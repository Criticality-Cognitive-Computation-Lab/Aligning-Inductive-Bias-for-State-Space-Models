import torch
import math
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim


def _continuous_labels_to_bins(Y_data, num_bins=10):
    """Convert scalar continuous targets to quantile bins for Fisher spectra."""
    values = Y_data.squeeze()
    if values.dim() != 1:
        values = values.reshape(values.shape[0], -1).mean(dim=1)

    unique_values = torch.unique(values)
    if unique_values.numel() <= 1:
        return torch.ones(values.shape[0], 1, device=values.device, dtype=Y_data.dtype)

    bins = min(num_bins, unique_values.numel())
    quantile_grid = torch.linspace(0, 1, bins + 1, device=values.device, dtype=values.dtype)[1:-1]
    boundaries = torch.quantile(values, quantile_grid)
    boundaries = torch.unique(boundaries)
    bin_ids = torch.bucketize(values, boundaries)
    return F.one_hot(bin_ids, num_classes=boundaries.numel() + 1).to(dtype=Y_data.dtype)


def compute_task_spectrum(U_data, Y_data, fisher_reg=1e-4, power_eps=1e-6):
    """Compute the task spectrum template used for S4D alignment."""
    if Y_data.dim() == 1:
        Y_data = Y_data.unsqueeze(1)

    if Y_data.shape[1] == 1:
        Y_data = _continuous_labels_to_bins(Y_data)

    class_counts = Y_data.sum(dim=0)
    class_priors = class_counts / class_counts.sum().clamp_min(1.0)

    U_fft = torch.fft.rfft(U_data, dim=1)
    log_power = torch.log(torch.abs(U_fft) ** 2 + power_eps)

    class_log_power_sum = log_power.T @ Y_data
    class_log_power_sq_sum = (log_power ** 2).T @ Y_data

    safe_counts = class_counts.clamp_min(1.0).unsqueeze(0)
    class_log_power_mean = class_log_power_sum / safe_counts
    class_log_power_var = class_log_power_sq_sum / safe_counts - class_log_power_mean ** 2
    class_log_power_var = class_log_power_var.clamp_min(0.0)

    global_log_power_mean = torch.sum(
        class_log_power_mean * class_priors.unsqueeze(0),
        dim=1,
        keepdim=True,
    )
    between_class = torch.sum(
        ((class_log_power_mean - global_log_power_mean) ** 2) * class_priors.unsqueeze(0),
        dim=1,
    )
    within_class = torch.sum(class_log_power_var * class_priors.unsqueeze(0), dim=1)
    return between_class / (within_class + fisher_reg)


def init_from_task_peaks(task_spectrum, state_size, seq_len, device, base_log_A_real, delta, log_A_real_drop=1.0):
    num_modes = base_log_A_real.numel()
    positive_spectrum = task_spectrum
    top = min(num_modes, positive_spectrum.numel())
    peak_values, peak_indices = torch.topk(positive_spectrum, k=top)
    sorted_peak_indices = torch.argsort(peak_indices)
    peak_indices = peak_indices[sorted_peak_indices]
    peak_values = peak_values[sorted_peak_indices]

    delta = delta.to(device).clamp_min(1e-8)
    A_imag = torch.zeros(num_modes, device=device)
    A_imag[:top] = 2 * math.pi * peak_indices.to(device=device, dtype=A_imag.dtype) / (seq_len * delta)
    if top < num_modes:
        fallback_indices = torch.arange(top, num_modes, device=device, dtype=A_imag.dtype)
        A_imag[top:] = 2 * math.pi * fallback_indices / (seq_len * delta)

    log_A_real = base_log_A_real.to(device).clone()
    peak_strength = peak_values / peak_values.max().clamp_min(1e-8)
    log_A_real[:top] = log_A_real[:top] - log_A_real_drop * peak_strength.to(device=device, dtype=log_A_real.dtype)
    return A_imag, log_A_real


def s4d_impulse_response(A, C, dt, L, device='cuda'):
    """
    Computes the impulse response of an S4D.
    This function handles the ZOH discretization.
    """
    A, C, dt = A.to(device), C.to(device), dt.to(device)
    dtA = A * dt
    K = dtA.unsqueeze(-1) * torch.arange(L,device=device)
    C = C * (torch.exp(dtA) - 1.) / A
    k_kernel = 2 * torch.einsum('n, nl -> l', C, torch.exp(K)).real
    Tk = torch.zeros((L, L), dtype=torch.float32, device=device)
    i = torch.arange(L, device=device).view(-1, 1)
    j = torch.arange(L, device=device).view(1, -1)
    mask = i >= j
    index_matrix = (i - j).clamp(min=0)
    Tk[mask] = k_kernel[index_matrix[mask]]
    return k_kernel, Tk

def find_s4d(U_data, Y_data, seq_len, state_size, learning_rate=1e-3, num_iterations=[1000], verbose=True,
    init_ssm_params=None, device='cuda'):
    """
    Finds the optimal SSM parameters using the algebraic alignment method.

    Args:
        U_data (torch.Tensor): Input sequences, shape (num_samples, seq_len).
        Y_data (torch.Tensor): Output scalars for each sequence, shape (num_samples, label_dim).
        seq_len (int): The length of the sequences (L).
        state_size (int): The desired state size of the SSM (N).
        learning_rate (float): Learning rate for the Adam optimizer.
        num_iterations (list): List of numbers of optimization steps.
        verbose (bool): If True, prints loss during training.

    Returns:
        dict: A dictionary with the optimized SSM parameters 'A', 'B', 'C', 'Delta'.
        fft_to_plot (list): List of frequency spectra at specified iterations.
        losses (list): List of losses at specified iterations.
    """
    device = U_data.device
    # --- Step 1: Characterize the Task (for multi-label y) ---
    if Y_data.dim() == 1:
        Y_data = Y_data.unsqueeze(1)

    label_dim = Y_data.shape[1]
    task_spectrum = compute_task_spectrum(U_data, Y_data)
    task_spectrum_plot = F.normalize(task_spectrum, p=2, dim=0).cpu().numpy()
    task_spectrum_norm = F.normalize(task_spectrum, p=2, dim=0)

    # --- Step 2: Parameterize the SSM (same as before) ---
    if init_ssm_params is not None:
        raw_C = init_ssm_params['C'].to(device)
        raw_log_dt = torch.log(init_ssm_params['Delta']).to(device)
        raw_log_A_real = init_ssm_params['log_A_real'].to(device)
        raw_A_imag = init_ssm_params['A_imag'].to(device)
        A_imag_init, log_A_real_init = init_from_task_peaks(
            task_spectrum,
            state_size,
            seq_len,
            device,
            raw_log_A_real,
            init_ssm_params['Delta'],
        )
    else:
        raw_C = torch.randn(state_size//2, dtype=torch.cfloat, device=device)
        log_dt_init = torch.rand(1) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        raw_log_dt = log_dt_init.to(device)
        raw_log_A_real = torch.log(0.5 * torch.ones(state_size//2, device=device))
        raw_A_imag = math.pi * torch.arange(state_size//2, device=device)
        delta_init = torch.exp(log_dt_init).to(device)
        A_imag_init, log_A_real_init = init_from_task_peaks(
            task_spectrum,
            state_size,
            seq_len,
            device,
            raw_log_A_real,
            delta_init,
        )

    C = nn.Parameter(raw_C)
    log_dt = nn.Parameter(raw_log_dt)
    log_A_real = nn.Parameter(log_A_real_init)
    A_imag = nn.Parameter(A_imag_init)
        
    # --- Step 3: Optimize ---
    optimizer = optim.Adam([log_A_real, C, log_dt, A_imag], lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_iterations[-1], eta_min=learning_rate/50)
    if verbose:
        print(f"Starting optimization for {label_dim} output dimension(s)...")

    raw_kernel, raw_Tk = s4d_impulse_response(torch.complex(-torch.exp(raw_log_A_real), raw_A_imag), raw_C, torch.exp(raw_log_dt), seq_len, device=device)
    raw_fft = torch.abs(torch.fft.rfft(raw_kernel.detach(), dim=0))
    raw_fft_norm = F.normalize(raw_fft**2, p=2, dim=0)
    raw_loss = torch.mean((raw_fft_norm - task_spectrum_norm)**2).item()

    origin_kernel, origin_Tk = s4d_impulse_response(torch.complex(-torch.exp(log_A_real), A_imag), C, torch.exp(log_dt), seq_len, device=device)
    origin_Tk = origin_Tk.detach()
    origin_fft = torch.abs(torch.fft.rfft(origin_kernel.detach(), dim=0))
    origin_fft_norm = F.normalize(origin_fft**2, p=2, dim=0)
    origin_loss = torch.mean((origin_fft_norm - task_spectrum_norm)**2).item()
    result = [
        {'A_imag': raw_A_imag.detach(),
         'log_A_real': raw_log_A_real.detach(),
         'C': raw_C.detach(),
         'Delta': torch.exp(raw_log_dt).detach(),
         'Tk': raw_Tk.detach()},
        {'A_imag': A_imag.detach(),
         'log_A_real': log_A_real.detach(),
         'C': C.detach(),
         'Delta': torch.exp(log_dt).detach(),
         'Tk': origin_Tk}
    ]
    
    fft_to_plot = [task_spectrum_plot]
    fft_to_plot.append(raw_fft_norm.cpu().numpy())
    fft_to_plot.append(origin_fft_norm.cpu().numpy())
    losses=[raw_loss, origin_loss]
    for i in range(1,num_iterations[-1]+1):
        optimizer.zero_grad()
        
        A = torch.complex(-torch.exp(log_A_real), A_imag)
        Delta = torch.exp(log_dt)

        k_bar, Tk = s4d_impulse_response(A, C, Delta, seq_len, device=device)

        # --- Define frequency spectral loss ---
        ssm_spectrum = torch.abs(torch.fft.rfft(k_bar)) # One-sided frequency response of the SSM
        ssm_spectrum_norm = F.normalize(ssm_spectrum**2, p=2, dim=0)
        loss = torch.mean((ssm_spectrum_norm - task_spectrum_norm)**2)

        loss.backward()
        optimizer.step()
        scheduler.step()
        if verbose and (i % 100 == 0 or i == num_iterations[-1]):
            print(f"Iteration {i:4d}/{num_iterations[-1]} | Loss: {loss.item()}")
        if verbose and i in num_iterations:
            print(f"Loss at iteration {i} to plot: {loss.item()}")
        if i in num_iterations:
            losses.append(loss.item())
        
        if i in num_iterations:
            log_A_real_detach = log_A_real.detach()
            A_imag_detach = A_imag.detach()
            log_dt_detach = log_dt.detach()
            C_detach = C.detach()
            A = torch.complex(-torch.exp(log_A_real_detach), A_imag_detach)
            Tk = s4d_impulse_response(A, C_detach, torch.exp(log_dt_detach), seq_len, device=device)[1]
            fft_to_plot.append(ssm_spectrum_norm.detach().cpu().numpy())
            result.append({
                'A': A,
                'log_A_real': log_A_real_detach,
                'A_imag': A_imag_detach,
                'C': C_detach,
                'Delta': torch.exp(log_dt_detach),
                'Tk': Tk
            })

    if verbose:
        print("Optimization finished.")

    return result, fft_to_plot, losses
