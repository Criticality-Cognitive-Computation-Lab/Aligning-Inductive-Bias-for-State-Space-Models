import torch
import math
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import logging
import numpy as np

from utils.task_spectrum import get_seq2class_task_spectrum, normalize_task_spectrum

log = logging.getLogger(__name__)

def _resolve_device(device=None, tensor=None):
    if device is not None:
        if isinstance(device, torch.device):
            return device
        return torch.device(device)
    if tensor is not None:
        return tensor.device
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def ssm_impulse_response(A, B, dt, L, device=None):
    """
    General continuous-time SSM impulse response with ZOH discretization.

    x' = A x + B u

    A: (N, N)
    B: (N,)
    dt: scalar tensor
    L: length of impulse response
    """
    device = _resolve_device(device, tensor=A)
    A, B, dt = A.to(device), B.to(device), dt.to(device)
    
    N = A.shape[0]
    C = torch.ones((1, N), device=device, dtype=A.dtype)
    # ---- ZOH discretization ----
    #A_bar = torch.matrix_exp(A * dt)
    #I = torch.eye(N, device=device)
    #B_bar = torch.linalg.solve(A, (A_bar - I) @ B)
    A_bar, B_bar = zoh_discretize(A, B, dt)
    # ---- impulse response ----
    h = torch.zeros(L, device=device)
    A_power = torch.eye(N, device=device)

    for k in range(L):
        h[k] = C @ (A_power @ B_bar)
        A_power = A_bar @ A_power

    # ---- Toeplitz convolution matrix ----
    Tk = torch.zeros((L, L), device=device)
    i = torch.arange(L, device=device).view(-1, 1)
    j = torch.arange(L, device=device).view(1, -1)
    mask = i >= j
    Tk[mask] = h[(i - j)[mask]]

    return h, Tk

def find_ssm(trainloader,
             num_classes,
             lr=1e-3, 
             num_iterations=[1000], 
             verbose=True,
             init_ssm_params=None, 
             device=None,
             task_spectrum_method='fisher_log_power'):
    """
    Finds the optimal SSM parameters using the algebraic alignment method.

    Args:
        U_data (torch.Tensor): Input sequences, shape (num_samples, seq_len).
        Y_data (torch.Tensor): Output scalars for each sequence, shape (num_samples, num_classes).
        lr (float): Learning rate for the Adam optimizer.
        num_iterations (list): List of numbers of optimization steps.
        verbose (bool): If True, prints loss during training.
        init_ssm_params (dict): Initial SSM parameters with keys 'A', 'B', 'dt'.
        device (str): Device to run the optimization on ('cuda' or 'cpu').

    Returns:
        dict: A dictionary with the optimized SSM parameters 'A', 'B', 'C'.
        fft_to_plot (list): List of frequency spectra at specified iterations.
        losses (list): List of losses at specified iterations.
        there are len(num_iterations)+1 entries in result, including the initial parameters.
    """
    device = _resolve_device(
        device,
        tensor=init_ssm_params['A'] if init_ssm_params is not None else None,
    )

    for data in trainloader:
        U_batch, Y_batch = data
        U_batch = U_batch.to(device)
        Y_batch = Y_batch.to(device)
        seq_len = U_batch.shape[1]
        break
    
    _, task_spectrum = get_seq2class_task_spectrum(
        dataloader=trainloader,
        num_classes=num_classes,
        method=task_spectrum_method,
        device=device,
        sample_spacing=1.0 / seq_len,
    )
    task_spectrum_norm = normalize_task_spectrum(task_spectrum, mode='l2')
    fft_to_plot = [task_spectrum_norm.detach().cpu().numpy()]
    
    # --- Step 2: Parameterize the SSM ---
    if init_ssm_params is not None:
        A = nn.Parameter(init_ssm_params['A'].to(device))
        B = nn.Parameter(init_ssm_params['B'].to(device))
        dt = nn.Parameter(init_ssm_params['dt'].to(device))
    else:
        raise NotImplementedError("Random initialization not implemented for general SSMs.")
    
    # --- Step 3: Optimize ---
    optimizer = optim.Adam([A, B, dt], lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_iterations[-1], eta_min=lr/50)
    if verbose:
        log.info(f"Starting optimization for {num_classes} output dimension(s)...")
    origin_kernel, origin_Tk = ssm_impulse_response(A, B, dt, seq_len, device=device)
    origin_Tk = origin_Tk.detach()
    result = [{'A': A.detach(),
               'B': B.detach(),
               'dt': dt.detach(),
               'Tk': origin_Tk
               }]
    
    origin_fft = torch.abs(torch.fft.rfft(origin_kernel.detach(), dim=0))
    origin_fft = normalize_task_spectrum(origin_fft**2, mode='l2')
    fft_to_plot.append(origin_fft.detach().cpu().numpy())
    losses=[]
    
    for i in range(1,num_iterations[-1]+1):
        optimizer.zero_grad()
        
        k_bar, Tk = ssm_impulse_response(A, B, dt, seq_len, device=device)

        # --- Define frequency spectral loss ---
        ssm_spectrum = torch.abs(torch.fft.rfft(k_bar)) # One-sided frequency response of the SSM
        ssm_spectrum_norm = normalize_task_spectrum(ssm_spectrum**2, mode='l2')
        
        loss = torch.mean((ssm_spectrum_norm - task_spectrum_norm)**2)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if verbose and (i % 100 == 0 or i == num_iterations[-1]):
            log.info(f"Iteration {i:4d}/{num_iterations[-1]} | Loss: {loss.item()} | lr: {scheduler.get_last_lr()[0]:.2e}")
        if verbose and i in num_iterations:
            log.info(f"Loss at iteration {i} to plot: {loss.item()}")
        if i in num_iterations or i == 1:    
            losses.append(loss.item())
        
        if i in num_iterations:
            A_detach = A.detach()
            B_detach = B.detach()
            dt_detach = dt.detach()
            Tk = ssm_impulse_response(A_detach, B_detach, dt_detach, seq_len, device=device)[1]
            fft_to_plot.append(ssm_spectrum_norm.detach().cpu().numpy())
            result.append({
                'A': A_detach,
                'B': B_detach,
                'dt': dt_detach,
                'Tk': Tk
            })
    if verbose:
        log.info("Optimization finished.")
    return result, fft_to_plot, losses

def find_ssm_Suu(trainloader,
                num_classes,
                lr=1e-3, 
                num_iterations=[1000], 
                verbose=True,
                init_ssm_params=None, 
                device=None,
                task_spectrum_method='fisher_log_power'):
    """
    Finds optimal SSM parameters by matching the task's spectral profile via Gradient Descent.
    """
    device = _resolve_device(
        device,
        tensor=init_ssm_params['A'] if init_ssm_params is not None else None,
    )

    # --- Step 0: Warmup / Get shapes ---
    for data in trainloader:
        U_batch, _ = data
        seq_len = U_batch.shape[1]
        break
    _, task_spectrum = get_seq2class_task_spectrum(
        dataloader=trainloader,
        num_classes=num_classes,
        method=task_spectrum_method,
        device=device,
        sample_spacing=1.0 / seq_len,
    )
    target_magnitude = normalize_task_spectrum(task_spectrum, mode='sum')
    
    target_to_plot = target_magnitude.cpu().numpy()
    fft_to_plot = [target_to_plot]
    
    # --- Step 2: Parameterize the SSM ---
    if init_ssm_params is not None:
        A = nn.Parameter(init_ssm_params['A'].to(device).detach().requires_grad_(True))
        B = nn.Parameter(init_ssm_params['B'].to(device).detach().requires_grad_(True))
        log_dt = nn.Parameter(torch.log(init_ssm_params['dt'].to(device)).detach().requires_grad_(True))
    else:
        raise NotImplementedError("Random initialization not implemented.")
    
    # --- Step 3: Optimize ---
    optimizer = optim.Adam([A, B, log_dt], lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_iterations[-1], eta_min=lr/100)
    
    losses = []
    
    with torch.no_grad():
        dt_val = torch.exp(log_dt)
        init_k, init_Tk = ssm_impulse_response(A, B, dt_val, seq_len, device=device)
        result = [{'A': A.detach().clone(), 'B': B.detach().clone(), 'dt': dt_val.detach().clone(), 'Tk': init_Tk.detach()}]
    
    if verbose:
        log.info(f"Starting gradient-based optimization...")

    for i in range(1, num_iterations[-1] + 1):
        optimizer.zero_grad()
        
        dt = torch.exp(log_dt)
        k_bar, Tk = ssm_impulse_response(A, B, dt, seq_len, device=device)
        
        if k_bar.dim() > 1:
            k_bar_flat = torch.mean(k_bar, dim=-1)
        else:
            k_bar_flat = k_bar
            
        ssm_fft = torch.fft.rfft(k_bar_flat)
        ssm_magnitude = torch.abs(ssm_fft)
        
        ssm_magnitude_norm = normalize_task_spectrum(ssm_magnitude, mode='sum')
        
        # --- Loss Function ---
        # loss = torch.mean((ssm_magnitude_norm - target_magnitude)**2)
        loss = torch.mean((torch.log(ssm_magnitude_norm + 1e-6) - torch.log(target_magnitude + 1e-6))**2)
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_([A, B, log_dt], max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        
        # Logging & Saving
        if i in num_iterations or i == num_iterations[-1]:
            curr_loss = loss.item()
            losses.append(curr_loss)
            
            # Save visual data
            fft_to_plot.append(ssm_magnitude_norm.detach().cpu().numpy())
            
            # Save params
            result.append({
                'A': A.detach().clone(),
                'B': B.detach().clone(),
                'dt': torch.exp(log_dt).detach().clone(), # Save real dt
                'Tk': Tk.detach()
            })
            
        if verbose and (i % 100 == 0 or i == num_iterations[-1]):
            curr_loss = loss.item()
            log.info(f"Iter {i} | Loss: {curr_loss:.4e} | dt: {dt.mean().item():.3e} | lr: {scheduler.get_last_lr()[0]:.2e}")

    return result, fft_to_plot, losses

def find_ssm_direct(trainloader,
             num_classes,
             lr=1e-3, 
             num_iterations=[1000], 
             verbose=True,
             init_ssm_params=None, 
             device=None,
             task_spectrum_method='fisher_log_power'):
    device = _resolve_device(
        device,
        tensor=init_ssm_params['A'] if init_ssm_params is not None else None,
    )

    for data in trainloader:
        U_batch, Y_batch = data
        U_batch = U_batch.to(device)
        Y_batch = Y_batch.to(device)
        seq_len = U_batch.shape[1]
        break
    
    _, task_spectrum = get_seq2class_task_spectrum(
        dataloader=trainloader,
        num_classes=num_classes,
        method=task_spectrum_method,
        device=device,
        sample_spacing=1.0 / seq_len,
    )
    task_spectrum_norm = normalize_task_spectrum(task_spectrum, mode='l2')
    task_spectrum_np = task_spectrum_norm.detach().cpu().numpy()
    fft_to_plot = [task_spectrum_np]

    # --- Step 2: Parameterize the SSM ---
    if init_ssm_params is not None:
        A = nn.Parameter(init_ssm_params['A'].to(device))
        B = nn.Parameter(init_ssm_params['B'].to(device))
        dt = nn.Parameter(init_ssm_params['dt'].to(device))
    else:
        raise NotImplementedError("Random initialization not implemented for general SSMs.")
    
    N = A.shape[0]
    assert N % 2 == 0, "Currently only even-dimensional SSMs are supported."
    top = min(task_spectrum_np.shape[0], N//2)
    idx = np.argpartition(task_spectrum_np, -top)[-top:]
    indices = idx[np.argsort(task_spectrum_np[idx])[::-1]]
    freqs = indices * (2*math.pi) / seq_len / dt.item()
    # Construct A/B from the selected frequency bins. Any unused states must be
    # input-silent; otherwise short sequences leave zero-dynamics states with
    # nonzero B from the base initialization, which dominates the fitted spectrum.
    with torch.no_grad():
        original_B = B.detach().clone()
        A.zero_()
        A.diagonal().fill_(-0.5)
        B.zero_()
        for i in range(top):
            omega = float(freqs[i])
            decay = 0.1 if i < 6 else 0.5
            A_block = torch.tensor(
                [[-decay, omega], [-omega, -decay]],
                device=device,
                dtype=A.dtype,
            )
            A[2*i:2*i+2, 2*i:2*i+2] = A_block
            B[2*i] = original_B[2*i]
    if verbose:
        log.info(
            "Direct TDI initialized %d/%d resonant block(s); top frequency bins: %s",
            top,
            N // 2,
            indices[: min(8, len(indices))].tolist(),
        )
    #dt.data.fill_(0.1)
    # --- Step 3: Optimize ---
    optimizer = optim.Adam([A, B, dt], lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_iterations[-1], eta_min=lr/50)
    if verbose:
        log.info(f"Starting optimization for {num_classes} output dimension(s)...")
    origin_kernel, origin_Tk = ssm_impulse_response(A, B, dt, seq_len, device=device)
    origin_Tk = origin_Tk.detach()
    result = [{'A': A.detach().clone(),
               'B': B.detach().clone(),
               'dt': dt.detach().clone(),
               'Tk': origin_Tk
               }]
    
    origin_fft = torch.abs(torch.fft.rfft(origin_kernel.detach(), dim=0))
    origin_fft = normalize_task_spectrum(origin_fft**2, mode='l2')
    fft_to_plot.append(origin_fft.detach().cpu().numpy())
    losses=[]
    
    for i in range(1,num_iterations[-1]+1):
        optimizer.zero_grad()
        
        k_bar, Tk = ssm_impulse_response(A, B, dt, seq_len, device=device)

        # --- Define frequency spectral loss ---
        ssm_spectrum = torch.abs(torch.fft.rfft(k_bar)) # One-sided frequency response of the SSM
        ssm_spectrum_norm = normalize_task_spectrum(ssm_spectrum**2, mode='l2')
        
        loss = torch.mean((ssm_spectrum_norm - task_spectrum_norm)**2)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if verbose and (i % 100 == 0 or i == num_iterations[-1]):
            log.info(f"Iteration {i:4d}/{num_iterations[-1]} | Loss: {loss.item()} | lr: {scheduler.get_last_lr()[0]:.2e}")
        if verbose and i in num_iterations:
            log.info(f"Loss at iteration {i} to plot: {loss.item()}")
        if i in num_iterations or i == 1:    
            losses.append(loss.item())
        
        if i in num_iterations:
            A_detach = A.detach().clone()
            B_detach = B.detach().clone()
            dt_detach = dt.detach().clone()
            Tk = ssm_impulse_response(A_detach, B_detach, dt_detach, seq_len, device=device)[1]
            fft_to_plot.append(ssm_spectrum_norm.detach().cpu().numpy())
            result.append({
                'A': A_detach,
                'B': B_detach,
                'dt': dt_detach,
                'Tk': Tk
            })
    if verbose:
        log.info("Optimization finished.")
    return result, fft_to_plot, losses

def get_find_ssm_method(name):
    if name == 'direct':
        return find_ssm_direct
    elif name == 'backprop':
        return find_ssm
    elif name == 'Suu':
        return find_ssm_Suu
    else:
        raise ValueError(f"Unknown SSM finding method: {name}")
    
def zoh_discretize(A, B, dt):
    """
    ZOH discretization valid for singular A.
    """
    device = A.device
    N = A.shape[0]

    M = torch.zeros((N + 1, N + 1), device=device, dtype=A.dtype)
    M[:N, :N] = A
    M[:N, N] = B.squeeze(-1)

    Md = torch.matrix_exp(M * dt)

    A_bar = Md[:N, :N]
    B_bar = Md[:N, N]

    return A_bar, B_bar

def test_kernel():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    A = torch.tensor([[-0.5, -2.0],
                      [1.0, -0.5]], dtype=torch.float32).to(device)
    B = torch.tensor([[1.0],
                      [-2.4]], dtype=torch.float32).to(device)
    C = torch.tensor([[1.0, 1.0]], dtype=torch.float32).to(device)
    dt = torch.tensor(0.1, dtype=torch.float32).to(device)
    L = 10
    k_kernel, Tk = ssm_impulse_response(A, B, dt, L)
    input_sequence = torch.randn(L, 1).to(device)
    output_sequence = Tk @ input_sequence
    log.info("Output sequence:", output_sequence.squeeze().cpu().numpy())
    output_sequence_manual = []
    h0 = torch.zeros(2, 1).to(device)
    A_bar = torch.matrix_exp(A * dt)
    B_bar = torch.linalg.solve(A, (A_bar - torch.eye(2, device=device)) @ B)
    A_bar1, B_bar1 = zoh_discretize(A, B, dt)
    log.info("A_bar difference:", A_bar - A_bar1)
    log.info("B_bar difference:", B_bar - B_bar1)
    C_bar = C
    for t in range(L):
        ut = input_sequence[t].unsqueeze(0)
        h0 = A_bar @ h0 + B_bar @ ut
        yt = C_bar @ h0
        output_sequence_manual.append(yt.item())
    log.info("Manual output sequence:", output_sequence_manual)
    log.info("Difference:", output_sequence.squeeze().cpu().numpy() - torch.tensor(output_sequence_manual).numpy())
    #log.info("Impulse response kernel:", k_kernel)
    #log.info("Convolution matrix Tk:", Tk)
    
if __name__ == "__main__":
    test_kernel()
