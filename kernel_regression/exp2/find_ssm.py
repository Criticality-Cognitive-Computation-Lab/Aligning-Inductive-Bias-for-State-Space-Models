import torch
import math
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import logging
import numpy as np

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
             device=None):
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
    
    C_uy = torch.zeros((seq_len, num_classes), device=device, dtype=U_batch.dtype)
    total_samples = 0
    # --- Step 1: Characterize the Task (for multi-label y) ---
    # Compute the full L x num_classes cross-covariance matrix C_uy.
    for U_batch, Y_batch in trainloader:
        U_batch = U_batch.to(device)
        Y_batch = Y_batch.to(device)
        if U_batch.dim() == 3:
            U_batch = torch.mean(U_batch, dim=-1)
        if Y_batch.dim() == 1 and num_classes == 1:
            Y_batch = Y_batch.unsqueeze(1)
        # One-hot encoding for classification tasks
        if num_classes > 1:
            Y_batch_onehot = torch.zeros((Y_batch.size(0), num_classes), device=device, dtype=U_batch.dtype)
            Y_batch_onehot.scatter_(1, Y_batch.unsqueeze(1), 1.0)
            Y_batch = Y_batch_onehot
        C_uy += U_batch.T @ Y_batch
        total_samples += U_batch.size(0)
    C_uy /= total_samples
    C_uy_fft = torch.mean(torch.abs(torch.fft.fft(C_uy, dim=0)),dim=1)
    C_uy_fft = F.normalize(C_uy_fft, p=2, dim=0).cpu().numpy()
    fft_to_plot = [C_uy_fft[:seq_len//2]]
    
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
    
    origin_fft = torch.abs(torch.fft.fft(origin_kernel.detach(), dim=0))
    origin_fft = F.normalize(origin_fft**2, p=2, dim=0)
    fft_to_plot.append((origin_fft.cpu().numpy())[:seq_len//2])
    losses=[]
    task_spectrum = torch.mean(torch.abs(torch.fft.fft(C_uy, dim=0)), dim=1) # Average frequency response of the task
    task_spectrum_norm = F.normalize(task_spectrum, p=2, dim=0)
    
    for i in range(1,num_iterations[-1]+1):
        optimizer.zero_grad()
        
        k_bar, Tk = ssm_impulse_response(A, B, dt, seq_len, device=device)

        # --- Define frequency spectral loss ---
        ssm_spectrum = torch.abs(torch.fft.fft(k_bar)) # Frequency response of the SSM
        ssm_spectrum_norm = F.normalize(ssm_spectrum**2, p=2, dim=0)
        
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
            fft_to_plot.append((ssm_spectrum_norm.detach().cpu().numpy())[:seq_len//2])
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
                device=None):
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
    # Initialize accumulators
    C_uy_accum = torch.zeros((seq_len, num_classes), device=device)
    S_uu_accum = torch.zeros((seq_len,), device=device)
    total_samples = 0
    
    # --- Step 1: Characterize the Task (Whitening) ---
    with torch.no_grad():
        for U_batch, Y_batch in trainloader:
            U_batch = U_batch.to(device).float()
            Y_batch = Y_batch.to(device)
            
            # 处理多维输入: 取平均或展平，视具体任务而定
            if U_batch.dim() == 3: 
                U_batch = torch.mean(U_batch, dim=-1)
            
            # Label 处理
            if Y_batch.dim() == 1:
                Y_onehot = torch.nn.functional.one_hot(Y_batch.long(), num_classes=num_classes).float()
            else:
                Y_onehot = Y_batch.float()
            
            # Time Domain Cross-Correlation
            C_uy_accum += U_batch.T @ Y_onehot
            
            # Frequency Domain Input Power Spectrum (PSD)
            U_fft = torch.fft.fft(U_batch, dim=1)
            S_uu_accum += torch.mean(torch.abs(U_fft)**2, dim=0)
            
            total_samples += U_batch.size(0)

    C_uy_mean = C_uy_accum / total_samples
    S_uu_mean = S_uu_accum / total_samples
    
    #Target Response H(w)
    C_uy_fft = torch.fft.fft(C_uy_mean, dim=0)
    S_uy = torch.mean(torch.abs(C_uy_fft), dim=1)
    
    #|H| = |S_uy| / S_uu
    #target_magnitude = S_uy / (S_uu_mean + 1e-8)
    target_magnitude = S_uy
    target_magnitude = target_magnitude / (torch.sum(target_magnitude) + 1e-8)
    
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
            
        ssm_fft = torch.fft.fft(k_bar_flat)
        ssm_magnitude = torch.abs(ssm_fft)
        
        ssm_magnitude_norm = ssm_magnitude / (torch.sum(ssm_magnitude) + 1e-8)
        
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
             device=None):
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
    
    C_uy = torch.zeros((seq_len, num_classes), device=device, dtype=U_batch.dtype)
    total_samples = 0
    # --- Step 1: Characterize the Task (for multi-label y) ---
    # Compute the full L x num_classes cross-covariance matrix C_uy.
    for U_batch, Y_batch in trainloader:
        U_batch = U_batch.to(device)
        Y_batch = Y_batch.to(device)
        if U_batch.dim() == 3:
            U_batch = torch.mean(U_batch, dim=-1)
        if Y_batch.dim() == 1 and num_classes == 1:
            Y_batch = Y_batch.unsqueeze(1)
        # One-hot encoding for classification tasks
        if num_classes > 1:
            Y_batch_onehot = torch.zeros((Y_batch.size(0), num_classes), device=device, dtype=U_batch.dtype)
            Y_batch_onehot.scatter_(1, Y_batch.unsqueeze(1), 1.0)
            Y_batch = Y_batch_onehot
        C_uy += U_batch.T @ Y_batch
        total_samples += U_batch.size(0)
    C_uy /= total_samples
    C_uy_fft = torch.mean(torch.abs(torch.fft.fft(C_uy, dim=0)),dim=1)
    C_uy_fft = F.normalize(C_uy_fft, p=2, dim=0).cpu().numpy()[:seq_len//2]
    fft_to_plot = [C_uy_fft]

    # --- Step 2: Parameterize the SSM ---
    if init_ssm_params is not None:
        A = nn.Parameter(init_ssm_params['A'].to(device))
        B = nn.Parameter(init_ssm_params['B'].to(device))
        dt = nn.Parameter(init_ssm_params['dt'].to(device))
    else:
        raise NotImplementedError("Random initialization not implemented for general SSMs.")
    
    N = A.shape[0]
    assert N % 2 == 0, "Currently only even-dimensional SSMs are supported."
    top = min(seq_len//2, N//2)
    idx = np.argpartition(C_uy_fft, -top)[-top:]
    indices = idx[np.argsort(C_uy_fft[idx])[::-1]]
    freqs = indices * (2*math.pi) / seq_len / dt.item()
    #Construct A matrix with these frequencies
    A.data.zero_()
    for i in range(top):
        omega = freqs[i]
        if i <= 5:
            A_block = torch.tensor([[-0.1, omega],
                                [-omega, -0.1]], device=device)
        else:
            A_block = torch.tensor([[-0.5, omega],
                                [-omega, -0.5]], device=device)
        A.data[2*i:2*i+2, 2*i:2*i+2] = A_block
    #dt.data.fill_(0.1)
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
    
    origin_fft = torch.abs(torch.fft.fft(origin_kernel.detach(), dim=0))
    origin_fft = F.normalize(origin_fft**2, p=2, dim=0)
    fft_to_plot.append((origin_fft.cpu().numpy())[:seq_len//2])
    losses=[]
    task_spectrum = torch.mean(torch.abs(torch.fft.fft(C_uy, dim=0)), dim=1) # Average frequency response of the task
    task_spectrum_norm = F.normalize(task_spectrum, p=2, dim=0)
    
    for i in range(1,num_iterations[-1]+1):
        optimizer.zero_grad()
        
        k_bar, Tk = ssm_impulse_response(A, B, dt, seq_len, device=device)

        # --- Define frequency spectral loss ---
        ssm_spectrum = torch.abs(torch.fft.fft(k_bar)) # Frequency response of the SSM
        ssm_spectrum_norm = F.normalize(ssm_spectrum**2, p=2, dim=0)
        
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
            fft_to_plot.append((ssm_spectrum_norm.detach().cpu().numpy())[:seq_len//2])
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
