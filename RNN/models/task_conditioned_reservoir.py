from typing import Dict, Optional

import torch

from .hippo import transition


EPS = 1e-8


def _weighted_quantile_indices(weights: torch.Tensor, count: int) -> torch.Tensor:
    if count <= 0:
        return torch.empty(0, dtype=torch.long, device=weights.device)
    weights = weights / weights.sum().clamp_min(EPS)
    cdf = torch.cumsum(weights, dim=0)
    targets = (torch.arange(count, device=weights.device, dtype=weights.dtype) + 0.5) / count
    indices = torch.searchsorted(cdf, targets)
    return indices.clamp(max=weights.numel() - 1)


def _build_resonant_blocks(
    omega: torch.Tensor,
    alpha: torch.Tensor,
    gain: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mode_count = omega.numel()
    size = 2 * mode_count
    A = torch.zeros(size, size, device=omega.device, dtype=omega.dtype)
    B = torch.zeros(size, device=omega.device, dtype=omega.dtype)

    for mode_idx in range(mode_count):
        start = 2 * mode_idx
        A[start, start] = -alpha[mode_idx]
        A[start, start + 1] = -omega[mode_idx]
        A[start + 1, start] = omega[mode_idx]
        A[start + 1, start + 1] = -alpha[mode_idx]
        B[start] = gain[mode_idx]

    return A, B


def _block_diag_with_optional_base(
    task_A: torch.Tensor,
    task_B: torch.Tensor,
    base_A: Optional[torch.Tensor],
    base_B: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    if base_A is None or base_A.numel() == 0:
        return task_A, task_B
    total_size = task_A.shape[0] + base_A.shape[0]
    A = torch.zeros(total_size, total_size, device=task_A.device, dtype=task_A.dtype)
    B = torch.zeros(total_size, device=task_A.device, dtype=task_A.dtype)
    task_size = task_A.shape[0]
    A[:task_size, :task_size] = task_A
    A[task_size:, task_size:] = base_A
    B[:task_size] = task_B
    B[task_size:] = base_B
    return A, B


def _bounded_low_rank_residual(
    left: Optional[torch.Tensor],
    right: Optional[torch.Tensor],
    scale: float,
) -> Optional[torch.Tensor]:
    if left is None or right is None or left.numel() == 0 or right.numel() == 0 or scale <= 0:
        return None
    rank = left.shape[1]
    if rank == 0:
        return None
    bounded_left = torch.tanh(left)
    bounded_right = torch.tanh(right)
    return scale * (bounded_left @ bounded_right.transpose(0, 1)) / float(rank)


def extract_resonant_block_parameters(block_A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if block_A.numel() == 0:
        empty = torch.empty(0, device=block_A.device, dtype=block_A.dtype)
        return empty, empty
    if block_A.dim() != 2 or block_A.shape[0] != block_A.shape[1]:
        raise ValueError("Expected a square matrix when extracting resonant block parameters.")
    if block_A.shape[0] % 2 != 0:
        raise ValueError("Resonant block extraction requires an even block size.")

    mode_count = block_A.shape[0] // 2
    alpha = torch.empty(mode_count, device=block_A.device, dtype=block_A.dtype)
    omega = torch.empty(mode_count, device=block_A.device, dtype=block_A.dtype)

    for mode_idx in range(mode_count):
        start = 2 * mode_idx
        block = block_A[start:start + 2, start:start + 2]
        alpha[mode_idx] = -0.5 * (block[0, 0] + block[1, 1])
        omega[mode_idx] = 0.5 * (block[1, 0] - block[0, 1])

    return alpha.clamp_min(1e-4), omega


def build_task_conditioned_template(
    trainloader,
    num_classes: int,
    hidden_size: int,
    base_dt: float,
    device: torch.device,
    task_spectrum_method: str = "fisher_log_power",
    base_family: str = "foud",
    base_mode_ratio: float = 0.25,
    alpha_min: float = 0.05,
    alpha_max: float = 1.0,
    gain_min: float = 0.1,
    gain_scale: float = 1.0,
    zoom_strength: float = 1.0,
    zoom_min: float = 0.5,
    zoom_max: float = 2.0,
) -> Dict[str, torch.Tensor]:
    from utils.task_spectrum import get_seq2class_task_spectrum, normalize_task_spectrum

    if hidden_size % 2 != 0:
        raise ValueError("Task-conditioned reservoir requires an even hidden_size.")
    if num_classes <= 1:
        raise ValueError("Task-conditioned reservoir only supports seq2class tasks.")

    seq_len = None
    for u_batch, _ in trainloader:
        seq_len = u_batch.shape[1]
        break
    if seq_len is None:
        raise ValueError("Cannot build task-conditioned reservoir from an empty trainloader.")

    freqs, task_spectrum = get_seq2class_task_spectrum(
        dataloader=trainloader,
        num_classes=num_classes,
        method=task_spectrum_method,
        device=device,
        sample_spacing=1.0 / seq_len,
    )
    task_spectrum = normalize_task_spectrum(task_spectrum, mode="sum")

    num_modes = hidden_size // 2
    base_modes = int(round(num_modes * base_mode_ratio))
    if num_modes > 1:
        base_modes = min(max(base_modes, 0), num_modes - 1)
    else:
        base_modes = 0
    task_modes = num_modes - base_modes

    positive_mask = freqs > 0
    positive_freqs = freqs[positive_mask]
    positive_spectrum = task_spectrum[positive_mask]
    if positive_freqs.numel() == 0:
        positive_freqs = freqs
        positive_spectrum = task_spectrum
    if positive_spectrum.sum() <= 0:
        positive_spectrum = torch.ones_like(positive_spectrum) / positive_spectrum.numel()

    spectral_centroid = torch.sum(positive_freqs * positive_spectrum) / positive_spectrum.sum().clamp_min(EPS)
    reference_centroid = positive_freqs.mean().clamp_min(1.0)
    dt_zoom = torch.clamp((spectral_centroid / reference_centroid) ** zoom_strength, zoom_min, zoom_max)
    dt_template = torch.tensor(base_dt, device=device, dtype=task_spectrum.dtype) * dt_zoom

    selected_idx = _weighted_quantile_indices(positive_spectrum, task_modes)
    selected_freqs = positive_freqs[selected_idx]
    selected_strengths = positive_spectrum[selected_idx] / positive_spectrum.max().clamp_min(EPS)
    discrete_phase = 2 * torch.pi * selected_freqs / float(seq_len)
    omega_template = discrete_phase / dt_template
    alpha_template = alpha_min + (alpha_max - alpha_min) * (1.0 - selected_strengths)
    gain_template = gain_min + gain_scale * selected_strengths

    if base_modes > 0:
        base_A_np, base_B_np = transition(base_family, 2 * base_modes)
        base_A = torch.tensor(base_A_np, dtype=task_spectrum.dtype, device=device)
        base_B = torch.tensor(base_B_np, dtype=task_spectrum.dtype, device=device).reshape(-1)
    else:
        base_A = torch.empty(0, 0, dtype=task_spectrum.dtype, device=device)
        base_B = torch.empty(0, dtype=task_spectrum.dtype, device=device)

    return {
        "task_omega": omega_template,
        "task_alpha": alpha_template,
        "task_gain": gain_template,
        "base_A": base_A,
        "base_B": base_B,
        "dt": dt_template,
        "task_modes": torch.tensor(task_modes, device=device),
        "base_modes": torch.tensor(base_modes, device=device),
        "task_spectrum": task_spectrum,
    }


def assemble_task_conditioned_state_space(
    task_omega_template: torch.Tensor,
    task_alpha_template: torch.Tensor,
    task_gain_template: torch.Tensor,
    base_A: torch.Tensor,
    base_B: torch.Tensor,
    dt_template: torch.Tensor,
    residual_scale: float = 0.1,
    delta_a_left: Optional[torch.Tensor] = None,
    delta_a_right: Optional[torch.Tensor] = None,
    delta_a_scale: float = 0.0,
    delta_b: Optional[torch.Tensor] = None,
    delta_b_scale: float = 0.0,
    delta_omega: Optional[torch.Tensor] = None,
    delta_alpha: Optional[torch.Tensor] = None,
    delta_gain: Optional[torch.Tensor] = None,
    delta_dt: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    omega = task_omega_template
    alpha = task_alpha_template
    gain = task_gain_template
    dt = dt_template

    if delta_omega is not None:
        omega = task_omega_template * torch.exp(residual_scale * torch.tanh(delta_omega))
    if delta_alpha is not None:
        alpha = task_alpha_template * torch.exp(residual_scale * torch.tanh(delta_alpha))
    if delta_gain is not None:
        gain = task_gain_template * torch.exp(residual_scale * torch.tanh(delta_gain))
    if delta_dt is not None:
        dt = dt_template * torch.exp(residual_scale * torch.tanh(delta_dt))

    alpha = alpha.clamp_min(1e-4)
    gain = gain.clamp_min(1e-4)
    dt = dt.clamp_min(1e-5)

    task_A, task_B = _build_resonant_blocks(omega, alpha, gain)
    A, B = _block_diag_with_optional_base(task_A, task_B, base_A, base_B)
    low_rank_delta_A = _bounded_low_rank_residual(delta_a_left, delta_a_right, delta_a_scale)
    if low_rank_delta_A is not None:
        A = A + low_rank_delta_A.to(device=A.device, dtype=A.dtype)
    if delta_b is not None and delta_b.numel() > 0 and delta_b_scale > 0:
        B = B + delta_b_scale * torch.tanh(delta_b).to(device=B.device, dtype=B.dtype)
    return A, B, dt
