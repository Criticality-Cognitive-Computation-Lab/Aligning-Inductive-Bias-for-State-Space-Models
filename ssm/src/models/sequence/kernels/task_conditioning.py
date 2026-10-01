from typing import Dict, Mapping, Optional

import math
import os

import torch
import torch.nn as nn
import torch.optim as optim

from .task_spectrum import estimate_seq2class_task_spectra, normalize_task_spectrum, smooth_task_spectrum


EPS = 1e-8
_TASK_SPECTRUM_CACHE = {}


def _freeze_for_cache(value):
    """Convert nested config values into a stable, hashable cache key."""
    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _freeze_for_cache(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_for_cache(item) for item in value)
    return value


def _clone_spectrum_info(info: Dict, device: Optional[torch.device]) -> Dict:
    """Return independent tensors so one layer cannot mutate another's target."""
    cloned = {}
    for key, value in info.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().clone()
            if device is not None:
                value = value.to(device)
        cloned[key] = value
    return cloned


def resolve_task_conditioning_mode(task_spectrum_config: Optional[Dict]) -> str:
    cfg = task_spectrum_config or {}
    spectral_bias_cfg = cfg.get("spectral_bias") or {}
    spectral_bias_enabled = bool(spectral_bias_cfg.get("enabled", False))
    tdi_enabled = bool(cfg.get("tdi", False))

    if tdi_enabled and spectral_bias_enabled:
        raise ValueError("TDI and spectral bias are mutually exclusive. Please enable only one mode.")
    if spectral_bias_enabled:
        mode = spectral_bias_cfg.get("mode", "hard")
        if mode not in {"hard", "soft"}:
            raise ValueError("spectral_bias.mode must be 'hard' or 'soft'.")
        return f"spectral_bias_{mode}"
    if tdi_enabled:
        return "tdi"
    return "baseline"


def estimate_task_spectrum_from_config(
    trainloader,
    task_spectrum_config: Optional[Dict],
    device: Optional[torch.device],
) -> Dict[str, torch.Tensor]:
    cfg = task_spectrum_config or {}
    cache_key = (id(trainloader), _freeze_for_cache(cfg))
    cached = _TASK_SPECTRUM_CACHE.get(cache_key)
    if cached is not None and cached[0] is trainloader:
        return _clone_spectrum_info(cached[1], device)
    common_cfg = cfg.get("task_spectrum") or {}
    spectral_bias_cfg = cfg.get("spectral_bias") or {}

    method = cfg.get("task_spectrum_method", "fisher_log_power")
    if spectral_bias_cfg.get("enabled", False):
        method = spectral_bias_cfg.get("task_spectrum_method", method)

    normalization = common_cfg.get("normalization", "l2")
    sample_spacing = common_cfg.get("sample_spacing", None)
    fisher_reg = float(common_cfg.get("fisher_reg", 1e-4))
    power_eps = float(common_cfg.get("power_eps", 1e-6))
    fisher_mode = str(common_cfg.get("fisher_log_power_mode", "normal")).lower()
    fisher_smoothing_kernel_size = int(common_cfg.get("fisher_smoothing_kernel_size", 9))
    fisher_smoothing_passes = int(common_cfg.get("fisher_smoothing_passes", 1))
    label_permutation_cfg = common_cfg.get("label_permutation") or {}
    label_permutation = bool(label_permutation_cfg.get("enabled", False))
    label_permutation_seed = int(label_permutation_cfg.get("seed", 0))

    spectra = estimate_seq2class_task_spectra(
        dataloader=trainloader,
        num_classes=None,
        device=device,
        sample_spacing=sample_spacing,
        fisher_reg=fisher_reg,
        power_eps=power_eps,
        label_permutation=label_permutation,
        label_permutation_seed=label_permutation_seed,
    )
    freqs = spectra["freqs"]
    resolved_method = "repo_current" if method == "original" else method
    task_spectrum = spectra[resolved_method]
    if resolved_method == "fisher_log_power":
        if fisher_mode in {"normal", "separate"}:
            pass
        elif fisher_mode == "smooth":
            task_spectrum = smooth_task_spectrum(
                task_spectrum,
                kernel_size=fisher_smoothing_kernel_size,
                passes=fisher_smoothing_passes,
            )
        else:
            raise ValueError(
                "task_spectrum.fisher_log_power_mode must be one of "
                "'normal', 'smooth', or 'separate'."
            )
    result = {
        "freqs": freqs,
        "task_spectrum": task_spectrum,
        "task_spectrum_normalized": normalize_task_spectrum(task_spectrum, mode=normalization),
        "sequence_length": int(spectra["sequence_length"]),
        "method": method,
        "normalization": normalization,
        "fisher_log_power_mode": fisher_mode if resolved_method == "fisher_log_power" else "normal",
        "label_permutation": label_permutation,
        "label_permutation_seed": label_permutation_seed,
    }
    # Keep CPU copies: every layer gets the same spectrum without retaining an
    # extra GPU allocation or sharing mutable tensors.
    _TASK_SPECTRUM_CACHE[cache_key] = (
        trainloader,
        _clone_spectrum_info(result, torch.device("cpu")),
    )
    return result


def s4d_impulse_response(A: torch.Tensor, C: torch.Tensor, dt: torch.Tensor, length: int) -> torch.Tensor:
    dtA = A * dt
    steps = torch.arange(length, device=A.device, dtype=A.real.dtype)
    kernel = dtA.unsqueeze(-1) * steps
    coeff = C * (torch.exp(dtA) - 1.0) / A
    response = 2 * torch.einsum("n,nl->l", coeff, torch.exp(kernel)).real
    return response


def fit_s4d_with_task_spectrum(
    task_spectrum: torch.Tensor,
    sequence_length: int,
    init_A: torch.Tensor,
    init_C: torch.Tensor,
    init_dt: torch.Tensor,
    normalization: str = "l2",
    learning_rate: float = 1e-3,
    num_iterations: int = 500,
    device: Optional[torch.device] = None,
    verbose: bool = True,
    log_every: int = 100,
    save_spectrum_plot: bool = True,
    plot_path: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    if device is None:
        device = init_A.device

    task_spectrum = task_spectrum.to(device)
    init_A = init_A.to(device)
    init_C = init_C.to(device)
    init_dt = init_dt.to(device)

    log_A_real = nn.Parameter(torch.log((-init_A.real).clamp_min(1e-4)))
    A_imag = nn.Parameter((-init_A.imag).clamp_min(0.0))
    C = nn.Parameter(init_C.reshape(-1).clone())
    log_dt = nn.Parameter(torch.log(init_dt.clamp_min(1e-6)))

    optimizer = optim.Adam([log_A_real, A_imag, C, log_dt], lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(num_iterations)),
        eta_min=learning_rate / 50.0,
    )

    target = normalize_task_spectrum(task_spectrum, mode=normalization)
    with torch.no_grad():
        initial_A = torch.complex(-torch.exp(log_A_real), -A_imag)
        initial_dt = torch.exp(log_dt)
        initial_kernel = s4d_impulse_response(initial_A, C, initial_dt, sequence_length)
        initial_spectrum = normalize_task_spectrum(torch.abs(torch.fft.rfft(initial_kernel)) ** 2, mode=normalization)
        initial_loss = torch.mean((initial_spectrum - target) ** 2)
    if verbose:
        print(
            f"[TDI] start | iterations={int(num_iterations)} "
            f"| lr={learning_rate:.2e} | initial_loss={initial_loss.item():.6e}"
        )

    last_loss = initial_loss
    for iteration in range(1, int(num_iterations) + 1):
        optimizer.zero_grad()
        A = torch.complex(-torch.exp(log_A_real), -A_imag)
        dt = torch.exp(log_dt)
        kernel = s4d_impulse_response(A, C, dt, sequence_length)
        ssm_spectrum = torch.abs(torch.fft.rfft(kernel))
        ssm_spectrum = normalize_task_spectrum(ssm_spectrum ** 2, mode=normalization)
        loss = torch.mean((ssm_spectrum - target) ** 2)
        loss.backward()
        optimizer.step()
        scheduler.step()
        last_loss = loss.detach()
        if verbose and (iteration == 1 or iteration % max(1, int(log_every)) == 0 or iteration == int(num_iterations)):
            print(
                f"[TDI] iter={iteration}/{int(num_iterations)} "
                f"| loss={last_loss.item():.6e} | lr={scheduler.get_last_lr()[0]:.2e}"
            )

    A = torch.complex(-torch.exp(log_A_real), -A_imag).detach()
    dt = torch.exp(log_dt).detach()
    C = C.detach()
    with torch.no_grad():
        final_kernel = s4d_impulse_response(A, C, dt, sequence_length)
        final_spectrum = normalize_task_spectrum(torch.abs(torch.fft.rfft(final_kernel)) ** 2, mode=normalization)
        final_loss = torch.mean((final_spectrum - target) ** 2)
    if verbose:
        print(f"[TDI] done | initial_loss={initial_loss.item():.6e} | final_loss={final_loss.item():.6e}")

    if save_spectrum_plot and plot_path is not None:
        save_tdi_spectrum_plot(
            target_spectrum=target,
            initial_spectrum=initial_spectrum,
            final_spectrum=final_spectrum,
            normalization=normalization,
            plot_path=plot_path,
            verbose=verbose,
        )

    return {
        "A": A,
        "C": C,
        "dt": dt,
        "target_spectrum": target.detach(),
        "initial_spectrum": initial_spectrum.detach(),
        "final_spectrum": final_spectrum.detach(),
        "initial_loss": initial_loss.detach(),
        "final_loss": final_loss.detach(),
    }


def save_tdi_spectrum_plot(
    target_spectrum: torch.Tensor,
    initial_spectrum: torch.Tensor,
    final_spectrum: torch.Tensor,
    normalization: str,
    plot_path: str,
    verbose: bool = True,
) -> None:
    """Save a TDI diagnostic plot comparing task, initial SSM, and final SSM spectra."""
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
        plt.figure(figsize=(8, 6), constrained_layout=True)
        plt.plot(target_spectrum.detach().cpu().numpy(), label="Task Spectrum", color="black")
        plt.plot(initial_spectrum.detach().cpu().numpy(), label="Initial SSM Spectrum", linestyle=":", color="red")
        plt.plot(final_spectrum.detach().cpu().numpy(), label="Final SSM Spectrum", linestyle="--", color="blue")
        plt.xlabel("Frequency Index")
        plt.ylabel(f"Normalized Power ({normalization})")
        plt.legend(loc="best")
        plt.savefig(plot_path)
        plt.close()
        if verbose:
            print(f"[TDI] saved spectrum plot to {plot_path}")
    except Exception as exc:
        if verbose:
            print(f"[TDI] warning: failed to save spectrum plot to {plot_path}: {exc}")


def mean_s4d_spectrum(
    A: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
    sequence_length: int,
    normalization: str = "l2",
) -> torch.Tensor:
    """Average raw S4D power spectra across heads, then normalize once for plotting."""
    if C.dim() == 3:
        C = C.mean(dim=0)
    raw_power_spectra = []
    for head_idx in range(A.shape[0]):
        head_dt = dt[head_idx].reshape(-1).mean()
        kernel = s4d_impulse_response(A[head_idx], C[head_idx], head_dt, sequence_length)
        raw_power = torch.abs(torch.fft.rfft(kernel)) ** 2
        raw_power_spectra.append(raw_power.unsqueeze(0))
    return normalize_task_spectrum(torch.cat(raw_power_spectra, dim=0).mean(dim=0), mode=normalization)


def _select_diverse_topk_indices(
    spectrum: torch.Tensor,
    k: int,
    min_distance: int,
) -> torch.Tensor:
    """Greedily choose high-valued bins while keeping selected bins separated."""
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=spectrum.device)
    if min_distance <= 1:
        return torch.topk(spectrum, k=k, largest=True, sorted=True).indices

    sorted_indices = torch.argsort(spectrum, descending=True)
    selected = []
    selected_set = set()
    for idx in sorted_indices.detach().cpu().tolist():
        if all(abs(idx - prev) >= min_distance for prev in selected):
            selected.append(idx)
            selected_set.add(idx)
            if len(selected) == k:
                break

    if len(selected) < k:
        for idx in sorted_indices.detach().cpu().tolist():
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
                if len(selected) == k:
                    break

    return torch.tensor(selected, dtype=torch.long, device=spectrum.device)


def inject_topk_task_frequencies_into_s4d_init(
    freqs: torch.Tensor,
    task_spectrum: torch.Tensor,
    init_A: torch.Tensor,
    init_C: torch.Tensor,
    init_dt: torch.Tensor,
    top_k: int = 10,
    strategy: str = "topk",
    min_distance: Optional[int] = None,
    exclude_dc: bool = True,
    damping_min: float = 0.05,
    damping_max: float = 0.5,
    gain_min: float = 0.25,
    gain_max: float = 1.0,
) -> Dict[str, torch.Tensor]:
    if top_k <= 0:
        return {"A": init_A, "C": init_C}

    if exclude_dc and freqs.numel() > 1:
        freqs_view = freqs[1:]
        spectrum_view = task_spectrum[1:]
    else:
        freqs_view = freqs
        spectrum_view = task_spectrum

    if freqs_view.numel() == 0:
        return {"A": init_A, "C": init_C}

    k = min(int(top_k), int(freqs_view.numel()))
    strategy = str(strategy).lower()
    if strategy in {"diverse", "diverse_topk", "separate", "separated"}:
        if min_distance is None:
            min_distance = max(1, int(freqs_view.numel()) // max(1, 2 * k))
        peak_indices = _select_diverse_topk_indices(spectrum_view, k=k, min_distance=int(min_distance))
        peak_values = spectrum_view[peak_indices]
    elif strategy == "topk":
        peak_values, peak_indices = torch.topk(spectrum_view, k=k, largest=True, sorted=True)
    else:
        raise ValueError("tdi_optimizer.peak_init_strategy must be 'topk', 'diverse_topk', or 'auto'.")
    peak_freqs = freqs_view[peak_indices]
    peak_strengths = normalize_task_spectrum(peak_values, mode="max")

    assignment = torch.arange(init_A.numel(), device=init_A.device) % k
    assigned_freqs = peak_freqs[assignment].view_as(init_A.real)
    assigned_strengths = peak_strengths[assignment].view_as(init_A.real)

    dt = init_dt
    if dt.dim() == 0:
        dt = dt.view(1, 1).expand_as(init_A.real)
    elif dt.dim() == 1:
        dt = dt.unsqueeze(-1).expand_as(init_A.real)
    else:
        dt = dt.expand_as(init_A.real)

    damping = damping_min + (damping_max - damping_min) * (1.0 - assigned_strengths)
    angular_freqs = 2.0 * math.pi * assigned_freqs
    peak_A = torch.complex(-damping, -(angular_freqs / dt.clamp_min(1e-6)))

    init_phase = init_C / init_C.abs().clamp_min(EPS)
    target_gain = gain_min + (gain_max - gain_min) * assigned_strengths
    peak_C = target_gain.to(init_C.dtype) * init_phase

    return {"A": peak_A, "C": peak_C}


def _weighted_quantile_indices(weights: torch.Tensor, count: int) -> torch.Tensor:
    if count <= 0:
        return torch.empty(0, dtype=torch.long, device=weights.device)
    weights = weights / weights.sum().clamp_min(EPS)
    cdf = torch.cumsum(weights, dim=0)
    targets = (torch.arange(count, device=weights.device, dtype=weights.dtype) + 0.5) / count
    indices = torch.searchsorted(cdf, targets)
    return indices.clamp(max=weights.numel() - 1)


def _select_diverse_quantile_indices(
    weights: torch.Tensor,
    count: int,
    min_distance: int,
) -> torch.Tensor:
    """Weighted quantile selection with a light spacing constraint and nearest fallback."""
    if count <= 0:
        return torch.empty(0, dtype=torch.long, device=weights.device)
    base_indices = _weighted_quantile_indices(weights, count)
    if min_distance <= 1:
        return base_indices

    candidates = torch.argsort(weights, descending=True).detach().cpu().tolist()
    selected = []
    selected_set = set()
    for idx in base_indices.detach().cpu().tolist():
        if all(abs(idx - prev) >= min_distance for prev in selected):
            selected.append(idx)
            selected_set.add(idx)
        else:
            replacement = None
            for candidate in candidates:
                if candidate in selected_set:
                    continue
                if all(abs(candidate - prev) >= min_distance for prev in selected):
                    replacement = candidate
                    break
            if replacement is None:
                replacement = idx
            selected.append(replacement)
            selected_set.add(replacement)

    return torch.tensor(selected, dtype=torch.long, device=weights.device)


def build_s4d_spectral_template(
    freqs: torch.Tensor,
    task_spectrum: torch.Tensor,
    init_dt: torch.Tensor,
    num_heads: int,
    d_state: int,
    channels: int,
    damping_min: float = 0.05,
    damping_max: float = 1.0,
    gain_min: float = 0.1,
    gain_scale: float = 1.0,
    exclude_dc: bool = True,
    exclude_low_freq_bins: int = 2,
    selection_strategy: str = "quantile",
    min_distance: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    task_spectrum = normalize_task_spectrum(task_spectrum, mode="l2")
    start_idx = max(1 if exclude_dc else 0, int(exclude_low_freq_bins))
    if start_idx > 0 and freqs.numel() > start_idx:
        freqs_view = freqs[start_idx:]
        spectrum_view = task_spectrum[start_idx:]
    else:
        freqs_view = freqs
        spectrum_view = task_spectrum

    if spectrum_view.numel() == 0:
        raise ValueError("Task spectrum is empty after frequency selection.")
    if spectrum_view.sum() <= 0:
        spectrum_view = torch.ones_like(spectrum_view) / float(spectrum_view.numel())

    total_states = num_heads * d_state
    selection_strategy = str(selection_strategy).lower()
    if min_distance is None:
        min_distance = max(1, int(freqs_view.numel()) // max(1, 2 * d_state))
    if selection_strategy in {"quantile", "weighted_quantile"}:
        selected_idx = _weighted_quantile_indices(spectrum_view, total_states)
    elif selection_strategy in {"diverse_quantile", "separate_quantile"}:
        selected_idx = _select_diverse_quantile_indices(spectrum_view, total_states, int(min_distance))
    elif selection_strategy in {"diverse_topk", "topk"}:
        selected_idx = _select_diverse_topk_indices(spectrum_view, total_states, int(min_distance))
    else:
        raise ValueError(
            "spectral_bias.selection_strategy must be one of "
            "'quantile', 'diverse_quantile', or 'diverse_topk'."
        )
    selected_idx = selected_idx.view(num_heads, d_state)
    selected_freqs = freqs_view[selected_idx]
    selected_strengths = spectrum_view[selected_idx] / spectrum_view.max().clamp_min(EPS)

    angular_freqs = 2.0 * math.pi * selected_freqs
    dt_template = init_dt.clone()
    if dt_template.dim() == 1:
        dt_template = dt_template.unsqueeze(-1)
    if dt_template.shape[0] != num_heads:
        raise ValueError(f"Expected init_dt to have {num_heads} rows, got {dt_template.shape[0]}.")

    damping = damping_min + (damping_max - damping_min) * (1.0 - selected_strengths)
    gain = gain_min + gain_scale * selected_strengths

    A = -damping - 1j * (angular_freqs / dt_template.clamp_min(1e-6))
    B = gain.to(torch.cfloat)
    C_base = gain.to(torch.cfloat)
    C = C_base.unsqueeze(0).expand(channels, num_heads, d_state).contiguous()

    return {
        "A": A,
        "B": B,
        "C": C,
        "inv_dt": torch.log(dt_template.clamp_min(1e-6)),
        "selected_freqs": selected_freqs,
        "selected_strengths": selected_strengths,
    }
