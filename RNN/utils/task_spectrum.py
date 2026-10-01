import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


EPS = 1e-8
SEQ2CLASS_TASK_SPECTRUM_METHODS = (
    "repo_current",
    "mean_centered",
    "power_variance",
    "fisher_log_power",
    "original",
)


def _resolve_device(device: Optional[torch.device] = None) -> torch.device:
    if device is not None:
        if isinstance(device, torch.device):
            return device
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _prepare_inputs(u_batch: torch.Tensor) -> torch.Tensor:
    if u_batch.dim() == 3:
        # Keep the first prototype simple: collapse channels to one scalar sequence.
        return torch.mean(u_batch, dim=-1)
    if u_batch.dim() == 2:
        return u_batch
    raise ValueError(f"Expected input batch with shape (B, L) or (B, L, C), got {tuple(u_batch.shape)}")


def _prepare_labels(y_batch: torch.Tensor, num_classes: int, dtype: torch.dtype) -> torch.Tensor:
    if y_batch.dim() == 1:
        return torch.nn.functional.one_hot(y_batch.long(), num_classes=num_classes).to(dtype=dtype)
    if y_batch.dim() == 2 and y_batch.shape[1] == num_classes:
        return y_batch.to(dtype=dtype)
    raise ValueError(
        "Expected labels with shape (B,) or (B, num_classes), "
        f"got {tuple(y_batch.shape)} for num_classes={num_classes}"
    )


def _safe_class_average(values: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    return values / counts.clamp_min(1.0).unsqueeze(0)


def _normalize_for_plot(spec: torch.Tensor) -> torch.Tensor:
    return spec / spec.max().clamp_min(EPS)


def normalize_task_spectrum(spec: torch.Tensor, mode: str = "l2") -> torch.Tensor:
    if mode == "l2":
        return F.normalize(spec, p=2, dim=0)
    if mode == "sum":
        return spec / spec.sum().clamp_min(EPS)
    if mode == "max":
        return spec / spec.max().clamp_min(EPS)
    raise ValueError(f"Unsupported normalization mode: {mode}")


def get_seq2class_task_spectrum(
    dataloader,
    num_classes: int,
    method: str = "fisher_log_power",
    device: Optional[torch.device] = None,
    fisher_reg: float = 1e-4,
    power_eps: float = 1e-6,
    sample_spacing: Optional[float] = None,
):
    resolved_method = "repo_current" if method == "original" else method
    spectra = estimate_seq2class_task_spectra(
        dataloader=dataloader,
        num_classes=num_classes,
        device=device,
        fisher_reg=fisher_reg,
        power_eps=power_eps,
        sample_spacing=sample_spacing,
    )
    if resolved_method not in spectra:
        valid = ", ".join(SEQ2CLASS_TASK_SPECTRUM_METHODS)
        raise ValueError(f"Unknown task_spectrum_method '{method}'. Valid options: {valid}")
    return spectra["freqs"], spectra[resolved_method]


def estimate_seq2class_task_spectra(
    dataloader,
    num_classes: int,
    device: Optional[torch.device] = None,
    fisher_reg: float = 1e-4,
    power_eps: float = 1e-6,
    sample_spacing: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """
    Estimate several scalar task spectra for seq2class tasks.

    Returns a dictionary with:
    - freqs: positive-frequency grid
    - repo_current: current repo heuristic, mean_j |FFT(E[u y_j])|
    - mean_centered: weighted energy of centered class-conditional means
    - power_variance: between-class variance of log class power spectra
    - fisher_log_power: frequency-wise Fisher score on log power
    - class_priors: empirical class priors
    """
    device = _resolve_device(device)

    seq_len = None
    total_samples = 0
    class_counts = None
    class_sums_time = None
    c_uy_sum = None
    class_power_sum = None
    class_log_power_sum = None
    class_log_power_sq_sum = None

    for u_batch, y_batch in dataloader:
        u_batch = _prepare_inputs(u_batch.to(device).float())
        y_batch = _prepare_labels(y_batch.to(device), num_classes=num_classes, dtype=u_batch.dtype)

        if seq_len is None:
            seq_len = u_batch.shape[1]
            num_freqs = seq_len // 2 + 1
            class_counts = torch.zeros(num_classes, device=device, dtype=u_batch.dtype)
            class_sums_time = torch.zeros(seq_len, num_classes, device=device, dtype=u_batch.dtype)
            c_uy_sum = torch.zeros(seq_len, num_classes, device=device, dtype=u_batch.dtype)
            class_power_sum = torch.zeros(num_freqs, num_classes, device=device, dtype=u_batch.dtype)
            class_log_power_sum = torch.zeros(num_freqs, num_classes, device=device, dtype=u_batch.dtype)
            class_log_power_sq_sum = torch.zeros(num_freqs, num_classes, device=device, dtype=u_batch.dtype)

        if u_batch.shape[1] != seq_len:
            raise ValueError(f"Inconsistent sequence length: expected {seq_len}, got {u_batch.shape[1]}")

        batch_size = u_batch.shape[0]
        total_samples += batch_size
        class_counts += y_batch.sum(dim=0)
        class_sums_time += u_batch.T @ y_batch
        c_uy_sum += u_batch.T @ y_batch

        u_rfft = torch.fft.rfft(u_batch, dim=1)
        power = torch.abs(u_rfft) ** 2
        log_power = torch.log(power + power_eps)

        class_power_sum += power.T @ y_batch
        class_log_power_sum += log_power.T @ y_batch
        class_log_power_sq_sum += (log_power ** 2).T @ y_batch

    if seq_len is None:
        raise ValueError("Cannot estimate task spectra from an empty dataloader.")

    class_priors = class_counts / class_counts.sum().clamp_min(1.0)
    c_uy = c_uy_sum / max(total_samples, 1)

    c_uy_rfft = torch.fft.rfft(c_uy, dim=0)
    repo_current = torch.mean(torch.abs(c_uy_rfft), dim=1)

    class_means = _safe_class_average(class_sums_time, class_counts)
    global_mean = torch.sum(class_means * class_priors.unsqueeze(0), dim=1, keepdim=True)
    centered_means = class_means - global_mean
    mean_centered = torch.sum(
        (torch.abs(torch.fft.rfft(centered_means, dim=0)) ** 2) * class_priors.unsqueeze(0),
        dim=1,
    )

    class_power = _safe_class_average(class_power_sum, class_counts)
    log_class_power = torch.log(class_power + power_eps)
    mean_log_class_power = torch.sum(log_class_power * class_priors.unsqueeze(0), dim=1, keepdim=True)
    power_variance = torch.sum(
        ((log_class_power - mean_log_class_power) ** 2) * class_priors.unsqueeze(0),
        dim=1,
    )

    class_log_power_mean = _safe_class_average(class_log_power_sum, class_counts)
    class_log_power_var = _safe_class_average(class_log_power_sq_sum, class_counts) - class_log_power_mean ** 2
    class_log_power_var = class_log_power_var.clamp_min(0.0)
    global_log_power_mean = torch.sum(class_log_power_mean * class_priors.unsqueeze(0), dim=1, keepdim=True)
    between_class = torch.sum(
        ((class_log_power_mean - global_log_power_mean) ** 2) * class_priors.unsqueeze(0),
        dim=1,
    )
    within_class = torch.sum(class_log_power_var * class_priors.unsqueeze(0), dim=1)
    fisher_log_power = between_class / (within_class + fisher_reg)

    if sample_spacing is None:
        sample_spacing = 1.0 / seq_len
    freqs = torch.fft.rfftfreq(seq_len, d=sample_spacing).to(device)

    return {
        "freqs": freqs,
        "repo_current": repo_current,
        "mean_centered": mean_centered,
        "power_variance": power_variance,
        "fisher_log_power": fisher_log_power,
        "class_priors": class_priors,
    }


def summarize_top_frequencies(
    freqs: torch.Tensor,
    spectra: Dict[str, torch.Tensor],
    top_k: int = 5,
) -> Dict[str, Dict[str, torch.Tensor]]:
    summary: Dict[str, Dict[str, torch.Tensor]] = {}
    for name, spec in spectra.items():
        if name in {"freqs", "class_priors"}:
            continue
        values, indices = torch.topk(spec, k=min(top_k, spec.numel()))
        summary[name] = {
            "indices": indices.detach().cpu(),
            "freqs": freqs[indices].detach().cpu(),
            "values": values.detach().cpu(),
        }
    return summary


def plot_seq2class_task_spectra_comparison(
    freqs: torch.Tensor,
    spectra: Dict[str, torch.Tensor],
    save_path: str,
    title: str,
    target_freqs: Optional[list] = None,
    distractor_freqs: Optional[list] = None,
) -> str:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(12, 8))
    ax_linear = plt.subplot(2, 1, 1)
    ax_log = plt.subplot(2, 1, 2)

    plotted = [
        ("repo_current", "Current repo heuristic"),
        ("mean_centered", "Centered class means"),
        ("power_variance", "Log-power variance"),
        ("fisher_log_power", "Fisher score on log power"),
    ]

    freqs_np = freqs.detach().cpu().numpy()

    for key, label in plotted:
        spec = _normalize_for_plot(spectra[key].detach().cpu())
        spec_np = spec.numpy()
        ax_linear.plot(freqs_np, spec_np, label=label, linewidth=2)
        ax_log.semilogy(freqs_np, spec_np + 1e-4, label=label, linewidth=2)

    for ax in (ax_linear, ax_log):
        if distractor_freqs:
            for idx, freq in enumerate(distractor_freqs):
                ax.axvline(
                    x=freq,
                    color="gray",
                    linestyle="--",
                    alpha=0.35,
                    label="Distractor freq" if idx == 0 else None,
                )
        if target_freqs:
            for idx, freq in enumerate(target_freqs):
                ax.axvline(
                    x=freq,
                    color="black",
                    linestyle="-.",
                    alpha=0.7,
                    label="Target freq" if idx == 0 else None,
                )
        ax.grid(True, alpha=0.3)
        ax.set_xlim(freqs_np[0], freqs_np[-1])

    ax_linear.set_title(title)
    ax_linear.set_ylabel("Normalized score")
    ax_linear.legend(loc="upper right")

    ax_log.set_xlabel("Frequency")
    ax_log.set_ylabel("Normalized score (log)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()
    return save_path
