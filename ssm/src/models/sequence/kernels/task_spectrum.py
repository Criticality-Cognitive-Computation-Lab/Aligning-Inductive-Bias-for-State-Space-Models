from typing import Dict, Optional, Tuple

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


def _extract_batch(batch) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, (tuple, list)):
        if len(batch) < 2:
            raise ValueError("Expected seq2class batch to contain at least (input, target).")
        return batch[0], batch[1]
    if isinstance(batch, dict):
        if "input" in batch and "target" in batch:
            return batch["input"], batch["target"]
        if "inputs" in batch and "targets" in batch:
            return batch["inputs"], batch["targets"]
    raise ValueError("Unsupported batch format for seq2class task spectrum estimation.")


def _prepare_inputs(u_batch: torch.Tensor) -> torch.Tensor:
    if u_batch.dim() == 3:
        return torch.mean(u_batch, dim=-1)
    if u_batch.dim() == 2:
        return u_batch
    raise ValueError(
        f"Expected inputs with shape (B, L) or (B, L, C), got {tuple(u_batch.shape)}."
    )


def _infer_num_classes_from_labels(y_batch: torch.Tensor) -> int:
    if y_batch.dim() == 1:
        if not torch.is_floating_point(y_batch):
            return int(y_batch.max().item()) + 1
        return 1
    if y_batch.dim() == 2 and y_batch.shape[1] == 1 and not torch.is_floating_point(y_batch):
        return int(y_batch.max().item()) + 1
    if y_batch.dim() == 2:
        return y_batch.shape[1]
    raise ValueError(f"Unsupported target shape for seq2class task spectrum: {tuple(y_batch.shape)}.")


def _prepare_labels(y_batch: torch.Tensor, num_classes: int, dtype: torch.dtype) -> torch.Tensor:
    if y_batch.dim() == 1:
        return F.one_hot(y_batch.long(), num_classes=num_classes).to(dtype=dtype)
    if y_batch.dim() == 2 and y_batch.shape[1] == 1 and not torch.is_floating_point(y_batch):
        return F.one_hot(y_batch.long().view(-1), num_classes=num_classes).to(dtype=dtype)
    if y_batch.dim() == 2 and y_batch.shape[1] == num_classes:
        return y_batch.to(dtype=dtype)
    raise ValueError(
        "Expected labels with shape (B,), (B, 1), or (B, num_classes), "
        f"got {tuple(y_batch.shape)} for num_classes={num_classes}."
    )


def _align_batch_sizes(u_batch: torch.Tensor, y_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if u_batch.size(0) == y_batch.size(0):
        return u_batch, y_batch
    if u_batch.size(0) == 2 * y_batch.size(0):
        return u_batch, y_batch.repeat_interleave(2, dim=0)
    raise ValueError(
        "Input and label batch sizes do not match and cannot be aligned: "
        f"{u_batch.size(0)} vs {y_batch.size(0)}."
    )


def inspect_seq2class_dataloader(
    dataloader,
    num_classes: Optional[int] = None,
) -> Tuple[int, int]:
    max_len = 0
    inferred_num_classes = 0

    for batch in dataloader:
        u_batch, y_batch = _extract_batch(batch)
        u_batch = _prepare_inputs(u_batch)
        max_len = max(max_len, int(u_batch.shape[1]))
        inferred_num_classes = max(inferred_num_classes, _infer_num_classes_from_labels(y_batch))

    if max_len == 0:
        raise ValueError("Cannot estimate task spectrum from an empty dataloader.")

    final_num_classes = inferred_num_classes if num_classes is None else max(int(num_classes), inferred_num_classes)
    return max_len, final_num_classes


def normalize_task_spectrum(spec: torch.Tensor, mode: str = "l2") -> torch.Tensor:
    if mode == "none":
        return spec
    if mode == "l2":
        return F.normalize(spec, p=2, dim=0)
    if mode == "sum":
        return spec / spec.sum().clamp_min(EPS)
    if mode == "max":
        return spec / spec.max().clamp_min(EPS)
    raise ValueError(f"Unsupported task spectrum normalization mode: {mode}")


def smooth_task_spectrum(spec: torch.Tensor, kernel_size: int = 9, passes: int = 1) -> torch.Tensor:
    """Smooth a scalar frequency spectrum with a small moving-average kernel."""
    if kernel_size <= 1 or passes <= 0 or spec.numel() <= 2:
        return spec

    kernel_size = min(int(kernel_size), int(spec.numel()))
    if kernel_size % 2 == 0:
        kernel_size = max(1, kernel_size - 1)
    if kernel_size <= 1:
        return spec

    dtype = spec.dtype
    smoothed = spec.float()
    kernel = torch.ones(1, 1, kernel_size, device=spec.device, dtype=smoothed.dtype) / float(kernel_size)
    pad = kernel_size // 2
    for _ in range(int(passes)):
        x = smoothed.view(1, 1, -1)
        x = F.pad(x, (pad, pad), mode="replicate")
        smoothed = F.conv1d(x, kernel).view(-1)
    return smoothed.to(dtype=dtype)


def _safe_class_average(values: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    return values / counts.clamp_min(1.0).unsqueeze(0)


def estimate_seq2class_task_spectra(
    dataloader,
    num_classes: Optional[int] = None,
    device: Optional[torch.device] = None,
    fisher_reg: float = 1e-4,
    power_eps: float = 1e-6,
    sample_spacing: Optional[float] = None,
    label_permutation: bool = False,
    label_permutation_seed: int = 0,
) -> Dict[str, torch.Tensor]:
    device = _resolve_device(device)
    seq_len, num_classes = inspect_seq2class_dataloader(dataloader, num_classes=num_classes)

    num_freqs = seq_len // 2 + 1
    class_counts = torch.zeros(num_classes, device=device, dtype=torch.float32)
    class_sums_time = torch.zeros(seq_len, num_classes, device=device, dtype=torch.float32)
    c_uy_sum = torch.zeros(seq_len, num_classes, device=device, dtype=torch.float32)
    class_power_sum = torch.zeros(num_freqs, num_classes, device=device, dtype=torch.float32)
    class_log_power_sum = torch.zeros(num_freqs, num_classes, device=device, dtype=torch.float32)
    class_log_power_sq_sum = torch.zeros(num_freqs, num_classes, device=device, dtype=torch.float32)
    total_samples = 0
    label_generator = None
    if label_permutation:
        label_generator = torch.Generator()
        label_generator.manual_seed(int(label_permutation_seed))

    for batch in dataloader:
        u_batch, y_batch = _extract_batch(batch)
        u_batch = _prepare_inputs(u_batch.to(device).float())
        y_batch = y_batch.to(device)
        u_batch, y_batch = _align_batch_sizes(u_batch, y_batch)
        if label_permutation:
            permutation = torch.randperm(
                y_batch.shape[0],
                generator=label_generator,
                device=torch.device("cpu"),
            ).to(y_batch.device)
            y_batch = y_batch.index_select(0, permutation)

        pad_len = seq_len - u_batch.shape[1]
        if pad_len > 0:
            u_batch = F.pad(u_batch, (0, pad_len), value=0.0)
        else:
            u_batch = u_batch[:, :seq_len]

        y_batch = _prepare_labels(y_batch, num_classes=num_classes, dtype=u_batch.dtype)

        batch_size = u_batch.shape[0]
        total_samples += batch_size
        class_counts += y_batch.sum(dim=0)
        class_sums_time += u_batch.transpose(0, 1) @ y_batch
        c_uy_sum += u_batch.transpose(0, 1) @ y_batch

        u_rfft = torch.fft.rfft(u_batch, dim=1)
        power = torch.abs(u_rfft) ** 2
        log_power = torch.log(power + power_eps)

        class_power_sum += power.transpose(0, 1) @ y_batch
        class_log_power_sum += log_power.transpose(0, 1) @ y_batch
        class_log_power_sq_sum += (log_power ** 2).transpose(0, 1) @ y_batch

    class_priors = class_counts / class_counts.sum().clamp_min(1.0)
    c_uy = c_uy_sum / max(total_samples, 1)

    repo_current = torch.mean(torch.abs(torch.fft.rfft(c_uy, dim=0)), dim=1)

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
        sample_spacing = 1.0
    freqs = torch.fft.rfftfreq(seq_len, d=sample_spacing).to(device)

    return {
        "freqs": freqs,
        "sequence_length": seq_len,
        "repo_current": repo_current,
        "mean_centered": mean_centered,
        "power_variance": power_variance,
        "fisher_log_power": fisher_log_power,
        "class_priors": class_priors,
        "label_permutation": bool(label_permutation),
        "label_permutation_seed": int(label_permutation_seed),
    }


def get_seq2class_task_spectrum(
    dataloader,
    num_classes: Optional[int] = None,
    method: str = "fisher_log_power",
    device: Optional[torch.device] = None,
    fisher_reg: float = 1e-4,
    power_eps: float = 1e-6,
    sample_spacing: Optional[float] = None,
    label_permutation: bool = False,
    label_permutation_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    resolved_method = "repo_current" if method == "original" else method
    spectra = estimate_seq2class_task_spectra(
        dataloader=dataloader,
        num_classes=num_classes,
        device=device,
        fisher_reg=fisher_reg,
        power_eps=power_eps,
        sample_spacing=sample_spacing,
        label_permutation=label_permutation,
        label_permutation_seed=label_permutation_seed,
    )
    if resolved_method not in spectra:
        valid = ", ".join(SEQ2CLASS_TASK_SPECTRUM_METHODS)
        raise ValueError(f"Unknown task_spectrum_method '{method}'. Valid options: {valid}")
    return spectra["freqs"], spectra[resolved_method]
