"""Callbacks for first-layer SSM spectrum diagnostics."""

import csv
import os
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
import torch.nn.functional as F
try:
    import pytorch_lightning as pl
except ModuleNotFoundError:
    class _Callback:
        pass

    class _LightningFallback:
        Callback = _Callback

    pl = _LightningFallback()

EPS = 1e-8


def _to_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _sanitize_path_part(value) -> str:
    value = str(value or "none")
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)


def _as_cpu_1d(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    return tensor.detach().float().flatten().cpu()


def _normalize_spectrum(spec: torch.Tensor, mode: str = "l2") -> torch.Tensor:
    if mode == "none":
        return spec
    if mode == "l2":
        return F.normalize(spec, p=2, dim=0)
    if mode == "sum":
        return spec / spec.sum().clamp_min(EPS)
    if mode == "max":
        return spec / spec.max().clamp_min(EPS)
    raise ValueError(f"Unsupported spectrum normalization mode: {mode}")


def summarize_kernel_spectrum(
    kernel_values: torch.Tensor,
    normalization: str = "l2",
) -> Dict[str, torch.Tensor]:
    """Summarize per-group spectra from a raw SSM kernel tensor.

    Args:
        kernel_values: Tensor shaped like (channels, hidden, length) or any tensor
            whose last dimension is sequence length.
        normalization: Per-group normalization mode before aggregation.

    Returns:
        A dictionary with frequency-bin summaries. ``freqs`` are normalized FFT
        bin frequencies because sample spacing is task-dependent and optional.
    """
    if kernel_values.dim() < 2:
        raise ValueError(f"Expected kernel with at least 2 dimensions, got {tuple(kernel_values.shape)}.")

    length = int(kernel_values.shape[-1])
    groups = kernel_values.detach().float().reshape(-1, length)
    power = torch.abs(torch.fft.rfft(groups, dim=-1)) ** 2
    if normalization != "none":
        power = torch.stack([_normalize_spectrum(row, mode=normalization) for row in power], dim=0)

    mean_spectrum = power.mean(dim=0)
    if normalization != "none":
        mean_spectrum = _normalize_spectrum(mean_spectrum, mode=normalization)

    return {
        "freqs": torch.fft.rfftfreq(length, d=1.0).detach().cpu(),
        "mean_spectrum": mean_spectrum.detach().cpu(),
        "q25": torch.quantile(power, 0.25, dim=0).detach().cpu(),
        "q75": torch.quantile(power, 0.75, dim=0).detach().cpu(),
        "peak_indices": torch.argmax(power, dim=1).detach().cpu(),
    }


def spectrum_metrics(
    current_spectrum: torch.Tensor,
    init_spectrum: Optional[torch.Tensor] = None,
    task_spectrum: Optional[torch.Tensor] = None,
) -> Dict[str, Optional[float]]:
    current = current_spectrum.detach().float().flatten()
    metrics = {"spectrum_retention": None, "task_alignment": None}
    if init_spectrum is not None:
        init = _match_length(init_spectrum.detach().float().flatten(), current.numel())
        metrics["spectrum_retention"] = float(F.cosine_similarity(current, init, dim=0).item())
    if task_spectrum is not None:
        task = _match_length(task_spectrum.detach().float().flatten(), current.numel())
        metrics["task_alignment"] = float(F.cosine_similarity(current, task, dim=0).item())
    return metrics


def _match_length(tensor: torch.Tensor, length: int) -> torch.Tensor:
    if tensor.numel() == length:
        return tensor
    if tensor.numel() > length:
        return tensor[:length]
    return F.pad(tensor, (0, length - tensor.numel()))


class FirstLayerSpectrumLogger(pl.Callback):
    """Log first-layer SSM spectra at initialization, selected epochs, and final."""

    def __init__(
        self,
        enabled: bool = False,
        log_init: bool = True,
        log_epochs: Optional[Iterable[int]] = None,
        log_final: bool = True,
        length: Optional[int] = None,
        normalization: str = "l2",
        plot_dir: str = "spectrum_evolution",
        log_wandb: bool = True,
        save_csv: bool = True,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.log_init = bool(log_init)
        self.log_epochs = set(int(epoch) for epoch in (log_epochs or []))
        self.log_final = bool(log_final)
        self.length = None if length is None else int(length)
        self.normalization = str(normalization)
        self.plot_dir = str(plot_dir)
        self.log_wandb = bool(log_wandb)
        self.save_csv = bool(save_csv)

        self._kernel = None
        self._task_spectrum = None
        self._init_spectrum = None
        self._init_im_dtA = None
        self._snapshots = {}
        self._metrics_rows = []
        self._output_dir = None

    def on_fit_start(self, trainer, pl_module):
        if not self.enabled:
            return
        self._kernel = self._find_first_ssm_kernel(pl_module)
        self._task_spectrum = self._resolve_task_spectrum(pl_module)
        self._output_dir = self._build_output_dir(pl_module)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._init_im_dtA = self._current_im_dtA().detach().float().cpu()
        if self.log_init:
            self._capture("init", trainer, pl_module)

    def on_train_epoch_end(self, trainer, pl_module):
        if not self.enabled:
            return
        epoch = int(trainer.current_epoch) + 1
        if epoch in self.log_epochs:
            self._capture(f"epoch{epoch}", trainer, pl_module)

    def on_train_end(self, trainer, pl_module):
        if not self.enabled or not self.log_final:
            return
        self._capture("final", trainer, pl_module)

    def _capture(self, label: str, trainer, pl_module) -> None:
        summary = self._current_spectrum_summary()
        mean_spectrum = summary["mean_spectrum"].float()
        if self._init_spectrum is None:
            self._init_spectrum = mean_spectrum.clone()

        im_dtA = self._current_im_dtA().detach().float().cpu()
        rel_change = float(
            torch.linalg.vector_norm(im_dtA - self._init_im_dtA)
            / torch.linalg.vector_norm(self._init_im_dtA).clamp_min(EPS)
        )
        metrics = spectrum_metrics(mean_spectrum, self._init_spectrum, self._task_spectrum)
        row = {
            "label": label,
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "spectrum_retention": metrics["spectrum_retention"],
            "task_alignment": metrics["task_alignment"],
            "relative_change_Im_dtA": rel_change,
        }

        self._snapshots[label] = summary
        self._metrics_rows.append(row)
        if self.save_csv:
            self._write_spectrum_csv(label, summary)
            self._write_metrics_csv()
        plot_path = self._write_overlay_plot()
        self._log_wandb(trainer, label, row, plot_path)

    def _find_first_ssm_kernel(self, pl_module):
        if not hasattr(pl_module.model, "layers") or len(pl_module.model.layers) == 0:
            raise ValueError("FirstLayerSpectrumLogger expected pl_module.model.layers to be non-empty.")
        first_layer = pl_module.model.layers[0]
        for module in first_layer.modules():
            if hasattr(module, "_get_params") and hasattr(module, "task_conditioning_mode") and hasattr(module, "H"):
                return module
        raise ValueError("Could not find a first-layer SSM kernel with _get_params().")

    def _resolve_task_spectrum(self, pl_module) -> Optional[torch.Tensor]:
        if hasattr(self._kernel, "task_spectrum_values"):
            return self._normalize_task_spectrum(_as_cpu_1d(self._kernel.task_spectrum_values))

        try:
            from src.models.sequence.kernels.task_conditioning import estimate_task_spectrum_from_config

            model_cfg = pl_module.hparams.model
            device = next(pl_module.parameters()).device
            spectrum_info = estimate_task_spectrum_from_config(
                trainloader=pl_module.train_dataloader(),
                task_spectrum_config=model_cfg,
                device=device,
            )
            return self._normalize_task_spectrum(_as_cpu_1d(spectrum_info["task_spectrum"]))
        except Exception as exc:
            print(f"[FirstLayerSpectrumLogger] warning: failed to estimate S_task: {exc}")
            return None

    def _normalize_task_spectrum(self, task_spectrum: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if task_spectrum is None:
            return None
        return _normalize_spectrum(task_spectrum.detach().float().flatten(), mode=self.normalization).detach().cpu()

    def _build_output_dir(self, pl_module) -> Path:
        hparams = pl_module.hparams
        wandb_cfg = getattr(hparams, "wandb", {}) or {}
        dataset_cfg = getattr(hparams, "dataset", {}) or {}
        train_cfg = getattr(hparams, "train", {}) or {}
        project = _sanitize_path_part(wandb_cfg.get("project", "no_project"))
        group = _sanitize_path_part(wandb_cfg.get("group", "no_group"))
        seed = train_cfg.get("seed", dataset_cfg.get("seed", "seed"))
        ratio = dataset_cfg.get("train_subset_ratio", "ratio")
        run_part = _sanitize_path_part(f"seed{seed}_ratio{ratio}")
        plot_root = Path(self.plot_dir).expanduser()
        if not plot_root.is_absolute():
            try:
                from hydra.utils import get_original_cwd

                plot_root = Path(get_original_cwd()) / plot_root
            except Exception:
                plot_root = Path.cwd() / plot_root
        return plot_root / project / group / run_part

    def _current_spectrum_summary(self) -> Dict[str, torch.Tensor]:
        length = self._resolve_length()
        was_training = self._kernel.training
        self._kernel.eval()
        with torch.no_grad():
            kernel_values, _ = self._kernel(L=length)
        if was_training:
            self._kernel.train()
        return summarize_kernel_spectrum(kernel_values.detach().cpu(), normalization=self.normalization)

    def _resolve_length(self) -> int:
        if self.length is not None:
            return int(self.length)
        if self._task_spectrum is not None:
            return max(2, 2 * (int(self._task_spectrum.numel()) - 1))
        l_max = getattr(self._kernel, "l_max", None)
        if l_max is not None:
            return int(l_max)
        return 1024

    def _current_im_dtA(self) -> torch.Tensor:
        with torch.no_grad():
            dt, A, _, _ = self._kernel._get_params()
            return (dt * A).imag.detach()

    def _write_spectrum_csv(self, label: str, summary: Dict[str, torch.Tensor]) -> None:
        path = self._output_dir / f"{label}_spectrum.csv"
        task = _match_length(self._task_spectrum, summary["mean_spectrum"].numel()) if self._task_spectrum is not None else None
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            header = ["freq", "mean_spectrum", "q25", "q75"]
            if task is not None:
                header.append("task_spectrum")
            writer.writerow(header)
            for idx in range(summary["mean_spectrum"].numel()):
                row = [
                    float(summary["freqs"][idx]),
                    float(summary["mean_spectrum"][idx]),
                    float(summary["q25"][idx]),
                    float(summary["q75"][idx]),
                ]
                if task is not None:
                    row.append(float(task[idx]))
                writer.writerow(row)

    def _write_metrics_csv(self) -> None:
        path = self._output_dir / "metrics.csv"
        fields = [
            "label",
            "epoch",
            "global_step",
            "spectrum_retention",
            "task_alignment",
            "relative_change_Im_dtA",
        ]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in self._metrics_rows:
                writer.writerow(row)

    def _write_overlay_plot(self) -> Optional[Path]:
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
        except Exception as exc:
            print(f"[FirstLayerSpectrumLogger] warning: matplotlib unavailable: {exc}")
            return None

        path = self._output_dir / "first_layer_spectrum_overlay.png"
        plt.figure(figsize=(9, 6), constrained_layout=True)
        if self._task_spectrum is not None:
            task = _match_length(self._task_spectrum, next(iter(self._snapshots.values()))["mean_spectrum"].numel())
            freqs = next(iter(self._snapshots.values()))["freqs"]
            plt.plot(freqs.numpy(), task.numpy(), color="black", linewidth=2.0, label="S_task")
        for label, summary in self._snapshots.items():
            freqs = summary["freqs"].numpy()
            mean = summary["mean_spectrum"].numpy()
            plt.plot(freqs, mean, linewidth=1.6, label=label)
            plt.fill_between(freqs, summary["q25"].numpy(), summary["q75"].numpy(), alpha=0.12)
        plt.xlabel("Normalized frequency")
        plt.ylabel(f"Spectrum ({self.normalization})")
        plt.title("First-layer SSM spectrum evolution")
        plt.legend(loc="best")
        plt.savefig(path)
        plt.close()
        return path

    def _log_wandb(self, trainer, label: str, row: Dict, plot_path: Optional[Path]) -> None:
        if not self.log_wandb or trainer.logger is None:
            return
        try:
            import wandb

            payload = {
                f"spectrum/task_alignment/{label}": row["task_alignment"],
                f"spectrum/retention_from_init/{label}": row["spectrum_retention"],
                f"spectrum/relative_change_Im_dtA/{label}": row["relative_change_Im_dtA"],
            }
            payload = {key: value for key, value in payload.items() if value is not None}
            if plot_path is not None:
                payload["spectrum/first_layer_overlay"] = wandb.Image(str(plot_path))
            trainer.logger.experiment.log(payload, commit=False)
        except Exception as exc:
            print(f"[FirstLayerSpectrumLogger] warning: failed to log to wandb: {exc}")
