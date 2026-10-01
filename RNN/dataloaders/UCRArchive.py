import os
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


_HF_UCR_BASE_URL = (
    "https://huggingface.co/datasets/AutonLab/Timeseries-PILE/resolve/main/classification/UCR"
)


@dataclass(frozen=True)
class UCRArchiveSpec:
    dataset_name: str
    train_file: str
    test_file: str
    default_num_classes: int
    train_url: Optional[str] = None
    test_url: Optional[str] = None


def _download_file(url: str, destination: str, timeout: float = 60.0) -> None:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=timeout) as response, open(destination, "wb") as output_file:
        shutil.copyfileobj(response, output_file)


def _resolve_root(
    dataset_name: str,
    root: Optional[str] = None,
    data_root: str = "./data",
) -> str:
    if root:
        return os.path.abspath(root)
    return os.path.abspath(os.path.join(data_root, dataset_name))


def _find_file_recursive(root: str, filename: str) -> Optional[str]:
    expected = filename.lower()
    for dirpath, _, filenames in os.walk(root):
        for candidate in filenames:
            if candidate.lower() == expected:
                return os.path.join(dirpath, candidate)
    return None


def _default_hf_file_url(dataset_name: str, filename: str) -> str:
    return f"{_HF_UCR_BASE_URL}/{dataset_name}/{filename}"


def _ensure_ucr_archive_downloaded(root: str, spec: UCRArchiveSpec) -> Tuple[str, str]:
    train_path = _find_file_recursive(root, spec.train_file)
    test_path = _find_file_recursive(root, spec.test_file)
    if train_path and test_path:
        return train_path, test_path

    os.makedirs(root, exist_ok=True)
    train_destination = os.path.join(root, spec.train_file)
    test_destination = os.path.join(root, spec.test_file)
    train_url = spec.train_url or _default_hf_file_url(spec.dataset_name, spec.train_file)
    test_url = spec.test_url or _default_hf_file_url(spec.dataset_name, spec.test_file)

    try:
        if not os.path.exists(train_destination):
            _download_file(train_url, train_destination)
        if not os.path.exists(test_destination):
            _download_file(test_url, test_destination)
    except URLError as exc:
        if os.path.exists(train_destination) and not train_path:
            os.remove(train_destination)
        if os.path.exists(test_destination) and not test_path:
            os.remove(test_destination)
        raise RuntimeError(
            f"Failed to download {spec.dataset_name} from the UCR archive mirror: {exc}"
        ) from exc

    train_path = _find_file_recursive(root, spec.train_file)
    test_path = _find_file_recursive(root, spec.test_file)
    if not train_path or not test_path:
        raise FileNotFoundError(
            f"Downloaded {spec.dataset_name}, but could not find {spec.train_file} and "
            f"{spec.test_file} under {root}."
        )
    return train_path, test_path


def _parse_series_values(values: str) -> np.ndarray:
    tokens = [token.strip() for token in values.split(",") if token.strip()]
    parsed = [np.nan if token == "?" else float(token) for token in tokens]
    return np.asarray(parsed, dtype=np.float32)


def _parse_ts_file(
    path: str,
    class_to_idx: Optional[Dict[str, int]] = None,
    normalize: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    class_values: List[str] = []
    samples: List[np.ndarray] = []
    raw_labels: List[str] = []
    metadata: Dict[str, object] = {"path": os.path.abspath(path)}
    data_started = False
    class_labels_enabled = False

    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            lower = line.lower()
            if not data_started:
                if lower.startswith("@problemname"):
                    parts = line.split(maxsplit=1)
                    metadata["problem_name"] = parts[1] if len(parts) > 1 else ""
                elif lower.startswith("@timestamps"):
                    metadata["timestamps"] = lower.split()[-1] == "true"
                elif lower.startswith("@univariate"):
                    metadata["univariate"] = lower.split()[-1] == "true"
                elif lower.startswith("@classlabel"):
                    parts = line.split()
                    class_labels_enabled = len(parts) > 1 and parts[1].lower() == "true"
                    class_values = parts[2:] if class_labels_enabled else []
                elif lower.startswith("@data"):
                    data_started = True
                continue

            parts = [part.strip() for part in line.split(":")]
            if class_labels_enabled:
                if len(parts) < 2:
                    raise ValueError(f"Malformed labelled TS row in {path}: {line}")
                label = parts[-1]
                dims = parts[:-1]
            else:
                label = "0"
                dims = parts

            if not dims:
                raise ValueError(f"Sample in {path} does not contain any dimensions: {line}")

            series_dims = [_parse_series_values(dim) for dim in dims]
            lengths = {dim.shape[0] for dim in series_dims}
            if len(lengths) != 1:
                raise ValueError(f"Found unequal dimension lengths in {path}: {line}")

            sample = np.stack(series_dims, axis=-1)
            samples.append(sample)
            raw_labels.append(label)

    if not data_started:
        raise ValueError(f"TS file {path} is missing an @data section.")
    if not samples:
        raise ValueError(f"TS file {path} did not contain any samples.")

    seq_lens = {sample.shape[0] for sample in samples}
    num_dims = {sample.shape[1] for sample in samples}
    if len(seq_lens) != 1 or len(num_dims) != 1:
        raise ValueError(f"Dataset in {path} is not equal-length; current loader expects fixed-length samples.")

    stacked = np.stack(samples, axis=0).astype(np.float32, copy=False)
    if normalize:
        mean = stacked.mean(axis=1, keepdims=True)
        std = stacked.std(axis=1, keepdims=True)
        stacked = (stacked - mean) / (std + 1e-8)

    if class_to_idx is None:
        ordered_labels = class_values if class_values else []
        for label in raw_labels:
            if label not in ordered_labels:
                ordered_labels.append(label)
        class_to_idx = {label: idx for idx, label in enumerate(ordered_labels)}

    labels = np.asarray([class_to_idx[label] for label in raw_labels], dtype=np.int64)
    class_counts = {
        label_name: int(np.sum(labels == label_idx))
        for label_name, label_idx in class_to_idx.items()
    }
    metadata.update(
        {
            "class_to_idx": dict(class_to_idx),
            "class_counts": class_counts,
            "num_samples": int(stacked.shape[0]),
            "seq_len": int(stacked.shape[1]),
            "input_size": int(stacked.shape[2]),
        }
    )
    return stacked, labels, metadata


class UCRArchiveDataset(Dataset):
    def __init__(self, samples: np.ndarray, labels: np.ndarray) -> None:
        super().__init__()
        self.samples = torch.from_numpy(samples)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx], self.labels[idx]


def get_ucr_archive_loaders(
    spec: UCRArchiveSpec,
    batch_size: int = 128,
    sequence: bool = True,
    train_ratio: float = 0.8,
    train_subset_ratio: float = 1.0,
    seed: int = 42,
    normalize: bool = False,
    num_workers: int = 0,
    download: bool = False,
    root: Optional[str] = None,
    data_root: str = "./data",
    **kwargs,
):
    del train_ratio, kwargs

    if not sequence:
        raise ValueError(f"{spec.dataset_name} loader currently supports sequence=True only.")
    if not 0 < train_subset_ratio <= 1:
        raise ValueError("train_subset_ratio must be between 0 and 1.")

    resolved_root = _resolve_root(spec.dataset_name, root=root, data_root=data_root)
    train_path = _find_file_recursive(resolved_root, spec.train_file)
    test_path = _find_file_recursive(resolved_root, spec.test_file)

    if download:
        train_path, test_path = _ensure_ucr_archive_downloaded(resolved_root, spec)
    elif not train_path or not test_path:
        raise FileNotFoundError(
            f"{spec.dataset_name} dataset directory does not contain {spec.train_file} and "
            f"{spec.test_file}: {resolved_root}. Set download=True to fetch them automatically."
        )

    train_samples, train_labels, train_info = _parse_ts_file(train_path, normalize=normalize)
    test_samples, test_labels, test_info = _parse_ts_file(
        test_path,
        class_to_idx=train_info["class_to_idx"],
        normalize=normalize,
    )

    train_dataset: Dataset = UCRArchiveDataset(train_samples, train_labels)
    if train_subset_ratio < 1.0:
        subset_size = max(1, int(len(train_dataset) * train_subset_ratio))
        train_dataset, _ = torch.utils.data.random_split(
            train_dataset,
            [subset_size, len(train_dataset) - subset_size],
            generator=torch.Generator().manual_seed(seed),
        )

    test_dataset = UCRArchiveDataset(test_samples, test_labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    info = {
        "dataset_name": spec.dataset_name,
        "root": resolved_root,
        "train_file": os.path.abspath(train_path),
        "test_file": os.path.abspath(test_path),
        "seq_len": train_info["seq_len"],
        "input_size": train_info["input_size"],
        "class_to_idx": dict(train_info["class_to_idx"]),
        "train_class_counts": dict(train_info["class_counts"]),
        "test_class_counts": dict(test_info["class_counts"]),
        "download_source": {
            "train": spec.train_url or _default_hf_file_url(spec.dataset_name, spec.train_file),
            "test": spec.test_url or _default_hf_file_url(spec.dataset_name, spec.test_file),
        },
        "num_classes": spec.default_num_classes,
    }
    return train_loader, test_loader, info
