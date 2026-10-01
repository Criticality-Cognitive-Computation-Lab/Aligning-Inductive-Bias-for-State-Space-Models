from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import torchaudio
    from torchaudio.datasets import SPEECHCOMMANDS
except ImportError as exc:  # pragma: no cover - import guard
    torchaudio = None
    SPEECHCOMMANDS = None
    TORCHAUDIO_IMPORT_ERROR = exc
else:
    TORCHAUDIO_IMPORT_ERROR = None


DEFAULT_SPEECH_COMMANDS_LABELS = (
    'yes',
    'no',
    'up',
    'down',
    'left',
    'right',
    'on',
    'off',
    'stop',
    'go',
)


class SpeechCommandsKeywordDataset(Dataset):
    """
    Minimal Speech Commands seq2class dataset.

    We intentionally start with a small keyword subset instead of the full 35-class
    release. Each waveform is resampled to a fixed sample rate, padded/cropped to a
    fixed length, and returned as `(seq_len, 1)` so it matches the repo's sequence
    format used by the RNN/ESN models.
    """

    def __init__(
        self,
        root: str = './data',
        subset: str = 'training',
        labels: Sequence[str] | None = None,
        seq_len: int = 16000,
        target_sample_rate: int = 16000,
        sequence: bool = True,
        download: bool = False,
    ):
        if torchaudio is None or SPEECHCOMMANDS is None:
            raise ImportError(
                "torchaudio is required for Speech Commands support."
            ) from TORCHAUDIO_IMPORT_ERROR
        if seq_len <= 0:
            raise ValueError("speech_commands_seq_len must be a positive integer.")
        if target_sample_rate <= 0:
            raise ValueError("speech_commands_sample_rate must be a positive integer.")

        self.labels = tuple(labels) if labels is not None else DEFAULT_SPEECH_COMMANDS_LABELS
        if len(self.labels) < 2:
            raise ValueError("Speech Commands needs at least two labels for seq2class.")
        self.label_to_index = {label: idx for idx, label in enumerate(self.labels)}
        self.seq_len = int(seq_len)
        self.target_sample_rate = int(target_sample_rate)
        self.sequence = sequence
        self.base_dataset = SPEECHCOMMANDS(root=root, subset=subset, download=download)
        self.indices = []

        for idx in range(len(self.base_dataset)):
            _, _, label, _, _ = self.base_dataset.get_metadata(idx)
            if label in self.label_to_index:
                self.indices.append(idx)

        if not self.indices:
            label_list = ", ".join(self.labels)
            raise RuntimeError(
                "No Speech Commands samples matched the configured labels: "
                f"{label_list}. Check speech_commands_root/download/labels."
            )

    def __len__(self):
        return len(self.indices)

    def _prepare_waveform(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        waveform = waveform.float()
        if waveform.dim() == 2:
            waveform = waveform.mean(dim=0)
        if sample_rate != self.target_sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sample_rate,
                new_freq=self.target_sample_rate,
            )
        if waveform.numel() >= self.seq_len:
            start = (waveform.numel() - self.seq_len) // 2
            waveform = waveform[start:start + self.seq_len]
        else:
            waveform = F.pad(waveform, (0, self.seq_len - waveform.numel()))
        waveform = waveform / waveform.abs().max().clamp_min(1e-6)
        if self.sequence:
            return waveform.unsqueeze(-1)
        return waveform.unsqueeze(0)

    def __getitem__(self, idx: int):
        waveform, sample_rate, label, _, _ = self.base_dataset[self.indices[idx]]
        waveform = self._prepare_waveform(waveform, sample_rate)
        return waveform, self.label_to_index[label]

    def get_info(self) -> dict:
        return {
            'labels': list(self.labels),
            'num_classes': len(self.labels),
            'seq_len': self.seq_len,
            'target_sample_rate': self.target_sample_rate,
            'num_samples': len(self.indices),
            'logic': (
                "Use a configurable keyword subset from Speech Commands, then "
                "resample, pad/crop, normalize, and reshape each waveform to (L, 1)."
            ),
        }


def get_speechcommands_loaders(batch_size=128, sequence=True, **kwargs):
    """
    Returns train/test loaders for a minimal Speech Commands benchmark.

    Logic:
    - start from the official torchaudio Speech Commands dataset
    - keep a configurable keyword subset (default: 10 core commands)
    - resample and align every waveform to a fixed `(seq_len, 1)` format
    - apply `train_subset_ratio` only to the training split, so the low-data sweep
      matches the rest of the repo
    """
    root = kwargs.get('speech_commands_root', kwargs.get('data_root', './data'))
    download = kwargs.get('speech_commands_download', False)
    labels = kwargs.get('speech_commands_labels', DEFAULT_SPEECH_COMMANDS_LABELS)
    seq_len = kwargs.get('speech_commands_seq_len', 16000)
    target_sample_rate = kwargs.get('speech_commands_sample_rate', 16000)
    train_subset_ratio = kwargs.get('train_subset_ratio', 1.0)
    num_workers = kwargs.get('num_workers', 4)
    seed = kwargs.get('seed', 42)

    train_set = SpeechCommandsKeywordDataset(
        root=root,
        subset='training',
        labels=labels,
        seq_len=seq_len,
        target_sample_rate=target_sample_rate,
        sequence=sequence,
        download=download,
    )
    test_set = SpeechCommandsKeywordDataset(
        root=root,
        subset='testing',
        labels=labels,
        seq_len=seq_len,
        target_sample_rate=target_sample_rate,
        sequence=sequence,
        download=download,
    )

    if train_subset_ratio < 1.0:
        subset_size = max(1, int(len(train_set) * train_subset_ratio))
        train_set, _ = torch.utils.data.random_split(
            train_set,
            [subset_size, len(train_set) - subset_size],
            generator=torch.Generator().manual_seed(seed),
        )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    if hasattr(train_set, 'dataset') and hasattr(train_set.dataset, 'get_info'):
        info = train_set.dataset.get_info()
    else:
        info = train_set.get_info()
    return train_loader, test_loader, info
