from dataclasses import dataclass, field
from typing import Any, List

@dataclass
class TrainerConfig:
    lr: float = 0.001
    wd: float = 0.01
    epochs: int = 10
    clip_value: float = 1.0
    seed: int = 42

@dataclass
class DataloaderConfig:
    dataset: str = 'mnist'
    batch_size: int = 128
    sequence: bool = False
    train_subset_ratio: float = 1.0
    seed: int = 42
    data_root: str = './data'
    download: bool = False
    num_workers: int = 4

@dataclass
class ModelConfig:
    name: str = 'ESN'
    layers: int = 1
    hidden_size: int = 128
    train_W: bool = False
    train_W_in: bool = False
    bias: bool = False
    nonlinearity: str = 'tanh'
    spectral_radius: float = 0.9
    tdi: bool = False
    tdi_lr: float = 0.001
    find_ssm_method: str = 'backprop'  # 'backprop', 'direct', or 'Suu'
    task_spectrum_method: str = 'fisher_log_power'
    spectral_bias: Any = field(default_factory=lambda: {
        'enabled': False,
        'mode': 'hard',
        'task_spectrum_method': 'fisher_log_power',
        'base_family': 'foud',
        'base_mode_ratio': 0.25,
        'alpha_min': 0.05,
        'alpha_max': 1.0,
        'gain_min': 0.1,
        'gain_scale': 1.0,
        'zoom_strength': 1.0,
        'zoom_min': 0.5,
        'zoom_max': 2.0,
        'residual_scale': 0.2,
        'delta_a_rank': 4,
        'delta_a_scale': 0.05,
        'delta_b_scale': 0.05,
        'dynamic_dt': {
            'enabled': False,
            'scale': 0.2,
            'ratio_min': 0.5,
            'ratio_max': 2.0,
        },
    })
    num_classes: int = 10  # Will be set based on dataset

@dataclass
class SchedulerConfig:
    type: str = 'cosine'
    factor: float = 0.1
    patience: int = 10
    min_lr: float = 1e-6

@dataclass
class SweepConfig:
    enabled: bool = True
    methods: List[str] = field(default_factory=lambda: [
        'standard_rnn',
        'baseline',
        'tdi',
        'spectral_bias_hard',
        'spectral_bias_hard_gated',
        'spectral_bias_soft',
        'spectral_bias_soft_gated',
    ])
    ratios: List[float] = field(default_factory=lambda: [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.0])
    seeds: List[int] = field(default_factory=lambda: [42, 123, 1024])

@dataclass
class Config:
    # This is the main config object.
    # It's composed of the other config classes.
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
