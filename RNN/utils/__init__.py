from .trainer import train_epoch, test_epoch
from .plotter import plot_losses, plot_accuracies
from .dataloader import get_loader, get_num_classes
from .model import get_model
from .scheduler import get_sheduler
from .task_spectrum import (
    estimate_seq2class_task_spectra,
    get_seq2class_task_spectrum,
    normalize_task_spectrum,
    plot_seq2class_task_spectra_comparison,
    summarize_top_frequencies,
)
from .sweep import build_experiment_plan, build_method_spec, infer_single_run_metadata, slugify
import torch

def set_device(cpu=False):
    """Sets the device for PyTorch operations."""
    if not cpu and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    return device

__all__ = [
    'train_epoch',
    'test_epoch',
    'plot_losses',
    'plot_accuracies',
    'get_loader',
    'get_num_classes',
    'get_model',
    'get_sheduler',
    'set_device',
    'estimate_seq2class_task_spectra',
    'get_seq2class_task_spectrum',
    'normalize_task_spectrum',
    'plot_seq2class_task_spectra_comparison',
    'summarize_top_frequencies',
    'build_experiment_plan',
    'build_method_spec',
    'infer_single_run_metadata',
    'slugify',
]
