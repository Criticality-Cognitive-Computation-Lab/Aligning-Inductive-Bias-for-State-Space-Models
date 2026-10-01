from .dataloaders import get_cifar_loaders, get_mnist_loaders
from .FreqClassification import get_binary_freq_dataloaders
from .SpeechCommands import get_speechcommands_loaders
from .ChlorineConcentration import get_chlorineconcentration_loaders
from .ECG5000 import get_ecg5000_loaders
from .ElectricDevices import get_electricdevices_loaders
from .FordA import get_forda_loaders
from .FordB import get_fordb_loaders
from .StarLightCurves import get_starlightcurves_loaders
from .SyntheticControl import get_syntheticcontrol_loaders
from .TwoPatterns import get_twopatterns_loaders
from .Wafer import get_wafer_loaders
from .UWaveGestureLibraryX import get_uwavegesturelibraryx_loaders

__all__ = [
    'get_cifar_loaders',
    'get_mnist_loaders',
    'get_binary_freq_dataloaders',
    'get_speechcommands_loaders',
    'get_chlorineconcentration_loaders',
    'get_ecg5000_loaders',
    'get_electricdevices_loaders',
    'get_forda_loaders',
    'get_fordb_loaders',
    'get_starlightcurves_loaders',
    'get_syntheticcontrol_loaders',
    'get_twopatterns_loaders',
    'get_wafer_loaders',
    'get_uwavegesturelibraryx_loaders',
]
