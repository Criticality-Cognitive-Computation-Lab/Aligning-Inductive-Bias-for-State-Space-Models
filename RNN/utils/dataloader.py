from dataloaders import (
    get_binary_freq_dataloaders,
    get_cifar_loaders,
    get_chlorineconcentration_loaders,
    get_ecg5000_loaders,
    get_electricdevices_loaders,
    get_forda_loaders,
    get_fordb_loaders,
    get_mnist_loaders,
    get_speechcommands_loaders,
    get_starlightcurves_loaders,
    get_syntheticcontrol_loaders,
    get_twopatterns_loaders,
    get_uwavegesturelibraryx_loaders,
    get_wafer_loaders,
)

def get_loader(dataset: str, **kwargs):
    '''
    Dataset loader selector.
    Args:
        dataset (str): 'mnist' or 'cifar'.
        kwargs: Additional arguments for the specific dataset loader.
    Returns:
        train_loader, test_loader: DataLoader objects for the specified dataset.
    '''
    LOADERS = {
        'mnist': get_mnist_loaders,
        'cifar': get_cifar_loaders,
        'chlorineconcentration': get_chlorineconcentration_loaders,
        'chlorine_concentration': get_chlorineconcentration_loaders,
        'ecg5000': get_ecg5000_loaders,
        'electricdevices': get_electricdevices_loaders,
        'electric_devices': get_electricdevices_loaders,
        'forda': get_forda_loaders,
        'fordb': get_fordb_loaders,
        'starlightcurves': get_starlightcurves_loaders,
        'star_light_curves': get_starlightcurves_loaders,
        'syntheticcontrol': get_syntheticcontrol_loaders,
        'synthetic_control': get_syntheticcontrol_loaders,
        'twopatterns': get_twopatterns_loaders,
        'two_patterns': get_twopatterns_loaders,
        'wafer': get_wafer_loaders,
        'uwavegesturelibraryx': get_uwavegesturelibraryx_loaders,
        'uwave_gesture_library_x': get_uwavegesturelibraryx_loaders,
        'uwave_gesture_libraryx': get_uwavegesturelibraryx_loaders,
        'binary_freq_classification': get_binary_freq_dataloaders,
        'speech_commands': get_speechcommands_loaders,
        'speechcommands': get_speechcommands_loaders,
    }
    dataset = dataset.lower()
    if dataset not in LOADERS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    
    return LOADERS[dataset](**kwargs)[:2]   # Return only train and test loaders

def get_num_classes(dataset: str, **kwargs) -> int:
    '''
    Get the number of classes for a given dataset.
    Args:
        dataset (str): 'mnist' or 'cifar'.
    Returns:
        int: Number of classes in the dataset.
    '''
    dataset = dataset.lower()
    if dataset in {'speech_commands', 'speechcommands'}:
        labels = kwargs.get('speech_commands_labels')
        if labels is not None:
            return len(labels)

    NUM_CLASSES = {
        'mnist': 10,
        'cifar': 10,
        'chlorineconcentration': 3,
        'chlorine_concentration': 3,
        'ecg5000': 5,
        'electricdevices': 7,
        'electric_devices': 7,
        'forda': 2,
        'fordb': 2,
        'starlightcurves': 3,
        'star_light_curves': 3,
        'syntheticcontrol': 6,
        'synthetic_control': 6,
        'twopatterns': 4,
        'two_patterns': 4,
        'wafer': 2,
        'uwavegesturelibraryx': 8,
        'uwave_gesture_library_x': 8,
        'uwave_gesture_libraryx': 8,
        'binary_freq_classification': 2,
        'speech_commands': 10,
        'speechcommands': 10,
    }
    if dataset not in NUM_CLASSES:
        raise ValueError(f"Unsupported dataset: {dataset}")
    
    return NUM_CLASSES[dataset]
