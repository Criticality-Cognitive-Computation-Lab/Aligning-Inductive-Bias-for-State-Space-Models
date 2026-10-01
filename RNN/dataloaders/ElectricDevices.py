from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="ElectricDevices",
    train_file="ElectricDevices_TRAIN.ts",
    test_file="ElectricDevices_TEST.ts",
    default_num_classes=7,
)


def get_electricdevices_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
