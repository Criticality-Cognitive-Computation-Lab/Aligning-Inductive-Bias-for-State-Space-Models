from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="ECG5000",
    train_file="ECG5000_TRAIN.ts",
    test_file="ECG5000_TEST.ts",
    default_num_classes=5,
)


def get_ecg5000_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
