from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="Wafer",
    train_file="Wafer_TRAIN.ts",
    test_file="Wafer_TEST.ts",
    default_num_classes=2,
)


def get_wafer_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
