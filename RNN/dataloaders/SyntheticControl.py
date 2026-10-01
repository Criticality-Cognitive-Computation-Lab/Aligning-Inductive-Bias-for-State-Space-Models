from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="SyntheticControl",
    train_file="SyntheticControl_TRAIN.ts",
    test_file="SyntheticControl_TEST.ts",
    default_num_classes=6,
)


def get_syntheticcontrol_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
