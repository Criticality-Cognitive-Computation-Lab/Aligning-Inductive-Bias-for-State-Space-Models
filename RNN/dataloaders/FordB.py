from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="FordB",
    train_file="FordB_TRAIN.ts",
    test_file="FordB_TEST.ts",
    default_num_classes=2,
)


def get_fordb_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
