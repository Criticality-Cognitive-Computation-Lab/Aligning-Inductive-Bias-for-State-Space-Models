from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="FordA",
    train_file="FordA_TRAIN.ts",
    test_file="FordA_TEST.ts",
    default_num_classes=2,
)


def get_forda_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
