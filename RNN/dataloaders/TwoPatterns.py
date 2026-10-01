from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="TwoPatterns",
    train_file="TwoPatterns_TRAIN.ts",
    test_file="TwoPatterns_TEST.ts",
    default_num_classes=4,
)


def get_twopatterns_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
