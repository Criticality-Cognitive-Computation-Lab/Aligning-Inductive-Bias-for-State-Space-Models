from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="ChlorineConcentration",
    train_file="ChlorineConcentration_TRAIN.ts",
    test_file="ChlorineConcentration_TEST.ts",
    default_num_classes=3,
)


def get_chlorineconcentration_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
