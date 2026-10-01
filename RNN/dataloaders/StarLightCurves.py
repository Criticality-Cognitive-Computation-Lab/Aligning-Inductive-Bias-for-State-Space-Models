from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="StarLightCurves",
    train_file="StarLightCurves_TRAIN.ts",
    test_file="StarLightCurves_TEST.ts",
    default_num_classes=3,
)


def get_starlightcurves_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
