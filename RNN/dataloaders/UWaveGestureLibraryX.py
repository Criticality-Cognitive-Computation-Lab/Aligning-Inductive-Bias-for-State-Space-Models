from .UCRArchive import UCRArchiveSpec, get_ucr_archive_loaders


_SPEC = UCRArchiveSpec(
    dataset_name="UWaveGestureLibraryX",
    train_file="UWaveGestureLibraryX_TRAIN.ts",
    test_file="UWaveGestureLibraryX_TEST.ts",
    default_num_classes=8,
)


def get_uwavegesturelibraryx_loaders(**kwargs):
    return get_ucr_archive_loaders(_SPEC, **kwargs)
