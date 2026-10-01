from pathlib import Path

import numpy as np
from utils.dataloader import get_loader, get_num_classes
from utils.model import get_model


def _write_ts_file(path, problem_name, class_labels, samples):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"@problemName {problem_name}\n")
        handle.write("@timestamps false\n")
        handle.write("@univariate true\n")
        handle.write("@missing false\n")
        handle.write("@equalLength true\n")
        handle.write("@seriesLength {}\n".format(len(samples[0][0])))
        handle.write("@classLabel true {}\n".format(" ".join(class_labels)))
        handle.write("@data\n")
        for values, label in samples:
            joined = ",".join(f"{value:.6f}" for value in values)
            handle.write(f"{joined}:{label}\n")


def _build_series(length, base_freq, phase=0.0):
    time = np.linspace(0, 1, length, endpoint=False, dtype=np.float32)
    return np.sin(2 * np.pi * base_freq * time + phase).astype(np.float32)


def _write_dataset_split(root, dataset_name, train_samples, test_samples, class_labels):
    root.mkdir(parents=True, exist_ok=True)
    _write_ts_file(root / f"{dataset_name}_TRAIN.ts", dataset_name, class_labels, train_samples)
    _write_ts_file(root / f"{dataset_name}_TEST.ts", dataset_name, class_labels, test_samples)


def _write_downloaded_file(destination, dataset_name, train_samples, test_samples, class_labels):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.name.endswith("_TRAIN.ts"):
        _write_ts_file(destination, dataset_name, class_labels, train_samples)
    elif destination.name.endswith("_TEST.ts"):
        _write_ts_file(destination, dataset_name, class_labels, test_samples)
    else:
        raise ValueError(f"Unexpected download destination: {destination}")


def _smoke_check_model(x_batch, dataset_name):
    model = get_model(
        "esn",
        input_size=1,
        hidden_size=16,
        spectral_radius=0.9,
        train_W_in=False,
        train_W=False,
        nonlinearity="linear",
        bias=False,
        ssm={"init": "foud", "dt": 0.01},
        tdi=False,
        num_classes=get_num_classes(dataset_name),
    )
    output = model(x_batch)
    assert output.shape == (x_batch.shape[0], get_num_classes(dataset_name))


def test_forda_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "FordA"
    class_labels = ["-1", "1"]
    train_samples = [
        (_build_series(500, 3.0, phase=0.0), "-1"),
        (_build_series(500, 4.0, phase=0.2), "-1"),
        (_build_series(500, 9.0, phase=0.1), "1"),
        (_build_series(500, 10.0, phase=0.3), "1"),
    ]
    test_samples = [
        (_build_series(500, 3.5, phase=0.1), "-1"),
        (_build_series(500, 9.5, phase=0.4), "1"),
    ]
    _write_dataset_split(data_root, "FordA", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "forda",
        root=str(data_root),
        batch_size=2,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (2, 500, 1)
    assert y_batch.shape == (2,)
    assert set(y_batch.tolist()).issubset({0, 1})
    assert len(test_loader.dataset) == 2
    assert get_num_classes("forda") == 2
    _smoke_check_model(x_batch, "forda")


def test_fordb_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "FordB"
    class_labels = ["-1", "1"]
    train_samples = [
        (_build_series(500, 3.0, phase=0.0), "-1"),
        (_build_series(500, 4.0, phase=0.2), "-1"),
        (_build_series(500, 9.0, phase=0.1), "1"),
        (_build_series(500, 10.0, phase=0.3), "1"),
    ]
    test_samples = [
        (_build_series(500, 3.5, phase=0.1), "-1"),
        (_build_series(500, 9.5, phase=0.4), "1"),
    ]
    _write_dataset_split(data_root, "FordB", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "fordb",
        root=str(data_root),
        batch_size=2,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (2, 500, 1)
    assert y_batch.shape == (2,)
    assert set(y_batch.tolist()).issubset({0, 1})
    assert len(test_loader.dataset) == 2
    assert get_num_classes("fordb") == 2
    _smoke_check_model(x_batch, "fordb")


def test_ecg5000_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "ECG5000"
    class_labels = [str(idx) for idx in range(1, 6)]
    train_samples = [
        (_build_series(140, 1.0 + idx, phase=0.1 * idx), label)
        for idx, label in enumerate(class_labels)
    ]
    test_samples = [
        (_build_series(140, 1.5 + idx, phase=0.05 * idx), label)
        for idx, label in enumerate(class_labels[:3])
    ]
    _write_dataset_split(data_root, "ECG5000", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "ecg5000",
        root=str(data_root),
        batch_size=3,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (3, 140, 1)
    assert y_batch.shape == (3,)
    assert set(y_batch.tolist()).issubset(set(range(5)))
    assert len(test_loader.dataset) == 3
    assert get_num_classes("ecg5000") == 5
    _smoke_check_model(x_batch, "ecg5000")


def test_syntheticcontrol_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "SyntheticControl"
    class_labels = [str(idx) for idx in range(1, 7)]
    train_samples = [
        (_build_series(60, 1.0 + idx, phase=0.1 * idx), label)
        for idx, label in enumerate(class_labels)
    ]
    test_samples = [
        (_build_series(60, 1.5 + idx, phase=0.05 * idx), label)
        for idx, label in enumerate(class_labels[:3])
    ]
    _write_dataset_split(data_root, "SyntheticControl", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "syntheticcontrol",
        root=str(data_root),
        batch_size=3,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (3, 60, 1)
    assert y_batch.shape == (3,)
    assert set(y_batch.tolist()).issubset(set(range(6)))
    assert len(test_loader.dataset) == 3
    assert get_num_classes("syntheticcontrol") == 6
    _smoke_check_model(x_batch, "syntheticcontrol")


def test_chlorineconcentration_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "ChlorineConcentration"
    class_labels = [str(idx) for idx in range(1, 4)]
    train_samples = [
        (_build_series(166, 1.0 + idx, phase=0.1 * idx), label)
        for idx, label in enumerate(class_labels)
    ]
    test_samples = [
        (_build_series(166, 1.5 + idx, phase=0.05 * idx), label)
        for idx, label in enumerate(class_labels)
    ]
    _write_dataset_split(data_root, "ChlorineConcentration", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "chlorineconcentration",
        root=str(data_root),
        batch_size=3,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (3, 166, 1)
    assert y_batch.shape == (3,)
    assert set(y_batch.tolist()).issubset(set(range(3)))
    assert len(test_loader.dataset) == 3
    assert get_num_classes("chlorineconcentration") == 3
    _smoke_check_model(x_batch, "chlorineconcentration")


def test_electricdevices_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "ElectricDevices"
    class_labels = [str(idx) for idx in range(1, 8)]
    train_samples = [
        (_build_series(96, 1.0 + idx, phase=0.1 * idx), label)
        for idx, label in enumerate(class_labels)
    ]
    test_samples = [
        (_build_series(96, 1.5 + idx, phase=0.05 * idx), label)
        for idx, label in enumerate(class_labels[:4])
    ]
    _write_dataset_split(data_root, "ElectricDevices", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "electricdevices",
        root=str(data_root),
        batch_size=4,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (4, 96, 1)
    assert y_batch.shape == (4,)
    assert set(y_batch.tolist()).issubset(set(range(7)))
    assert len(test_loader.dataset) == 4
    assert get_num_classes("electricdevices") == 7
    _smoke_check_model(x_batch, "electricdevices")


def test_wafer_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "Wafer"
    class_labels = ["0", "1"]
    train_samples = [
        (_build_series(152, 2.0, phase=0.0), "0"),
        (_build_series(152, 2.5, phase=0.4), "0"),
        (_build_series(152, 7.0, phase=0.2), "1"),
        (_build_series(152, 7.5, phase=0.6), "1"),
    ]
    test_samples = [
        (_build_series(152, 2.2, phase=0.1), "0"),
        (_build_series(152, 7.2, phase=0.5), "1"),
    ]
    _write_dataset_split(data_root, "Wafer", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "wafer",
        root=str(data_root),
        batch_size=2,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (2, 152, 1)
    assert y_batch.shape == (2,)
    assert set(y_batch.tolist()).issubset({0, 1})
    assert len(test_loader.dataset) == 2
    assert get_num_classes("wafer") == 2
    _smoke_check_model(x_batch, "wafer")


def test_starlightcurves_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "StarLightCurves"
    class_labels = ["1", "2", "3"]
    train_samples = [
        (_build_series(1024, 1.5, phase=0.0), "1"),
        (_build_series(1024, 3.0, phase=0.2), "1"),
        (_build_series(1024, 6.0, phase=0.1), "2"),
        (_build_series(1024, 8.0, phase=0.3), "2"),
        (_build_series(1024, 12.0, phase=0.2), "3"),
        (_build_series(1024, 14.0, phase=0.4), "3"),
    ]
    test_samples = [
        (_build_series(1024, 1.8, phase=0.1), "1"),
        (_build_series(1024, 6.3, phase=0.2), "2"),
        (_build_series(1024, 12.3, phase=0.3), "3"),
    ]
    _write_dataset_split(data_root, "StarLightCurves", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "starlightcurves",
        root=str(data_root),
        batch_size=3,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (3, 1024, 1)
    assert y_batch.shape == (3,)
    assert set(y_batch.tolist()).issubset({0, 1, 2})
    assert len(test_loader.dataset) == 3
    assert get_num_classes("starlightcurves") == 3
    _smoke_check_model(x_batch, "starlightcurves")


def test_twopatterns_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "TwoPatterns"
    class_labels = ["1", "2", "3", "4"]
    train_samples = [
        (_build_series(128, 1.0, phase=0.0), "1"),
        (_build_series(128, 3.0, phase=0.2), "2"),
        (_build_series(128, 5.0, phase=0.1), "3"),
        (_build_series(128, 7.0, phase=0.3), "4"),
    ]
    test_samples = [
        (_build_series(128, 1.5, phase=0.1), "1"),
        (_build_series(128, 3.5, phase=0.2), "2"),
        (_build_series(128, 5.5, phase=0.3), "3"),
        (_build_series(128, 7.5, phase=0.4), "4"),
    ]
    _write_dataset_split(data_root, "TwoPatterns", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "twopatterns",
        root=str(data_root),
        batch_size=4,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (4, 128, 1)
    assert y_batch.shape == (4,)
    assert set(y_batch.tolist()).issubset({0, 1, 2, 3})
    assert len(test_loader.dataset) == 4
    assert get_num_classes("twopatterns") == 4
    _smoke_check_model(x_batch, "twopatterns")


def test_uwavegesturelibraryx_loader_and_rnn_smoke(tmp_path):
    data_root = tmp_path / "UWaveGestureLibraryX"
    class_labels = [str(idx) for idx in range(1, 9)]
    train_samples = [
        (_build_series(315, 1.0 + idx, phase=0.1 * idx), label)
        for idx, label in enumerate(class_labels)
    ]
    test_samples = [
        (_build_series(315, 1.2 + idx, phase=0.05 * idx), label)
        for idx, label in enumerate(class_labels[:4])
    ]
    _write_dataset_split(data_root, "UWaveGestureLibraryX", train_samples, test_samples, class_labels)

    train_loader, test_loader = get_loader(
        "uwavegesturelibraryx",
        root=str(data_root),
        batch_size=4,
        sequence=True,
        num_workers=0,
    )

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.shape == (4, 315, 1)
    assert y_batch.shape == (4,)
    assert set(y_batch.tolist()).issubset(set(range(8)))
    assert len(test_loader.dataset) == 4
    assert get_num_classes("uwavegesturelibraryx") == 8
    _smoke_check_model(x_batch, "uwavegesturelibraryx")


def test_ucr_auto_download_smoke(tmp_path, monkeypatch):
    archives = {
        "ChlorineConcentration": (
            [str(idx) for idx in range(1, 4)],
            [
                (_build_series(166, 1.0 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 4)])
            ],
            [
                (_build_series(166, 1.5 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 4)])
            ],
        ),
        "ECG5000": (
            [str(idx) for idx in range(1, 6)],
            [
                (_build_series(140, 1.0 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 6)])
            ],
            [
                (_build_series(140, 1.5 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 4)])
            ],
        ),
        "FordA": (
            ["-1", "1"],
            [
                (_build_series(500, 3.0), "-1"),
                (_build_series(500, 9.0), "1"),
            ],
            [
                (_build_series(500, 3.5), "-1"),
                (_build_series(500, 9.5), "1"),
            ],
        ),
        "FordB": (
            ["-1", "1"],
            [
                (_build_series(500, 3.0), "-1"),
                (_build_series(500, 9.0), "1"),
            ],
            [
                (_build_series(500, 3.5), "-1"),
                (_build_series(500, 9.5), "1"),
            ],
        ),
        "ElectricDevices": (
            [str(idx) for idx in range(1, 8)],
            [
                (_build_series(96, 1.0 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 8)])
            ],
            [
                (_build_series(96, 1.5 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 5)])
            ],
        ),
        "Wafer": (
            ["0", "1"],
            [
                (_build_series(152, 2.0), "0"),
                (_build_series(152, 7.0), "1"),
            ],
            [
                (_build_series(152, 2.2), "0"),
                (_build_series(152, 7.2), "1"),
            ],
        ),
        "UWaveGestureLibraryX": (
            [str(idx) for idx in range(1, 9)],
            [
                (_build_series(315, 1.0 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 9)])
            ],
            [
                (_build_series(315, 1.5 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 5)])
            ],
        ),
        "StarLightCurves": (
            ["1", "2", "3"],
            [
                (_build_series(1024, 1.5), "1"),
                (_build_series(1024, 6.0), "2"),
                (_build_series(1024, 12.0), "3"),
            ],
            [
                (_build_series(1024, 1.8), "1"),
                (_build_series(1024, 6.3), "2"),
                (_build_series(1024, 12.3), "3"),
            ],
        ),
        "SyntheticControl": (
            [str(idx) for idx in range(1, 7)],
            [
                (_build_series(60, 1.0 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 7)])
            ],
            [
                (_build_series(60, 1.5 + idx), label)
                for idx, label in enumerate([str(idx) for idx in range(1, 4)])
            ],
        ),
        "TwoPatterns": (
            ["1", "2", "3", "4"],
            [
                (_build_series(128, 1.0), "1"),
                (_build_series(128, 3.0), "2"),
                (_build_series(128, 5.0), "3"),
                (_build_series(128, 7.0), "4"),
            ],
            [
                (_build_series(128, 1.5), "1"),
                (_build_series(128, 3.5), "2"),
                (_build_series(128, 5.5), "3"),
                (_build_series(128, 7.5), "4"),
            ],
        ),
    }
    download_calls = []

    def fake_download(url, destination, timeout=60.0):
        destination = Path(destination)
        download_calls.append((url, destination, timeout))
        dataset_name = destination.name.replace("_TRAIN.ts", "").replace("_TEST.ts", "")
        class_labels, train_samples, test_samples = archives[dataset_name]
        _write_downloaded_file(
            destination=destination,
            dataset_name=dataset_name,
            train_samples=train_samples,
            test_samples=test_samples,
            class_labels=class_labels,
        )

    monkeypatch.setattr("dataloaders.UCRArchive._download_file", fake_download)

    for dataset_name in (
        "chlorineconcentration",
        "ecg5000",
        "electricdevices",
        "forda",
        "fordb",
        "starlightcurves",
        "syntheticcontrol",
        "twopatterns",
        "wafer",
        "uwavegesturelibraryx",
    ):
        data_root = tmp_path / dataset_name
        train_loader, test_loader = get_loader(
            dataset_name,
            root=str(data_root),
            batch_size=2,
            sequence=True,
            num_workers=0,
            download=True,
        )
        assert len(train_loader.dataset) > 0
        assert len(test_loader.dataset) > 0

    assert len(download_calls) == 20
