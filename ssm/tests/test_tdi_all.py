import torch
import pytest

pytest.importorskip("pytorch_lightning")

from src.models.sequence.backbones.model import SequenceModel
from src.models.sequence.kernels import task_conditioning
from src.models.sequence.kernels.ssm import SSMKernelDiag


def _layer_config():
    return {
        "_name_": "s4",
        "layer": "fftconv",
        "mode": "diag",
        "init": "diag-lin",
        "d_state": 4,
        "n_ssm": 1,
        "dt_transform": "exp",
        "final_act": "id",
    }


def test_tdi_all_conditions_every_s4_layer(monkeypatch):
    calls = []

    def skip_task_fit(self, trainloader, A_init, B_init, C_init, inv_dt_init):
        calls.append(id(self))
        return A_init, B_init, C_init, inv_dt_init

    monkeypatch.setattr(SSMKernelDiag, "_configure_task_conditioned_kernel", skip_task_fit)
    model = SequenceModel(
        d_model=4,
        n_layers=3,
        layer=_layer_config(),
        tdi=True,
        tdi_scope="all_layers",
        trainloader=object(),
    )

    assert len(calls) == 3
    assert model.tdi_metadata["scope"] == "all_layers"
    assert model.tdi_metadata["conditioned_layer_indices"] == [0, 1, 2]
    assert model.tdi_metadata["n_ssm_by_layer"] == [4, 4, 4]


def test_tdi_first_layer_scope_remains_backward_compatible(monkeypatch):
    calls = []

    def skip_task_fit(self, trainloader, A_init, B_init, C_init, inv_dt_init):
        calls.append(id(self))
        return A_init, B_init, C_init, inv_dt_init

    monkeypatch.setattr(SSMKernelDiag, "_configure_task_conditioned_kernel", skip_task_fit)
    model = SequenceModel(
        d_model=4,
        n_layers=3,
        layer=_layer_config(),
        tdi=True,
        tdi_scope="first_layer",
        trainloader=object(),
    )

    assert len(calls) == 1
    assert model.tdi_metadata["conditioned_layer_indices"] == [0]
    assert model.tdi_metadata["n_ssm_by_layer"] == [4, 1, 1]


def test_task_spectrum_estimation_is_cached_and_cloned(monkeypatch):
    task_conditioning._TASK_SPECTRUM_CACHE.clear()
    calls = []

    def fake_estimator(**kwargs):
        calls.append(kwargs["dataloader"])
        return {
            "freqs": torch.tensor([0.0, 1.0]),
            "fisher_log_power": torch.tensor([1.0, 2.0]),
            "sequence_length": 2,
        }

    monkeypatch.setattr(task_conditioning, "estimate_seq2class_task_spectra", fake_estimator)
    loader = object()
    cfg = {"task_spectrum_method": "fisher_log_power", "task_spectrum": {"normalization": "l2"}}

    first = task_conditioning.estimate_task_spectrum_from_config(loader, cfg, torch.device("cpu"))
    second = task_conditioning.estimate_task_spectrum_from_config(loader, cfg, torch.device("cpu"))

    assert len(calls) == 1
    assert first["task_spectrum"].data_ptr() != second["task_spectrum"].data_ptr()
    first["task_spectrum"].zero_()
    assert torch.equal(second["task_spectrum"], torch.tensor([1.0, 2.0]))
