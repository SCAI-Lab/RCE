"""The baseline-label fusion terms 'sbp_b' / 'dbp_b' (24 Oct 2026), end to end on CPU."""

import pytest
import torch
from helpers import ARMS, model_cfg

from rce.training import train as T
from rce.training.dataset_new import delta_collate
from rce.training.networks import UFusion

LABEL_FUSION = "u:z_e+z_b+sbp_b+dbp_b"
BATCH = 4


def _label_model(fusion=LABEL_FUSION):
    cfg = model_cfg(ARMS["R1c"][:-2] + ["--loss_modes", "R1", "--fusion", fusion])
    torch.manual_seed(0)
    return cfg, T.build_model(cfg)


def _inputs(cfg):
    shape = (BATCH, cfg["arch"].get("in_channels", 1), cfg["arch"]["input_length"])
    return torch.randn(shape), torch.randn(shape)


def test_ufusion_registers_dbp_buffers_only_when_named():
    with_dbp = UFusion("z_e+z_b+sbp_b+dbp_b", 8, token_channels=8)
    without = UFusion("z_e+z_b+sbp_b", 8, token_channels=8)
    assert with_dbp.needs_dbp_b and not without.needs_dbp_b
    assert {"dbp_mean", "dbp_std", "sbp_mean", "sbp_std"} <= set(with_dbp.state_dict())
    assert not {"dbp_mean", "dbp_std"} & set(without.state_dict())
    with_dbp.set_dbp_stats(80.0, 10.0)
    assert float(with_dbp.dbp_mean) == 80.0 and float(with_dbp.dbp_std) == 10.0


def test_model_with_label_terms_forwards_and_requires_dbp_b():
    cfg, model = _label_model()
    assert model.needs_sbp_b and model.needs_dbp_b
    model.set_sbp_b_stats(120.0, 15.0)
    model.set_dbp_b_stats(70.0, 10.0)
    x_event, x_base = _inputs(cfg)
    sbp_b, dbp_b = torch.full((BATCH,), 125.0), torch.full((BATCH,), 75.0)
    model.eval()
    with torch.no_grad():
        out = model(x_event, x_base, sbp_b=sbp_b, dbp_b=dbp_b)
        pred = out["pred"] if isinstance(out, dict) else out
        assert pred.shape == (BATCH, 2) and torch.isfinite(pred).all()
        with pytest.raises(RuntimeError, match="dbp_b"):
            model(x_event, x_base, sbp_b=sbp_b)


def test_dbp_b_changes_the_prediction():
    cfg, model = _label_model()
    x_event, x_base = _inputs(cfg)
    sbp_b = torch.full((BATCH,), 120.0)
    model.eval()
    with torch.no_grad():
        low = model(x_event, x_base, sbp_b=sbp_b, dbp_b=torch.full((BATCH,), 60.0))
        high = model(x_event, x_base, sbp_b=sbp_b, dbp_b=torch.full((BATCH,), 90.0))
    assert not torch.equal(low, high)


def test_collate_splits_the_baseline_bp_into_sbp_b_and_dbp_b():
    length = 16
    batch = [
        (
            torch.randn(1, length),
            torch.randn(1, length),
            torch.randn(2),
            subject,
            subject,
            0,
            torch.tensor([120.0 + subject, 70.0 + subject]),
        )
        for subject in range(BATCH)
    ]
    _, _, target, meta = delta_collate(batch)
    assert target.shape == (BATCH, 2)
    assert meta["sbp_b"].shape == (BATCH,) and meta["dbp_b"].shape == (BATCH,)
    assert meta["sbp_b"].tolist() == [120.0, 121.0, 122.0, 123.0]
    assert meta["dbp_b"].tolist() == [70.0, 71.0, 72.0, 73.0]


def test_six_tuple_collates_without_baseline_labels():
    batch = [(torch.zeros(1, 4), torch.zeros(1, 4), torch.zeros(2), 0, 0, 0)] * 2
    assert not {"sbp_b", "dbp_b"} & set(delta_collate(batch)[3])
