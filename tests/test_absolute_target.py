"""The --target abs switch (14 Nov 2026): absolute SBP / DBP in the loss, delta-scale outputs."""

import numpy as np
import pytest
import torch
from helpers import ARMS, model_cfg

from rce.training import train as T
from rce.training.dataset_10sec import RCE10sDataset
from rce.training.dataset_new import delta_collate, unpack_delta_batch

BATCH = 6
CPU = torch.device("cpu")
R6_JOINT = ARMS["R1c"][:-2] + ["--loss_modes", "R6", "--rnc_warmup_epochs", "20"]


def _batch(cfg, absolute_labels=False):
    """Returns one collated 10 s style batch and its (delta, baseline BP) arrays.

    Args:
        cfg: Model config; sets the window shape.
        absolute_labels: Put delta + baseline BP in the label slot, as a delta run trained on
            absolute labels would see it.
    """
    generator = torch.Generator().manual_seed(1)
    shape = (cfg["arch"].get("in_channels", 1), cfg["arch"]["input_length"])
    delta = torch.randn(BATCH, 2, generator=generator) * 20.0
    baseline_bp = torch.tensor([120.0, 75.0]) + torch.randn(BATCH, 2, generator=generator) * 10.0
    samples = [
        (
            torch.randn(shape, generator=generator),
            torch.randn(shape, generator=generator),
            delta[i] + baseline_bp[i] if absolute_labels else delta[i],
            i % 3,
            i,
            7,
            baseline_bp[i],
        )
        for i in range(BATCH)
    ]
    return delta_collate(samples), delta.numpy(), baseline_bp.numpy()


def _evaluate(argv, absolute_labels=False):
    """Runs one evaluation epoch of a freshly seeded model on the fixed batch."""
    cfg = model_cfg(argv)
    torch.manual_seed(0)
    model = T.build_model(cfg)
    loss_fn = T.build_loss(cfg, CPU, loss_mode=T.eval_loss_mode(cfg))
    batch, delta, baseline_bp = _batch(cfg, absolute_labels)
    mean, std = torch.tensor([125.0, 70.0]), torch.tensor([18.0, 11.0])
    loss_fn.set_target_stats(mean, std)
    result = T.run_epoch(model, [batch], CPU, loss_fn, mean, std, unpack_delta_batch)
    return result, loss_fn, delta, baseline_bp


@pytest.mark.parametrize("arm", [ARMS["R1c"], R6_JOINT])
def test_delta_is_the_default(arm):
    result, loss_fn, delta, _ = _evaluate(arm)
    assert loss_fn.absolute_target is False
    np.testing.assert_array_equal(result["targets"], delta)


@pytest.mark.parametrize("arm", [ARMS["R1c"], R6_JOINT])
def test_abs_trains_on_absolute_bp_and_reports_delta(arm):
    absolute, loss_fn, delta, baseline_bp = _evaluate(arm + ["--target", "abs"])
    assert loss_fn.absolute_target is True
    # The same model scored as a delta run whose labels ARE the absolute BP.
    reference, _, _, _ = _evaluate(arm, absolute_labels=True)
    assert absolute["loss"] == pytest.approx(reference["loss"], rel=1e-6)
    for name, value in reference["parts"].items():
        if not name.startswith("strata_"):
            assert absolute["parts"][name] == pytest.approx(value, rel=1e-6), name
    # Stored on the delta scale: same errors, baseline BP removed from both sides.
    np.testing.assert_array_equal(absolute["targets"], delta)
    np.testing.assert_allclose(absolute["preds"] + baseline_bp, reference["preds"], atol=1e-4)
    np.testing.assert_allclose(absolute["mae"], reference["mae"], atol=1e-4)


def test_abs_needs_the_baseline_bp_in_the_batch():
    cfg = model_cfg(ARMS["R1c"] + ["--target", "abs"])
    model = T.build_model(cfg)
    loss_fn = T.build_loss(cfg, CPU, loss_mode=T.eval_loss_mode(cfg))
    (x_event, x_base, target, meta), _, _ = _batch(cfg)
    del meta["sbp_b"], meta["dbp_b"]
    stats = (torch.zeros(2), torch.ones(2))
    with pytest.raises(ValueError, match="--target abs"):
        T.run_epoch(
            model, [(x_event, x_base, target, meta)], CPU, loss_fn, *stats, unpack_delta_batch
        )


def test_unknown_target_scale_is_refused():
    cfg = model_cfg(ARMS["R1c"])
    cfg["loss"]["target"] = "sbp"
    with pytest.raises(ValueError, match="delta or abs"):
        T.build_loss(cfg, CPU, loss_mode=T.eval_loss_mode(cfg))


def test_reference_bp_is_the_baseline_window_bp_of_the_rows():
    dataset = RCE10sDataset.__new__(RCE10sDataset)  # arrays only, no store on disk
    blood_pressure = np.array([[120, 80], [150, 95], [110, 70], [135, 85]], dtype=np.float32)
    dataset._bp = blood_pressure  # pylint: disable=protected-access  # under test
    dataset._baseline_row = np.array([0, 0, 2, 2])  # pylint: disable=protected-access
    dataset._targets = (
        blood_pressure - blood_pressure[[0, 0, 2, 2]]
    )  # pylint: disable=protected-access
    dataset.rows = np.array([1, 3])
    np.testing.assert_array_equal(dataset.reference_bp(), [[120, 80], [110, 70]])
    np.testing.assert_array_equal(
        dataset.targets() + dataset.reference_bp(), blood_pressure[[1, 3]]
    )
