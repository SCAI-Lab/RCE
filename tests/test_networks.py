"""Model construction and a CPU forward pass for the thesis arms (sizes frozen on 2026-10-21)."""

import json
from pathlib import Path

import pytest
import torch
from helpers import ARMS, model_cfg

from rce.training import train as T

SIZES = json.loads((Path(__file__).parent / "data" / "model_sizes_2026-10-21.json").read_text())


@pytest.mark.parametrize("arm", ["R1c", "R2c_2v", "R6c", "R9_joint", "R1u", "R2x"])
def test_model_size_matches_the_reference_and_forward_runs(arm):
    cfg = model_cfg(ARMS[arm])
    torch.manual_seed(0)
    model = T.build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == SIZES[arm]["params"]
    assert len(model.state_dict()) == SIZES[arm]["state_keys"]
    length = cfg["arch"]["input_length"]
    x_event = torch.randn(4, cfg["arch"].get("in_channels", 1), length)
    x_base = torch.randn(4, cfg["arch"].get("in_channels", 1), length)
    model.eval()
    with torch.no_grad():
        out = model(x_event, x_base)
    pred = out["pred"] if isinstance(out, dict) else out
    assert pred.shape == (4, 2)
    assert torch.isfinite(pred).all()


def test_loss_builds_for_every_phase_of_a_staged_recipe():
    cfg = model_cfg(ARMS["R6c"])
    spec = T.staged_spec(cfg)
    assert [p["name"] for p in spec] and all("loss_mode" in p for p in spec)
    for phase in spec:
        loss_fn = T.build_loss(cfg, torch.device("cpu"), loss_mode=phase["loss_mode"])
        assert loss_fn.loss_mode == phase["loss_mode"]
    assert T.build_loss(cfg, torch.device("cpu"), loss_mode=T.eval_loss_mode(cfg)).huber_beta == 0.4


def _phase_trainable_names(cfg, model, mode, phase):
    # pylint: disable=protected-access  # under test
    loss_fn = T.build_loss(
        cfg,
        torch.device("cpu"),
        loss_mode=phase["loss_mode"],
        lambda_overrides=T._phase_lambdas(cfg, phase),
    )
    opt = T._phase_optimizer(cfg, model, mode, phase, loss_fn)
    in_opt = {id(p) for group in opt.param_groups for p in group["params"]}
    return {name for name, p in model.named_parameters() if id(p) in in_opt}


def test_r6_stage_dec_builds_a_loss_for_every_phase():
    cfg = model_cfg(ARMS["R6c"][:-4] + ["--loss_modes", "R6_stage_dec"])
    spec = T.staged_spec(cfg)
    assert [p["loss_mode"] for p in spec] == ["rnc_recon", "huber_recon"]
    for phase in spec:
        loss_fn = T.build_loss(cfg, torch.device("cpu"), loss_mode=phase["loss_mode"])
        assert loss_fn.loss_mode == phase["loss_mode"] and loss_fn.needs_recon


def test_r6_stage_dec_trains_the_decoder_in_stage_2_of_full_mode_only():
    cfg = model_cfg(ARMS["R6c"][:-4] + ["--loss_modes", "R6_stage_dec"])
    predictor_phase = T.staged_spec(cfg)[1]
    torch.manual_seed(0)
    model = T.build_model(cfg)
    assert model.with_decoder
    full = _phase_trainable_names(cfg, model, "full", predictor_phase)
    assert any(n.startswith("decoder.") for n in full)
    assert any(n.startswith("recon_proj.") for n in full)
    assert not any(n.startswith("encoder.") for n in full)
    torch.manual_seed(0)
    model = T.build_model(cfg)
    rgn = _phase_trainable_names(cfg, model, "auto_rgn_ft", predictor_phase)
    assert not any(n.startswith(("decoder.", "recon_proj.")) for n in rgn)


def test_r6_stage_keeps_the_decoder_frozen_in_stage_2():
    cfg = model_cfg(ARMS["R6c"])
    torch.manual_seed(0)
    model = T.build_model(cfg)
    names = _phase_trainable_names(cfg, model, "full", T.staged_spec(cfg)[1])
    assert not any(n.startswith(("decoder.", "recon_proj.")) for n in names)
