"""Config assembly: overlay resolution, precedence and the resolved config of the A147 arms."""

import pytest
from helpers import ARMS, assembled_args

from rce import utils


def test_historical_config_spellings_resolve_to_the_same_section():
    by_name, label = utils.resolve_overlay("R2c_orig")
    by_file, _ = utils.resolve_overlay("config_R2c_orig.yaml")
    by_abs, _ = utils.resolve_overlay("/anywhere/RCE/config_R2c_orig.yaml")
    assert by_name == by_file == by_abs
    assert label == "overlays.yaml:R2c_orig"
    assert by_name["arch"]["blocks_per_stage"] == 2
    assert by_name["loss"]["staged"] == "R2_stage"


def test_aliases_point_at_consolidated_sections():
    assert utils.resolve_overlay("R1c")[0] == utils.resolve_overlay("R1")[0]
    assert utils.resolve_overlay("R2u_orig")[0] == utils.resolve_overlay("R2_orig")[0]
    assert utils.resolve_overlay("ranksim_fixed")[0] == utils.resolve_overlay("clip1")[0]
    assert utils.resolve_overlay("no_such_section") == (None, None)


def test_resolve_overlay_returns_a_copy():
    a, _ = utils.resolve_overlay("R2c_orig")
    a["arch"]["blocks_per_stage"] = 99
    assert utils.resolve_overlay("R2c_orig")[0]["arch"]["blocks_per_stage"] == 2


def test_every_listed_section_is_selectable():
    sections = utils.list_config_sections()
    assert len(sections) >= 10
    for _, name, _ in sections:
        assert utils.resolve_overlay(name)[0] is not None


@pytest.mark.parametrize("arm", ["R1c", "R2c_2v", "R6c"])
def test_a147_arms_assemble_the_reference_architecture(arm):
    cfg = assembled_args(ARMS[arm]).cfg
    arch = cfg["arch"]
    assert arch["encoder_type"] == "papagei"
    assert arch["stem_kernel"] == 3  # typed flag beats the overlay's 9
    assert arch["final_bn_relu"] is True
    assert arch["embed_dim"] == 128
    assert arch["input_length"] == 500
    assert cfg["data"]["remove_bp_outliers"] is True
    assert cfg["optim"]["stage1_scheduler"] == "cosine_rnc"
    assert cfg["loss"]["huber_beta"] == 0.4  # never set by a flag or overlay


def test_typed_flags_win_over_overlays_and_lambda_table_fills_the_rest():
    cfg = assembled_args(ARMS["R2c_2v"]).cfg
    assert cfg["optim"]["stage_epochs"] == [10, 30]  # last occurrence of a repeated flag
    assert cfg["loss"]["rnc_views"] == 2
    cfg = assembled_args(ARMS["R9_joint"]).cfg
    assert cfg["optim"]["grad_clip"] == 0  # config_ranksim_joint.yaml


def test_no_recompute_delta_without_anchor_is_rejected():
    with pytest.raises(ValueError, match="archived"):
        assembled_args(ARMS["R1c"] + ["--no_recompute_delta"])
