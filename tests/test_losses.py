"""The loss registry is frozen: every R-label maps to the same recipe as on 2026-10-21.

Labels added later live in their own dated snapshot, so the 2026-10-21 file stays untouched.
"""

import json
from pathlib import Path

from rce.training import losses as L

DATA = Path(__file__).parent / "data"
SNAPSHOT = json.loads((DATA / "loss_registry_2026-10-21.json").read_text())
ADDITIONS = json.loads((DATA / "loss_registry_2026-10-29_additions.json").read_text())


def _as_json(obj):
    return json.loads(json.dumps(obj))


def test_experiment_to_loss_keeps_the_frozen_entries():
    frozen = {label: L.EXPERIMENT_TO_LOSS.get(label) for label in SNAPSHOT["E2L"]}
    assert frozen == SNAPSHOT["E2L"]


def test_staged_recipes_keep_the_frozen_entries_and_default_lambdas():
    staged = _as_json(L.STAGED_LOSS_MODES)
    assert {label: staged.get(label) for label in SNAPSHOT["STAGED"]} == SNAPSHOT["STAGED"]
    assert _as_json(L.LOSS_DEFAULT_LAMBDAS) == SNAPSHOT["LAM"]


def test_registry_is_the_frozen_snapshot_plus_the_dated_additions():
    assert L.EXPERIMENT_TO_LOSS == {**SNAPSHOT["E2L"], **ADDITIONS["E2L"]}
    assert _as_json(L.STAGED_LOSS_MODES) == {**SNAPSHOT["STAGED"], **ADDITIONS["STAGED"]}
    assert not set(ADDITIONS["E2L"]) & set(SNAPSHOT["E2L"])


def test_r6_stage_dec_reconstructs_in_both_stages():
    first, second = L.STAGED_LOSS_MODES["R6_stage_dec"]
    assert first == L.STAGED_LOSS_MODES["R6_stage"][0]
    assert second["trainable"] == "predictor" and "recon" in L.terms_of(second["loss_mode"])
    assert L.recipe_terms(L.EXPERIMENT_TO_LOSS["R6_stage_dec"], staged="R6_stage_dec") >= {
        "rnc",
        "recon",
        "huber",
    }


def test_suffix_weightings_share_the_base_recipe():
    # a weighting suffix keeps the base recipe except for the Dist term, which it drops
    for label in ("R3_lds", "R3_focal", "R9_focal", "R3_stage_lds", "R3_stage_focal"):
        base = label.replace("_lds", "").replace("_focal", "")
        assert L.terms_of(L.EXPERIMENT_TO_LOSS[label]) == L.terms_of(L.EXPERIMENT_TO_LOSS[base]) - {
            "dist"
        }


def test_recipe_terms_follow_the_staged_recipe():
    r6 = L.recipe_terms(L.EXPERIMENT_TO_LOSS["R6_stage"], staged="R6_stage")
    r2 = L.recipe_terms(L.EXPERIMENT_TO_LOSS["R2_stage"], staged="R2_stage")
    assert {"recon", "rnc", "huber"} <= r6
    assert "recon" not in r2 and {"rnc", "huber"} <= r2
    assert L.recipe_terms(L.EXPERIMENT_TO_LOSS["R1"]) == {"huber"}


def test_every_label_has_default_lambdas_for_its_terms():
    for label, mode in L.EXPERIMENT_TO_LOSS.items():
        assert mode in L.LOSS_DEFAULT_LAMBDAS, label
