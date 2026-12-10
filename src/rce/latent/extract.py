"""Extracts the latent an RCE run's regression head reads, for the run's own test rows.

The dataset is rebuilt from the configuration saved in the checkpoint, the run's own test uids
select the rows, and the forward pass re-predicts delta-SBP, so the latent is checked against
the run's ``test_predictions.npz``. One npz is written per (run, cohort, setting)::

    Z              (N, D) float32   the fused representation the regression head reads
    uid            (N,)   int64     event template uid (3-peak runs) or -1
    window_row     (N,)   int64     row in the 10 s store (10 s runs) or -1
    subject        (N,)   int64     subject key as the run stored it
    delta_sbp      (N,)   float32   the run's own delta-SBP target (mmHg)
    baseline_sbp   (N,)   float32   SBP of the baseline window the delta is taken against
    pred_sbp       (N,)   float32   delta-SBP re-predicted by this forward pass
    saved_pred_sbp (N,)   float32   delta-SBP from the run's test_predictions.npz

Usage:
    python -m rce.latent.extract --run_dir results/RCE_10s_extended/seed_42 --cohort pulseDB \
        --window_root data/ppg_10sec_segments --out latents/RCE_10s/pulseDB__pretrain.npz
    python -m rce.latent.extract --run_dir results/RCE_10s_extended/seed_42 --cohort aurora_lab \
        --setting full --window_root data/ppg_10sec_segments \
        --out latents/RCE_10s/aurora_lab__full.npz
"""

from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from rce import main as rce_main
from rce.training import dataset_new
from rce.training import train as rce_train
from rce.utils import flatten_cfg_onto_args

SOURCE_PREPR = {
    "vitalDB": "vitaldb_znorm_subj_padded_aligned",
    "pulseDB": "downsampled_50_per_subj",
}
TARGET_PREPR = "downsampled_50_per_subj"
SOURCE_COHORTS = tuple(SOURCE_PREPR)
UNUSED_OUT_DIR = "latent_extract_unused"
PRETRAIN = "pretrain"
TOLERANCE_MMHG = 1e-3


def run_files(run_dir: Path, cohort: str, setting: str) -> tuple[Path, Path]:
    """Returns the checkpoint and the test predictions of one stage of a run.

    Args:
        run_dir: The run's seed directory.
        cohort: Cohort of the test rows.
        setting: ``pretrain`` (the source model) or a transfer mode folder such as ``full``.
    """
    if setting == PRETRAIN:
        stage_dir = run_dir / "a_pretraining"
    else:
        stage_dir = run_dir / "b_transfer" / cohort / setting
    return stage_dir / "best.pt", stage_dir / "test_predictions.npz"


def build_args(
    checkpoint_cfg: dict[str, Any],
    cohort: str,
    source: str,
    window_root: Optional[str] = None,
    root_dir: Optional[str] = None,
    extra: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    """Returns RCE's parsed and prepared arguments for rebuilding a checkpoint's dataset.

    Args:
        checkpoint_cfg: The configuration saved in the checkpoint.
        cohort: Cohort of the test rows; a source cohort selects the pretraining stage.
        source: The run's pretraining cohort (``pulseDB`` or ``vitalDB``).
        window_root: Root of the 10 s window stores for 10 s runs, else None (3-peak).
        root_dir: Root of the 3-peak template stores; None keeps the checkpoint's own.
        extra: Command-line choices the checkpoint configuration does not record.
    """
    arch, loss = checkpoint_cfg["arch"], checkpoint_cfg["loss"]
    argv = [
        "main.py",
        "--source_dataset",
        source,
        "--source_prepr_mode",
        SOURCE_PREPR[source],
        "--target_prepr_mode",
        TARGET_PREPR,
        "--fusion",
        str(arch["fusion"]),
        "--input_length",
        str(arch["input_length"]),
        "--encoder_type",
        str(arch.get("encoder_type", "resnet")),
        "--loss_modes",
        str(loss.get("loss_modes", "R1")).strip("[]'\" "),
        "--out_dir",
        UNUSED_OUT_DIR,
    ]
    if window_root:
        argv += ["--window_root", window_root]
    argv += list(extra or [])
    sys.argv = argv
    args, explicit = rce_main.parse_with_explicit(rce_main.build_parser())
    args = rce_main.prepare_args(args, explicit)
    cfg = copy.deepcopy(checkpoint_cfg)
    if root_dir:
        cfg["data"]["root_dir"] = str(root_dir).rstrip("/") + "/"
    args.cfg = cfg
    flatten_cfg_onto_args(args, cfg, explicit)
    args.stage = "pretraining" if cohort in SOURCE_COHORTS else "transfer"
    rce_main.RCEDataset = dataset_new.RCEDataset
    rce_main.make_split_fn = dataset_new.make_split_fn
    args.dist_kde_mode = "frozen"
    return args


def rows_for_saved_uids(
    uids: np.ndarray, rows: Sequence[int], saved_uids: np.ndarray
) -> np.ndarray:
    """Returns the dataset rows of the saved test uids, in the saved order.

    Args:
        uids: Uid of every row of the rebuilt dataset.
        rows: The rebuilt dataset's row numbers, aligned with ``uids``.
        saved_uids: ``test_predictions.npz["uids"]``.

    Raises:
        RuntimeError: If a saved uid is not in the rebuilt dataset.
    """
    position = {int(uid): int(row) for uid, row in zip(uids, rows)}
    missing = [int(uid) for uid in saved_uids if int(uid) not in position]
    if missing:
        raise RuntimeError(
            f"{len(missing)} saved test uids not in the rebuilt dataset (first {missing[:5]})"
        )
    return np.array([position[int(uid)] for uid in saved_uids], dtype=np.int64)


def check_against_saved(uids: np.ndarray, targets: np.ndarray, saved: Any) -> None:
    """Checks row order and delta-SBP targets against the run's ``test_predictions.npz``.

    Args:
        uids: Uids in the order the forward pass produced them.
        targets: (N, 2) targets of the forward pass; column 0 is delta-SBP.
        saved: The loaded ``test_predictions.npz``.

    Raises:
        RuntimeError: If the order or the targets differ.
    """
    if not np.array_equal(uids, saved["uids"]):
        raise RuntimeError("row order differs from test_predictions.npz")
    if np.max(np.abs(targets[:, 0] - saved["targets"][:, 0])) > TOLERANCE_MMHG:
        raise RuntimeError("targets differ from test_predictions.npz")


@torch.no_grad()
def extract(
    run_dir: Path,
    cohort: str,
    setting: str,
    out: Path,
    source: str = "pulseDB",
    window_root: Optional[str] = None,
    root_dir: Optional[str] = None,
    extra: Optional[Sequence[str]] = None,
    device: str = "cpu",
) -> float:
    """Extracts one latent npz and returns max |re-predicted - saved delta-SBP| in mmHg.

    Args:
        run_dir: The run's seed directory.
        cohort: Cohort of the test rows.
        setting: ``pretrain`` or a transfer mode folder (``full``, ``zeroshot``, ...).
        out: Output npz path; parent directories are created.
        source: The run's pretraining cohort.
        window_root: Root of the 10 s window stores for 10 s runs, else None.
        root_dir: Root of the 3-peak template stores; None keeps the checkpoint's own.
        extra: Command-line choices the checkpoint configuration does not record.
        device: Torch device of the forward pass.

    Raises:
        RuntimeError: If the checkpoint misses model weights or the rebuilt rows differ from
            the run's saved test predictions.
    """
    checkpoint_path, predictions_path = run_files(run_dir, cohort, setting)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved = np.load(predictions_path)
    args = build_args(checkpoint["cfg"], cohort, source, window_root, root_dir, extra)
    dataset = rce_main.load_base(args, cohort, UNUSED_OUT_DIR)
    # template runs: uid = template id; 10 s runs: uid = window row in the store
    if window_root:
        uids = np.asarray(dataset.rows, dtype=np.int64)
    else:
        uids = np.asarray(dataset.template_ids[dataset.rows], dtype=np.int64)
    subset = dataset.subset(rows_for_saved_uids(uids, dataset.rows, saved["uids"]))

    torch_device = torch.device(device)
    model = rce_train.build_model(checkpoint["cfg"]).to(torch_device)
    rce_train.align_model_to_ckpt(model, checkpoint)
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    if missing:
        raise RuntimeError(f"checkpoint misses model keys: {missing[:8]}")
    if unexpected:
        logging.info("ignored %d checkpoint keys not in the eval model", len(unexpected))
    model.eval()
    mean = checkpoint["target_mean"].to(torch_device)
    std = checkpoint["target_std"].to(torch_device)
    # --target abs runs predict the row's own [SBP, DBP]: moved back to the delta scale of the
    # saved predictions with each batch's baseline-window BP.
    absolute_target = checkpoint["cfg"].get("loss", {}).get("target") == "abs"

    latents, predictions, targets, subjects, baselines, batch_uids = [], [], [], [], [], []
    loader = DataLoader(
        subset, batch_size=512, shuffle=False, num_workers=4, collate_fn=rce_train.delta_collate
    )
    for batch in loader:
        inputs, target, meta = rce_train.unpack_delta_batch(batch, torch_device)
        sbp_b = meta["sbp_b"].to(torch_device) if "sbp_b" in meta else None
        dbp_b = meta["dbp_b"].to(torch_device) if "dbp_b" in meta else None
        output = model(*inputs, sbp_b=sbp_b, dbp_b=dbp_b, return_features=True)
        latents.append(output.get("dz_head", output["dz"]).float().cpu())
        prediction = (output["pred"] * std + mean).cpu()
        if absolute_target:
            prediction = prediction - torch.stack([meta["sbp_b"], meta["dbp_b"]], dim=1).float()
        predictions.append(prediction)
        targets.append(target.cpu().clone())
        # clones: tensors kept from worker batches would each hold a shared-memory file open
        batch_uids.append(meta["uid"].clone())
        subjects.append(meta["subject_id"].clone())
        baselines.append(
            meta["sbp_b"].clone() if "sbp_b" in meta else torch.full((len(target),), float("nan"))
        )
    uid_array = torch.cat(batch_uids).numpy().astype(np.int64)
    target_array = torch.cat(targets).numpy()
    prediction_array = torch.cat(predictions).numpy()
    check_against_saved(uid_array, target_array, saved)
    dataset.close()
    unset = np.full(len(uid_array), -1, np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        Z=torch.cat(latents).numpy(),
        uid=unset if window_root else uid_array,
        window_row=uid_array if window_root else unset,
        subject=torch.cat(subjects).numpy().astype(np.int64),
        delta_sbp=target_array[:, 0].astype(np.float32),
        baseline_sbp=torch.cat(baselines).numpy().astype(np.float32),
        pred_sbp=prediction_array[:, 0].astype(np.float32),
        saved_pred_sbp=saved["preds"][:, 0].astype(np.float32),
        cohort=cohort,
        setting=setting,
        ckpt=str(checkpoint_path),
    )
    difference = float(np.max(np.abs(prediction_array[:, 0] - saved["preds"][:, 0])))
    logging.info(
        "saved %s | N=%d | max |pred - saved pred| = %.4g mmHg", out, len(uid_array), difference
    )
    return difference


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parses the command line and extracts one latent."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_dir", type=Path, required=True, help="the run's seed directory")
    parser.add_argument("--cohort", required=True, help="cohort of the test rows")
    parser.add_argument("--setting", default=PRETRAIN, help="pretrain or a transfer mode folder")
    parser.add_argument("--out", type=Path, required=True, help="output npz")
    parser.add_argument("--source", default="pulseDB", choices=SOURCE_COHORTS)
    parser.add_argument("--window_root", default=None, help="10 s window root (10 s runs)")
    parser.add_argument("--root_dir", default=None, help="3-peak template root, if it moved")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("extra", nargs="*", help="further main.py flags, after --")
    options = parser.parse_args(argv)
    extract(
        options.run_dir,
        options.cohort,
        options.setting,
        options.out,
        source=options.source,
        window_root=options.window_root,
        root_dir=options.root_dir,
        extra=options.extra,
        device=options.device,
    )


if __name__ == "__main__":
    main()
