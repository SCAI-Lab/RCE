"""Prepares a copy of a finished RCE run whose training continues past its epoch budget.

The copy (<case>_extended/seed_<s>/) gets an a_pretraining/last.pt built so that
`main.py --resume` carries on from the source run. With --from_last (the paper's final models)
it continues from the source's LAST epoch: its weights, AdamW state and learning rate, RNG,
full history and its best checkpoint / best value, so the selected checkpoint is still the
best of all epochs. The early-stop counter restarts at 0 and the learning rate is the one the
source would have used next, held constant (main.py --scheduler none). Without --from_last
the copy continues from the source's best epoch with a fresh optimizer (--keep_optimizer
keeps the source's final AdamW moments at the best epoch's learning rate).

The script prints "--lr <lr> --epochs <budget>" on stdout for the main.py call that follows
it. It is idempotent: when the copy was already prepared (extension.json exists) it changes
nothing and prints the same arguments, so a resumed job does not overwrite training progress.

Usage:
    python extend_run.py --src SRC_SEED_DIR --dst DST_SEED_DIR [--total_epochs 70]
    python extend_run.py --transfer_run SEED_DIR --target aurora_lab --total_epochs 70
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

STATE_FILE = "extension.json"


def best_record(history: list[dict], phase: str, best_val: float) -> dict:
    """Returns the first epoch record of `phase` whose val_sel equals the checkpoint's best value.

    Args:
        history: per-epoch records of the source run.
        phase: the phase the resume checkpoint belongs to.
        best_val: best selection value stored in the resume checkpoint.

    Raises:
        ValueError: when no record of the phase matches the best value.
    """
    for record in history:
        if (
            record.get("phase") == phase
            and abs(record.get("val_sel", float("nan")) - best_val) < 1e-6
        ):
            return record
    raise ValueError(f"no {phase} epoch has val_sel == best_val {best_val}")


def optimizer_at_lr(state: dict, lr: float) -> dict:
    """Returns a copy of an optimizer state dict with every parameter group's lr set to `lr`.

    Args:
        state: optimizer.state_dict() of the source run.
        lr: learning rate to resume at.
    """
    groups = [dict(group, lr=lr) for group in state["param_groups"]]
    for group in groups:
        if "initial_lr" in group:
            group["initial_lr"] = lr
    return {"state": state["state"], "param_groups": groups}


def extended_checkpoint(
    source: dict,
    extra_epochs: int,
    total_epochs: int | None = None,
    keep_optimizer: bool = False,
    from_last: bool = False,
) -> tuple[dict, dict]:
    """Builds the resume checkpoint of the copy and a summary of what it continues from.

    Args:
        source: the source run's a_pretraining/last.pt contents.
        extra_epochs: number of epochs to train after the best one.
        total_epochs: absolute budget (last epoch number); replaces best + extra_epochs when set.
        keep_optimizer: keep the source's AdamW state (final-epoch moments) at the best epoch's lr.
        from_last: continue from the source's last epoch (see the module docstring).

    Raises:
        ValueError: when keep_optimizer is set and the source holds no optimizer state, or the
            budget does not exceed the epoch the copy continues from.

    Returns:
        (checkpoint, summary); summary holds best_epoch, lr and budget.
    """
    if from_last:
        return last_epoch_checkpoint(source, extra_epochs, total_epochs)
    phase = source["phase"]
    best = best_record(source["history"], phase, float(source["best_val"]))
    epoch = int(best["epoch"])
    budget = total_epochs if total_epochs is not None else epoch + extra_epochs
    if budget <= epoch:
        raise ValueError(f"budget {budget} does not exceed the best epoch {epoch}")
    summary = {
        "best_epoch": epoch,
        "lr": float(best["lr"]),
        "budget": budget,
        "best_val": float(source["best_val"]),
        "phase": phase,
        "optimizer": "source last.pt moments, lr of the best epoch" if keep_optimizer else "fresh",
    }
    keep = ("phase", "best_val", "rng_torch", "rng_numpy", "rng_cuda")
    checkpoint = {key: source[key] for key in keep if key in source}
    checkpoint.update(
        state_dict=source["best_state"],
        best_state=source["best_state"],
        epoch=epoch,
        epochs=summary["budget"],
        no_improve=0,
        history=[r for r in source["history"] if r.get("phase") != phase or r["epoch"] <= epoch],
    )
    if keep_optimizer:
        if not source.get("optimizer"):
            raise ValueError("keep_optimizer: the source last.pt holds no optimizer state")
        checkpoint["optimizer"] = optimizer_at_lr(source["optimizer"], summary["lr"])
    return checkpoint, summary


def last_epoch_checkpoint(
    source: dict, extra_epochs: int, total_epochs: int | None = None
) -> tuple[dict, dict]:
    """Resume checkpoint that continues the source from its last epoch, and its summary.

    Args:
        source: the source run's last.pt contents (weights and optimizer of its last epoch).
        extra_epochs: number of epochs to train after the last one.
        total_epochs: absolute budget (last epoch number); replaces last + extra_epochs when set.

    Raises:
        ValueError: when the source has no optimizer state or the budget does not exceed its
            last epoch.
    """
    if not source.get("optimizer"):
        raise ValueError("from_last: the source last.pt holds no optimizer state")
    epoch = int(source["epoch"])
    budget = total_epochs if total_epochs is not None else epoch + extra_epochs
    if budget <= epoch:
        raise ValueError(f"budget {budget} does not exceed the last epoch {epoch}")
    best = best_record(source["history"], source["phase"], float(source["best_val"]))
    summary = {
        "continues_from": "last epoch",
        "last_epoch": epoch,
        "best_epoch": int(best["epoch"]),
        "lr": float(source["optimizer"]["param_groups"][0]["lr"]),
        "budget": budget,
        "best_val": float(source["best_val"]),
        "phase": source["phase"],
        "optimizer": "source last.pt (last epoch), unchanged",
    }
    checkpoint = {key: value for key, value in source.items() if key != "scheduler"}
    checkpoint.update(epochs=budget, no_improve=0)
    return checkpoint, summary


def prepare(
    src: Path,
    dst: Path,
    extra_epochs: int,
    total_epochs: int | None = None,
    keep_optimizer: bool = False,
    from_last: bool = False,
) -> dict:
    """Writes the copy's a_pretraining/{last.pt, history.json} and extension.json once.

    Returns:
        The summary (best_epoch, lr, budget, ...), read back when the copy already exists.
    """
    state = dst / STATE_FILE
    if state.exists():
        return json.loads(state.read_text())
    source = torch.load(src / "a_pretraining" / "last.pt", map_location="cpu", weights_only=False)
    checkpoint, summary = extended_checkpoint(
        source, extra_epochs, total_epochs, keep_optimizer, from_last
    )
    history = json.loads((src / "a_pretraining" / "history.json").read_text())
    if not from_last:
        history["per_epoch"] = [
            r
            for r in history["per_epoch"]
            if r.get("phase") != summary["phase"] or r["epoch"] <= summary["best_epoch"]
        ]
    out = dst / "a_pretraining"
    out.mkdir(parents=True, exist_ok=False)
    torch.save(checkpoint, out / "last.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    summary.update(source=str(src), extra_epochs=extra_epochs, total_epochs=total_epochs)
    state.write_text(json.dumps(summary, indent=2))
    return summary


def prepare_transfer(
    run_dir: Path,
    target: str,
    total_epochs: int,
    mode: str = "full",
    keep_optimizer: bool = False,
    from_last: bool = False,
) -> dict:
    """Continues one finished transfer of a run in place.

    b_transfer/<target>/<mode> is renamed <mode>_last_<n> (n = epochs it ran), and a new <mode>/
    gets a resume checkpoint at that transfer's best epoch (weights, history up to the best epoch,
    best value), budget `total_epochs`. Idempotent like prepare(): the state file sits in the new
    <mode>/ folder.

    Args:
        run_dir: the run's seed directory.
        target: transfer target, e.g. aurora_lab.
        total_epochs: absolute transfer budget (last epoch number).
        mode: transfer mode folder.
        keep_optimizer: keep the source transfer's AdamW state at the best epoch's lr.
        from_last: continue the transfer from its last epoch (see the module docstring).

    Returns:
        The summary (best_epoch, lr, budget, ...).
    """
    base = run_dir / "b_transfer" / target
    out = base / mode
    state = out / STATE_FILE
    if state.exists():
        return json.loads(state.read_text())
    done = sorted(base.glob(f"{mode}_last_*"))
    if done:
        src = done[0]
    else:
        epochs = json.loads((out / "history.json").read_text())["per_epoch"][-1]["epoch"]
        src = base / f"{mode}_last_{epochs}"
        out.rename(src)
    source = torch.load(src / "last.pt", map_location="cpu", weights_only=False)
    checkpoint, summary = extended_checkpoint(source, 0, total_epochs, keep_optimizer, from_last)
    history = json.loads((src / "history.json").read_text())
    if not from_last:
        history["per_epoch"] = [
            r
            for r in history["per_epoch"]
            if r.get("phase") != summary["phase"] or r["epoch"] <= summary["best_epoch"]
        ]
    out.mkdir(exist_ok=False)
    torch.save(checkpoint, out / "last.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    summary.update(source=str(src), total_epochs=total_epochs)
    state.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    """Parses the arguments, prepares the copy and prints the main.py arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, help="source seed directory")
    parser.add_argument("--dst", type=Path, help="copy's seed directory")
    parser.add_argument(
        "--transfer_run",
        type=Path,
        default=None,
        help="continue this run's finished transfer (--target) in place; prints --lr only",
    )
    parser.add_argument("--target", default=None, help="transfer target, with --transfer_run")
    parser.add_argument("--mode", default="full", help="transfer mode, with --transfer_run")
    parser.add_argument("--extra_epochs", type=int, default=20)
    parser.add_argument(
        "--total_epochs", type=int, default=None, help="absolute budget; overrides --extra_epochs"
    )
    parser.add_argument(
        "--keep_optimizer",
        action="store_true",
        help="keep the source's AdamW state (final-epoch moments) at the best epoch's lr",
    )
    parser.add_argument(
        "--from_last",
        action="store_true",
        help="continue from the source's last epoch (weights, optimizer, lr, history)",
    )
    args = parser.parse_args()
    if args.transfer_run is not None:
        if not args.target or args.total_epochs is None:
            parser.error("--transfer_run needs --target and --total_epochs")
        summary = prepare_transfer(
            args.transfer_run,
            args.target,
            args.total_epochs,
            args.mode,
            args.keep_optimizer,
            args.from_last,
        )
        print(
            f"[extend_run] {args.transfer_run} {args.target}/{args.mode}: "
            f"from {summary.get('continues_from', 'best epoch')} "
            f"{summary.get('last_epoch', summary['best_epoch'])} -> budget {summary['budget']}, "
            f"lr {summary['lr']:.3g}",
            file=sys.stderr,
        )
        print(f"--lr {summary['lr']!r}")
        return
    if args.src is None or args.dst is None:
        parser.error("--src and --dst are required without --transfer_run")
    summary = prepare(
        args.src,
        args.dst,
        args.extra_epochs,
        args.total_epochs,
        args.keep_optimizer,
        args.from_last,
    )
    print(
        f"[extend_run] {args.dst}: from {summary.get('continues_from', 'best epoch')} "
        f"{summary.get('last_epoch', summary['best_epoch'])} -> "
        f"budget {summary['budget']}, lr {summary['lr']:.3g}",
        file=sys.stderr,
    )
    print(f"--lr {summary['lr']!r} --epochs {summary['budget']}")


if __name__ == "__main__":
    main()
