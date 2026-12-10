"""Relative Gradient Norm fine-tuning (Lee et al., ICLR 2023) for the ResNet1DSiamese pipeline.

Differences from the PaPaGei version:
  * unpack_fn returns ((x_event, x_baseline), target, meta) — two inputs.
  * loss_fn is RCELoss, which returns (total, parts) and may need
    features/recon, so the forward call goes through `_forward_for_loss`.
  * The optimizer builder understands the Siamese layout: encoder tensors are
    RGN-ranked, head + fuser get head_lr_scale, BatchNorm gets bn_lr_scale.
  * `run_auto_rgn_ft` returns (best_state, best_val_result, history), the
    same triple train.train_loop returns, so train.py can dispatch to it
    without special-casing the return.

RGN(tensor) = ||grad|| / ||weight||, averaged over `n_batches` calibration
batches. High RGN = the tensor is far from its optimum on the target data,
so it gets the largest learning rate.
"""

from __future__ import annotations

import logging
import time

import torch

from rce.training.optimizers import make_optimizer


# --------------------------------------------------------------------------- #
def _forward_for_loss(model, inputs, loss_fn, y_anchor=None, sbp_b=None, dbp_b=None):
    # *inputs, as run_epoch does: MorVaDE_extended's unpack_frozen_batch
    # returns more than (x_e, x_b). sbp_b / dbp_b: UFusion's baseline-label
    # terms (None unless the dataset emits them), as in run_epoch.
    baseline_kwargs = (
        {"sbp_b": sbp_b, "dbp_b": dbp_b} if (sbp_b is not None or dbp_b is not None) else {}
    )
    if loss_fn.needs_recon:
        return model(
            *inputs,
            y_anchor=y_anchor,
            return_features=True,
            return_recon=True,
            **baseline_kwargs,
        )
    if loss_fn.needs_features:
        return model(*inputs, y_anchor=y_anchor, return_features=True, **baseline_kwargs)
    return model(*inputs, y_anchor=y_anchor, **baseline_kwargs)


def compute_rgn(
    model,
    loader,
    device,
    loss_fn,
    unpack_fn,
    target_mean,
    target_std,
    n_batches=5,
    exclude_head=True,
):
    """Returns {param_name: rgn} averaged over `n_batches` calibration batches.

    Head params are excluded from the ranking by default: a randomly-initialised head
    has an enormous gradient norm and would otherwise become max_rgn, compressing every
    encoder tensor to a near-zero LR.
    """
    model.train()
    # A gradient probe, not an eval, so RankSim belongs in the loss it measures
    # — and a loss_fn handed over after a val pass arrives in eval mode.
    loss_fn.train()
    model.zero_grad(set_to_none=True)

    head_names = set()
    if exclude_head:
        for mod_name in ("head", "fuser", "recon_proj", "decoder"):
            mod = getattr(model, mod_name, None)
            if mod is not None:
                head_names |= {f"{mod_name}.{n}" for n, _ in mod.named_parameters()}

    accum, seen = {}, 0
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        inputs, target, meta = unpack_fn(batch, device)
        target_std_ = (target - target_mean) / target_std

        # anchor_mode='anchor': the model adds the anchor's own delta as a
        # standardised offset and raises without it. None everywhere else.
        y_anchor = meta["y_anchor"].to(device, non_blocking=True) if "y_anchor" in meta else None

        sbp_b = meta["sbp_b"].to(device) if "sbp_b" in meta else None
        dbp_b = meta["dbp_b"].to(device) if "dbp_b" in meta else None
        out = _forward_for_loss(model, inputs, loss_fn, y_anchor, sbp_b, dbp_b)
        x_e = inputs[0] if loss_fn.needs_recon else None
        x_b = inputs[1] if loss_fn.needs_recon else None
        loss, _ = loss_fn(out, target_std_, x_event=x_e, x_baseline=x_b)

        model.zero_grad(set_to_none=True)
        loss.backward()

        # norms collected on the device, ONE host transfer per batch (was two
        # .item() syncs per parameter tensor); same kernels, same float32 values
        named = [
            (name, p)
            for name, p in model.named_parameters()
            if p.grad is not None and p.requires_grad
        ]
        if named:
            norms = torch.stack(
                [torch.stack([p.detach().norm(), p.grad.detach().norm()]) for _, p in named]
            ).tolist()
            for (name, _), (wn, gn) in zip(named, norms):
                accum.setdefault(name, 0.0)
                accum[name] += gn / (wn + 1e-12)
        seen += 1

    model.zero_grad(set_to_none=True)
    if seen == 0:
        raise RuntimeError("compute_rgn: loader yielded no batches")

    rgn = {k: v / seen for k, v in accum.items()}
    if exclude_head:
        rgn = {k: v for k, v in rgn.items() if k not in head_names}
    return rgn


def build_per_tensor_optimizer(
    model,
    rgn,
    base_lr,
    weight_decay=1e-5,
    bn_lr_scale=1.0,
    head_lr_scale=1.0,
    min_lr_scale=0.0,
    log_report=True,
    optim_cfg=None,
    optim_stage=None,
):
    """Builds an optimizer whose per-tensor LR is base_lr * rgn(t) / max_rgn.

    BatchNorm weights/biases and head params are not RGN-ranked and get their own
    scales.

    `log_report=False` skips the per-tensor listing below — used for a staged
    recipe's encoder/RnC phase, where every trainable tensor is an encoder
    layer and the full list is printed every epoch.
    """
    max_rgn = max(rgn.values()) if rgn else 1.0
    bn_names = set()
    for mname, mod in model.named_modules():
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.LayerNorm)):
            bn_names |= {
                f"{mname}.{n}" if mname else n for n, _ in mod.named_parameters(recurse=False)
            }

    head_prefixes = ("head.", "fuser.", "extra_fusers.", "recon_proj.", "decoder.")
    groups, report = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name in bn_names:
            lr, kind = base_lr * bn_lr_scale, "bn"
        elif name.startswith(head_prefixes):
            lr, kind = base_lr * head_lr_scale, "head"
        else:
            scale = max(min_lr_scale, rgn.get(name, 0.0) / (max_rgn + 1e-12))
            lr, kind = base_lr * scale, "rgn"
        groups.append(
            {"params": [p], "lr": lr, "weight_decay": 0.0 if kind == "bn" else weight_decay}
        )
        report.append((name, kind, lr))

    report.sort(key=lambda r: -r[2])
    if log_report:
        logging.info("[rgn] optimizer: %d tensor groups | base_lr=%.2e", len(groups), base_lr)
        for name, kind, lr in report[:10]:
            logging.info("[rgn]   %-55s %-4s lr=%.3e", name, kind, lr)
        if len(report) > 10:
            logging.info("[rgn]   ... %d more, min lr=%.3e", len(report) - 10, report[-1][2])

    return make_optimizer(groups, optim_cfg, base_lr, weight_decay, stage=optim_stage)


# --------------------------------------------------------------------------- #
def run_auto_rgn_ft(
    model,
    train_loader,
    val_loader,
    device,
    loss_fn,
    unpack_fn,
    target_mean,
    target_std,
    *,
    epochs,
    base_lr,
    weight_decay,
    patience,
    n_batches,
    bn_lr_scale,
    run_epoch_fn,
    head_lr_scale=1.0,
    phase_prefix="auto_rgn_ft",
    log_report=True,
    optim_cfg=None,
    optim_stage=None,
    rnc_warmup_epochs=0,
):
    """RGN recomputed and the optimizer rebuilt at the start of every epoch.

    The epoch loop is inlined because the shared `_train_loop` can't swap
    optimizers between epochs.

    Trains whatever is currently trainable on `model` (requires_grad=True) —
    the caller is responsible for freezing/unfreezing before calling this, so
    a phase of a staged recipe (e.g. R2_stage) can restrict RGN to that
    phase's own trainable set instead of it quietly retraining the whole
    model regardless of what the recipe says.
    """
    best_val, best_state, best_val_result, no_improve = float("inf"), None, None, 0
    history = []
    # RnC warmup, identical in meaning to train.train_loop's: lambda_rnc ramps to
    # its target over the first rnc_warmup_epochs epochs, and a ramp epoch can
    # neither be selected nor advance the patience counter.
    rnc_target = getattr(loss_fn, "lambda_rnc", 0.0)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        warming = bool(rnc_warmup_epochs) and epoch < rnc_warmup_epochs
        if rnc_warmup_epochs:
            loss_fn.lambda_rnc = rnc_target * min(1.0, epoch / rnc_warmup_epochs)
        rgn = compute_rgn(
            model,
            train_loader,
            device,
            loss_fn,
            unpack_fn,
            target_mean,
            target_std,
            n_batches=n_batches,
        )
        opt = build_per_tensor_optimizer(
            model,
            rgn,
            base_lr,
            weight_decay=weight_decay,
            bn_lr_scale=bn_lr_scale,
            head_lr_scale=head_lr_scale,
            log_report=log_report,
            optim_cfg=optim_cfg,
            optim_stage=optim_stage,
        )

        tr = run_epoch_fn(
            model,
            train_loader,
            device,
            loss_fn,
            target_mean,
            target_std,
            unpack_fn,
            optimizer=opt,
            keep_preds=False,
            desc=f"[{phase_prefix}] ep{epoch:3d} train",
        )
        va = run_epoch_fn(
            model,
            val_loader,
            device,
            loss_fn,
            target_mean,
            target_std,
            unpack_fn,
            desc=f"[{phase_prefix}] ep{epoch:3d} val  ",
        )

        history.append(
            {
                "phase": phase_prefix,
                "epoch": epoch,
                "lr": base_lr,
                "train_loss": tr["loss"],
                "train_mae_sbp": tr["mae"][0],
                "train_mae_dbp": tr["mae"][1],
                "val_loss": va["loss"],
                "val_mae_sbp": va["mae"][0],
                "val_mae_dbp": va["mae"][1],
                "val_me_sbp": va["me"][0],
                "val_me_dbp": va["me"][1],
                "val_sd_sbp": va["sd"][0],
                "val_sd_dbp": va["sd"][1],
                **({"lambda_rnc": float(loss_fn.lambda_rnc)} if rnc_warmup_epochs else {}),
            }
        )
        logging.info(
            "[%s] ep %3d | train %.4f mae [%.2f %.2f] | " "val %.4f mae [%.2f %.2f] | %.1fs",
            phase_prefix,
            epoch,
            tr["loss"],
            tr["mae"][0],
            tr["mae"][1],
            va["loss"],
            va["mae"][0],
            va["mae"][1],
            time.time() - t0,
        )

        if warming:
            no_improve = 0
        elif va["loss"] < best_val - 1e-4:
            best_val = va["loss"]
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            best_val_result, no_improve = va, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logging.info("[%s] early stop at epoch %d", phase_prefix, epoch)
                break

    loss_fn.lambda_rnc = rnc_target
    if best_state is None:
        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    return best_state, best_val_result, history


# --------------------------------------------------------------------------- #
def diagnose_rgn(
    model,
    loader,
    device,
    loss_fn,
    unpack_fn,
    target_mean,
    target_std,
    n_batches=5,
    top_k_tensors=20,
    block_depth=2,
):
    """Log a per-tensor and per-block RGN report, no training. Returns both."""
    rgn = compute_rgn(
        model, loader, device, loss_fn, unpack_fn, target_mean, target_std, n_batches=n_batches
    )
    mx = max(rgn.values()) if rgn else 1.0

    logging.info("=" * 72)
    logging.info(" RGN per tensor (top %d) — lr_scale = rgn / max_rgn", top_k_tensors)
    logging.info("=" * 72)
    for name, v in sorted(rgn.items(), key=lambda kv: -kv[1])[:top_k_tensors]:
        logging.info("  %-58s %.3e  (%.3f)", name, v, v / mx)

    blocks = {}
    for name, v in rgn.items():
        key = ".".join(name.split(".")[:block_depth])
        blocks.setdefault(key, []).append(v)
    block_rgn = {k: float(sum(v) / len(v)) for k, v in blocks.items()}

    logging.info("-" * 72)
    logging.info(" RGN per block (mean over tensors)")
    logging.info("-" * 72)
    for k, v in sorted(block_rgn.items(), key=lambda kv: -kv[1]):
        logging.info("  %-40s %.3e  (%.3f)", k, v, v / mx)

    return rgn, block_rgn
