"""losses.py — the RCE-BP objective.

    L = L_Huber + lambda_R*L_RnC + lambda_D*L_Dist + lambda_M*L_recon

The Huber regression term is ALWAYS present; RnC / Dist / Recon are auxiliary
terms layered on top. Mode names say so explicitly:

    R1  huber                       Huber only                  (baseline)
    R2  huber_rnc                   + ranking on Delta z
    R3  huber_rnc_dist              + label-distribution alignment
    R4  huber_rnc_dist_recon        + waveform reconstruction
    R5  huber_dist                  Dist WITHOUT ranking

R5 is the ablation that separates the two effects R3 bundles together: if R3
beats R2 you cannot tell whether the gain came from distribution matching or
from its interaction with the ranking term. R5 isolates Dist.

This module is INDEPENDENT of fusion mode and fine-tuning strategy. Those are
orthogonal axes selected on the CLI, and nothing here should ever branch on
them.

The loss always returns (total, parts_dict) so every component can be logged
separately — a collapsing ranking term is invisible inside a flat total.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Frozen ΔSBP prior of the Dist loss (znorm padded store, BP-range filter on, baseline
# rows dropped, grid -160..160 at 1 mmHg). Not used by the final RCE objective.
DIST_KDE_ROOT = Path("data/kde")
DIST_KDE_DEFAULT = DIST_KDE_ROOT / "dist_kde_frozen.json"

# --------------------------------------------------------------------------- #
# RnC — Rank-N-Contrast (Zha et al., NeurIPS 2023)
# Ported from github.com/kaiwenzha/Rank-N-Contrast/loss.py
# --------------------------------------------------------------------------- #
# How many positives rnc_loss evaluates per pass. Purely a memory/speed knob:
# the loss is INVARIANT to it (verified for widths 1..1000), it only bounds the
# peak size of the (n, chunk, n-1) mask. 64 keeps that under ~4 MB at n=128.
_RNC_K_CHUNK = 64


def rnc_loss(features, labels, temperature=2.0, label_diff="l1", return_per_anchor=False):
    """Faithful port of the reference `RnCLoss`.

    features : (B, V, D) with V views, or (B, D) for the single-view case.
    labels   : (B, L)    or (B,). L1 label distance SUMS over label dims, as
               in the reference — it is not restricted to one channel.

    Reference semantics preserved here:
      * similarity is NEGATIVE L2 on the RAW features. The reference does NOT
        L2-normalise (model.py returns raw pooled features; main_rnc.py passes
        them straight in). Normalising changes the geometry the temperature
        acts on, so it is off by default — see `normalize`.
      * views are concatenated to (V*B, D) and labels tiled to match, so a
        sample's other view sits at label distance 0 and acts as the closest
        possible positive.
      * numerically stabilised by subtracting the row max before exp, rather
        than by masking with -inf.
      * normalised by n(n-1), i.e. the mean over all ordered anchor/positive
        pairs.

    return_per_anchor=True (diagnostics, --log_strata_losses) also returns the
    (B,) per-SAMPLE loss: anchor i's sum over its n-1 positives / (n-1),
    averaged over the sample's V views. Its mean equals the loss; the loss
    itself is computed exactly as without the flag.
    """
    if features.dim() == 2:
        features = features.unsqueeze(1)  # (B, 1, D)
    if labels.dim() == 1:
        labels = labels.unsqueeze(1)  # (B, 1)

    n_batch, n_views, _ = features.shape
    features = torch.cat([features[:, v] for v in range(n_views)], dim=0)  # (VB, D)
    labels = labels.repeat(n_views, 1)  # (VB, L)

    if label_diff != "l1":
        raise ValueError(f"label_diff={label_diff!r}; reference supports 'l1'")
    label_diffs = torch.abs(labels[:, None, :] - labels[None, :, :]).sum(dim=-1)
    logits = -(features[:, None, :] - features[None, :, :]).norm(2, dim=-1)
    logits = logits.div(temperature)

    n = logits.shape[0]
    if n < 3:
        z = features.sum() * 0.0
        return (z, features.new_zeros(n_batch)) if return_per_anchor else z

    logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
    exp_logits = logits.exp()

    off = ~torch.eye(n, dtype=torch.bool, device=logits.device)
    logits = logits.masked_select(off).view(n, n - 1)
    exp_logits = exp_logits.masked_select(off).view(n, n - 1)
    label_diffs = label_diffs.masked_select(off).view(n, n - 1)

    # Vectorised over k. The reference loops `for k in range(n-1)`, where k is
    # WHICH PARTNER plays the positive, and rebuilds an (n, n-1) neg_mask each
    # time. The iterations are independent — nothing carries across them but the
    # running sum — so the loop is a parallel computation written serially. At
    # n=128 that is 127 iterations of ~6 tiny CUDA kernels, measured at ~53% of
    # a training step: the term is launch-bound, not FLOP-bound (its cost scaled
    # LINEARLY in n, which work that is genuinely O(n^2) cannot do).
    #
    # Same arithmetic, all k at once — the mask just gains a dimension:
    #   neg_mask[i,k,j] = label_diffs[i,j] >= label_diffs[i,k]
    #   denom[i,k]      = sum_j neg_mask[i,k,j] * exp_logits[i,j]
    #   loss            = -sum_{i,k} (logits[i,k] - log(denom[i,k] + 1e-12))
    #                     / (n * (n-1))
    # Only the float reduction ORDER differs from the loop, so this is NOT
    # bit-identical to runs saved before it: verified against the reference over
    # B in {4,17,33,128,256,257}, both view counts and every chunk width, at
    # relative error ~1e-7 and max gradient error ~1e-9 — float32 noise, the
    # magnitude of a PyTorch version bump. 7.4x faster at n=128.
    #
    # Chunked over k because neg_mask is (n, chunk, n-1): 8 MB at n=128, but it
    # grows as n^3 and optim.stage_batch_size can raise n per phase. The chunk
    # width bounds the peak at any batch size; results are invariant to it.
    loss = 0.0
    scale = n * (n - 1)
    per = logits.new_zeros(n) if return_per_anchor else None
    for lo in range(0, n - 1, _RNC_K_CHUNK):
        hi = min(lo + _RNC_K_CHUNK, n - 1)
        # (n, chunk, n-1): [i,k,j] -> label_diffs[i,j] >= label_diffs[i,k]
        neg_mask = (label_diffs.unsqueeze(1) >= label_diffs[:, lo:hi].unsqueeze(2)).to(
            exp_logits.dtype
        )
        denom = (neg_mask * exp_logits.unsqueeze(1)).sum(dim=-1)  # (n, chunk)
        loss = loss - ((logits[:, lo:hi] - torch.log(denom + 1e-12)) / scale).sum()
        if per is not None:
            per = per - (logits[:, lo:hi].detach() - torch.log(denom.detach() + 1e-12)).sum(
                dim=1
            ) / (n - 1)
    if per is not None:
        return loss, per.view(n_views, n_batch).mean(dim=0)
    return loss


# --------------------------------------------------------------------------- #
# RankSim (Gong et al., ICML 2022)
# Ported from github.com/BorealisAI/ranksim-imbalanced-regression
# (agedb-dir/ranking.py and agedb-dir/ranksim.py)
# --------------------------------------------------------------------------- #
# Used exactly as the reference does: a regulariser ADDED to the regression
# loss (train.py: `loss += args.regularization_weight * batchwise_ranking_
# regularizer(features, targets, args.interpolation_lambda)`), never a stage-1
# objective of its own. Reference defaults: gamma 100.0, interpolation lambda
# 2.0, batch 64.
def rank(seq):
    """Descending rank of every element along dim 1 (RankSim helper)."""
    return torch.argsort(torch.argsort(seq).flip(1))


def rank_normalised(seq):
    """Ranks along dim 1 scaled to (0, 1] (RankSim helper)."""
    return (rank(seq) + 1).float() / seq.size()[1]


class TrueRanker(torch.autograd.Function):
    """Blackbox-differentiable ranking operator (Rolinek et al., CVPR 2020).

    Blackbox differentiation of the (piecewise-constant) ranking operator: the
    forward is the true rank, and the backward is a finite difference between
    the rank of the input and the rank of an input perturbed along the incoming
    gradient. lambda_val sets how far to perturb — the interpolation strength.
    """

    @staticmethod
    def forward(ctx, sequence, lambda_val):
        ranks = rank_normalised(sequence)
        ctx.lambda_val = lambda_val
        ctx.save_for_backward(sequence, ranks)
        return ranks

    @staticmethod
    def backward(ctx, grad_output):
        sequence, ranks = ctx.saved_tensors
        assert grad_output.shape == ranks.shape
        sequence_prime = sequence + ctx.lambda_val * grad_output
        rank_prime = rank_normalised(sequence_prime)
        gradient = -(ranks - rank_prime) / (ctx.lambda_val + 1e-8)
        return gradient, None


def batchwise_ranking_regularizer(features, targets, lambda_val, sim="cosine", center=False):
    """MSE between the ranking of feature similarities and that of label distances, per anchor.

    Verbatim port at the defaults (sim='cosine', center=False); `sim` and
    `center` are LOCAL DEVIATIONS, see below.

    Args:
        features: (B, D) embeddings.
        targets: (B, 1) — ONE label column. The reference is single-label; here
            the caller passes RCELoss.rank_channel (SBP). RnC by contrast
            sums |dy| over rnc_channels, so the two terms do not share that
            knob.
        lambda_val: TrueRanker's interpolation strength — how far the backward
            perturbs the input along the incoming gradient.
        sim: 'cosine' (reference) or 'l2', which ranks by negative L2 distance
            normalised by the mean distance (local deviation).
        center: Whether to subtract the batch mean from the features first
            (local deviation).

    Scale-invariant in the label: only the ORDER of |y_i - y_j| is read, so
    passing the standardised target gives bit-identical ranks to passing mmHg.

    NOTE on the tie-breaking subsample: the reference restricts the batch to
    one sample per unique label to "reduce ties and boost relative
    representation of infrequent labels". That matters for AgeDB, whose labels
    are integer ages; dSBP here is continuous (48.3% of 154k training rows are
    unique values), so the subsample is close to a no-op. Kept verbatim rather
    than tuned, and the realised size is logged once by the caller.
    """
    # Reduce ties and boost relative representation of infrequent labels by
    # computing the regularizer over a subset of the batch in which each label
    # appears at most once
    #
    # The reference does this with a Python loop over the unique values, each
    # iteration ending in `random.choice(...).item()` — a host-device sync. On
    # continuous dSBP a batch of 128 typically has 127 unique values, so the
    # branch is ALWAYS taken and costs 127 syncs per step: measured here at
    # 2793 ms against 18 ms for the same call on an all-unique batch, i.e. a
    # single duplicated label was making the term ~150x more expensive than the
    # ranking it exists to compute.
    #
    # Same selection, no syncs: take the first occurrence of each unique value
    # in a RANDOM order, which is a uniform choice among that value's rows, as
    # random.choice is. scatter_reduce 'amin' is deterministic, so unlike an
    # arbitrary-winner scatter the pick is reproducible from the torch seed.
    n_batch = targets.shape[0]
    batch_unique_targets, inverse = torch.unique(targets.flatten(), return_inverse=True)
    if len(batch_unique_targets) < n_batch:
        order = torch.argsort(torch.rand(n_batch, device=targets.device))
        pos = torch.arange(n_batch, device=targets.device)
        first = torch.full(
            (len(batch_unique_targets),), n_batch, dtype=torch.long, device=targets.device
        )
        first = first.scatter_reduce(0, inverse[order], pos, reduce="amin", include_self=True)
        sampled_indices = order[first]
        x = features[sampled_indices]
        y = targets[sampled_indices]
    else:
        x = features
        y = targets

    # Compute feature similarities
    #
    # DEVIATION (sim, center). The reference reads COSINE order only, so it is
    # blind to any vector shared by every row: adding a common mode c to all of
    # x drives every cosine toward 1 at no cost to the loss, and measured here
    # the similarities then tie in float32 (median adjacent gap 0.0, sd 1e-7)
    # and the ranking information is gone. concat fusion supplies exactly that
    # c -- nn.Linear(2d, d) passes the shared PPG response straight through,
    # ||mean(dz)|| / ||centred dz|| = 11 at init and 325 after 400 steps --
    # while subtract fusion cancels it (0.29 -> 0.77).
    #
    #   center=True  subtracts the batch mean, removing c explicitly.
    #   sim='l2'     ranks by NEGATIVE L2 distance instead, which is exactly
    #                translation-invariant (||(xi+c)-(xj+c)|| == ||xi-xj||), so
    #                c costs nothing AND destroys nothing. Normalised by the
    #                mean distance because raw L2 is not scale-invariant: a
    #                uniform rescale of x preserves rank order but not the
    #                magnitude lambda_val is calibrated against, so over a long
    #                run the blackbox perturbation would drift out of range.
    #
    # Both default OFF, so an unflagged run is the reference bit-for-bit.
    # Note L2 on L2-NORMALISED features is identical to cosine (verified: same
    # ranks), so 'l2' is only meaningful on the raw features, as here.
    x = x.view(x.size(0), -1)
    if center:
        x = x - x.mean(0, keepdim=True)
    if sim == "cosine":
        xn = F.normalize(x)
        xxt = torch.matmul(xn, xn.permute(1, 0))
    elif sim == "l2":
        q = (x * x).sum(1)
        d = torch.sqrt((q[:, None] + q[None, :] - 2 * x @ x.T).clamp_min(0) + 1e-12)
        xxt = -d / d.mean()
    else:
        raise ValueError(f"ranksim_sim={sim!r}; expected 'cosine' or 'l2'")

    # Vectorised over the anchor i. The reference loops `for i in range(len(y))`
    # and calls rank_normalised / TrueRanker on ONE row (1, n) per iteration:
    #
    #     loss = sum_i  F.mse_loss(TrueRanker(xxt[i]), rank_normalised(-|y_i - y|))
    #
    # Every operation in that body is row-wise — argsort runs along dim 1,
    # rank_normalised divides by seq.size()[1], and TrueRanker's backward
    # perturbs `sequence + lambda * grad_output` elementwise — so the rows never
    # interact and the loop is a parallel computation written serially. At
    # n=128 it was ~2.1 s/step here (≈45 min/epoch), launch-bound on ~5 tiny
    # CUDA kernels x 127 iterations; this is the same fix, and for the same
    # reason, that rnc_loss above already carries.
    #
    # Passing the whole (n, n) matrix gives bit-identical ranks row by row. The
    # reference's per-row mse_loss averages over n elements and the results are
    # SUMMED over rows, so the batched equivalent is n * mse over all n^2
    # elements — which also leaves the gradient reaching TrueRanker unchanged
    # at 2*(fr - lr)/n per element.
    #
    # Verified against the reference loop over n in {4, 17, 64, 128, 256}: the
    # feature GRADIENT is bit-identical at every size, and the loss VALUE is
    # bit-identical up to n=64 and differs in the last float32 ulp at n>=128
    # (21.072645 vs 21.072647, rel. 1e-7) purely from summation order — the
    # same caveat rnc_loss carries, so saved runs are not bit-reproducible
    # against a hypothetical loop-based run, only against each other.
    # 170.1 ms -> 15.9 ms per forward+backward at n=128 on this GPU (10.7x).
    n = y.shape[0]
    label_ranks = rank_normalised(-torch.abs(y - y.transpose(0, 1)))
    feature_ranks = TrueRanker.apply(xxt, lambda_val)
    return n * F.mse_loss(feature_ranks, label_ranks)


# --------------------------------------------------------------------------- #
# ConR (Keramati et al., ICLR 2024)
# Ported from github.com/BorealisAI/ConR (agedb-dir/loss.py::ConR)
# --------------------------------------------------------------------------- #
# Also a regulariser ADDED to the regression loss (train.py: `loss += args.beta
# * l_c`), never a stage-1 objective: it reads the PREDICTIONS to decide which
# non-positives count as negatives, so it needs a live predictor. Reference
# defaults: beta 4, w 1, e 0.01, batch 64.
#
# TWO DELIBERATE DEVIATIONS from the reference, both forced by the modality:
#
#  1. SINGLE VIEW. The reference builds a 2B batch from two augmentations of
#     each image and ConR sees both. Its only structural role is to guarantee
#     every anchor a positive (a sample's other view sits at label distance 0).
#     This repo has no training-time augmentation, and applying an identity
#     "augmentation" twice is worse than no view at all: the duplicate sits at
#     cosine similarity exactly 1, so exp(1/0.07) ~ 1.6e6 swamps every
#     denominator and damps the real positives to nothing. dSBP is dense enough
#     that the guarantee is nearly free without views — measured on the vitalDB
#     training labels at the reference's own w=1 mmHg, a batch of 128 gives
#     4.29 positives per anchor and only 8.1% of anchors have none.
#  2. ZERO-POSITIVE GUARD. Which those 8.1% require. The reference divides by
#     `denom = pos_i.sum(1)` with no guard because views make denom >= 1 by
#     construction; single-view that is 0/0. Masked out the same way the
#     reference masks anchors with no negative (no_neg_flag).
#
# w and e are in LABEL units (years in the reference), so the caller passes
# targets and predictions in mmHg, as the Dist and LDS terms do.
def conr_loss(features, targets, preds, w=1, weights=1, t=0.2, e=0.01):
    # Verbatim from the reference, including this line: `t` is reassigned on
    # entry, so the argument (and the reference's own --t default of 0.2) never
    # reaches the temperature. Kept so the geometry matches the published runs.
    """Contrastive regulariser ConR (Keramati et al., ICLR 2024), verbatim port of the reference."""
    t = 0.07

    q = torch.nn.functional.normalize(features, dim=1)
    k = torch.nn.functional.normalize(features, dim=1)

    l_k = targets.flatten()[None, :]
    l_q = targets

    p_k = preds.flatten()[None, :]
    p_q = preds

    # label distance as a coefficient for neg samples
    l_dist = torch.abs(l_q - l_k)
    p_dist = torch.abs(p_q - p_k)

    pos_i = l_dist.le(w)
    neg_i = (~(l_dist.le(w))) * (p_dist.le(w))

    # Reference: `for i in range(pos_i.shape[0]): pos_i[i][i] = 0`. Same
    # operation — exclude each anchor from its own positive set — in one kernel
    # instead of n indexed scalar writes, each of which forces a host-device
    # sync on CUDA. Measured at n=128 on this GPU: 1845.54 ms for the loop
    # against 0.29 ms here, i.e. the loop WAS the whole cost of the term
    # (full conr_loss fwd+bwd 1833 ms), and torch.equal on the resulting mask
    # is True. Nothing about the objective changes.
    pos_i.fill_diagonal_(False)

    prod = torch.einsum("nc,kc->nk", [q, k]) / t
    pos = prod * pos_i
    neg = prod * neg_i

    pushing_w = weights * torch.exp(l_dist * e)
    neg_exp_dot = (pushing_w * (torch.exp(neg)) * neg_i).sum(1)

    # For each query sample, if there is no negative pair, zero-out the loss.
    no_neg_flag = (neg_i).sum(1).bool()

    # Loss = sum over all samples in the batch (sum over (positive dot product/
    # (negative dot product+positive dot product)))
    denom = pos_i.sum(1)
    # DEVIATION 2: single-view anchors can have no positive at all. Mask them
    # and keep the division finite instead of emitting 0/0 = nan.
    no_pos_flag = denom.bool()
    denom = denom.clamp_min(1)

    loss = (
        -torch.log(torch.div(torch.exp(pos), (torch.exp(pos).sum(1) + neg_exp_dot).unsqueeze(-1)))
        * (pos_i)
    ).sum(1) / denom

    loss = (weights * (loss * no_neg_flag * no_pos_flag).unsqueeze(-1)).mean()

    return loss


# --------------------------------------------------------------------------- #
# SICL — Subject-Invariant Contrastive Learning (Yarici et al., MLSP 2025)
# Ported from github.com/olivesgatech/SICL (models/simclr_um.py::SICL)
# --------------------------------------------------------------------------- #
# A SupCon-shaped loss whose positives are the two augmented VIEWS of a sample
# (self-supervised: no BP label enters it) and whose negatives are split by
# SUBJECT. Same-subject negatives are re-weighted as hard negatives, which is
# what pushes subject identity out of the embedding — the Robinson et al.
# hard-negative / debiased denominator with subject as the bias variable.
#
# Used as their protocol uses it: SSL pretraining of the encoder, then a
# supervised head. That is exactly R2_stage's shape, so R11_stage is
# `sicl -> huber` against R2_stage's `rnc -> huber`, and the two differ only in
# the stage-1 objective.
#
# Reference defaults: temperature 0.07, beta 0.5, tau 0.2, contrast_mode 'all'.
#
# TWO THINGS TO KNOW ABOUT THE REFERENCE, both kept verbatim:
#
#  1. `pos_matrix = torch.exp((mask * logits).sum())` has NO dim argument, so it
#     is a SCALAR — the sum over the whole (V*B, V*B) matrix, exponentiated.
#     With logits up to 1/temperature and thousands of positive entries that
#     overflows to +inf, Ng goes to -inf, and the clamp below is what actually
#     sets Ng. So in practice Ng is very often the constant
#     N * exp(-1/temperature) and the subject re-weighting never reaches the
#     loss. This looks like a bug (a per-anchor `.sum(1, keepdim=True)` is
#     surely intended), but it is what the published code computes, so it is
#     what runs here. `parts["sicl_ng_clamped"]` logs the FRACTION of anchors
#     sitting on the clamp — read it before drawing any conclusion about SICL,
#     because at 1.0 this is plain SupCon-over-views with a constant offset.
#  2. `logits` keeps its diagonal until `logits_mask` removes it, and the row
#     max subtraction happens before masking, both as in the reference.
def sicl_loss(features, subjects, temperature=0.07, beta=0.5, tau=0.2, base_temperature=0.07):
    """Subject-Invariant Contrastive Learning loss over the augmented views of a batch.

    Args:
        features: (B, V, D) — V augmented views per sample, V >= 2.
        subjects: (B,) — subject id; defines the same-subject negative set.
        temperature: Softmax temperature applied to the similarity logits.
        beta: Exponent of the same-subject (hard-negative) re-weighting.
        tau: Debiasing weight of the negative term.
        base_temperature: The loss is scaled by temperature / base_temperature.

    Returns:
        A ``(loss, diagnostics_dict)`` tuple.
    """
    if features.dim() != 3 or features.shape[1] < 2:
        raise ValueError(
            f"sicl_loss needs (B, V, D) with V>=2 views, got "
            f"{tuple(features.shape)}. SICL's positive pair IS the second view; "
            "there is no single-view form."
        )
    device = features.device
    n_batch, n_views, _ = features.shape
    features = F.normalize(features, dim=2)

    subjects = subjects.contiguous().view(-1, 1)
    super_mask = torch.eq(subjects, subjects.T).float().to(device)  # (B,B)
    mask = torch.eye(n_batch, dtype=torch.float32, device=device)  # same sample

    contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)  # (V*B, D)
    anchor_feature, anchor_count = contrast_feature, n_views

    logits = torch.matmul(anchor_feature, contrast_feature.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True)[0].detach()

    n = n_batch * anchor_count
    mask = mask.repeat(anchor_count, n_views)
    super_mask = super_mask.repeat(anchor_count, n_views)
    logits_mask = torch.scatter(
        torch.ones_like(mask), 1, torch.arange(n, device=device).view(-1, 1), 0
    )
    mask = mask * logits_mask  # positives: the OTHER view(s)
    super_mask = super_mask * logits_mask  # same-subject, excluding self

    exp_logits_super = torch.exp(logits) * super_mask  # same-subject negatives
    neg_mask = logits_mask - super_mask  # other-subject negatives
    exp_logits = torch.exp(logits) * neg_mask

    n_neg = n_batch * 2 - 2
    neg_log = torch.log(exp_logits_super.sum(1, keepdim=True))
    imp = (beta * neg_log).exp()
    reweight_neg = (imp * neg_log).sum(dim=-1) / imp.mean(dim=-1)
    pos_matrix = torch.exp((mask * logits).sum())  # scalar — see note 1
    neg_term = (-tau * n_neg * pos_matrix + reweight_neg) / (1 - tau)
    ng_floor = n_neg * float(np.e) ** (-1.0 / temperature)
    on_clamp = (neg_term <= ng_floor).float().mean().detach()
    neg_term = torch.clamp(neg_term, min=ng_floor)

    # DEVIATION: the reference takes log(exp_logits.sum(1)) unguarded. That is
    # -inf, and the loss NaN, for any anchor with NO other-subject negative —
    # impossible in their HAR batches but reachable here if one subject fills a
    # batch. Clamped, and the affected fraction is logged so a run that starts
    # relying on it is visible rather than silent.
    neg_sum = exp_logits.sum(1, keepdim=True)
    no_cross_subj = (neg_sum <= 0).float().mean().detach()
    log_prob = logits - neg_term - torch.log(neg_sum.clamp_min(1e-12))
    mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1).clamp_min(1.0)

    loss = -(temperature / base_temperature) * mean_log_prob_pos
    loss = loss.view(anchor_count, n_batch).mean()
    return loss, {
        "sicl_ng_clamped": on_clamp,
        "sicl_no_cross_subj": no_cross_subj,
        "sicl_same_subj_frac": super_mask.sum().detach() / max(n * (n - 1), 1),
    }


# --------------------------------------------------------------------------- #
# Dist Loss (Nie et al., ICLR 2025)
# Ported from the method in arxiv.org/abs/2411.15216
# --------------------------------------------------------------------------- #
def _official_batch_counts(density, batch_size, region_adjustment=0.5):
    """Per-bin pseudo-label counts for one batch, as the reference code builds them.

    This is `get_batch_label_distribution` from Ngk03/DIR-Dist-Loss@d487e68
    (agedb-dir/loss_utils.py), unchanged. NOT the paper's eq. (1): each tail is
    merged into one bin until it holds a whole sample, the inner bins are
    rounded, and the leftover is spread around the MODE rather than the tails,
    so empty edge bins of a wide theoretical grid never receive a label.
    """
    num_density = density * batch_size
    range_res = int(region_adjustment * len(density))
    batch_label_distribution = np.zeros_like(num_density)

    forward_cumsum = num_density.cumsum()
    backward_cumsum = num_density[::-1].cumsum()[::-1]
    forward_index = np.searchsorted(forward_cumsum, 1)
    backward_index = len(backward_cumsum) - np.searchsorted(backward_cumsum[::-1], 1) - 1

    forward_index_cumsum = round(forward_cumsum[forward_index])
    backward_index_cumsum = round(backward_cumsum[backward_index])

    batch_label_distribution[forward_index] = forward_index_cumsum
    batch_label_distribution[forward_index + 1 : backward_index] = np.round(
        num_density[forward_index + 1 : backward_index]
    )
    batch_label_distribution[backward_index] = backward_index_cumsum

    res_sum = batch_size - int(batch_label_distribution.sum())
    maximum_index = batch_label_distribution.argmax()

    if abs(res_sum) <= range_res:
        left_index = maximum_index - abs(res_sum) // 2
        right_index = left_index + abs(res_sum)
        batch_label_distribution[left_index:right_index] += np.sign(res_sum)
    else:
        iters = res_sum // range_res
        remainder = res_sum % range_res
        left_index = maximum_index - range_res // 2
        right_index = left_index + range_res
        batch_label_distribution[left_index:right_index] += iters * np.sign(res_sum)
        batch_label_distribution[maximum_index] += remainder

    return batch_label_distribution


class DistLoss(nn.Module):
    """Faithful implementation of Dist Loss (Nie et al., ICLR 2025).

    Compares two SORTED sequences (the paper explicitly rejects KL/JS between
    histograms as non-differentiable for regression):

      1. Pseudo-labels S_L: KDE over the FULL TRAINING label set, discretised
         into B bins; expected per-batch frequency n_i = M * p_i; floored, and
         the rounding remainder distributed by `remainder`. S_L is the bin
         values repeated by frequency, ascending, length M. Computed ONCE at
         fit time.
      2. Pseudo-predictions S_P: the batch predictions, sorted ascending.
      3. Distance L(S_P, S_L), with L = inverse-probability-weighted MSE
         (INV-L2, the paper's best setting).

    FIDELITY NOTES (defaults now match the reference method):
      * soft_sort=True by default — the paper's method IS the Blondel et al.
        differentiable sort. Hard torch.sort only propagates gradient through
        the permutation and flattens the loss surface; it is a speed/no-dep
        fallback, not the method. If torchsort is unavailable we fall back to
        torch.sort AND log a warning, so a silent deviation can't happen.
      * sort_reg=0.01 to match the reference README (was 0.1, a 10x stronger
        smoothing that changes the loss surface).
      * remainder='outer' reproduces the paper's eq. (1). 'largest_fraction'
        is the batch-size-robust alternative for the small-M/large-B regime.
    """

    def __init__(
        self,
        bin_edges,
        train_labels=None,
        kde_bandwidth=None,
        seq_loss="inv_l2",
        soft_sort=True,
        sort_reg=0.01,
        eps=1e-8,
        remainder="outer",
    ):
        """Initializes the module; see the class docstring."""
        super().__init__()
        self.seq_loss = seq_loss
        self.remainder = remainder
        self.soft_sort = soft_sort
        self.sort_reg = sort_reg
        self.eps = eps
        self._warned_no_torchsort = False

        edges = torch.as_tensor(bin_edges, dtype=torch.float32)
        self.register_buffer("bin_edges", edges)
        self.register_buffer("bin_centers", (edges[:-1] + edges[1:]) / 2.0)
        self.bandwidth = kde_bandwidth or float(edges[1] - edges[0])

        self.register_buffer("bin_probs", torch.zeros(len(edges) - 1))
        self._fitted = False
        if train_labels is not None:
            self.fit(train_labels)
        self._frozen = False
        self.max_weight = None

    # ------------------------------------------------------------------ #
    def fit(self, train_labels, force=False):
        """KDE over the whole training label set -> per-bin probabilities."""
        if getattr(self, "_frozen", False) and not force:
            return self
        c = self.bin_centers
        y = torch.as_tensor(
            np.asarray(train_labels).reshape(-1), dtype=torch.float32, device=c.device
        )  # match buffer device
        if y.numel() == 0:
            raise ValueError(
                "DistLoss.fit got an EMPTY label set. The pseudo-labels come "
                "from the TRAIN split; this usually means fit_dist was called "
                "on a zero-shot path (empty train split). Skip the Dist term "
                "when there is no train split to fit on."
            )
        c = self.bin_centers
        w = torch.exp(-0.5 * ((y.view(-1, 1) - c.view(1, -1)) / self.bandwidth) ** 2)
        dens = w.sum(0)
        with torch.no_grad():
            self.bin_probs.copy_(dens / dens.sum().clamp(min=self.eps))
        self._fitted = True
        nz = int((self.bin_probs > 1e-6).sum())
        logging.info(
            "DistLoss: KDE over %d labels -> %d bins (%d occupied), "
            "bandwidth=%.2f, remainder=%s, soft_sort=%s(reg=%.3g)",
            len(y),
            len(c),
            nz,
            self.bandwidth,
            self.remainder,
            self.soft_sort,
            self.sort_reg,
        )
        self._n_bins = len(c)
        return self

    def check_batch_size(self, n_preds):
        """Warn when the batch is too small for the paper's remainder rule.

        Dist Loss assumes M >> B (the paper uses M=256-512). If B is a large
        fraction of M, eq. (1) pushes a big share of the pseudo-labels into the
        outermost bins and the pseudo-label spread stops resembling the
        training distribution.
        """
        n_bins = len(self.bin_centers)
        if self.remainder == "outer" and n_preds < 4 * n_bins:
            logging.warning(
                "DistLoss: batch_size=%d with %d bins. The paper's remainder "
                "rule assumes M >> B (it used M=256-512); at this ratio the "
                "pseudo-labels are heavily tail-shifted. Raise --batch_size, "
                "widen --bin_width, or set remainder='largest_fraction'.",
                n_preds,
                n_bins,
            )

    # ------------------------------------------------------------------ #
    def _pseudo_labels(self, n_preds, device):
        """Integerises M*p_i so the counts sum to M, then expands bin centres by their counts.

        The rounding remainder is distributed per `remainder`.
        """
        if self.remainder == "official":
            # Reference get_batch_theoretical_labels: bin i fills positions
            # cumsum[i-1]:cumsum[i] of the (already ascending) sequence.
            counts = _official_batch_counts(self.bin_probs.detach().double().cpu().numpy(), n_preds)
            cum = np.cumsum(counts).astype(int)
            centres = self.bin_centers.detach().cpu().numpy()
            labels = np.zeros(n_preds)
            for i, centre in enumerate(centres):
                labels[0 if i == 0 else cum[i - 1] : cum[i]] = centre
            return torch.as_tensor(labels, dtype=torch.float32, device=device)
        n = self.bin_probs.to(device) * n_preds
        floor = torch.floor(n)
        a = int(n_preds - floor.sum().item())
        counts = floor.clone()
        if a > 0:
            n_bins = len(counts)
            idx = torch.arange(n_bins, device=device)
            if self.remainder == "outer":
                # Paper eq. (1): remainder to the OUTERMOST bins. Deliberately
                # over-weights the tails (the point of the method) but assumes
                # M >> B; see check_batch_size(). Use 'largest_fraction' for
                # the distribution-preserving alternative.
                aux = ((idx < (a + 1) // 2) | (idx >= n_bins - a // 2)).float()
                if aux.sum() > a:  # the two ends can overlap
                    on = torch.nonzero(aux).flatten()[:a]
                    aux = torch.zeros_like(aux)
                    aux[on] = 1.0
            elif self.remainder == "largest_fraction":
                # Standard largest-remainder rounding: remainder to the bins
                # with the biggest fractional parts, so S_L stays faithful to
                # the KDE at any batch size.
                frac = n - floor
                on = torch.argsort(frac, descending=True)[:a]
                aux = torch.zeros_like(floor)
                aux[on] = 1.0
            else:
                raise ValueError(self.remainder)
            counts = counts + aux
        counts = counts.long()

        drift = n_preds - int(counts.sum().item())
        if drift != 0:  # numerical safety, not in the paper
            j = int(torch.argmax(self.bin_probs).item())
            counts[j] = max(0, counts[j] + drift)

        return torch.repeat_interleave(self.bin_centers.to(device), counts)

    def _bin_weights_for(self, values):
        idx = torch.bucketize(values.detach(), self.bin_edges.to(values.device))
        idx = idx.clamp(1, len(self.bin_centers)) - 1
        p = self.bin_probs.to(values.device)[idx]
        w = 1.0 / (p + self.eps)
        cap = getattr(self, "max_weight", None)
        if cap is not None:
            med = w.median().clamp(min=self.eps)
            w = torch.minimum(w, cap * med)  # cap at N× median
            w = w.clamp(max=self.max_weight * w.min().clamp(min=self.eps))
        return w / w.mean().clamp(min=self.eps)

    def _sort(self, x):
        """Differentiable sort (paper) with a hard-sort fallback that warns exactly once.

        The warning is emitted once so the deviation is never silent.
        """
        if self.soft_sort:
            try:
                import torchsort  # pylint: disable=import-outside-toplevel  # optional dependency

                return torchsort.soft_sort(
                    x.view(1, -1), regularization_strength=self.sort_reg
                ).view(-1)
            except ImportError:
                if not self._warned_no_torchsort:
                    logging.warning(
                        "DistLoss: soft_sort requested but torchsort is not "
                        "installed — FALLING BACK to hard torch.sort, which is "
                        "NOT the paper's method (gradient flows only through "
                        "the permutation). Install `torchsort` to match the "
                        "paper. This warning is shown once."
                    )
                    self._warned_no_torchsort = True
                self.soft_sort = False
        return torch.sort(x)[0]

    # ------------------------------------------------------------------ #
    def forward(self, preds):
        """preds: (M,) predictions in LABEL UNITS (mmHg), not standardised."""
        if not self._fitted:
            raise RuntimeError(
                "DistLoss.fit(train_labels) must be called "
                "before use — the pseudo-labels come from the "
                "training distribution, not the batch."
            )
        n_preds = preds.numel()
        if n_preds < 2:
            return preds.sum() * 0.0

        sorted_preds = self._sort(preds.view(-1))
        sorted_labels = self._pseudo_labels(n_preds, preds.device)
        if len(sorted_labels) != n_preds:  # guard
            sorted_labels = torch.nn.functional.interpolate(
                sorted_labels.view(1, 1, -1), size=n_preds, mode="linear", align_corners=True
            ).view(-1)

        d = sorted_preds - sorted_labels
        if self.seq_loss == "inv_l2":
            return (self._bin_weights_for(sorted_labels) * d**2).mean()
        if self.seq_loss == "inv_l1":
            return (self._bin_weights_for(sorted_labels) * d.abs()).mean()
        if self.seq_loss == "l2":
            return (d**2).mean()
        if self.seq_loss == "l1":
            return d.abs().mean()
        raise ValueError(self.seq_loss)

    @classmethod
    def from_frozen(
        cls,
        path,
        seq_loss="inv_l2",
        soft_sort=True,
        sort_reg=0.01,
        remainder="largest_fraction",
        max_weight=40.0,
    ):
        """Build a DistLoss from a frozen KDE prior (json)."""
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        obj = cls(
            bin_edges=d["bin_edges"],
            seq_loss=seq_loss,
            soft_sort=soft_sort,
            sort_reg=sort_reg,
            remainder=remainder,
            kde_bandwidth=d["bandwidth"],
        )
        obj.bin_probs = torch.as_tensor(d["bin_probs"], dtype=torch.float32)
        obj.bandwidth = float(d["bandwidth"])
        obj.max_weight = max_weight  # <-- the cap from your sweep
        obj._fitted = True
        obj._frozen = True
        logging.info(
            "DistLoss: frozen KDE %d bins bw=%.1f cap=%.0f× from %s",
            len(obj.bin_centers),
            obj.bandwidth,
            max_weight,
            path,
        )
        return obj


def _resolve_dist_kde_path(explicit=None):
    """Resolves the frozen Dist KDE path: explicit path wins; else the known root; else None.

    Without an explicit path, the frozen file at the known root
    (DIST_KDE_DEFAULT) is returned when present, and None means fall back to
    fitting a KDE the old way.

    Raises:
        FileNotFoundError: If `explicit` is given but does not exist.
    """
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"dist_kde_path={explicit} does not exist")
        return p
    if DIST_KDE_DEFAULT.exists():
        return DIST_KDE_DEFAULT
    return None


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
# Two-stage recipes. A staged experiment is NOT one objective; it is an ordered
# list of (loss_mode, what-is-trainable) phases, so it lives in its own table
# rather than being squeezed into a term list. train.fit_staged consumes this.
#
# R2_stage reproduces Rank-N-Contrast exactly as published:
#   stage 1  encoder (+ fusion, + RnC projector) trained by L_RnC alone.
#            No regression head in the objective, so the representation is
#            shaped ONLY by label order — the whole point of the paper.
#   stage 2  encoder FROZEN, predictor trained by L1.
#
# The difference from R2 is not cosmetic. In R2 the Huber gradient reaches the
# encoder every step, so the embedding is co-adapted to the current head and
# the ranking term is only ever a regulariser on that. Here the ordering is
# established first and then read out, which is why R2 vs R2_stage is a
# meaningful ablation rather than a scheduling detail.
STAGED_LOSS_MODES = {
    # R2_stage — Rank-N-Contrast as published, with Huber in stage 2.
    # Huber rather than L1 because Table 2 shows the two are interchangeable
    # (RNC(L1) 6.14 vs RNC(HUBER) 6.15 on AgeDB, seed sd +/-0.08; Huber wins on
    # MPIIFaceGaze), and it keeps the regression term identical to R1/R2 so
    # R2_stage vs R2 isolates joint-vs-staged on its own.
    "R2_stage": [
        {"name": "rnc", "loss_mode": "rnc", "trainable": "encoder", "lambda_rnc": 1.0},
        {"name": "predictor", "loss_mode": "huber", "trainable": "predictor"},
    ],
    # R9_stage — RankSim staged, same shape as R2_stage, so R9_stage vs R9
    # isolates joint-vs-staged for the ranking regulariser exactly as R2_stage vs
    # R2 does for RnC. The joint arms collapse to a constant because RankSim (~21)
    # dwarfs Huber on standardised targets (~0.58) from step 1 against a random
    # encoder; staged removes that comparison entirely. The collapse is also not a
    # minimum of RankSim alone -- measured on saved latents at batch 128, collapsed
    # features score 21.09 +/- 0.58 against random's 20.68 +/- 0.27 and a
    # Huber-trained encoder's 16.11 +/- 0.84 -- so a ranksim-only stage 1 is
    # pushed AWAY from the configuration the joint arms fall into.
    "R9_stage": [
        {"name": "ranksim", "loss_mode": "ranksim", "trainable": "encoder", "lambda_ranksim": 1.0},
        {"name": "predictor", "loss_mode": "huber", "trainable": "predictor"},
    ],
    # R2_stage_l1 — literal reproduction: stage 2 on L1, as in the reference's
    # main_linear.py. Only needed if you want to quote the paper's exact setup.
    "R2_stage_l1": [
        {"name": "rnc", "loss_mode": "rnc", "trainable": "encoder", "lambda_rnc": 1.0},
        {"name": "predictor", "loss_mode": "l1", "trainable": "predictor"},
    ],
    # R3_stage — R2_stage with Dist in stage 2 ONLY. Stage 1 is RnC alone, so
    # the representation (and a copied R2_stage last_rnc.pt) is unchanged; Dist
    # then shapes only the predictor on the frozen encoder, and stays on in
    # transfer 'full', which trains under the final phase's objective. The
    # phase name "rnc" is what lets --resume reuse an R2_stage stage 1.
    # lambda_dist here is only the default (the R5 table's 1e-3): a non-zero
    # --lambda_dist wins, as for every phase weight.
    "R3_stage": [
        {"name": "rnc", "loss_mode": "rnc", "trainable": "encoder", "lambda_rnc": 1.0},
        {
            "name": "predictor",
            "loss_mode": "huber_dist",
            "trainable": "predictor",
            "lambda_dist": 1e-3,
        },
    ],
    # R4_stage — the mode you asked for: RnC + reconstruction in stage 1, then
    # Huber on the frozen encoder.
    #
    # Recon belongs in stage 1, not stage 2. It is an encoder-shaping term
    # (it constrains what the embedding must retain about the waveform); in
    # stage 2 the encoder is frozen, so an added recon term would have no
    # parameters to act on except the decoder, which no longer matters.
    # Pairing it with RnC also gives the ranking term something to push
    # against: RnC alone is invariant to any order-preserving collapse of the
    # embedding, and a reconstruction target penalises exactly that collapse.
    "R6_stage": [
        {
            "name": "rnc_recon",
            "loss_mode": "rnc_recon",
            "trainable": "encoder",
            "lambda_rnc": 1.0,
            "lambda_recon": 0.1,
        },
        {"name": "predictor", "loss_mode": "huber", "trainable": "predictor"},
    ],
    # R6_stage_dec: R6_stage with reconstruction kept on in
    # stage 2 and the decoder trainable there; the encoder stays frozen. Stage 1
    # is R6_stage's rnc_recon phase, so a copied last_rnc_recon.pt resumes here.
    "R6_stage_dec": [
        {
            "name": "rnc_recon",
            "loss_mode": "rnc_recon",
            "trainable": "encoder",
            "lambda_rnc": 1.0,
            "lambda_recon": 0.1,
        },
        {
            "name": "predictor",
            "loss_mode": "huber_recon",
            "trainable": "predictor",
            "lambda_recon": 0.1,
        },
    ],
    # R7_stage — R6_stage without RnC: reconstruction alone in stage 1 (a plain
    # autoencoder pretraining), then Huber on the frozen encoder. R6_stage vs
    # R7_stage isolates the ranking term. Recon is the ENTIRE stage-1 loss, so
    # its weight is a pure lr rescale and stays at 1.0 (as RnC in R2_stage).
    "R7_stage": [
        {"name": "recon", "loss_mode": "recon", "trainable": "encoder", "lambda_recon": 1.0},
        {"name": "predictor", "loss_mode": "huber", "trainable": "predictor"},
    ],
    # R11_stage — SICL in place of RnC. Stage 1 trains the encoder by SICL
    # alone (label-free: its positives are the two augmented views, its
    # negatives are split by subject), stage 2 is R2_stage's own frozen-encoder
    # Huber probe, so the two recipes differ ONLY in the stage-1 objective.
    "R11_stage": [
        {"name": "sicl", "loss_mode": "sicl", "trainable": "encoder", "lambda_sicl": 1.0},
        {"name": "predictor", "loss_mode": "huber", "trainable": "predictor"},
    ],
}


# ---- suffixed labels are DERIVED from their base label ----------------------
# '<label>_lds' / '_focal' / '_macro' occupy the SAME slot as their Dist
# counterpart with the Dist term dropped and the regression term weighted
# instead (loss.reg_weighting, set from the suffix in main._apply_loss_mode);
# '_bmc' additionally replaces Huber by Balanced MSE (Ren et al. 2022). So
# R5_lds is R5 with LDS in place of Dist, and compares against R1 and R5. For a
# staged recipe only the phase that carried Dist changes, so the stage-1 phase
# (and a copied last_rnc*.pt) is reusable across R2_stage / R3_stage_lds /
# R3_stage_focal / R2_stage_macro. Every generated entry equals the literal it
# replaced on 2026-10-21 (asserted below).
def _without_dist(mode, reg="huber"):
    """'huber_rnc_dist' -> 'huber_rnc' (reg='bmc': 'bmc_rnc')."""
    return "_".join(reg if t == "huber" else t for t in mode.split("_") if t != "dist")


def _recipe_without_dist(phases, reg="huber"):
    out = []
    for p in phases:
        p = {k: v for k, v in p.items() if k != "lambda_dist"}
        p["loss_mode"] = _without_dist(p["loss_mode"], reg)
        out.append(p)
    return out


STAGED_LOSS_MODES.update(
    {
        "R3_stage_lds": _recipe_without_dist(STAGED_LOSS_MODES["R3_stage"]),
        "R3_stage_focal": _recipe_without_dist(STAGED_LOSS_MODES["R3_stage"]),
        "R3_stage_bmc": _recipe_without_dist(STAGED_LOSS_MODES["R3_stage"], reg="bmc"),
        "R2_stage_macro": _recipe_without_dist(STAGED_LOSS_MODES["R2_stage"]),
        "R6_stage_macro": _recipe_without_dist(STAGED_LOSS_MODES["R6_stage"]),
        "R6_stage_focal": _recipe_without_dist(STAGED_LOSS_MODES["R6_stage"]),
    }
)

# The ONLY thing an R-label determines is the loss. Fusion, fine-tuning
# strategy and target cohort are independent axes chosen on the CLI.
EXPERIMENT_TO_LOSS = {
    "R1": "huber",
    "R2": "huber_rnc",  # joint: Huber + RnC in one objective
    "R3": "huber_rnc_dist",
    "R4": "huber_rnc_dist_recon",
    "R5": "huber_dist",
    # JOINT counterparts of R6_stage / R7_stage: one objective, encoder and
    # head trained together, same term weights as the staged stage 1 (lambda_rnc 1.0,
    # lambda_recon 0.1).
    "R6": "huber_rnc_recon",
    "R7": "huber_recon",
    # RankSim (Gong et al. 2022) and ConR (Keramati et al. 2024). Both are used
    # as their papers use them: a regulariser ADDED to the regression loss, in
    # one joint objective. ConR has no staged form: it reads the predictions
    # and so needs a live predictor.
    "R9": "huber_ranksim",
    "R10": "huber_conr",
    # Combination arms. --rnc_views 2 is passed on the CLI.
    "R3_conr": "huber_rnc_conr",
    "R9_conr": "huber_ranksim_conr",
}
# a staged label maps to the mode of its FIRST phase, so a caller that only
# knows about single-objective runs still builds something coherent
EXPERIMENT_TO_LOSS.update({k: v[0]["loss_mode"] for k, v in STAGED_LOSS_MODES.items()})
for _label, _base, _reg in (
    ("R3_lds", "R3", "huber"),
    ("R4_lds", "R4", "huber"),
    ("R5_lds", "R5", "huber"),
    ("R5_bmc", "R5", "bmc"),
    ("R3_bmc", "R3", "bmc"),
    ("R5_focal", "R5", "huber"),
    ("R1_macro", "R1", "huber"),
    ("R3_focal", "R3", "huber"),
    ("R9_focal", "R9", "huber"),
    ("R3_conr_focal", "R3_conr", "huber"),
    ("R9_conr_focal", "R9_conr", "huber"),
):
    EXPERIMENT_TO_LOSS[_label] = _without_dist(EXPERIMENT_TO_LOSS[_base], _reg)

# What the hand-written table said before the derivation above replaced it. Frozen:
# labels added later (R6_stage_dec, 26 Oct 2026) are not in it, so the check below
# covers only the keys the literal names -- none of them may change or disappear.
_EXPERIMENT_TO_LOSS_2026_10_21 = {
    "R1": "huber",
    "R2": "huber_rnc",
    "R2_stage": "rnc",
    "R2_stage_l1": "rnc",
    "R3": "huber_rnc_dist",
    "R3_stage": "rnc",
    "R4": "huber_rnc_dist_recon",
    "R5": "huber_dist",
    "R6_stage": "rnc_recon",
    "R7_stage": "recon",
    "R3_lds": "huber_rnc",
    "R4_lds": "huber_rnc_recon",
    "R6": "huber_rnc_recon",
    "R7": "huber_recon",
    "R5_lds": "huber",
    "R3_stage_lds": "rnc",
    "R5_bmc": "bmc",
    "R3_bmc": "bmc_rnc",
    "R3_stage_bmc": "rnc",
    "R5_focal": "huber",
    "R3_stage_focal": "rnc",
    "R6_stage_focal": "rnc_recon",
    "R1_macro": "huber",
    "R2_stage_macro": "rnc",
    "R6_stage_macro": "rnc_recon",
    "R9": "huber_ranksim",
    "R9_stage": "ranksim",
    "R10": "huber_conr",
    "R3_focal": "huber_rnc",
    "R3_conr": "huber_rnc_conr",
    "R3_conr_focal": "huber_rnc_conr",
    "R9_focal": "huber_ranksim",
    "R9_conr": "huber_ranksim_conr",
    "R9_conr_focal": "huber_ranksim_conr",
    "R11_stage": "sicl",
}
_LOSS_TABLE_DRIFT = {
    k: (EXPERIMENT_TO_LOSS.get(k), v)
    for k, v in _EXPERIMENT_TO_LOSS_2026_10_21.items()
    if EXPERIMENT_TO_LOSS.get(k) != v
}
assert (
    not _LOSS_TABLE_DRIFT
), f"the derived loss table drifted from the 2026-10-21 literal: {_LOSS_TABLE_DRIFT}"

# Default auxiliary weights per R-mode. Only the terms named in the mode are
# ever applied, so a stray non-zero lambda cannot silently switch a term on.
# The six weighted terms. main._apply_loss_mode, _parse_with_explicit and
# utils.CLI_OVERRIDE_MAP all iterate this tuple (was four hand-written copies).
LAMBDA_KEYS = (
    "lambda_rnc",
    "lambda_dist",
    "lambda_recon",
    "lambda_ranksim",
    "lambda_conr",
    "lambda_sicl",
)


def _lam(**nonzero):
    """A full six-weight row: every term 0.0 except the ones given.

    Every row carries every key because _apply_loss_mode resets each key on every label, so a weight
    left over from an earlier sweep iteration cannot leak into a mode that does not name the term.
    """
    row = dict.fromkeys(LAMBDA_KEYS, 0.0)
    row.update(nonzero)
    return row


LOSS_DEFAULT_LAMBDAS = {
    "huber": _lam(),
    "huber_rnc": _lam(lambda_rnc=1.0),
    "huber_rnc_recon": _lam(lambda_rnc=1.0, lambda_recon=0.1),
    "huber_recon": _lam(lambda_recon=0.1),
    "huber_rnc_dist": _lam(lambda_rnc=1.0, lambda_dist=1e-3),
    "huber_rnc_dist_recon": _lam(lambda_rnc=1.0, lambda_dist=1e-3, lambda_recon=0.1),
    "huber_dist": _lam(lambda_dist=1e-3),
    # RankSim / ConR: the reference weights (gamma 100.0, beta 4.0).
    "huber_ranksim": _lam(lambda_ranksim=100.0),
    "huber_conr": _lam(lambda_conr=4.0),
    # Combination arms (20 Sep 2026). The reference papers stack RankSim on a
    # tail-aware base (SQINV / FDS / LDS in the agedb README), never on plain
    # Huber, so these pair it -- and RnC -- with ConR and/or Focal-R. ConR is
    # joint-only (it reads the predictions), which is why the RnC arms here are
    # the JOINT huber_rnc and not the staged R2_stage of the matched block.
    # lambda_ranksim defaults to 0.1, not the reference 100.0: gamma=100 was
    # tuned against an L1 loss in YEARS, and measured here it scores below
    # Huber alone once the similarity is l2.
    "huber_rnc_conr": _lam(lambda_rnc=1.0, lambda_conr=4.0),
    "huber_ranksim_conr": _lam(lambda_ranksim=0.1, lambda_conr=4.0),
    # staged phases. In stage 1 RnC is the ENTIRE loss, so its weight is a pure
    # rescaling of the gradient (i.e. equivalent to changing lr) and is fixed
    # at 1.0 — tuning it would just duplicate the lr axis. The same holds for
    # RankSim alone (R9_stage), recon alone (R7_stage) and SICL (R11_stage).
    "rnc": _lam(lambda_rnc=1.0),
    "rnc_recon": _lam(lambda_rnc=1.0, lambda_recon=0.1),
    "recon": _lam(lambda_recon=1.0),
    "ranksim": _lam(lambda_ranksim=1.0),
    # Balanced MSE replaces the regression term, so it carries no aux weights.
    "bmc": _lam(),
    "bmc_rnc": _lam(lambda_rnc=1.0),
    "sicl": _lam(lambda_sicl=1.0),
}


LOSS_MODES = (
    "huber",  # R1
    "huber_rnc",  # R2  joint / "regularization" scheme
    "huber_rnc_dist",  # R3
    "huber_rnc_dist_recon",  # R4
    "huber_dist",  # R5
    "huber_ranksim",  # R9   RankSim, joint as published
    "huber_conr",  # R10  ConR, joint as published
    "huber_rnc_conr",  # R3_conr   RnC + ConR, joint
    "huber_ranksim_conr",  # R9_conr   RankSim + ConR, joint
    "sicl",  # R11_stage stage 1: encoder, SICL alone
    # --- representation-stage modes (no regression term) ------------------
    "rnc",  # stage 1 of R2_stage
    "rnc_recon",  # stage 1 of R6_stage
    "recon",  # stage 1 of R7_stage
    "l1",  # stage 2 of R2_stage_l1
)

# Modes that are ALLOWED to carry no regression term. These are stage-1
# objectives: the encoder is shaped by the auxiliary losses alone and no
# predictor exists in the objective yet. Every other mode must name 'huber'
# or 'l1', so a joint run can never lose its supervised signal by accident.
REPRESENTATION_MODES = frozenset({"rnc", "rnc_recon", "recon", "sicl", "ranksim"})

REGRESSION_TERMS = ("huber", "l1", "bmc")

# |delta SBP| strata (mmHg) shared by --log_strata_losses, --strata_select and
# the '_macro' objectives: the report bins <20, 20-40, 40-60, >60.
STRATA_EDGES = (20.0, 40.0, 60.0)
STRATA_NAMES = ("lt20", "20_40", "40_60", "gt60")


def terms_of(mode: str) -> list:
    """'huber_rnc_dist' -> {'huber', 'rnc', 'dist'}; None/'' -> set(). No validation."""
    return set((mode or "").split("_")) - {""}


def recipe_terms(loss_mode: str, staged: Optional[str] = None) -> set:
    """Returns every term the run trains with.

    That is the (first-phase) loss_mode plus every phase of the staged recipe
    `staged`, when it is one. main, networks and train used to compute this
    with ~12 ad-hoc split("_") checks.
    """
    terms = terms_of(loss_mode)
    for phase in STAGED_LOSS_MODES.get(staged, []):
        terms |= terms_of(phase["loss_mode"])
    return terms


def parse_loss_mode(loss_mode):
    """'huber_rnc_dist' -> {'huber', 'rnc', 'dist'}. Validates term names.

    BUG (original): the exemption was hard-coded as `terms != {"rnc"}`, so
    'rnc_recon' — a perfectly well-formed stage-1 mode — was rejected with
    "has no regression term". The exemption is now a named set.
    """
    known = {"huber", "l1", "bmc", "rnc", "dist", "recon", "ranksim", "conr", "sicl"}
    terms = set(loss_mode.split("_"))
    bad = terms - known
    if bad:
        raise ValueError(
            f"loss_mode={loss_mode!r} has unknown term(s) "
            f"{sorted(bad)}; known terms: {sorted(known)}"
        )
    reg = terms & set(REGRESSION_TERMS)
    if len(reg) > 1:
        raise ValueError(
            f"loss_mode={loss_mode!r} names both 'huber' and " "'l1'; pick one regression term."
        )
    if not reg and loss_mode not in REPRESENTATION_MODES:
        raise ValueError(
            f"loss_mode={loss_mode!r} has no regression term. Only the "
            f"representation stages {sorted(REPRESENTATION_MODES)} may omit "
            "it; any other mode must include 'huber' or 'l1'."
        )
    return terms


def lds_weight_table(labels, bin_width=1.0, ks=5, sigma=2.0, reweight="inv", max_weight=None):
    """Per-bin regression weights from the SMOOTHED label distribution.

    LDS (Yang et al., ICML 2021; github.com/YyzHarry/imbalanced-regression):
    bin the TRAINING labels, convolve the empirical distribution with a
    symmetric Gaussian kernel — neighbouring labels are not independent, so the
    raw histogram overstates how rare a value is — then weight each sample by
    1/p (or 1/sqrt(p)) of its own bin.

    Weights are scaled to mean 1 over the training labels, so the overall
    gradient magnitude of the regression term matches an unweighted run and only
    its distribution over samples changes. Unlike Dist this needs no frozen
    prior: it is fitted on the split the phase trains on.
    """
    y = np.asarray(labels, dtype=float).reshape(-1)
    y = y[np.isfinite(y)]
    if y.size == 0:
        raise ValueError(
            "lds_weight_table got an EMPTY label set — it must be "
            "fitted on the phase's train split."
        )
    lo = np.floor(y.min() / bin_width) * bin_width
    hi = np.ceil(y.max() / bin_width) * bin_width
    edges = np.arange(lo, hi + bin_width, bin_width)
    hist = np.histogram(y, bins=edges)[0].astype(float)

    half = int(ks) // 2
    x = np.arange(-half, half + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / float(sigma)) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(hist, kernel, mode="same")

    p = smooth / max(smooth.sum(), 1e-12)
    if reweight == "inv":
        w = 1.0 / np.maximum(p, 1e-12)
    elif reweight == "sqrt_inv":
        w = 1.0 / np.sqrt(np.maximum(p, 1e-12))
    else:
        raise ValueError(f"lds reweight={reweight!r} (expected inv/sqrt_inv)")
    w[hist == 0] = 0.0  # no training label occupies the bin
    if max_weight is not None:
        w = np.minimum(w, float(max_weight) * np.median(w[hist > 0]))
    # Mean 1 over the LABELS, not over the bins: bins are not equally populated
    # and it is the per-sample weight that has to average 1.
    idx = np.clip(np.digitize(y, edges) - 1, 0, len(w) - 1)
    w = w / max(w[idx].mean(), 1e-12)
    logging.info(
        "LDS: %d labels -> %d bins of %.3g (%d occupied), ks=%d "
        "sigma=%.2f reweight=%s | per-sample weight %.2f-%.2f",
        len(y),
        len(w),
        bin_width,
        int((hist > 0).sum()),
        ks,
        sigma,
        reweight,
        w[idx].min(),
        w[idx].max(),
    )
    return edges, w


class LDSWeighter(nn.Module):
    """Label (mmHg) -> its LDS weight, from a table fitted on the train split."""

    def __init__(self, edges, weights):
        """Initializes the module; see the class docstring."""
        super().__init__()
        self.register_buffer("edges", torch.as_tensor(edges, dtype=torch.float32))
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float32))

    def forward(self, y):
        idx = torch.bucketize(y.detach(), self.edges) - 1
        return self.weights[idx.clamp(0, len(self.weights) - 1)]


class BMCLoss(nn.Module):
    """Balanced MSE, BMC variant (Ren et al., CVPR 2022; github.com/jiawei-ren/BalancedMSE).

    Instead of reweighting, it corrects the prior directly: the batch's own
    targets act as the label candidates, and the loss is the cross-entropy of
    matching each prediction to its own target under a Gaussian likelihood of
    variance sigma^2. That is the Bayes-optimal correction of the training
    label distribution towards a uniform one, with no density estimate to fit.

    `noise_sigma` is LEARNED, as in the reference, so it has to be handed to the
    optimizer (see RCELoss.trainable_parameters and build_optimizer). The
    loss is rescaled by the detached 2*sigma^2 to keep its gradient magnitude
    from drifting as sigma moves.
    """

    def __init__(self, init_noise_sigma=1.0):
        """Initializes the module; see the class docstring."""
        super().__init__()
        self.noise_sigma = nn.Parameter(torch.tensor(float(init_noise_sigma)))

    def forward(self, pred, target):
        noise_var = self.noise_sigma**2
        # (B, B): squared distance of every prediction to every target in batch
        logits = -((pred.unsqueeze(1) - target.unsqueeze(0)) ** 2).sum(-1) / (2 * noise_var)
        labels = torch.arange(pred.shape[0], device=pred.device)
        return F.cross_entropy(logits, labels) * (2 * noise_var).detach()


class RCELoss(nn.Module):
    """L = L_Huber + lambda_R*L_RnC + lambda_D*L_Dist + lambda_M*L_recon.

    Which auxiliary terms are active is decided by the term list in
    `loss_mode`, NOT by whether a lambda happens to be non-zero. A term that
    is not named in the mode is skipped even if its lambda is set, so an
    inherited config can never quietly change the objective.

    This class knows nothing about fusion or fine-tuning strategy — those are
    orthogonal axes handled in main_rce.py.
    """

    def __init__(
        self,
        loss_mode="huber",
        huber_beta=1.0,
        lambda_rnc=0.0,
        lambda_dist=0.0,
        lambda_recon=0.0,
        tau=2.0,
        bin_edges=None,
        rank_channel=0,
        rnc_channels=None,
        dist_remainder="outer",
        dist_seq_loss="inv_l2",
        dist_soft_sort=False,
        rnc_views=1,
        dist_kde_mode="frozen",
        dist_min_labels=2000,
        dist_bandwidth=None,
        dist_kde_path=None,
        reg_weighting="none",
        lds_table=None,
        bmc_init_sigma=1.0,
        focal_beta=0.2,
        focal_gamma=1.0,
        lambda_ranksim=0.0,
        ranksim_lambda_val=2.0,
        ranksim_sim="cosine",
        ranksim_center=False,
        lambda_conr=0.0,
        conr_w=1.0,
        conr_t=0.2,
        conr_e=0.01,
        lambda_sicl=0.0,
        sicl_temperature=0.07,
        sicl_beta=0.5,
        sicl_tau=0.2,
        view_jitter_sigma=0.05,
        view_wander_sigma=0.1,
        view_crop_max=10,
        view_aug_p=0.75,
    ):
        """Initializes the module; see the class docstring."""
        super().__init__()
        # Which device this loss lives on. A plain read of self.buffers() is not
        # enough: a Huber-only loss has no Dist/KDE buffers, so every device
        # lookup fell back to CPU and anything fitted later (LDS table, target
        # stats) stayed there while the batch was on the GPU. Not persistent, so
        # it never reaches a checkpoint's state_dict.
        self.register_buffer("_device_anchor", torch.zeros(1), persistent=False)
        self.terms = parse_loss_mode(loss_mode)
        self.loss_mode = loss_mode

        # Which regression term (if any) is active. 'huber' keeps the original
        # behaviour; 'l1' is the staged recipe's stage-2 objective; None is
        # stage 1, where there is no supervised term at all.
        self.reg_term = next((t for t in REGRESSION_TERMS if t in self.terms), None)
        if self.reg_term == "huber":
            self.huber = nn.SmoothL1Loss(beta=huber_beta)
            self.regression = self.huber
        elif self.reg_term == "l1":
            self.huber = None
            self.regression = nn.L1Loss()
        elif self.reg_term == "bmc":
            # Balanced MSE: a REPLACEMENT for Huber, with a learned sigma that
            # the optimizer must receive (trainable_parameters()).
            self.huber = None
            self.regression = BMCLoss(init_noise_sigma=bmc_init_sigma)
        else:
            self.huber = self.regression = None
            logging.info(
                "RCELoss: loss_mode=%r has NO regression term — "
                "this is the representation stage; predictions are "
                "computed for logging but do not enter the loss.",
                loss_mode,
            )
        # LDS is a WEIGHTING of the regression term, not an extra term, so it
        # lives on its own axis: reg_weighting='none' leaves the objective
        # bit-identical to a run without it.
        if reg_weighting not in ("none", "lds", "focal_r", "macro_strata"):
            raise ValueError(
                f"reg_weighting={reg_weighting!r} (expected "
                "'none', 'lds', 'focal_r' or 'macro_strata')"
            )
        if reg_weighting != "none" and self.regression is None:
            raise ValueError(
                f"reg_weighting={reg_weighting!r} needs a regression "
                f"term, but loss_mode={loss_mode!r} has none (stage 1)."
            )
        if reg_weighting != "none" and self.reg_term == "bmc":
            # Balanced MSE is a batch-level cross-entropy, not a sum of
            # per-sample errors, so there is nothing to weight per sample.
            raise ValueError(
                "reg_weighting cannot be combined with 'bmc': "
                "Balanced MSE already corrects the label prior."
            )
        self.reg_weighting = reg_weighting
        self.huber_beta = huber_beta
        self.focal_beta, self.focal_gamma = focal_beta, focal_gamma
        self.lds = LDSWeighter(*lds_table) if lds_table else None
        self.lambda_rnc = lambda_rnc
        self.lambda_dist = lambda_dist
        self.lambda_recon = lambda_recon
        self.lambda_ranksim = lambda_ranksim
        self.ranksim_lambda_val = ranksim_lambda_val
        self.ranksim_sim = ranksim_sim
        self.ranksim_center = bool(ranksim_center)
        self.lambda_conr = lambda_conr
        # conr_w / conr_e are in LABEL units (mmHg), as in the reference, so
        # forward() de-standardises the targets and predictions before the call.
        self.conr_w, self.conr_t, self.conr_e = conr_w, conr_t, conr_e
        self.lambda_sicl = lambda_sicl
        self.sicl_temperature, self.sicl_beta = sicl_temperature, sicl_beta
        self.sicl_tau = sicl_tau
        # Read by train._view_augment. They live on the loss so the augmentation
        # is switched on by the OBJECTIVE, not by a separate global flag that
        # could silently alter a non-SICL run.
        self.view_jitter_sigma = view_jitter_sigma
        self.view_wander_sigma = view_wander_sigma
        self.view_crop_max = view_crop_max
        self.view_aug_p = view_aug_p
        self._ranksim_logged = False
        self.tau = tau
        # rank_channel is the DIST channel: its KDE is a 1-D distribution over
        # one target column. RnC has no such restriction — the reference's label
        # distance SUMS |Δ| over label dims (see rnc_loss) — so it gets its own
        # knob. None => (rank_channel,), i.e. exactly the previous behaviour.
        self.rank_channel = rank_channel
        self.rnc_channels = tuple(rnc_channels) if rnc_channels else (rank_channel,)
        self.rnc_views = rnc_views
        self._strata_edges = torch.tensor(STRATA_EDGES)
        # Set by train.build_loss from loss.log_strata_losses (diagnostics).
        self.log_strata = False
        self.last_per_sample = None
        if len(self.rnc_channels) > 1:
            logging.info(
                "RCELoss: RnC ranks on target columns %s "
                "(label distance summed over them); Dist stays on "
                "channel %d.",
                list(self.rnc_channels),
                self.rank_channel,
            )

        for term, lam in (
            ("rnc", lambda_rnc),
            ("dist", lambda_dist),
            ("recon", lambda_recon),
            ("ranksim", lambda_ranksim),
            ("conr", lambda_conr),
            ("sicl", lambda_sicl),
        ):
            if term in self.terms and lam <= 0:
                raise ValueError(
                    f"loss_mode={loss_mode!r} includes '{term}' but "
                    f"lambda_{term}={lam}. Set a positive weight or drop the "
                    "term from the mode name."
                )
            if term not in self.terms and lam > 0:
                logging.warning(
                    "lambda_%s=%.3g is set but '%s' is not in loss_mode=%r — "
                    "the term is IGNORED.",
                    term,
                    lam,
                    term,
                    loss_mode,
                )

        # Dist Loss is a stateful module: its pseudo-labels come from a KDE
        # over the FULL training label set, so it must be fit() before use.
        self.dist_min_labels = dist_min_labels
        if "dist" in self.terms:
            # dist_kde_mode='frozen' (default) uses the pre-computed KDE so
            # every split scores against the SAME reference distribution;
            # 'fit' recomputes it per split from bin_edges.
            if dist_kde_mode not in ("frozen", "fit"):
                raise ValueError(f"dist_kde_mode={dist_kde_mode!r} " "(expected 'frozen' or 'fit')")
            # None => "look for the frozen file at the known root, and return
            # None if it isn't there" (an EXPLICIT path would raise instead).
            # loss.dist_kde_path selects a DIFFERENT frozen prior (e.g. the
            # re-binned strata-width grid); None keeps DIST_KDE_DEFAULT.
            kde_path = _resolve_dist_kde_path(dist_kde_path) if dist_kde_mode == "frozen" else None
            if kde_path is not None:
                self.dist = DistLoss.from_frozen(
                    str(kde_path),
                    seq_loss=dist_seq_loss,
                    soft_sort=dist_soft_sort,
                    remainder=dist_remainder,
                )
                logging.info("DistLoss: auto-loaded frozen KDE from %s", kde_path)
            else:
                if bin_edges is None:
                    raise ValueError(
                        f"loss_mode={loss_mode!r} needs a frozen KDE at "
                        f"{DIST_KDE_DEFAULT} or explicit bin_edges"
                    )
                self.dist = DistLoss(
                    bin_edges,
                    seq_loss=dist_seq_loss,
                    soft_sort=dist_soft_sort,
                    remainder=dist_remainder,
                )
                logging.warning(
                    "DistLoss: no frozen KDE found — fitting per-split "
                    "(bin_edges fallback). Freeze one at %s for a fixed "
                    "reference.",
                    DIST_KDE_DEFAULT,
                )
            if dist_bandwidth is not None:
                self.dist.bandwidth = float(dist_bandwidth)
                logging.info("DistLoss: bandwidth overridden to %.3f", self.dist.bandwidth)
        else:
            self.dist = None

        # filled by set_target_stats() once the train split's statistics exist
        self.target_mean = self.target_std = None

    def fit_dist(self, train_labels, batch_size=None):
        """Fit the Dist prior on the training labels (no-op for a frozen prior or without Dist)."""
        if self.dist is None:
            return self
        if getattr(self.dist, "_frozen", False):
            return self  # frozen KDE loaded — nothing to fit per split
        self.dist.fit(np.asarray(train_labels).reshape(-1))
        if batch_size:
            self.dist.check_batch_size(batch_size)
        return self

    def trainable_parameters(self):
        """Parameters the OPTIMIZER must receive: Balanced MSE's learned sigma.

        Empty for every other loss, so callers can pass this unconditionally.
        """
        return [p for p in self.parameters() if p.requires_grad]

    def fit_lds(
        self, train_labels, bin_width=1.0, ks=5, sigma=2.0, reweight="inv", max_weight=None
    ):
        """Fit the LDS weights on THIS phase's training labels (mmHg)."""
        if self.reg_weighting != "lds":
            return self
        self.lds = LDSWeighter(
            *lds_weight_table(
                train_labels,
                bin_width=bin_width,
                ks=ks,
                sigma=sigma,
                reweight=reweight,
                max_weight=max_weight,
            )
        )
        # The table is built on CPU and has to follow the loss: before the
        # anchor, this read returned 'cpu' for a Huber-only loss and every
        # transfer phase died on the first batch (bucketize with CPU boundaries).
        self.lds.to(self._device_anchor.device)
        return self

    def _apply(self, fn, *args, **kwargs):
        # keep the stratum edges on the loss's device (.to / .cuda)
        self._strata_edges = fn(self._strata_edges)
        return super()._apply(fn, *args, **kwargs)

    def set_target_stats(self, mean, std):
        """Called by the trainer once the train-split statistics are known."""
        dev = self._device_anchor.device
        self.target_mean = torch.as_tensor(mean, dtype=torch.float32).to(dev)
        self.target_std = torch.as_tensor(std, dtype=torch.float32).to(dev)
        return self

    @property
    def needs_features(self):
        """Whether the model must return the fused embedding.

        RnC, RankSim, ConR and SICL all consume it.
        """
        return bool(self.terms & {"rnc", "ranksim", "conr", "sicl"})

    @property
    def needs_views(self):
        """Whether run_epoch must forward the batch twice and stack the embeddings to (B, V, D).

        SICL always needs it — its positive pair IS the second view. RnC needs
        it only at rnc_views >= 2, which is the REFERENCE form: Rank-N-Contrast
        feeds (B, 2, D) so a sample's other view sits at label distance 0 and is
        the closest possible positive. rnc_views defaults to 1, the single-view
        form every saved R2_stage run used, so this is off unless asked for and
        run_epoch is then byte-identical to before.
        """
        return "sicl" in self.terms or ("rnc" in self.terms and self.rnc_views >= 2)

    @property
    def needs_recon(self):
        """True when the active recipe has a reconstruction term (the model needs its decoder)."""
        return "recon" in self.terms

    # --- small helpers shared by the terms in forward() ---------------------
    def _per_elem(self, pred, target):
        """Per-element regression error (B, k), unreduced: Huber or L1."""
        if self.reg_term == "huber":
            return F.smooth_l1_loss(pred, target, beta=self.huber_beta, reduction="none")
        return (pred - target).abs()

    def _mm(self, x, c):
        """Returns column c of a standardised (B, k) tensor back in mmHg.

        Identity until set_target_stats() has run.
        """
        if self.target_mean is None:
            return x[:, c]
        return x[:, c] * self.target_std[c] + self.target_mean[c]

    @staticmethod
    def _need_z(z, term):
        if z is None:
            raise RuntimeError(
                f"loss_mode includes '{term}' but the model did "
                "not return 'dz' (pass return_features=True)."
            )

    def _add(self, total, parts, name, lam, term):
        """Returns total + lam * term, logging the raw and the weighted term."""
        parts[name] = term.detach()
        parts[f"{name}_weighted"] = lam * term.detach()
        return total + lam * term

    def forward(self, out, target, x_event=None, x_baseline=None):
        """Computes the total objective and its logged parts for one batch.

        Args:
            out: tensor (huber-only) or dict with keys pred/dz[/x_hat].
            target: (B, 2) STANDARDISED targets.
            x_event: Input waveform, the reconstruction target when the recipe
                has a recon term.
            x_baseline: Baseline waveform, the second reconstruction target when
                the model produced x_hat_b (--recon_baseline).

        Returns:
            A ``(total, parts)`` tuple: the loss and a dict of detached terms.
        """
        if isinstance(out, dict):
            pred, dz, x_hat = out["pred"], out.get("dz"), out.get("x_hat")
            z_rnc = out.get("z_rnc", dz)
        else:
            pred, dz, x_hat, z_rnc = out, None, None, None

        parts = {}
        # --log_strata_losses: per-sample, UNWEIGHTED terms for train.run_epoch
        # to average within |dSBP| strata. Detached; never enters `total`.
        per_sample = {} if self.log_strata else None
        self.last_per_sample = per_sample
        if per_sample is not None and self.reg_term in ("huber", "l1"):
            per_sample[self.reg_term] = (  # pylint: disable=unsupported-assignment-operation
                self._per_elem(pred, target).detach().mean(dim=1)
            )
        if self.regression is None:
            total = pred.sum() * 0.0
        elif self.reg_weighting == "focal_r":
            # Focal-R (Yang et al., ICML 2021): scale each sample's error by
            # (2*sigmoid(beta*|e|) - 1)^gamma, i.e. by how hard it is, with
            # no reference to the label distribution. beta is the reference's,
            # tuned on LABEL units (years for age), so the error has to be in
            # mmHg: on standardised targets the same beta gives weights near
            # 0.07 and would act as a ~13x smaller learning rate instead.
            per = self._per_elem(pred, target)
            err = (pred - target).abs().detach()
            if self.target_std is not None:
                err = err * self.target_std
            w = (2 * torch.sigmoid(self.focal_beta * err) - 1) ** self.focal_gamma
            total = (w * per).mean()
            parts["focal_weight"] = w.mean().detach()
        elif self.reg_weighting == "lds":
            if self.lds is None:
                raise RuntimeError(
                    "reg_weighting='lds' but fit_lds(train_labels) was "
                    "never called — the weights come from the phase's "
                    "training split, not from the batch."
                )
            # The weight is a property of the TARGET, so it needs the label
            # in mmHg: same de-standardisation the Dist term does.
            w = self.lds(self._mm(target, self.rank_channel))
            total = (w * self._per_elem(pred, target).mean(dim=1)).mean()
            parts["lds_weight"] = w.mean().detach()
        elif self.reg_weighting == "macro_strata":
            # Macro-stratum Huber: mean over the |dSBP| strata present in
            # the batch of each stratum's mean per-row Huber (rows average
            # their output channels). Equivalent to inverse-frequency
            # weighting renormalised per batch; a stratum absent from the
            # batch contributes nothing. The stratum is a property of the
            # TARGET in mmHg, de-standardised as the LDS term does.
            if self.target_mean is None:
                raise RuntimeError(
                    "reg_weighting='macro_strata' needs " "set_target_stats() before forward()."
                )
            y_mm = self._mm(target, self.rank_channel)
            per = self._per_elem(pred, target).mean(dim=1)
            sid = torch.bucketize(y_mm.abs().detach(), self._strata_edges, right=True)
            cnt = torch.bincount(sid, minlength=len(STRATA_NAMES))
            present = cnt > 0
            means = torch.zeros(len(STRATA_NAMES), device=per.device, dtype=per.dtype).index_add_(
                0, sid, per
            ) / cnt.clamp_min(1).to(per.dtype)
            total = means[present].mean()
            parts["macro_strata_present"] = present.sum().detach()
        else:
            total = self.regression(pred, target)
        if self.regression is not None:
            parts[self.reg_term] = total.detach()
        parts.setdefault("huber", parts.get(self.reg_term, 0.0))

        y_rank = target[:, list(self.rnc_channels)]  # (B, k)

        if "rnc" in self.terms:
            self._need_z(z_rnc, "rnc")
            # z_rnc is Δz itself (no projection head, no normalisation: the
            # Rank-N-Contrast reference contrasts the raw pooled features).
            # At rnc_views=1 it arrives as (B, D) — the single-view form all
            # saved R2_stage runs used, where no pair sits at label distance 0.
            # At rnc_views>=2 run_epoch stacks the augmented views to (B, V, D),
            # which is what the reference actually contrasts; rnc_loss already
            # accepts both shapes.
            z_for_rnc = z_rnc
            if self.rnc_views >= 2:
                z_for_rnc = out.get("z_views") if isinstance(out, dict) else None
                if z_for_rnc is None:
                    raise RuntimeError(
                        "rnc_views>=2 but the model output carries no "
                        "'z_views' — run_epoch must build the two-view batch "
                        "(loss_fn.needs_views)."
                    )
            term = rnc_loss(
                z_for_rnc,
                y_rank,
                temperature=self.tau,
                label_diff="l1",
                return_per_anchor=per_sample is not None,
            )
            if per_sample is not None:
                term, per_sample["rnc"] = term
            total = self._add(total, parts, "rnc", self.lambda_rnc, term)

        # --- RankSim: ranks feature similarity against label distance. Reads
        #     ONE label column (rank_channel), and only its order, so the
        #     standardised target gives identical ranks to mmHg.
        #
        # TRAIN ONLY, as in the reference: its resnet returns `features` at all
        # only under self.training, so the regulariser never reaches a val or
        # test number there. run_epoch mirrors that with loss_fn.train(train).
        # Exception: a phase with no regression term (loss_mode 'ranksim') is
        # SELECTED on val_loss, and dropping the only term would leave that a
        # constant 0. Same predicate train_loop uses to choose `sel`, so the
        # two cannot drift apart.
        if "ranksim" in self.terms and (self.training or self.reg_term is None):
            self._need_z(z_rnc, "ranksim")
            y_rs = target[:, self.rank_channel].unsqueeze(1)  # (B, 1)
            if not self._ranksim_logged:
                n_uniq = int(torch.unique(y_rs).numel())
                logging.info(
                    "RankSim: batch %d -> %d unique labels used "
                    "(the reference's tie subsample; dSBP is "
                    "continuous, so this is near a no-op)",
                    y_rs.shape[0],
                    n_uniq,
                )
                self._ranksim_logged = True
            term = batchwise_ranking_regularizer(
                z_rnc,
                y_rs,
                self.ranksim_lambda_val,
                sim=self.ranksim_sim,
                center=self.ranksim_center,
            )
            total = self._add(total, parts, "ranksim", self.lambda_ranksim, term)

        # --- ConR: contrastive on the embedding, with positives/negatives set
        #     by label and PREDICTION proximity. w and e are in mmHg, so both
        #     have to be de-standardised (as the Dist and LDS terms are).
        if "conr" in self.terms:
            self._need_z(z_rnc, "conr")
            c = self.rank_channel
            y_mm, p_mm = self._mm(target, c), self._mm(pred, c)
            term = conr_loss(
                z_rnc,
                y_mm.unsqueeze(1),
                p_mm.detach().unsqueeze(1),
                w=self.conr_w,
                t=self.conr_t,
                e=self.conr_e,
            )
            total = self._add(total, parts, "conr", self.lambda_conr, term)

        # --- SICL: self-supervised over the two augmented views, negatives
        #     split by subject. No BP label enters it; the ONLY label-like input
        #     is the subject id, which run_epoch puts in out["subject"].
        if "sicl" in self.terms:
            z_views = out.get("z_views") if isinstance(out, dict) else None
            subj = out.get("subject") if isinstance(out, dict) else None
            if z_views is None or subj is None:
                raise RuntimeError(
                    "loss_mode includes 'sicl' but the model output carries no "
                    "'z_views'/'subject' — run_epoch must build the two-view "
                    "batch (loss_fn.needs_views)."
                )
            term, diag = sicl_loss(
                z_views,
                subj,
                temperature=self.sicl_temperature,
                beta=self.sicl_beta,
                tau=self.sicl_tau,
            )
            total = self._add(total, parts, "sicl", self.lambda_sicl, term)
            parts.update(diag)

        # --- Dist: pseudo-labels are in mmHg, so de-standardise first. Note
        #     it takes ONLY the predictions: the reference distribution comes
        #     from the fitted KDE, not from the batch labels.
        if "dist" in self.terms:
            term = self.dist(self._mm(pred, self.rank_channel))
            total = self._add(total, parts, "dist", self.lambda_dist, term)

        # --- Recon ---
        if "recon" in self.terms:
            if x_hat is None or x_event is None:
                raise RuntimeError("loss_mode includes 'recon' but x_hat or " "x_event is missing.")
            # The decoder emits arch.input_length samples. Nothing else checks
            # that value against the data (the encoders pool over time), so a
            # mismatch otherwise surfaces as a bare broadcast error here.
            if x_hat.shape[-1] != x_event.shape[-1]:
                raise ValueError(
                    f"reconstruction has {x_hat.shape[-1]} samples "
                    f"(arch.input_length) but the input waveform has "
                    f"{x_event.shape[-1]}. Set --input_length "
                    f"{x_event.shape[-1]} to match the data."
                )
            term = F.mse_loss(x_hat, x_event)
            if per_sample is not None:
                per_sample["recon"] = (x_hat.detach() - x_event).pow(2).flatten(1).mean(1)
            # --recon_baseline: the baseline waveform is a SECOND target through
            # the same decoder. The two halves are averaged, so lambda_recon keeps
            # its meaning and a two-target run stays on the same scale as a
            # one-target one; both halves are logged so they can be read apart.
            x_hat_b = out.get("x_hat_b") if isinstance(out, dict) else None
            if x_hat_b is not None:
                if x_baseline is None:
                    raise RuntimeError(
                        "the model produced x_hat_b (--recon_baseline) but the "
                        "training loop passed no x_baseline."
                    )
                l_b = F.mse_loss(x_hat_b, x_baseline)
                parts["recon_e"] = term.detach()
                parts["recon_b"] = l_b.detach()
                term = 0.5 * (term + l_b)
            total = self._add(total, parts, "recon", self.lambda_recon, term)

        parts["total"] = total.detach()
        return total, parts


def make_delta_bin_edges(
    bin_width: float = 5.0, lo: float = -70.0, hi: float = 100.0
) -> np.ndarray:
    """Bin edges `lo..hi` in steps of `bin_width` for the LDS / Dist label histograms."""
    return np.arange(lo, hi + bin_width, bin_width)
