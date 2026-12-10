"""Configuration and dataset-path helpers shared by the RCE entry point.

Overlay resolution (config_fixed.yaml plus the named sections of overlays.yaml / advanced.yaml),
arm codes, dataset store paths per prepr_mode, the encoder and depth presets, the nested-cfg
assembly and its flattening onto the argparse Namespace.
"""

import argparse
import copy
import functools
import glob
import logging
import os
import re
from pathlib import Path
from typing import Optional

import yaml

MODEL_ROOT = Path(__file__).resolve().parent
CONFIG_DIR = MODEL_ROOT / "configs"
FIXED_CONFIG = str(CONFIG_DIR / "config_fixed.yaml")
# Every selectable overlay lives in these two files as a named section
# (overlays.yaml: everyday arms and ablations; advanced.yaml: rare / legacy presets).
OVERLAY_FILES = (CONFIG_DIR / "overlays.yaml", CONFIG_DIR / "advanced.yaml")
# Historical file names / arm codes -> section. Seeded with the pre-consolidation
# outcomes (R1c/R1u/R1x and R2a/R2u/R2x_orig were byte-identical files), so every
# saved run re-resolves to the same values. arm_code's known collisions
# (R10 -> R1c, R11_stage -> R1c_orig) are deliberately NOT corrected here: that
# would change what those labels train.
OVERLAY_ALIASES = {
    "R1c": "R1",
    "R1u": "R1",
    "R1x": "R1",
    "R2a_orig": "R2_orig",
    "R2u_orig": "R2_orig",
    "R2x_orig": "R2_orig",
    "ranksim_fixed": "clip1",
}


@functools.lru_cache(maxsize=None)
def _overlay_sections():
    """Returns {section: (file, block)} from OVERLAY_FILES, read once per process."""
    secs = {}
    for f in OVERLAY_FILES:
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
        for name, block in doc.items():
            if name.startswith("_") or not isinstance(block, dict):
                continue  # "_shared": YAML anchors only
            if name in secs:
                raise ValueError(
                    f"config section {name!r} is defined in both "
                    f"{secs[name][0].name} and {f.name}"
                )
            secs[name] = (f, block)
    return secs


def _section_name(spec):
    name = Path(str(spec)).name
    for suf in (".yaml", ".yml"):
        if name.endswith(suf):
            name = name[: -len(suf)]
    if name.startswith("config_"):
        name = name[len("config_") :]
    return OVERLAY_ALIASES.get(name, name)


def resolve_overlay(spec: str) -> tuple:
    """Resolves one --config entry (or the auto arm overlay) to (block, label).

    Returns (None, None) when nothing matches.

    A real file wins (cwd-relative or absolute, exactly as before). Otherwise
    the spec's basename names a section: "config_R2c_orig.yaml",
    "/anywhere/RCE/config_R2c_orig.yaml" and "R2c_orig" all select
    overlays.yaml:R2c_orig, so every queue line written before the
    consolidation keeps resolving. The block is a deep copy: sections share
    YAML anchors and the caller mutates cfg in place.
    """
    p = Path(str(spec))
    if p.is_file():
        with open(p, encoding="utf-8") as fh:
            return (yaml.safe_load(fh) or {}), str(p)
    name = _section_name(spec)
    hit = _overlay_sections().get(name)
    if hit is None:
        return None, None
    f, block = hit
    return copy.deepcopy(block), f"{f.name}:{name}"


def list_config_sections() -> list:
    """Returns [(file, section, comment)] rows for `main.py --list_configs`.

    The comment is whatever follows '#' on the section's own line.
    """
    rows = []
    for f in OVERLAY_FILES:
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                m = re.match(r"^([A-Za-z]\w*):\s*(?:#\s*(.*))?$", line)
                if m:
                    rows.append((f.name, m.group(1), (m.group(2) or "").strip()))
    return rows


_FUSION_CODE = {"subtract": "s", "cross_attention": "x", "attention": "a", "concat": "c"}
_ENCODER_CODE = {"transformer": "T", "papagei": "PG", "tang": "TG"}  # else R


def arm_code(encoder_type, fusion, loss_label):
    """One experimental arm -> its config/study name.

    [encoder][loss digit][fusion][_orig if staged]: R1s = resnet subtract R1,
    R2x_orig = resnet cross_attention R2_stage, T1s = transformer subtract R1,
    PG1c = papagei concat R1, TG1s = tang subtract R1. The presets get codes
    of their own, so tuning one can never overwrite a resnet/transformer
    overlay.
    assemble_cfg (which READS the overlay) and main_tuning_new._config_path
    (which WRITES it) both go through here, so a tuned config lands exactly
    where the next run looks for it. Returns None when the arm is not fully
    determined, and the caller then loads no overlay.
    """
    if not fusion or not isinstance(loss_label, str) or len(loss_label) < 2:
        return None
    enc = _ENCODER_CODE.get(encoder_type, "R")
    # "u:<spec>" arms all share ONE code, hence one overlay: the point of
    # the sweep is to vary the head input with the encoder held fixed, so
    # every u: arm must load the same tuned arch. Explicit rather than
    # relying on the [:1] fallback below happening to return "u".
    fus = (
        "u"
        if str(fusion).split(":", maxsplit=1)[0] in ("u", "ul", "ur")
        else _FUSION_CODE.get(fusion, str(fusion)[:1])
    )
    return f"{enc}{loss_label[1]}{fus}{'_orig' if loss_label.endswith('_stage') else ''}"


# Which typed CLI flags are routed into the nested cfg, and where. Order =
# the order the "[config] CLI overrides" log line lists them. A flag not
# listed here stays on args only (flatten_cfg_onto_args protects it).
# The lambda_* flags are routed too: _apply_loss_mode still decides, per loss
# mode, whether a typed/overlaid weight is kept (it reads _<k>_explicit).
_CLI_TO_CFG = [
    ("runtime", "out_dir stage resume save_best_resume"),
    ("transfer", "transfer_modes transfer_epochs transfer_patience"),
    ("loss", "loss_modes"),
    (
        "optim",
        "epochs patience batch_size weight_decay lr optimizer momentum nesterov "
        "scheduler stage1_scheduler stage2_scheduler lr_patience lr_factor "
        "lr_decay_rate t_0 t_mult sched_switch warmup_epochs",
    ),
    ("runtime", "num_workers"),
    (
        "loss",
        "bin_lo bin_hi tau rnc_channels rnc_views dist_kde_path ranksim_lambda_val "
        "ranksim_sim ranksim_center conr_w conr_e sicl_tau sicl_beta "
        "view_jitter_sigma view_wander_sigma view_crop_max",
    ),
    (
        "arch",
        "embed_dim fc_hidden fusion stage2_fusion base_channels blocks_per_stage "
        "n_stages stem_kernel papagei_block_dropout papagei_halving papagei_skip "
        "papagei_preact0 final_bn_relu conv_bias head_type moe_experts",
    ),
    ("data", "remove_bp_outliers"),
    ("runtime", "seed gpu_device"),
    ("loss", "lds_reweight lds_max_weight"),
    (
        "arch",
        "input_length encoder_type d_model depth n_heads mlp_ratio patch_size "
        "patch_stride attn_dropout transformer_pool pos_encoding head_dropout "
        "token_proj pool_in_head cls_token norm_first final_norm_affine tang_init",
    ),
    ("arch", "adapter_bottleneck adapter_dropout adapter_last_n_blocks adapter_train_bn_stats"),
    ("optim", "adapter_lr"),
    ("arch", "lora_r lora_alpha lora_dropout lora_target lora_train_bn_stats"),
    ("optim", "lora_lr head_lr"),
    ("optim", "stage_epochs stage_patience stage_patience_grace stage_batch_size"),
    ("loss", "stage_limit"),
    ("arch", "recon_baseline"),
    (
        "loss",
        "rnc_warmup_epochs rnc_warmup_select_from log_strata_losses strata_select "
        "ranksim_warmup_epochs target",
    ),
    ("optim", "stage1_lr stage2_lr stage1_optimizer stage2_optimizer"),
    # routed since 2026-10-21 (main.py used to copy them into cfg by hand)
    (
        "data",
        "recompute_delta anchor_mode exclude_baseline_rows baseline_select "
        "downsample_pulse modalities",
    ),
    ("loss", "lambda_rnc lambda_dist lambda_recon lambda_ranksim lambda_conr lambda_sicl"),
]
_CLI_ALIASES = {"head_dropout": "dropout"}  # flag name -> cfg key when they differ
CLI_OVERRIDE_MAP = {
    flag: (section, _CLI_ALIASES.get(flag, flag))
    for section, flags in _CLI_TO_CFG
    for flag in flags.split()
}


def _store_files(store_dir, prefix):
    """The four files of one template store: templates, index, metadata, uids."""
    return tuple(
        os.path.join(store_dir, f"{prefix}_{part}.npy")
        for part in (
            "ppg_templates_p2p_with_id",
            "template_index_with_id",
            "metadata_with_id",
            "template_ids",
        )
    )


# prepr_mode -> (directory under root_dir, file prefix); "{ds}" = args.dataset.
# Modes not listed: the glob branch and the prefix branches in
# setup_dataset_paths. Keys are store names on disk and must not change.
_STORES = {
    "postpr": ("{ds}/postpr", "postpr"),
    "all_merged": ("all_merged", "final_merged"),
    "all_augm_merged": ("all_augm_merged", "final_augmented_merged"),
    "downsampled_50_per_subj": ("{ds}/balanced_delta_sbp_per_subj", "downsampled_50"),
    # the same ds50 rows z-normed with ONE (mean, sd) over the cohort's train
    # split instead of per subject (preprocess_datasets_v2 --train_znorm, Oct
    # 2026): same index/metadata/uids, so split and baselines are identical
    "znorm_train_downsampled_50_per_subj": (
        "{ds}/balanced_delta_sbp_per_subj",
        "znorm_train_downsampled_50",
    ),
    "downsampled_25_per_subj": ("{ds}/balanced_delta_sbp_per_subj", "downsampled_25"),
}


def is_pooled_store(prepr_mode):
    """Returns True for a merged multi-cohort store (all_merged, all_augm_merged).

    In a pooled store rows carry a dataset id and holdout lists apply. Single-cohort stores
    are never pooled.
    """
    return "merged" in str(prepr_mode)


def setup_dataset_paths(args, root_dir):
    """Returns the (templates, index, metadata, template_ids) paths of args.dataset's store.

    The store is the one for args.prepr_mode; None for an unknown mode (the caller raises).
    """
    mode = args.prepr_mode
    if mode == "total_var_noise_infer_uid":
        subset_dir = glob.glob(os.path.join(root_dir, f"{args.dataset}/total_clean_kn*"))[0]
        prefix = os.path.basename(
            glob.glob(
                os.path.join(subset_dir, "final_clean_excl*th_ppg_templates_p2p_with_id.npy")
            )[0]
        ).split("_ppg_templates")[0]
        return _store_files(subset_dir, prefix)
    if mode in _STORES:
        sub, prefix = _STORES[mode]
        return _store_files(os.path.join(root_dir, sub.format(ds=args.dataset)), prefix)
    # Raw VitalDB (preprocess_vitalDB.py): NOT min-max normalised at source, so
    # these templates carry true amplitude. prepr_mode IS the file prefix, e.g.
    # vitaldb_znorm_subj_padded_aligned or vitaldb_unnorm_padded_aligned
    # ("aligned" = restricted to, and carrying the uids of, the preprocessed
    # PulseDB set). The uid column is always present.
    if mode.startswith("vitaldb"):
        return _store_files(os.path.join(root_dir, "vitalDB"), mode)
    # postpr stores and their filtered variants: prefix = mode
    if mode.startswith("znorm_subj_padded_"):
        return _store_files(os.path.join(root_dir, args.dataset), mode)


def deep_update(base: dict, extra: Optional[dict]) -> dict:
    """Recursively merge `extra` into `base` in place and return `base`."""
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def sec(cfg: dict, name: str) -> dict:
    """A cfg section as a dict, or {} if absent."""
    v = (cfg or {}).get(name)
    return v if isinstance(v, dict) else {}


def get_or(d: dict, key: str, fallback):
    """Returns d.get(key), or `fallback` when that is None.

    A present-but-None key (a flag that exists but was not passed) must not defeat the default,
    while an explicit 0.0 (e.g. weight_decay=0 in the Rank-N-Contrast predictor grid) must survive.
    The one None-aware getter for train / optimizers / networks.
    """
    v = d.get(key)
    return fallback if v is None else v


# encoder_type presets: the architecture keys a named encoder fixes. Applied in
# assemble_cfg after every overlay and before explicit CLI flags. Neither is an
# exact port of the original model.
ENCODER_PRESETS = {
    # PaPaGei-S (PaPaGei/models/resnet.py::ResNet1DMoE: base_filters 32,
    # kernel_size 3, n_block 18, n_classes 512; checked against
    # PaPaGei/weights/papagei_s.pt). Widths 32/64/128/256/512 span 4-4-4-4-2
    # blocks, hence 5 stages. papagei_style matches its block internals:
    # halving at every odd block (9x), Dropout 0.5 before both convs, the
    # weight-free maxpool / zero-pad shortcut with 'same' padding, and no
    # BN-ReLU-dropout before block 0's first conv. Still differs: no final
    # BN-ReLU before pooling, no conv biases, dropout masks paired across the
    # Siamese pair, and no MoE heads.
    "papagei": {
        "base_channels": 32,
        "blocks_per_stage": [4, 4, 4, 4, 2],
        "n_stages": 5,
        "kernel_size": 3,
        "stem_kernel": 3,
        "embed_dim": 512,
        "papagei_style": True,
    },
    # Tang (Tang_10s_Baseline/tang10s/models.py::TangArchitecture and
    # TangRegressor): 50-sample patches, 512 wide, 8 layers, 8 heads, MLP x4,
    # no dropout, attention pooling; tang_style adds its CLS / eps / final-norm
    # / init details. Differs: fused Q/K/V attention, a Linear proj to
    # embed_dim before the pool, and no per-window z-normalisation of the input.
    # ResNet-24: the RCE resnet trunk (basic pre-activation blocks) with
    # blocks 3-3-3-2 = 11 blocks x 2 convs + stem + head = 24 layers, widths
    # 64/128/256/512, and embed_dim 512 so the 512-d pooled vector is not
    # compressed. No arm code of its own: it loads the resnet overlays
    # (config_R1c / config_R2c_orig), so only depth + embed_dim differ from
    # ResNet-18 (config_R2c_orig: blocks 2-2-2-2, embed 128).
    # Tang's CNN (models/resunet.py): ResUNet1D encoder -- 4 residual stages,
    # base 64, kernel 11, GroupNorm, max-pool -- + bottleneck (1024 wide) +
    # attention pool; per-window z-normalisation as in both author forwards.
    # Pretrained with M7_stage (masked-patch U-Net reconstruction).
    "tang_cnn": {
        "base_channels": 64,
        "n_stages": 4,
        "kernel_size": 11,
        "embed_dim": 1024,
        "n_heads": 8,
        "mlp_ratio": 4.0,
        "window_znorm": True,
        "mask_ratio": 0.75,
        "mask_patch": 50,
    },
    "resnet24": {
        "base_channels": 64,
        "blocks_per_stage": [3, 3, 3, 2],
        "n_stages": 4,
        "kernel_size": 3,
        "embed_dim": 512,
    },
    "tang": {
        "d_model": 512,
        "depth": 8,
        "n_heads": 8,
        "mlp_ratio": 4.0,
        "patch_size": 50,
        "patch_stride": 50,
        "stem_kernel": 0,  # no conv stem: the patch conv sees raw samples
        "attn_dropout": 0.0,
        "pos_encoding": "sinusoidal",
        "transformer_pool": "attention",
        "tang_style": True,
        "embed_dim": 512,
    },
}

# --resnet_depth presets for the conv trunks (resnet, papagei): the block layout
# and the widths that go with it, so resnet and papagei can be compared at the
# same depth and only the block type differs (halving schedule, skips, PaPaGei's
# in-block dropout) plus each encoder's stem kernel. Applied after the
# encoder_type preset and before explicit CLI flags. Unset => nothing changes.
DEPTH_PRESETS = {
    # PaPaGei-S layout: 18 blocks, widths 32/64/128/256/512
    "deep": {"base_channels": 32, "blocks_per_stage": [4, 4, 4, 4, 2], "n_stages": 5},
    # ResNet-18 layout (Rank-N-Contrast reference): 8 blocks, widths 64/128/256/512
    "shallow": {"base_channels": 64, "blocks_per_stage": [2, 2, 2, 2], "n_stages": 4},
}


def assemble_cfg(args: argparse.Namespace, explicit_cli: set) -> dict:
    """Builds the nested cfg: fixed yaml <- --config files <- encoder/depth presets <- CLI.

    The last layer is the explicit CLI overrides. `explicit_cli` is the set of dests the
    user actually typed, so a flag left at its argparse default never clobbers a yaml value.
    Only flags listed in CLI_OVERRIDE_MAP get routed into cfg here; unmapped flags
    (--downsample_pulse, the run-identity flags) stay on args and are protected from being
    overwritten by flatten_cfg_onto_args below.
    """
    cfg = {}
    fixed = getattr(args, "fixed_config", None) or FIXED_CONFIG
    if fixed and Path(fixed).exists():
        with open(fixed, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        logging.info("[config] fixed base: %s", fixed)
    elif fixed:
        logging.warning("[config] fixed config not found: %s", fixed)

    overlays = []  # specs as typed (+ the auto arm overlay), for run.log continuity
    overlay_sections = []  # where each one was actually read from
    fusion = getattr(args, "fusion", None)
    lm = args.loss_modes
    lm = lm[0] if isinstance(lm, (list, tuple)) and len(lm) == 1 else lm
    code = arm_code(getattr(args, "encoder_type", None), fusion, lm)
    # Kept in the historical "config_<code>.yaml" spelling so run.log greps and
    # saved runs line up; resolve_overlay maps it to its section.
    auto = str(MODEL_ROOT / f"config_{code}.yaml") if code else None
    missing = None
    if auto:
        if resolve_overlay(auto)[0] is not None:
            logging.info("[config] auto overlay: %s", auto)
            overlays.append(auto)
        else:
            missing = auto
            # Silence here is what makes an unfair comparison: the run falls
            # back to config_fixed's untuned defaults while the arm it is being
            # compared against loads its tuned overlay, so the difference
            # measures tuning effort rather than the thing under test.
            logging.warning(
                "[config] NO TUNED OVERLAY for encoder=%s fusion=%s loss=%s "
                "(looked for %s). This run uses config_fixed defaults and is "
                "NOT comparable to an arm that has one.",
                args.encoder_type,
                fusion,
                lm or "-",
                Path(auto).name,
            )
    overlays.extend(getattr(args, "config", None) or [])

    # Which lambda_* the OVERLAY set, so _apply_loss_mode's per-mode table does
    # not silently overwrite a tuned value. config_fixed's own lambdas are NOT
    # counted: they are placeholders the table is meant to fill in.
    overlay_loss_keys = set()
    for extra in overlays:
        block, label = resolve_overlay(extra)
        if block is None:
            raise FileNotFoundError(
                f"--config {extra}: no such file, and no section "
                f"{_section_name(extra)!r} in {[p.name for p in OVERLAY_FILES]} "
                f"(python main.py --list_configs lists them)"
            )
        overlay_loss_keys |= {k for k in (block.get("loss") or {}) if k.startswith("lambda_")}
        deep_update(cfg, block)
        overlay_sections.append(label)
        logging.info("[config] overlaid: %s (= %s)", extra, label)
    args.overlay_loss_keys = overlay_loss_keys
    # Kept for main(): these [config] lines are logged before run.log's file
    # handler exists, so without a copy run.log never records what was loaded.
    args.config_sources = {
        "fixed": fixed,
        "overlays": list(overlays),
        "overlay_sections": overlay_sections,
        "missing_overlay": missing,
    }

    # An encoder_type preset goes AFTER every overlay (a --config file may set
    # its own base_channels / d_model / ...) and BEFORE the explicit CLI
    # overrides below, so e.g. --embed_dim still wins. --encoder_type is read
    # off args because the CLI loop that would put it in cfg has not run yet.
    # Lists are copied so cfg never aliases ENCODER_PRESETS.
    enc = getattr(args, "encoder_type", None) or sec(cfg, "arch").get("encoder_type")
    preset = ENCODER_PRESETS.get(enc)
    if preset:
        arch = cfg.setdefault("arch", {})
        for k, v in preset.items():
            arch[k] = list(v) if isinstance(v, list) else v
        logging.info("[config] encoder_type=%s preset: %s", enc, preset)
    args.config_sources["preset"] = enc if preset else None

    depth = getattr(args, "resnet_depth", None)
    if depth:
        if (enc or "resnet") not in ("resnet", "papagei"):
            raise ValueError(f"--resnet_depth applies to resnet/papagei, not encoder_type={enc}")
        arch = cfg.setdefault("arch", {})
        for k, v in DEPTH_PRESETS[depth].items():
            arch[k] = list(v) if isinstance(v, list) else v
        logging.info("[config] resnet_depth=%s: %s", depth, DEPTH_PRESETS[depth])
    args.config_sources["resnet_depth"] = depth

    applied = []
    for arg_name, (section, key) in CLI_OVERRIDE_MAP.items():
        if arg_name not in explicit_cli:
            continue
        val = getattr(args, arg_name, None)
        if val is None:
            continue
        cfg.setdefault(section, {})[key] = val
        applied.append(f"{section}.{key}={val}")
    if applied:
        logging.info("[config] CLI overrides: %s", ", ".join(applied))
    args.cli_overrides = applied
    return cfg


def flatten_cfg_onto_args(
    args: argparse.Namespace, cfg: dict, explicit_cli: Optional[set] = None
) -> None:
    """Copies every cfg leaf onto args as a flat attribute.

    Flat consumers (train.py, dataset_new.py) and nested consumers (build_model/build_loss)
    then agree.

    Leaves whose name is in `explicit_cli` are LEFT ALONE — the user typed them
    on the CLI and CLI wins over cfg, whether or not the flag is wired into
    CLI_OVERRIDE_MAP. This is what keeps unmapped flags (--downsample_pulse and
    the other run-identity flags) from being silently reset to their cfg value.

    A cross-section name collision is logged: two sections defining the same
    leaf is a config smell worth seeing.
    """
    explicit_cli = explicit_cli or set()
    seen = {}
    skipped = []
    for section, block in cfg.items():
        if not isinstance(block, dict):
            if section in explicit_cli:
                skipped.append(section)
                continue
            setattr(args, section, block)
            continue
        for k, v in block.items():
            if k in explicit_cli:
                skipped.append(k)
                continue
            if k in seen and seen[k] != section:
                logging.warning(
                    "[config] key %r defined in both %r and %r " "sections; %r wins on args",
                    k,
                    seen[k],
                    section,
                    section,
                )
            seen[k] = section
            setattr(args, k, v)
    if skipped:
        logging.info("[config] CLI wins over cfg for: %s", sorted(set(skipped)))
    args.cfg = cfg
    return args
