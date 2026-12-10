"""Which dataset implementation a run uses, decided ONCE from the flags.

Before 2026-10-21 this if/elif/else lived in main.py's __main__ block, so every
importer of main (the export scripts, the latent extraction)
repeated it by hand and some of them disagreed. main.prepare_args calls
resolve_dataset and binds the result to main.RCEDataset / main.make_split_fn;
a caller that rebinds those two names afterwards still wins.
"""

from rce.training import dataset_new


def resolve_dataset(args):
    """Returns (Dataset class, make_split_fn, ID_BITS) for the flags on `args`.

    recompute_delta (default on) and anchor_mode 'anchor' both live in
    dataset_new (3-peak templates). --window_root (10 s windows,
    dataset_10sec) is layered on top by main._load_base / main._split_fn and
    does not change this choice. The pre-September loader that served
    recompute_delta=False without an anchor is archived (archive/dataset_old.py).
    """
    recompute = getattr(args, "recompute_delta", True)
    anchor = getattr(args, "anchor_mode", "reference")
    if getattr(args, "baseline_select", "reference") == "first" and anchor == "anchor":
        raise ValueError(
            "--baseline_select first already picks the first row; "
            "combine it with --anchor_mode reference (the default)."
        )
    if anchor == "anchor":
        if recompute:
            raise ValueError(
                "--anchor_mode anchor requires --no_recompute_delta: the "
                "offset is the anchor's stored delta, which the Δ rewrite "
                "would set to 0 for every pair."
            )
    elif not recompute:
        raise ValueError(
            "--no_recompute_delta without --anchor_mode anchor selected the "
            "pre-September loader, which is archived (archive/dataset_old.py). "
            "Drop the flag, or use --anchor_mode anchor."
        )
    return dataset_new.RCEDataset, dataset_new.make_split_fn, dataset_new.ID_BITS
