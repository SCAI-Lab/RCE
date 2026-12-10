"""Shared helpers: the A147 reference command line and config assembly without data."""

from rce import main

A147 = (
    "--source_dataset pulseDB --source_prepr_mode downsampled_50_per_subj --fusion concat "
    "--config config_R2c_orig.yaml --stage_epochs 50 30 --stage_patience 50 15 --stage1_lr 0.05 "
    "--lr_patience 3 --weight_decay 1e-4 --batch_size 128 --num_workers 8 --remove_bp_outliers "
    "--stage1_scheduler cosine_rnc --stage2_scheduler none --epochs 50 --embed_dim 128 "
    "--target_datasets aurora_lab aurora_amb --stage pretraining --resnet_depth shallow "
    "--encoder_type papagei --no_papagei_halving --no_papagei_skip --papagei_preact0 "
    "--stem_kernel 3 --final_bn_relu --input_length 500"
).split()

ARMS = {
    "R1c": A147 + ["--loss_modes", "R1"],
    "R2c_2v": A147 + ["--loss_modes", "R2_stage", "--rnc_views", "2", "--stage_epochs", "10", "30"],
    "R6c": A147 + ["--loss_modes", "R6_stage", "--rnc_warmup_epochs", "20"],
    "R9_joint": A147
    + ["--config", "config_R2c_orig.yaml", "config_ranksim_joint.yaml", "--loss_modes", "R9"],
    "R1u": ["--encoder_type", "resnet", "--fusion", "u:z_e+z_b", "--loss_modes", "R1"]
    + ["--source_dataset", "vitalDB"],
    "R2x": ["--encoder_type", "resnet", "--fusion", "cross_attention", "--loss_modes", "R2_stage"]
    + ["--source_dataset", "vitalDB"],
}


def assembled_args(argv):
    """Parse `argv` as main.py would and return the prepared args (cfg on args.cfg).

    No dataset is opened: prepare_args only assembles the config and binds the loader class.
    """
    parser = main.build_parser()
    args, explicit = main.parse_with_explicit(parser, argv)
    return main.prepare_args(args, explicit)


def model_cfg(argv):
    """The config of `argv` with the two keys a real run fills from the data."""
    args = assembled_args(argv)
    loss_mode = args.loss_modes if isinstance(args.loss_modes, str) else args.loss_modes[0]
    main._apply_loss_mode(args, loss_mode)  # pylint: disable=protected-access  # under test
    cfg = args.cfg
    cfg["data"]["target_cols"] = ["delta_sbp", "delta_dbp"]
    cfg["loss"]["rank_channel"] = 0
    return cfg
