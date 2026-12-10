# RCE — configuration, CLI and output reference

Moved out of `README.md` on 30 Oct 2026; the README keeps the quick start and the main cases.
See also `README_ABLATIONS.md` (ablation families -> flags).

## Configuration

A run's config is assembled in this order (later wins):

```
configs/config_fixed.yaml
  < arm overlay          auto, from the arm code  (encoder, fusion, loss) -> section of overlays.yaml
  < --config A B …       sections of overlays.yaml / advanced.yaml or yaml files, in the order given
  < encoder preset       --encoder_type papagei | resnet24 | tang   (utils.ENCODER_PRESETS)
  < depth preset         --resnet_depth deep | shallow              (utils.DEPTH_PRESETS)
  < typed CLI flags      only flags actually typed; routed to section.key (table below)
  < loss-mode lambdas    per --loss_modes, only for lambdas neither typed nor overlaid
```

Arm codes: `R1c` = R1 + concat, `R2c_orig` = R2_stage + concat, `PG6c` = papagei + R6_stage + concat,
`TG1c` = tang + R1 + concat, … The auto overlay is `R1` for R1c/R1u/R1x, `R2_orig` for
R2a/R2u/R2x_orig, `R2c_orig` for R2c_orig; other arms log "NO TUNED OVERLAY" and use the base.

`--config` accepts section names (`R2c_orig dist`), the historical file spellings
(`config_R2c_orig.yaml`, an absolute `…/RCE/config_R2c_orig.yaml`) and real yaml files
(a file path always wins over a section name). `python main.py --list_configs` prints every
selectable section with its comment. Every run writes the assembled config to
`<out_dir>/config_resolved.yaml` and logs which sections were applied.

Overlay sections (`configs/overlays.yaml`):

| section | sets | used for |
|---|---|---|
| `R1` | tuned R1 encoder (base 64, 1 block/stage, k5, stem 9, embed 128), AdamW + cosine_warm, `loss.staged: null` | R1c / R1u / R1x arms (auto) |
| `R2_orig` | R1 encoder + R2_stage schedule (τ 2, SGD 0.01 cosine_warm → 1.5e-3 plateau, epochs 0.8/0.2) | R2a/R2u/R2x_orig arms (auto) |
| `R2c_orig` | `R2_orig` + 2 blocks/stage, k3, encoder_dropout 0, stage-1 cosine_rnc, grad_clip 0 | every A147 / PC run (`--config config_R2c_orig.yaml`) |
| `dist`, `dist_w20` | frozen-KDE Dist term, bins (`dist_w20`: 20 mmHg bins) | Dist arms |
| `clip1` (alias `ranksim_fixed`) | `optim.grad_clip: 1.0` | ConR / RankSim with clipping |
| `ranksim_joint` | `optim.grad_clip: 0` | joint RankSim / ConR arms (R9c, R10c, combos) |
| `encdrop0` | `arch.encoder_dropout: 0.0` | u-fusion full-FT arms |
| `mm3`, `mm4` | `arch.in_channels: 3 / 4` | multimodal `--modalities` with 3 / 4 channels |
| `train_shuffle` | `data.train_sampler: shuffle` | plain shuffled batches instead of subject-IID |

Advanced presets (`configs/advanced.yaml`); each is also a flag in the "advanced options"
group of `--help`:

| preset | keys | flag | when |
|---|---|---|---|
| `pulse_downsample_50` | `data.downsample_pulse: 50` | `--downsample_pulse 50` | on-the-fly PulseDB downsampling; the ds50 store is the normal route |
| `baseline_mean` / `baseline_first` | `data.baseline_select` | `--baseline_select mean|first` | alternative baseline row per subject |
| `stage_grace_2` | `optim.stage_patience_grace: 2` | `--stage_patience_grace 2` | hold early stopping for the first epochs of a stage |

The former `legacy_delta`, `legacy_arm_*` and `legacy_arch_*` presets are archived in
`archive/advanced_legacy_presets.yaml` (no final result uses them); the pre-September loader
they needed is `archive/dataset_old.py`.

## CLI reference (`python main.py …`)

Route = where a typed flag lands in the config (`section.key`); flags without a route are
read directly by `main.py`.

**Config plumbing**
`--fixed_config` (base yaml, default `configs/config_fixed.yaml`) · `--config SEC|FILE …` ·
`--list_configs`

**Run identity and data**

| flag | route | meaning |
|---|---|---|
| `--source_dataset`, `--source_prepr_mode` | — | pretraining cohort and store (`pulseDB downsampled_50_per_subj`, `vitalDB vitaldb_znorm_subj_padded_aligned`, `aurora_lab_reduced …`) |
| `--source_subjects IDS.npy` | — | pretraining only: keep only these raw source subject ids (the `<split>_subject` encoding of `export_rce_rows.py`, e.g. under `all_splits/seed_42/pulseDB_subjects/`) in train / val / test, after the usual split; unset = the full source (PulseDB source-size sweep) |
| `--source_split SPLIT.npz` | — | pretraining only: re-assign the source rows to train / val / test by their subject's part in a saved rows split (`export_rce_rows.py` `.npz`, e.g. `all_splits/seed_42/pulseDB_vitaltrainval/pulseDB_10s.npz`), after the usual split and before `--source_subjects`; unset = the drawn split (PulseDB split A, 31 Oct 2026) |
| `--target_datasets …`, `--target_prepr_mode` | — | transfer cohorts |
| `--stage pretraining|transfer` | runtime.stage | `transfer` loads `<out_dir>/a_pretraining/best.pt` and never re-pretrains |
| `--init_from CKPT` | — | checkpoint to transfer from instead of `<out_dir>/a_pretraining/best.pt` |
| `--stage1_target COHORT`, `--stage1_mode MODE`, `--skip_zeroshot` | — | two-stage transfer (README.md, Running) |
| `--window_root ROOT`, `--{vital,pulse,aurora}_window_segments` | — | 10 s windows instead of 3-peak templates; needs `--input_length 1250` |
| `--modalities ppg vpg apg integral …` | data.modalities | input channels; >1 channel needs `--config mm3|mm4` |
| `--target_modalities …` | — | input channels of the transfer cohorts when they differ from the source's (e.g. `--modalities abp --target_modalities ppg`: vitalDB ABP source, PPG targets); same channel count; unset = `--modalities` |
| `--input_length N` | arch.input_length | 500 (3-peak, vitalDB/pulseDB/aurora stores) or 1250 (10 s) |
| `--remove_bp_outliers` | data.remove_bp_outliers | drop rows outside SBP 60–220 / DBP 30–130 before baseline selection and split |
| `--exclude_baseline_rows none|train|all` | data.exclude_baseline_rows | drop each subject's baseline template from the event rows |
| `--anchor_mode reference|anchor` | data.anchor_mode | baseline row by reference BP (default) or first row with its Δ fed as offset (needs `--no_recompute_delta`) |
| `--out_dir DIR`, `--seed N`, `--n_seeds N`, `--gpu_device G`, `--num_workers N`, `--resume`, `--save_best_resume` | runtime.* | `--n_seeds` repeats the run under `seed_<s>/`; `--resume` continues each phase from `last_<phase>.pt`; `--save_best_resume` (off by default) also writes `best_resume_<phase>.pt` at each phase's best epoch (weights, optimizer, scheduler, lr, RNG, early-stop state, history) and stores the final phase's in `best.pt["resume"]` |

**Optimisation** (optim.*)
`--epochs --patience --batch_size --lr --weight_decay --optimizer adamw|sgd --momentum --nesterov
--scheduler none|cosine|cosine_warm|cosine_rnc|plateau --warmup_epochs --t_0 --t_mult
--lr_patience --lr_factor --lr_decay_rate`; staged recipes: `--stage_epochs E1 E2`
(ints or fractions of `--epochs`), `--stage_patience P1 P2`, `--stage_batch_size`,
`--stage1_lr --stage2_lr --stage1_optimizer --stage2_optimizer --stage1_scheduler --stage2_scheduler`;
transfers: `--transfer_epochs` (absolute, or fraction of `--epochs`; default 0.5), `--transfer_patience`.

**Architecture** (arch.*)
`--encoder_type resnet|resnet24|papagei|tang --resnet_depth deep|shallow --embed_dim --fc_hidden
--head_type fc|moe --moe_experts --head_dropout` (→ arch.dropout) `--fusion SPEC --stage2_fusion SPEC`
(`concat | subtract | attention | cross_attention | u:<spec>` such as `u:z_e+z_b`, `u:dz+diff.std`,
`ul:z_e+z_b+sbp_b+dbp_b` with the baseline row's own SBP / DBP as head inputs; see `archive/fusions.md`);
ResNet/PaPaGei trunk: `--base_channels --blocks_per_stage … --n_stages --stem_kernel
--papagei_block_dropout --no_papagei_halving --no_papagei_skip --papagei_preact0 --final_bn_relu --conv_bias`;
transformer (`tang`): `--d_model --depth --n_heads --mlp_ratio --patch_size --patch_stride --attn_dropout
--transformer_pool cls|mean|attention --pos_encoding --token_proj BOOL --pool_in_head --cls_token BOOL
--norm_first BOOL --final_norm_affine BOOL --tang_init BOOL`; recon modes: `--recon_baseline`.

**Loss** (loss.*)
`--loss_modes LABEL` (`R1`, `R2_stage`, `R6_stage`, `R6_stage_dec`, `R9`, `R10`, `R11_stage`, …
+ suffix `_lds|_focal|_bmc|_macro`; registry in `training/losses.py`; `R6_stage_dec` = R6_stage
with reconstruction kept in stage 2 and the decoder trainable there under full mode, encoder
frozen), `--tau`, `--rnc_views 1|2`, `--rnc_channels`, `--rnc_warmup_epochs N
--rnc_warmup_select_from M` (R6_stage stage 1 and joint R6, full mode), `--ranksim_warmup_epochs`,
`--lambda_rnc --lambda_dist --lambda_recon --lambda_ranksim --lambda_conr --lambda_sicl`,
`--ranksim_lambda_val --ranksim_sim cosine|l2 --ranksim_center`, `--conr_w --conr_e`,
`--sicl_tau --sicl_beta`, `--dist_kde_path`, `--bin_lo --bin_hi`, `--lds_reweight --lds_max_weight`,
view augmentation `--view_jitter_sigma --view_wander_sigma --view_crop_max`,
`--log_strata_losses` (diagnostics), `--strata_select` (select epochs on the macro mean over
|ΔSBP| strata), `--target delta|abs` (abs: train on the row's own SBP/DBP instead of ΔSBP/ΔDBP,
10 s windows only; predictions are stored and scored on the Δ scale), `--stage_limit N` (advanced).

**Transfer and PEFT**
`--transfer_modes zeroshot lp full lp_gradual_ft auto_rgn_ft adapter lora`;
adapter: `--adapter_bottleneck --adapter_dropout --adapter_last_n_blocks --adapter_lr --adapter_train_bn_stats`;
LoRA: `--lora_r --lora_alpha --lora_dropout --lora_lr --lora_target linears|qv|qv_only --lora_train_bn_stats`;
`--head_lr`.

**Advanced** (presets in `configs/advanced.yaml`)
`--prepr_mode --downsample_pulse --source_holdout --target_holdout --recompute_delta/--no_recompute_delta (the latter only with --anchor_mode anchor)
--baseline_select --stage_patience_grace --stage_limit`.

## Outputs

```
<out_dir>/                                       = results/<case>/seed_<s>/
├── run.log, config_resolved.yaml, results.json, split_diagnostics.pdf
├── a_pretraining/     best.pt  last_<phase>.pt  history.json  summary.json  {train,val,test}_predictions.npz
├── b_transfer/<cohort>/<mode>[ _non_iid]/        same files per direct transfer
├── c_transfer/<stage1>/<mode>/                   stage-1 models (two-stage)
│              <stage1>/<cohort>/<mode>/          stage-2 models, and zeroshot_<mode>/
└── seed_<s>/ …, seeds_summary.json               with --n_seeds
```

`history.json` holds one row per epoch (losses, val MAE, strata metrics, lr);
`summary.json` the pooled test metrics, per-channel skills and the train baselines;
`*_predictions.npz` the row-level predictions (`preds`, `targets`, `uids`, `subjs`,
`dataset_ids`, `train_target_mean/median`, `target_cols`). `best.pt["cfg"]` is the full config
of the run, and the only complete record for runs made before `config_resolved.yaml` existed.
`results.json` keeps `best_val_loss` / `best_val_mae` per phase; a phase skipped by
`--resume` (already complete) reports them as `nan`, its test metrics are unchanged.
