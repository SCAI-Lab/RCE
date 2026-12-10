#!/usr/bin/env bash
# RCE: the final models of the paper (PulseDB split A -> Aurora lab / Aurora amb).
#
#   bash run_main_cases.sh                             # RCE_10s and RCE_3peak, seed 42, GPU 0
#   SEED=43 GPU=1 CASES=RCE_10s bash run_main_cases.sh
#   DRY=1 bash run_main_cases.sh                       # print the commands, launch nothing
#
# DATA holds the prepared stores (README, "Datasets"): $DATA/ppg_3peak_segments (3-peak
# templates) and $DATA/ppg_10sec_segments (10 s windows). Each case runs the two steps of the
# paper: (1) joint Recon + RnC + Huber training for up to 30 epochs with full fine-tuning on
# the Aurora cohorts, (2) a copy of that run continued from its last epoch up to epoch 70 at
# the last learning rate, then zero-shot evaluation and full fine-tuning on the Aurora cohorts.
# Results: $OUT/<case>/seed_<SEED>/ (step 1) and $OUT/<case>_extended/seed_<SEED>/ (final).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GPU=${GPU:-0}
SEED=${SEED:-42}
DRY=${DRY:-0}
DATA=${DATA:-$REPO/data}
OUT=${OUT:-$REPO/results}
CASES=${CASES:-"RCE_10s RCE_3peak"}
SPLIT=${SPLIT:-$REPO/splits/pulseDB_splitA_subjects.npz}   # every VitalDB design subject in train/val
ROOT_CONFIG=$OUT/data_root.yaml                            # points data.root_dir at the template stores

# A147 backbone, paired input fused by concatenation, Recon + RnC + Huber trained jointly (R6),
# one view, RnC weight ramped over 20 epochs, checkpoint selected on the macro stratum MAE.
RCE="--source_dataset pulseDB --source_prepr_mode downsampled_50_per_subj --fusion concat \
  --config config_R2c_orig.yaml $ROOT_CONFIG --encoder_type papagei --resnet_depth shallow \
  --no_papagei_halving --no_papagei_skip --papagei_preact0 --stem_kernel 3 --final_bn_relu \
  --embed_dim 128 --stage_epochs 50 30 --stage_patience 10 15 --stage1_lr 0.05 --lr_patience 3 \
  --weight_decay 1e-4 --batch_size 128 --num_workers 8 --remove_bp_outliers \
  --stage1_scheduler cosine_rnc --stage2_scheduler none --loss_modes R6 --epochs 30 \
  --rnc_warmup_epochs 20 --rnc_warmup_select_from 10 --log_strata_losses --strata_select \
  --transfer_epochs 25 --source_split $SPLIT --target_datasets aurora_lab aurora_amb \
  --stage pretraining --resume --gpu_device $GPU --seed $SEED"
WINDOW_3PEAK="--input_length 500"
WINDOW_10S="--input_length 1250 --window_root $DATA/ppg_10sec_segments"

run() {
  echo "+ $*"
  if [ "$DRY" != 1 ]; then eval "$*"; fi
}

# run_case <name> <window flags...>
run_case() {
  local name=$1; shift
  local first=$OUT/$name/seed_$SEED final=$OUT/${name}_extended/seed_$SEED
  echo "== $name -> $final"
  run "cd $REPO && python main.py $RCE $* --transfer_modes full --out_dir $first"
  run "ARGS=\$(python $REPO/scripts/extend_run.py --src $first --dst $final --total_epochs 70 --from_last)"
  run "cd $REPO && python main.py $RCE $* --transfer_modes zeroshot --out_dir $final --scheduler none \$ARGS"
  run "cd $REPO && python main.py $RCE $* --transfer_modes full --out_dir $final"
}

if [ "$DRY" != 1 ]; then
  mkdir -p "$OUT"
  printf 'data:\n  root_dir: %s/\n' "$DATA/ppg_3peak_segments" > "$ROOT_CONFIG"
fi
for c in $CASES; do
  case $c in
    RCE_10s)   run_case RCE_10s   $WINDOW_10S ;;
    RCE_3peak) run_case RCE_3peak $WINDOW_3PEAK ;;
    *) echo "unknown case $c" >&2; exit 1 ;;
  esac
done
