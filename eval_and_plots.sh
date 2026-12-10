#!/usr/bin/env bash
# RCE — evaluation and plots of finished runs.
#
#   bash eval_and_plots.sh <out_dir> [<out_dir> ...]     # one or more run dirs (…/<case>/seed_<s>)
#   NBOOT=200 bash eval_and_plots.sh <out_dir>           # fewer bootstrap draws for the report
#
# Per run: report_after_run (report.json, stratified LaTeX table,
# Bland-Altman pdfs), compare_ft (paired per-row comparison of the fine-tuning modes) and, when the run
# has aurora_amb transfers, daytime_analysis (MAE by time of day). Outputs land inside the run dir.
set -euo pipefail
MO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NBOOT=${NBOOT:-1000}
export MPLBACKEND=Agg PYTHONPATH=$MO/src${PYTHONPATH:+:$PYTHONPATH}

[ $# -ge 1 ] || { sed -n 2,12p "$0"; exit 1; }

for run in "$@"; do
  run=$(cd "$run" && pwd)
  echo "=================== $run"
  python -m rce.plots.report_after_run "$run" --baseline_stat both --n_boot "$NBOOT"
  for tdir in "$run"/b_transfer "$run"/c_transfer/*/; do
    [ -d "$tdir" ] || continue
    python -m rce.plots.compare_ft "$tdir" --references full || echo "compare_ft skipped: $tdir"
  done
  if [ -d "$run/b_transfer/aurora_amb" ]; then
    python -m rce.plots.daytime_analysis "$run/b_transfer/aurora_amb" --modes full lp zeroshot
  fi
done
