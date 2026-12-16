#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
scratch=$(mktemp -d)
export MPLCONFIGDIR="$scratch/mpl"
trap 'rm -rf "$scratch"' EXIT
python -u panel.py "$scratch/panel.csv"
python -u refit.py "$scratch/panel.csv" "$scratch/forecasts.csv"
python -u summarize.py "$scratch/forecasts.csv"
python -u panel.py "$scratch/reconciled.csv" --reconcile
python -u availability_models.py "$scratch/panel.csv" "$scratch/reconciled.csv" "$scratch/gap.csv"
python -u evaluate_gaps.py "$scratch/forecasts.csv" "$scratch/gap.csv"
python -u panel.py "$scratch/full.csv" --full --histories "$scratch/histories.csv"
python -u main_study.py "$scratch/panel.csv" "$scratch/full.csv" "$scratch/main.pkl"
python -u evaluate_main.py "$scratch/main.pkl" "$scratch/full.csv"
python -u describe_sample.py "$scratch/panel.csv" "$scratch/full.csv"
python -u overlap_checks.py "$scratch/panel.csv" "$scratch/full.csv" "$scratch/checks.pkl"
python -u evaluate_checks.py "$scratch/main.pkl" "$scratch/checks.pkl" "$scratch/full.csv"
python -u sensitivity.py "$scratch/panel.csv" "$scratch/full.csv" "$scratch"
python -u review_checks.py "$scratch/main.pkl" "$scratch/full.csv"
python -u tree_limit.py "$scratch/panel.csv" "$scratch/full.csv"
python -u local_benchmark.py "$scratch/panel.csv" "$scratch/full.csv" "$scratch/local.pkl" "$scratch/histories.csv"
python -u evaluate_local.py "$scratch/local.pkl" "$scratch/main.pkl"
python -u replay_check.py
python -u svr_check.py
python -u dictionary.py
python -u rebuild.py
