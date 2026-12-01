#!/usr/bin/env bash
# Regenerate one figure or table from the saved results (no training, no GPU).
# Usage: bash scripts/reproduce.sh <target> [--compact]
#   figures: label_efficiency_full label_efficiency_half tsne_small tsne_large gap_vs_params training_loss
#   tables:  efficiency budget overflow benchmark calibration diagnostics ablation costs large_seeds
#            paired_full paired_half clustering_full clustering_half drawsd_full drawsd_half
#            acc_full_knn acc_full_linear_svm acc_full_rbf_svm acc_half_knn acc_half_linear_svm acc_half_rbf_svm
#            large_seeds_knn large_seeds_rbf_svm
#   all:     every figure and table
# Figures go to report/figures/, tables to outputs/results/tables/.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
target="${1:-}"
[ -n "$target" ] || { sed -n '2,10p' "$0"; exit 2; }
CONFIG=configs/study.json
if [ "${2:-}" = "--compact" ]; then CONFIG=configs/compact.json; fi
"$PY" -m mo433 --config "$CONFIG" analyze
case "$target" in
  all) "$PY" -m mo433 --config "$CONFIG" figures && "$PY" -m mo433 --config "$CONFIG" tables ;;
  label_efficiency_full|label_efficiency_half|tsne_small|tsne_large|gap_vs_params|training_loss)
    "$PY" -m mo433 --config "$CONFIG" figures --only "$target" ;;
  *) "$PY" -m mo433 --config "$CONFIG" tables --only "$target" ;;
esac
