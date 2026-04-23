#!/bin/bash
# Run everything end to end: tokenizer, all training runs, and figure generation.
#
# Usage:
#   bash run_all.sh              full pipeline
#   bash run_all.sh quick        baseline only (skip sweep and ablation)
#   bash run_all.sh figures      figures only (assumes checkpoints already exist)
set -e

MODE=${1:-full}
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
export PYTHONPATH="$HERE:${PYTHONPATH:-}"

echo "=== HW3 Tiny Transformer pipeline ==="
echo "Mode: $MODE"
echo "Working directory: $HERE"

train_tokenizer() {
    echo "--- Step 1: train BPE tokenizer (vocab <= 500) ---"
    python -m src.tokenizer
}

train_baseline() {
    echo "--- Step 2: train baseline model ---"
    python -m experiments.run_baseline
}

train_ablation() {
    echo "--- Step 3: train positional encoding ablation ---"
    python -m experiments.ablation_no_posenc
}

train_sweep() {
    echo "--- Step 4: hyperparameter sweep ---"
    python -m experiments.sweep_hparams
}

build_figures() {
    echo "--- Step 5: regenerate the four report figures ---"
    python - <<'PY'
from pathlib import Path
from src.visualize import (
    plot_report_fig1,
    plot_report_fig2,
    plot_report_fig3,
    plot_report_fig4,
)
from src.analysis import profile_step, memory_footprint
from src.evaluate import load_history

print(plot_report_fig1())
print(plot_report_fig2())

if (Path('checkpoints') / 'no_posenc' / 'history.json').exists():
    print(plot_report_fig3())
else:
    print("Skipping fig 3 (no_posenc run not found)")

prof = profile_step('baseline', iters=20)
mem = memory_footprint('baseline')
print(plot_report_fig4(prof, mem))

print("\nFinal validation metrics:")
runs = ['baseline', 'no_posenc', 'lr_1e4', 'lr_1e3', 'dmodel_64', 'seqlen_32', 'seqlen_128']
for run in runs:
    path = Path('checkpoints') / run / 'history.json'
    if path.exists():
        h = load_history(run)
        print(f"  {run:14s} val_loss={h['val_loss_epoch'][-1]:.4f}  PPL={h['val_ppl_epoch'][-1]:.2f}")
PY
}

case "$MODE" in
    full)
        train_tokenizer
        train_baseline
        train_ablation
        train_sweep
        build_figures
        ;;
    quick)
        train_tokenizer
        train_baseline
        build_figures
        ;;
    figures)
        build_figures
        ;;
    *)
        echo "Unknown mode: $MODE (use full, quick, or figures)"
        exit 1
        ;;
esac

echo "=== Done. Figures in figures/  Checkpoints in checkpoints/ ==="
