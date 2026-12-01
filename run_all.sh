#!/bin/bash
# Reproduces every table and figure of the paper from the tracking data and the phase table (paths in .env).
# Runtimes on 20 cores (about 2.5 h in total): cut_breaks 5 min, prepare 4 min, decomposition 35 min, HMM features
# 4 min, HMM fit 80 min, the rest a few minutes each.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export OMP_NUM_THREADS=1  # the scripts parallelise over processes
mkdir -p logs

# Tables (results/tables)
$PY -m scripts.cut_breaks                     > logs/cut_breaks.log 2>&1
$PY -m scripts.prepare                        > logs/prepare.log 2>&1
$PY -m scripts.label_lineup                   > logs/label_lineup.log 2>&1
$PY -m scripts.templates                      > logs/templates.log 2>&1
$PY -m scripts.efpi                           > logs/efpi.log 2>&1
$PY -m scripts.decomposition                  > logs/decomposition.log 2>&1
$PY -m scripts.decomposition_ci               > logs/decomposition_ci.log 2>&1
$PY -m scripts.marking features               > logs/marking_features.log 2>&1
$PY -m scripts.marking fit --iters 20         > logs/marking_fit.log 2>&1
$PY -m scripts.marking score                  > logs/marking_score.log 2>&1
$PY -m scripts.marking_checks                 > logs/marking_checks.log 2>&1
$PY -m scripts.instability                    > logs/instability.log 2>&1
$PY -m scripts.coach_changes                  > logs/coach_changes.log 2>&1

# Figures (results/figures)
$PY -m scripts.label_shape_figure             > logs/fig_label_shape.log 2>&1     # Figure 1
$PY -m scripts.shape_figure                   > logs/fig_shape.log 2>&1           # Figure 2
$PY -m scripts.decomposition_figure           > logs/fig_decomposition.log 2>&1   # Figure 3
$PY -m scripts.figures                        > logs/figures.log 2>&1             # Figures 4-6
$PY -m scripts.templates_figure               > logs/fig_templates.log 2>&1       # Figure A.1
echo "done: results/tables, results/figures"
