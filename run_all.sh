#!/bin/bash
# Reproduces every result of the abstract from the tracking data and the phase table (paths in .env).
# Runtimes on 20 cores: prepare 4 min, templates 15 min, decomposition 1 h, HMM features 15 min, HMM fit ~4 h,
# HMM scoring ~1.5 h, the rest a few minutes.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export OMP_NUM_THREADS=1  # the scripts parallelise over processes
mkdir -p logs

$PY -m scripts.prepare                        > logs/prepare.log 2>&1
$PY -m scripts.label_lineup                   > logs/label_lineup.log 2>&1
$PY -m scripts.templates                      > logs/templates.log 2>&1
$PY -m scripts.decomposition                  > logs/decomposition.log 2>&1
$PY -m scripts.marking features               > logs/marking_features.log 2>&1
$PY -m scripts.marking fit --iters 20         > logs/marking_fit.log 2>&1
$PY -m scripts.marking score                  > logs/marking_score.log 2>&1
$PY -m scripts.marking_checks                 > logs/marking_checks.log 2>&1
$PY -m scripts.instability                    > logs/instability.log 2>&1
$PY -m scripts.coach_changes                  > logs/coach_changes.log 2>&1
$PY -m scripts.figures                        > logs/figures.log 2>&1
echo "done: results/tables, results/figures"
