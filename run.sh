#!/bin/sh
# usage: run.sh <Big Data Bowl 2027 parquet folder> <pair table parquet> [python]
set -e
cd "$(dirname "$0")"; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; PY=${3:-python}
for s in engine forecast couple robust use display; do "$PY" -W ignore $s.py "$1" "$2"; done
"$PY" -W ignore gate.py
