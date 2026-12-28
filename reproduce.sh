#!/bin/sh
# usage: reproduce.sh <competition csv folder> <empty work folder> [python]
# csv -> parquet -> table of paired reps -> every number (out/) and figure (figures/) of WRITEUP.md, then gate.py.
set -e
[ $# -ge 2 ] || { sed -n 2,3p "$0"; exit 2; }
data=$(cd "$1" && pwd); mkdir -p "$2"; work=$(cd "$2" && pwd); PY=${3:-python}
cd "$(dirname "$0")"; mkdir -p figures out "$work/pairs"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$PY" prepare_data.py "$data" "$work/parquet"
"$PY" -W ignore coverage_duel.py "$work/parquet" "$work/pairs"
sh run.sh "$work/parquet" "$work/pairs/coverage_pairs.parquet" "$PY"
