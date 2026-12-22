#!/usr/bin/env bash
# Forecast with frozen fits: run.sh OUTDIR WIN NAME DAYS MAP COEF flags...   (needs SFI= a Stochastic Force Inference checkout, PY= python with jax)
export PYTHONIOENCODING=utf-8 PYTHONPATH="${SFI:?}"; O=$1 w=$2 n=$3 d=$4 mp=$5 co=$6; shift 6
cd "$(dirname "$0")/.." && "${PY:?}" -u experiments.py $O $n win=$w basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls batch jax bch=100 fixfrom=$mp reuse=$co days=$d "$@" > $O/logs/r_$n.log 2>&1 && echo "ok $n $(grep -aoE '"(err_km|median_all_km)"[^,]*' $O/logs/r_$n.log | head -2 | tr '\n' ' ')" || { echo "FAIL $n"; tail -n 4 $O/logs/r_$n.log; }
