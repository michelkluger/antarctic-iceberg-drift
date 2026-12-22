#!/usr/bin/env bash
# usage: stage2.sh WIN TAG [days...]
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
cd C:/Users/miche/iceberg-drift/scripts; w=$1; t=$2; shift 2; L=C:/Users/miche/iceberg-drift/out/forces/stopgo/logs
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls batch jax bch=100"
C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python -u experiments.py C:/Users/miche/iceberg-drift/out/forces/stopgo ${w}_m_$t win=$w $FL fixfrom=${w}_$t days=30 > $L/s2_${w}_$t.log 2>&1 || echo "FAIL $w $t"
for d in "$@"; do C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python -u experiments.py C:/Users/miche/iceberg-drift/out/forces/stopgo ${w}_m_${t}_d$d win=$w $FL fixfrom=${w}_$t reuse=${w}_m_$t days=$d > $L/s2_${w}_${t}_d$d.log 2>&1 || echo "FAIL $w $t $d"; done
grep -a '"err_km"' $L/s2_${w}_$t.log | cut -c1-200
