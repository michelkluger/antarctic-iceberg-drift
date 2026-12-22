#!/usr/bin/env bash
# usage: rel.sh WIN TAG DAYS flags...
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
cd C:/Users/miche/iceberg-drift/scripts; w=$1; t=$2; d=$3; shift 3; sfx=""; [ "$d" != 30 ] && sfx="_d$d"
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls hdur batch jax bch=100"
C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python -u experiments.py C:/Users/miche/iceberg-drift/out/forces/stopgo ${w}_m_$t$sfx win=$w $FL fixfrom=${w}_${FX:-b1} reuse=${w}_m_${FX:-b1} days=$d "$@" > C:/Users/miche/iceberg-drift/out/forces/stopgo/logs/r_${w}_$t$sfx.log 2>&1 || echo "FAIL $w $t $d: $(tail -n 3 C:/Users/miche/iceberg-drift/out/forces/stopgo/logs/r_${w}_$t$sfx.log)"
echo "$w $t $d $(date +%H:%M)"; grep -aE "re-ground ratio|free/day by half" C:/Users/miche/iceberg-drift/out/forces/stopgo/logs/r_${w}_$t$sfx.log
