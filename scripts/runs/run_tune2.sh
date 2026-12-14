#!/usr/bin/env bash
# Round 2: break-free rate alone (pre-registered in notes/experiments-log.md). Grid mode: one process per group of settings, 90 d from the 1-y paths.
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'; L="$O/tune2_run.log"
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls hdur batch jax step=30 days=365 hz=90 fscl=1 dscl=1"
g() { local w=$1 hs=$2 tag=$3; ( cd "$S" && "$PY" -u experiments.py ../out/forces ${w}_t2_@_d365 win=$w $FL hzsl=$hs fixfrom=${w}_ae_fine100 reuse=${w}_mtc10_v4_past > "$O/xlogs/${w}_t2_$tag.log" 2>&1 ); echo "$w $hs exit $? $(date +%H:%M)" >> "$L"; }
echo "== start $(date +%H:%M)" > "$L"
g A 1.0,0.3 a & g A 0.2,0.1 b & wait
echo "A DONE $(date +%H:%M)" >> "$L"
