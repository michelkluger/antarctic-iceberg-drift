#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
L="$O/untried_run.log"; echo "== untried $(date)" > "$L"
until grep -q "ALL DONE" "$O/head_run.log"; do sleep 30; done; echo "heading runs done, starting $(date +%H:%M)" >> "$L"
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls"
run() { local w=$1 n=$2; shift 2
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL fixfrom=${w}_ae_fine100 "$@" > "$O/xlogs/$n.log" 2>&1 ); echo "$n exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/$n.log" | cut -c1-120)" >> "$L"
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w $n ) >> "$L" 2>&1
  ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_mtc10_v4_past_gm ${n}_gm stays-put15_ae_past ) >> "$O/untried_pairs.txt" 2>&1; }
rm -f "$O/untried_pairs.txt"
( run A A_mtc10sz_past size; run A A_mtc10ice_past icefric; run A A_mtc10band_past banded ) &
( run B B_mtc10sz_past size; run B B_mtc10ice_past icefric ) &
wait; echo "ALL DONE $(date +%H:%M)" >> "$L"
