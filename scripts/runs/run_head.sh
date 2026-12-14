#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
L="$O/head_run.log"; echo "== head $(date)" > "$L"
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls"
run() { local w=$1 n=$2; shift 2
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL fixfrom=${w}_ae_fine100 "$@" > "$O/xlogs/$n.log" 2>&1 ); echo "$n exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/$n.log" | cut -c1-120)" >> "$L"
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w $n ) >> "$L" 2>&1; }
chain() { local w=$1
  [ $w = B ] && run B B_mtc10_v4_d90_past days=90 reuse=B_mtc10_v4_past
  run $w ${w}_mtc10hd_past head=30
  run $w ${w}_mtc10hd_d7_past head=30 days=7 reuse=${w}_mtc10hd_past
  run $w ${w}_mtc10hd_d90_past head=30 days=90 reuse=${w}_mtc10hd_past
  for d in _d7 "" _d90; do
    ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_mtc10_v4${d}_past_gm ${w}_mtc10hd${d}_past_gm stays-put15_ae_past${d} ) >> "$O/head_pairs_$w.txt" 2>&1; done
  echo "CHAIN $w DONE $(date +%H:%M)" >> "$L"; }
rm -f "$O/head_pairs_A.txt" "$O/head_pairs_B.txt"
chain A & chain B & wait
echo "ALL DONE $(date +%H:%M)" >> "$L"
