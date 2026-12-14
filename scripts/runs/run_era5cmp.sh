#!/usr/bin/env bash
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'
w=$1; R="$O/era5_cmp_$w.txt"; echo "ERA5 vs NCEP, window $w, started $(date)" > "$R"
FL="basis=fixed fixfrom=${w}_ae_fine100 isobath shalfric sisobath ground groundv allends starts=past twostate h30 trainfrom=1999"
for v in nowind ncep era5; do
  n=${w}_f99_${v}_past; X=""
  [ $v = ncep ] && X="wind wmodes=lead7,known"; [ $v = era5 ] && X="wind windsrc=era5 wmodes=lead7,known"
  echo "== $n $(date +%H:%M)" >> "$R"
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL $X > "$O/xlogs/$n.log" 2>&1 )
  grep -a -E "terms|^fit|^wind|Traceback|Error" "$O/xlogs/$n.log" | cut -c1-300 >> "$R"
done
( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w ${w}_f99_nowind_past ${w}_f99_ncep_past_lead7 ${w}_f99_era5_past_lead7 ${w}_f99_ncep_past ${w}_f99_era5_past ) >> "$R" 2>&1
echo "DONE $(date)" >> "$R"
