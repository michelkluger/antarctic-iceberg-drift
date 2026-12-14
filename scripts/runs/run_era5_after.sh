#!/usr/bin/env bash
# after all ERA5 years arrive: unstick finished downloads, join files, run the full-training wind comparison, then sleep the PC
D='C:/Users/miche/iceberg-drift'; S="$D/raw/wind_staging"; L="$D/out/forces/era5_after.log"; O="$D/out/forces"
K() { powershell -NoProfile -ExecutionPolicy Bypass -File 'C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/kill_hung.ps1' "$1" >> "$L" 2>&1; }
echo "== after-script $(date)" >> "$L"
t98=0; t26=0
while :; do
  [ -f "$S/era5_1998.npz" ] && { t98=$((t98+1)); [ $t98 -eq 6 ] && K "fetch_era5_wb2.py raw 1978 1998"; }
  [ -f "$S/era5_2026.npz" ] && { t26=$((t26+1)); [ $t26 -eq 6 ] && K "fetch_era5_arco.py"; }
  arco_alive=$(ps -ef | grep -c "[f]etch_era5_arco")
  if grep -q "WB2 MORE DONE" "$O/era5_more.log" 2>/dev/null && [ "$arco_alive" -eq 0 ]; then
    [ -f "$S/era5_2026.npz" ] || echo "WARN: ARCO stopped before 2026 (see era5_arco.log); joining what arrived" >> "$L"
    break
  fi
  sleep 30
done
until grep -q "PIPELINE DONE\|STOP" "$O/era5_fetch.log"; do sleep 60; done      # 1999-only comparison still reads raw/wind
mv "$S"/era5_*.npz "$D/raw/wind/" 2>>"$L"
( cd "$D" && uv run --no-project --python 3.13 --with numpy python -I 'C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/check_wind.py' raw era5 ) >> "$L" 2>&1 || { echo "STOP: ERA5 files not contiguous" >> "$L"; touch "$O/AFTER_DONE"; exit 1; }
run() {   # window, variant
  w=$1; v=$2; n=${w}_full_${v}_past; X=""
  [ $v = ncep ] && X="wind wmodes=lead7,known"; [ $v = era5 ] && X="wind windsrc=era5 wmodes=lead7,known"
  ( cd "$D/scripts" && PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis' 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python' -u experiments.py ../out/forces $n win=$w \
      basis=fixed fixfrom=${w}_ae_fine100 isobath shalfric sisobath ground groundv allends starts=past twostate h30 $X > "$O/xlogs/$n.log" 2>&1 )
  echo "$n exit $? $(date +%H:%M)" >> "$L"
}
( for v in nowind ncep era5; do run A $v; done ) & ( for v in ncep era5 nowind; do run B $v; done ) & wait   # staggered: never two ERA5 loads at once
for w in A B; do
  ( cd "$D/scripts" && 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python' -I eval_blocks.py ../out/forces $w ${w}_full_nowind_past ${w}_full_ncep_past_lead7 ${w}_full_era5_past_lead7 ${w}_full_ncep_past ${w}_full_era5_past ) > "$O/era5_full_$w.txt" 2>&1
done
echo "AFTER DONE $(date)" >> "$L"; touch "$O/AFTER_DONE"
