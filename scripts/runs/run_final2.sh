#!/usr/bin/env bash
# one job at a time: ERA5 2023-2026, gap check, 6 wind runs (A then B), scoring
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; L="$O/final_run.log"
echo "== final run 2 $(date)" > "$L"
( cd "$D" && uv run --no-project --python 3.13 --with numpy python -I 'C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/check_wind.py' raw era5 ) >> "$L" 2>&1 || { echo "STOP: ERA5 gaps" >> "$L"; touch "$O/FINAL_DONE"; exit 1; }
[ -f "$D/raw/wind/era5_2026.npz" ] || echo "WARN: no 2026 ERA5 file" >> "$L"
for w in A B; do for v in nowind ncep era5; do
  n=${w}_full_${v}_past; X=""
  [ $v = ncep ] && X="wind wmodes=lead7,known"; [ $v = era5 ] && X="wind windsrc=era5 wmodes=lead7,known"
  ( cd "$D/scripts" && PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis' 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python' -u experiments.py ../out/forces $n win=$w \
      basis=fixed fixfrom=${w}_ae_fine100 isobath shalfric sisobath ground groundv allends starts=past twostate h30 $X > "$O/xlogs/$n.log" 2>&1 )
  echo "$n exit $? $(date +%H:%M): $(grep -a -h '^wind \|"err_km"' "$O/xlogs/$n.log" | cut -c1-160 | tr '\n' ' ')" >> "$L"
done; done
for w in A B; do
  ( cd "$D/scripts" && 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python' -I eval_blocks.py ../out/forces $w ${w}_full_nowind_past ${w}_full_ncep_past_lead7 ${w}_full_era5_past_lead7 ${w}_full_ncep_past ${w}_full_era5_past ) > "$O/era5_full_$w.txt" 2>&1
  echo "eval $w exit $?" >> "$L"
done
( cd "$D" && uv run --no-project --python 3.13 --with xarray --with zarr --with gcsfs --with dask --with numpy --with pandas python -I scripts/fetch_era5_arco.py raw/wind 2026 2026 > "$O/era5_arco2026.log" 2>&1 )
echo "arco 2026 exit $? $(date +%H:%M)" >> "$L"; tail -2 "$O/era5_arco2026.log" >> "$L"
echo "FINAL DONE $(date)" >> "$L"; touch "$O/FINAL_DONE"
