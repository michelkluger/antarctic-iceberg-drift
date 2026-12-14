#!/usr/bin/env bash
# wait for the first fetch, retry missing years 2 at a time (CDS limits queued requests), then compare winds
D='C:/Users/miche/iceberg-drift'; L="$D/out/forces/era5_fetch.log"
while tasklist | grep -q "^python.exe" && ps -ef | grep -q "[f]etch_era5"; do sleep 30; done
for try in 1 2 3 4 5 6 7 8; do
  n=$(ls $D/raw/wind/era5_*.npz 2>/dev/null | wc -l); echo "try $try: $n of 19 years $(date +%H:%M)" >> "$L"
  [ "$n" -ge 19 ] && break
  ( cd "$D" && uv run --no-project --python 3.13 --with cdsapi --with netCDF4 --with numpy --with pandas python -I scripts/fetch_era5.py raw 1999 2017 2 >> "$L" 2>&1 )
  sleep 60
done
n=$(ls $D/raw/wind/era5_*.npz 2>/dev/null | wc -l); [ "$n" -ge 19 ] || { echo "STOP: only $n years" >> "$L"; exit 1; }
bash 'C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/run_era5cmp.sh' A & bash 'C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/run_era5cmp.sh' B & wait
echo "PIPELINE DONE $(date)" >> "$L"
