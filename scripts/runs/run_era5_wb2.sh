#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; L="$D/out/forces/era5_fetch.log"
echo "== WeatherBench2 route $(date)" >> "$L"
( cd "$D" && uv run --no-project --python 3.13 --with xarray --with zarr --with gcsfs --with dask --with numpy --with pandas python -I scripts/fetch_era5_wb2.py raw 1999 2017 >> "$L" 2>&1 )
n=$(ls $D/raw/wind/era5_*.npz 2>/dev/null | wc -l); [ "$n" -ge 19 ] || { echo "STOP: only $n years" >> "$L"; exit 1; }
bash 'C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/run_era5cmp.sh' A & bash 'C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/run_era5cmp.sh' B & wait
echo "PIPELINE DONE $(date)" >> "$L"
