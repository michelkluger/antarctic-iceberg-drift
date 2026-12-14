#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
UV='uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch --with xarray --with netCDF4 python'; L="$O/fair_run.log"
sleep 5; ( cd "$S" && $UV models_compare.py ../out/forces A past plus cloud "only=torch net" days=30 2>&1 | grep -v -i "warn\|clim = " ) >> "$L" 2>&1; echo "ml A torch net 30 (rerun, capped) exit $? $(date +%H:%M)" >> "$L"
