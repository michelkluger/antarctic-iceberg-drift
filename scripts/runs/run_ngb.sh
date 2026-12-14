#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"; L="$O/moreml_run.log"
UV='uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch --with xarray --with netCDF4 --with lightgbm --with xgboost --with catboost --with ngboost python'
for w in A C; do ( cd "$S" && $UV models_compare.py ../out/forces $w past plus hist cloud "only=ngboost" days=30 2>&1 | grep -v -i "warn\|clim = " ) >> "$L" 2>&1; echo "ml $w ngboost 30 (every 3rd day) exit $? $(date +%H:%M)" >> "$L"; done
