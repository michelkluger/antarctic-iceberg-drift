#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"; L="$O/moreml2_run.log"; echo "== ML 7/90 rerun $(date)" > "$L"
UV='uv run --offline --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch --with xarray --with netCDF4 --with lightgbm --with xgboost --with catboost --with ngboost python'
for N in 7 90; do for f in lgbm xgb catboost; do
  ( cd "$S" && $UV models_compare.py ../out/forces A past plus hist cloud "only=$f" days=$N 2>&1 | grep -v -i "warn\|clim = " ) >> "$L" 2>&1
  echo "ml A $f $N done $(date +%H:%M): $(ls $O/detail_x_A_mc_${f}plushist_past_d$N.npz 2>&1 | tail -1)" >> "$L"; done; done
( cd "$S" && 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python' -I select_best.py ../out/forces choice_more.json ) >> "$L" 2>&1; echo "ALL DONE $(date +%H:%M)" >> "$L"
