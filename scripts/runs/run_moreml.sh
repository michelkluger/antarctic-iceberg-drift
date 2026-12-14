#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
L="$O/moreml_run.log"; echo "== more ML $(date)" > "$L"
UV='uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch --with xarray --with netCDF4 --with lightgbm --with xgboost --with catboost --with ngboost python'
ml() {  # win family days
  ( cd "$S" && $UV models_compare.py ../out/forces $1 past plus hist cloud "only=$2" days=$3 2>&1 | grep -v -i "warn\|clim = " ) >> "$L" 2>&1; echo "ml $1 $2 $3 exit $? $(date +%H:%M)" >> "$L"; }
( for N in 30 7 90; do for f in lgbm xgb catboost ngboost gp; do ml A $f $N; done; done; echo "Q1 DONE" >> "$L" ) &
( ml A gru 30; ml C gru 30; ml A gru 7; ml A gru 90; echo "Q2 DONE" >> "$L" ) &
( for f in lgbm xgb catboost ngboost gp; do ml C $f 30; done; echo "Q3 DONE" >> "$L" ) &
wait
( cd "$S" && "$PY" -I select_best.py ../out/forces choice_more.json ) >> "$L" 2>&1
for w in A C; do
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w stays-put15_ae_past mc_treesplushist_past mc_lgbmplushist_past mc_xgbplushist_past mc_catboostplushist_past mc_ngboostplushist_past mc_gpplushist_past mc_gruplushist_past ${w}_mtc10_v4_past_gm ) > "$O/moreml_$w.txt" 2>&1
done
echo "ALL DONE $(date +%H:%M)" >> "$L"
