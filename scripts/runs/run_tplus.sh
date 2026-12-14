#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
# trees+ (more inputs, wider grid) at every horizon; after the long run so at most two jobs run
L="$O/tplus_run.log"; echo "== trees+ $(date)" > "$L"
until [ -f "$O/LONG_DONE" ]; do sleep 60; done
for N in 30 7 90 365 1 3 14 60 180 730; do for w in A B; do
  [ $N = 30 ] && [ $w = A ] && [ -f "$O/detail_x_A_mc_treesplus_past.npz" ] && continue   # done by the smoke test
  st=15; [ $N -ge 365 ] && st=30
  ( cd "$S" && uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch --with xarray --with netCDF4 python models_compare.py ../out/forces $w past plus only=trees days=$N step=$st 2>&1 | grep -v -i warn ) >> "$L" 2>&1
  echo "trees+ $w $N exit $? $(date +%H:%M)" >> "$L"
done; done
echo "TPLUS DONE $(date)" >> "$L"; touch "$O/TPLUS_DONE"
# scoring, once both are done
until [ -f "$O/HDUR_DONE" ]; do sleep 60; done
for N in 1 3 7 14 30 60 90 180 365 730; do for w in A B; do
  d=""; [ $N = 30 ] || d="_d$N"; sp_=stays-put15_ae_past$d; [ $N -ge 365 ] && sp_=stays-put30_ae_past$d
  R="$sp_ mc_trees_past$d mc_treesplus_past$d ${w}_full_nowind${d}_past_gm"
  for x in ${w}_mtc10_v4${d}_past_gm ${w}_mtc10h${d}_past_gm; do [ -f "$O/detail_x_${w}_$x.npz" ] && R="$R $x"; done
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w $R ) > "$O/hz2_${w}_$N.txt" 2>&1
  echo "eval $w $N exit $?" >> "$L"
done; done
echo "ALL DONE $(date)" >> "$L"; touch "$O/HZ2_DONE"
