#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
# 1-year check of the stuck-age fix, after the A 365-day run ends: SFI mtc10h vs 2b vs trees+ (A and B)
L="$O/long2_run.log"; echo "== long2 $(date)" > "$L"
UV='uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch --with xarray --with netCDF4 python'
until grep -q '"err_km"' "$O/xlogs/A_mtc10h_d365_past.log" 2>/dev/null; do sleep 60; done; sleep 20
( cd "$S" && "$PY" -I point_swap.py ../out/forces A A_mtc10h_d365_past ) >> "$L" 2>&1
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls hdur"
( cd "$S" && "$PY" -u experiments.py ../out/forces B_mtc10h_d365_past win=B $FL fixfrom=B_ae_fine100 reuse=B_mtc10_v4_past days=365 step=30 > "$O/xlogs/B_mtc10h_d365_past.log" 2>&1 )
echo "B365 exit $? $(date +%H:%M)" >> "$L"
( cd "$S" && "$PY" -I point_swap.py ../out/forces B B_mtc10h_d365_past ) >> "$L" 2>&1
for w in A B; do ( cd "$S" && $UV models_compare.py ../out/forces $w past plus hist cloud only=trees days=365 step=30 2>&1 | grep -v -i "warn\|clim = " ) >> "$L" 2>&1
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w stays-put30_ae_past_d365 mc_trees_past_d365 mc_treesplushist_past_d365 ${w}_full_nowind_d365_past_gm ${w}_mtc10h_d365_past_gm ) > "$O/hz3_${w}_365.txt" 2>&1
  echo "eval $w 365 exit $?" >> "$L"; done
echo "LONG2 DONE $(date)" >> "$L"
