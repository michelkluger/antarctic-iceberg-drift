#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
# exploratory hybrid (not pre-registered): trees+ with SFI's own 30-day forecast as an input; A and C in parallel
L="$O/hyb_run.log"; echo "== hyb $(date)" > "$L"; UV='uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch --with xarray --with netCDF4 python'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls"
one() { w=$1
  ( cd "$S" && "$PY" -u experiments.py ../out/forces ${w}_mtc10_tp win=$w $FL fixfrom=${w}_ae_fine100 reuse=${w}_mtc10_v4_past days=30 trainpred tpstep=5 > "$O/xlogs/${w}_mtc10_tp.log" 2>&1 ); echo "$w trainpred exit $? $(date +%H:%M)" >> "$L"
  ( cd "$S" && $UV models_compare.py ../out/forces $w past plus hist cloud only=trees sfi=${w}_mtc10_tp sfitest=${w}_mtc10_v4_past_gm 2>&1 | grep -v -i "warn\|clim = " ) >> "$L" 2>&1; echo "$w hybrid exit $? $(date +%H:%M)" >> "$L"
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w stays-put15_ae_past mc_treesplushist_past mc_treesplushisthyb_past ${w}_mtc10_v4_past_gm ) > "$O/hyb_$w.txt" 2>&1
  ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_mtc10_v4_past_gm mc_treesplushisthyb_past stays-put15_ae_past; "$PY" -I pair_ci.py ../out/forces $w mc_treesplushist_past mc_treesplushisthyb_past stays-put15_ae_past ) >> "$O/hyb_$w.txt" 2>&1; }
one A & one C & wait
echo "HYB DONE $(date)" >> "$L"
