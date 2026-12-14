#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
# exploratory, NOT pre-registered for the pick: runner-up candidates on C at 30 days, to see if the pick mattered
L="$O/explore_run.log"; echo "== explore $(date)" > "$L"; UV='uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch --with xarray --with netCDF4 python'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30"
for f in trees "torch net"; do ( cd "$S" && $UV models_compare.py ../out/forces C past plus cloud "only=$f" days=30 2>&1 | grep -v -i "warn\|clim = " ) >> "$L" 2>&1; echo "ml C $f plus exit $?" >> "$L"; done
( cd "$S" && "$PY" -u experiments.py ../out/forces C_full_nowind_past win=C $FL fixfrom=C_ae_fine100 days=30 > "$O/xlogs/C_full_nowind_past.log" 2>&1 ); echo "C 2b exit $?" >> "$L"
( cd "$S" && "$PY" -I point_swap.py ../out/forces C C_full_nowind_past ) >> "$L" 2>&1
until grep -q "C_mtc10_v4_past exit" "$O/fair_run.log"; do sleep 60; done
( cd "$S" && "$PY" -u experiments.py ../out/forces C_mtc10h_past win=C $FL v4 memtau=10 mobcls hdur fixfrom=C_ae_fine100 reuse=C_mtc10_v4_past days=30 > "$O/xlogs/C_mtc10h_past.log" 2>&1 ); echo "C mtc10h exit $?" >> "$L"
( cd "$S" && "$PY" -I point_swap.py ../out/forces C C_mtc10h_past ) >> "$L" 2>&1
until [ -f "$O/FAIR_PRIMARY_DONE" ]; do sleep 60; done
( cd "$S" && "$PY" -I eval_blocks.py ../out/forces C stays-put15_ae_past dpersist15_past mc_treesplushist_past mc_treesplus_past mc_torchnetplus_past C_full_nowind_past_gm C_mtc10_v4_past_gm C_mtc10h_past_gm ) > "$O/exploreC_30.txt" 2>&1
echo "EXPLORE DONE $(date)" >> "$L"
