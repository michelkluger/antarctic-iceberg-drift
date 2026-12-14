#!/usr/bin/env bash
# 1, 2 and 4 years: SFI 2b + trees + Wagner (A), a start every 30 days; runs after run_more.sh
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"; L="$O/long_run.log"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30"
until [ -f "$O/MORE_DONE" ]; do sleep 60; done
echo "== long run $(date)" > "$L"
for N in 365 730 1461; do for w in A B; do n=${w}_full_nowind_d${N}_past
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL fixfrom=${w}_ae_fine100 reuse=${w}_full_nowind_past days=$N step=30 > "$O/xlogs/$n.log" 2>&1 )
  echo "$n exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/$n.log" | cut -c1-130)" >> "$L"
  ( cd "$S" && uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch python models_compare.py ../out/forces $w past only=trees days=$N step=30 2>&1 | grep -v -i warn ) >> "$L" 2>&1
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w $n ) >> "$L" 2>&1
  X=""
  if [ $w = A ]; then ( cd "$S" && "$PY" -I wagner_eval.py ../out/forces ../raw A $N $n 30 ) >> "$L" 2>&1; X="wagner_past_d$N wagner_fill_past_d$N wagner_fill_cur_past_d$N"; fi
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w stays-put30_ae_past_d$N dpersist30_past_d$N mc_trees_past_d$N ${n}_gm $X ) > "$O/hz_${w}_$N.txt" 2>&1
  echo "eval $w $N exit $?" >> "$L"
done; done
echo "LONG DONE $(date)" >> "$L"; touch "$O/LONG_DONE"
