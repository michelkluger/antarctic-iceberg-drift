#!/usr/bin/env bash
# seeds, horizons (SFI 2b + trees), Wagner check, point swaps, scoring - one job at a time
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"; L="$O/more_run.log"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30"
sfi() { w=$1; n=$2; shift 2
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL fixfrom=${w}_ae_fine100 reuse=${w}_full_nowind_past "$@" > "$O/xlogs/$n.log" 2>&1 )
  echo "$n exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/$n.log" | cut -c1-130)" >> "$L"; }
trees() { ( cd "$S" && uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch python models_compare.py ../out/forces $1 past only=trees days=$2 2>&1 | grep -v -i warn ) >> "$L" 2>&1; }
ds() { [ $1 = 30 ] && echo "" || echo "_d$1"; }
echo "== more run $(date)" > "$L"
for w in A B; do for s in 1 2; do sfi $w ${w}_full_nowind_s${s}_past seed=$s; done; done
for N in 7 60 90 1 3 14 180; do for w in A B; do sfi $w ${w}_full_nowind_d${N}_past days=$N; trees $w $N; done; done
for N in 1 3 7 14 30 60 90 180; do r=A_full_nowind$(ds $N)_past; [ $N = 30 ] && r=A_full_nowind_past
  ( cd "$S" && "$PY" -I wagner_eval.py ../out/forces ../raw A $N $r ) >> "$L" 2>&1; done
for w in A B; do
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w ${w}_full_nowind_past mc_trees_past ) >> "$L" 2>&1
  for r in s1 s2 d1 d3 d7 d14 d60 d90 d180; do ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w ${w}_full_nowind_${r}_past ) >> "$L" 2>&1; done
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w ${w}_full_nowind_past_gm ${w}_full_nowind_s1_past_gm ${w}_full_nowind_s2_past_gm ) > "$O/seeds_$w.txt" 2>&1
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w stays-put15_ae_past ${w}_full_nowind_past_gm ${w}_full_nowind_past_tp ${w}_full_nowind_past_tpm mc_trees_past ) > "$O/swap_$w.txt" 2>&1
  for N in 1 3 7 14 30 60 90 180; do d=$(ds $N); X=""
    [ $w = A ] && X="wagner_past$d wagner_fill_past$d wagner_fill_cur_past$d"
    ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w stays-put15_ae_past$d dpersist15_past$d mc_trees_past$d ${w}_full_nowind${d}_past_gm $X ) > "$O/hz_${w}_$N.txt" 2>&1
    echo "eval $w $N exit $?" >> "$L"; done
done
echo "MORE DONE $(date)" >> "$L"; touch "$O/MORE_DONE"
