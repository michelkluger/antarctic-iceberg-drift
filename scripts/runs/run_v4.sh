#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"; L="$O/v4_run.log"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4"
echo "== v4 $(date)" > "$L"
for N in 7 30 60; do for w in A B; do d=""; [ $N = 30 ] || d="_d$N"; n=${w}_full_v4${d}_past
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL fixfrom=${w}_ae_fine100 reuse=${w}_full_nowind_past days=$N > "$O/xlogs/$n.log" 2>&1 )
  echo "$n exit $? $(date +%H:%M): $(grep -a 'P0 by recent\|"err_km"' "$O/xlogs/$n.log" | cut -c1-130 | tr '\n' ' ')" >> "$L"
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w $n ) >> "$L" 2>&1
done; done
echo "V4 DONE $(date)" >> "$L"
