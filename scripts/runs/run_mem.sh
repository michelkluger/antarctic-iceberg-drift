#!/usr/bin/env bash
# slow memory: the berg's own velocity averaged over ~10 days as an extra state (memtau), plain or with slow/fast drift classes (mobcls)
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"; L="$O/mem_run.log"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4"
until grep -q "V4 DONE" "$O/v4_run.log" 2>/dev/null; do sleep 30; done
echo "== mem $(date)" > "$L"
for N in 7 30; do for w in A B; do for V in "mt10:memtau=10" "mtc10:memtau=10 mobcls"; do
  tag=${V%%:*}; X=${V#*:}; d=""; [ $N = 30 ] || d="_d$N"; n=${w}_${tag}_v4${d}_past
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL fixfrom=${w}_ae_fine100 days=$N $X > "$O/xlogs/$n.log" 2>&1 )
  echo "$n exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/$n.log" | cut -c1-130)" >> "$L"
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w $n ) >> "$L" 2>&1
done; done; done
echo "MEM DONE $(date)" >> "$L"
