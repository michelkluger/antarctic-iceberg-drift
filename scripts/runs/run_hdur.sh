#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
# new SFI (slow memory + speed classes + recent-speed stuck start) + break-free hazard by stuck age; fit reused from the 30-day run
L="$O/hdur_run.log"; echo "== hdur $(date)" > "$L"
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls hdur"
for N in 365 730 60 90 180 30; do for w in A B; do
  d=""; [ $N = 30 ] || d="_d$N"; st=15; [ $N -ge 365 ] && st=30; n=${w}_mtc10h${d}_past
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL fixfrom=${w}_ae_fine100 reuse=${w}_mtc10_v4_past days=$N step=$st > "$O/xlogs/$n.log" 2>&1 )
  echo "$n exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/$n.log" | cut -c1-130)" >> "$L"
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w $n ) >> "$L" 2>&1
done; done
echo "HDUR DONE $(date)" >> "$L"; touch "$O/HDUR_DONE"
