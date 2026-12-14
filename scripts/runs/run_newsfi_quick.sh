#!/usr/bin/env bash
# Quick check: only the best-model step (31 terms) on the new SFI, drift map fixed from the old ae_fine100 fit.
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/sfi-new'
L="$O/newsfi_quick.log"; echo "== quick new-SFI $(date)" > "$L"
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls"
for w in A B; do
  ( cd "$S" && "$PY" -u experiments.py ../out/forces ${w}_mtc10nwq_past $FL fixfrom=${w}_ae_fine100 win=$w > "$O/xlogs/${w}_mtc10nwq_past.log" 2>&1 ); echo "$w exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/${w}_mtc10nwq_past.log" | cut -c1-140)" >> "$L"
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w ${w}_mtc10nwq_past ) >> "$L" 2>&1
  ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_mtc10_v4_past_gm ${w}_mtc10nwq_past_gm stays-put15_ae_past ) >> "$O/newsfi_quick_pairs.txt" 2>&1
done; echo "ALL DONE $(date +%H:%M)" >> "$L"
