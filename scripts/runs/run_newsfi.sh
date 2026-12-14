#!/usr/bin/env bash
# Best model (mtc10) refit on latest SFI-private main (b728aa0, 2026-12-13) + our speed-ups (branch speedups-on-main in the sfi-new clone).
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/390227804919/scratchpad/sfi-new'
L="$O/newsfi_run.log"; echo "== new SFI-private b728aa0 $(date)" > "$L"; echo "start $(date +%H:%M)" >> "$L"
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls"
run() { local w=$1 n=$2; shift 2
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w "$@" > "$O/xlogs/$n.log" 2>&1 ); echo "$n exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/$n.log" | cut -c1-120)" >> "$L"; }
chain() { local w=$1
  run $w ${w}_nw_fine100 basis=bumps hf=200 isobath shalfric sisobath ridgeabs ground allends ridge=1 fine=100
  run $w ${w}_mtc10nw_past $FL fixfrom=${w}_nw_fine100
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w ${w}_mtc10nw_past ) >> "$L" 2>&1
  ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_mtc10_v4_past_gm ${w}_mtc10nw_past_gm stays-put15_ae_past ) >> "$O/newsfi_pairs.txt" 2>&1; }
chain A & chain B & wait; echo "ALL DONE $(date +%H:%M)" >> "$L"
