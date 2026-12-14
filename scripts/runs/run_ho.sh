#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
L="$O/ho_run.log"; echo "== holdout $(date)" > "$L"; HO='-120:-80,20:60,140:180'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls holdout=$HO"
run() {  # win name flags...
  local w=$1 n=$2; shift 2
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w "$@" > "$O/xlogs/$n.log" 2>&1 ); echo "$n exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/$n.log" | cut -c1-140)" >> "$L"; }
chain() {
  local w=$1
  run $w ${w}_ho_fine100 basis=bumps hf=200 isobath shalfric sisobath ridgeabs ground allends ridge=1 fine=100 holdout=$HO
  run $w ${w}_ho_base $FL fixfrom=${w}_ho_fine100
  run $w ${w}_ho_thin $FL fixfrom=${w}_ho_fine100 reuse=${w}_ho_base thin
  run $w ${w}_ho_drf $FL fixfrom=${w}_ho_fine100 drifter
  run $w ${w}_ho_drfthin $FL fixfrom=${w}_ho_fine100 reuse=${w}_ho_drf drifter thin
  for r in base thin drf drfthin; do ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w ${w}_ho_$r ) >> "$L" 2>&1; done
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w stays-put15_ae_past_ho dpersist15_past_ho ${w}_ho_base_gm ${w}_ho_thin_gm ${w}_ho_drf_gm ${w}_ho_drfthin_gm ) > "$O/ho_$w.txt" 2>&1
  for r in thin drf drfthin; do ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_ho_base_gm ${w}_ho_${r}_gm stays-put15_ae_past_ho ) >> "$O/ho_pairs_$w.txt" 2>&1; done
  echo "CHAIN $w DONE $(date +%H:%M)" >> "$L"; }
rm -f "$O/ho_pairs_A.txt" "$O/ho_pairs_B.txt"
chain A & chain B & wait
echo "ALL DONE $(date +%H:%M)" >> "$L"
