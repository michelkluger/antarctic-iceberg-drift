#!/usr/bin/env bash
# Three berg-model fixes (pre-registered in notes/experiments-log.md): hcure (never-leave share), sam (climate index). Areas fix is post-hoc (calib.py).
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'; L="$O/three_run.log"
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls"
run() { local n=$1; shift; ( cd "$S" && "$PY" -u experiments.py ../out/forces $n "$@" > "$O/xlogs/$n.log" 2>&1 ); echo "$n exit $? $(date +%H:%M): $(grep -a '^{' "$O/xlogs/$n.log" | tail -1 | cut -c1-160)" >> "$L"; ( cd "$S" && "$PY" -I point_swap.py ../out/forces ${n:0:1} $n ) >> "$L" 2>&1; }
lane() { local w=$1
  run ${w}_mtc10sam_past win=$w $FL sam fixfrom=${w}_ae_fine100 days=30
  run ${w}_mtc10sam_d90_past win=$w $FL sam fixfrom=${w}_ae_fine100 reuse=${w}_mtc10sam_past days=90
  [ -f "$O/detail_x_${w}_${w}_mtc10h_past.npz" ] || run ${w}_mtc10h_past win=$w $FL hdur fixfrom=${w}_ae_fine100 reuse=${w}_mtc10_v4_past days=30
  run ${w}_mtc10hc_past win=$w $FL hdur hcure fixfrom=${w}_ae_fine100 reuse=${w}_mtc10_v4_past days=30
  run ${w}_mtc10hc_d365_past win=$w $FL hdur hcure fixfrom=${w}_ae_fine100 reuse=${w}_mtc10_v4_past days=365 step=30
}
echo "== start $(date +%H:%M)" > "$L"
lane A & lane B & wait
P="$O/three_pairs.txt"; : > "$P"
for w in A B; do
  echo "## $w SAM 30 d" >> "$P"; ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_mtc10_v4_past_gm ${w}_mtc10sam_past_gm stays-put15_ae_past ) >> "$P" 2>&1
  echo "## $w SAM 90 d" >> "$P"; ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_mtc10_v4_d90_past_gm ${w}_mtc10sam_d90_past_gm stays-put15_ae_past_d90 ) >> "$P" 2>&1
  echo "## $w hcure 30 d" >> "$P"; ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_mtc10h_past_gm ${w}_mtc10hc_past_gm stays-put15_ae_past ) >> "$P" 2>&1
  echo "## $w hcure 1 y" >> "$P"; ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $w ${w}_mtc10h_d365_past_gm ${w}_mtc10hc_d365_past_gm stays-put30_ae_past_d365 ) >> "$P" 2>&1
done
echo "ALL DONE $(date +%H:%M)" >> "$L"
