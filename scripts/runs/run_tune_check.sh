#!/usr/bin/env bash
# Check of the long-horizon tuning pick on 2010-13 (B), plus item 3 (pick + hcure), pre-registered in notes/experiments-log.md.
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'; L="$O/tune_run.log"
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls hdur batch jax step=30"
one() { local w=$1 h=$2 f=$3 d=$4 days=$5 x=$6; local n=${w}_tn_h${h}_f${f}_n${d}${x}_d${days}
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL hzs=$h fsc=$f dscale=$d $( [ -n "$x" ] && echo hcure ) fixfrom=${w}_ae_fine100 reuse=${w}_mtc10_v4_past days=$days > "$O/xlogs/$n.log" 2>&1 ) \
    && ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w $n ) >> "$L" 2>&1 || echo "$n FAILED" >> "$L"; }
export -f one; export PY S O L FL
echo "== B check start $(date +%H:%M)" >> "$L"
printf "%s\n" "B 1.0 1.0 1.0 365" "B 0.3 0.85 0.6 365" "B 1.0 1.0 1.0 90" "B 0.3 0.85 0.6 90" "B 0.3 0.85 0.6 365 hc" "A 0.3 0.85 0.6 365 hc" \
  | xargs -P 4 -L 1 bash -c 'one $0 $1 $2 $3 $4 $5'
P="$O/tune_pairs.txt"; : > "$P"
pc() { echo "## $1 $3 vs $2" >> "$P"; ( cd "$S" && "$PY" -I pair_ci.py ../out/forces $1 $2 $3 $4 ) >> "$P" 2>&1; }
pc B B_tn_h1.0_f1.0_n1.0_d365_gm B_tn_h0.3_f0.85_n0.6_d365_gm stays-put30_ae_past_d365
pc B B_tn_h1.0_f1.0_n1.0_d90_gm B_tn_h0.3_f0.85_n0.6_d90_gm stays-put30_ae_past_d90
pc B B_tn_h0.3_f0.85_n0.6_d365_gm B_tn_h0.3_f0.85_n0.6hc_d365_gm stays-put30_ae_past_d365
pc A A_tn_h0.3_f0.85_n0.6_d365_gm A_tn_h0.3_f0.85_n0.6hc_d365_gm stays-put30_ae_past_d365
pc B stays-put30_ae_past_d365 B_tn_h0.3_f0.85_n0.6_d365_gm stays-put30_ae_past_d365
pc A stays-put30_ae_past_d365 A_tn_h0.3_f0.85_n0.6_d365_gm stays-put30_ae_past_d365
echo "B CHECK DONE $(date +%H:%M)" >> "$L"
