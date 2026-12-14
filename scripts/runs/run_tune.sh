#!/usr/bin/env bash
# Long-horizon tuning grid (pre-registered in notes/experiments-log.md). Forecast-only runs: reuse=*_mtc10_v4_past, batch jax.
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'; L="$O/tune_run.log"
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls hdur batch jax step=30"
one() { local w=$1 h=$2 f=$3 d=$4 days=$5 x=$6; local n=${w}_tn_h${h}_f${f}_n${d}${x}_d${days}
  [ -f "$O/detail_x_${w}_${n}_gm.npz" ] && return
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL hzs=$h fsc=$f dscale=$d $( [ -n "$x" ] && echo hcure ) fixfrom=${w}_ae_fine100 reuse=${w}_mtc10_v4_past days=$days > "$O/xlogs/$n.log" 2>&1 ) \
    && ( cd "$S" && "$PY" -I point_swap.py ../out/forces $w $n ) >> "$L" 2>&1 || echo "$n FAILED" >> "$L"; }
export -f one; export PY S O L FL
echo "== grid start $(date +%H:%M)" >> "$L"
for h in 0.3 0.6 1.0; do for f in 0.85 1.0 1.15; do for d in 0.6 1.0; do for days in 90 365; do echo "A $h $f $d $days"; done; done; done; done \
  | xargs -P 4 -L 1 bash -c 'one $0 $1 $2 $3 $4'
echo "GRID DONE $(date +%H:%M)" >> "$L"
