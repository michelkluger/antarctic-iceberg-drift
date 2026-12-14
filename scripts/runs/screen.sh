#!/bin/bash
# screening runner: one job at a time, stops if free RAM < 2 GB
D0="C:/Users/miche/iceberg-drift"; SL="C:/Users/miche/iceberg-drift/out/forces/screen.log"; PY="C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python"
export PYTHONIOENCODING=utf-8
free_gb() { powershell -NoProfile -ExecutionPolicy Bypass -File "C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/mem.ps1" | sed -E 's/.*total, ([0-9.]+) GB free.*/\1/'; }
while pgrep -f "subset=upto2013" >/dev/null 2>&1 || tasklist //FI "IMAGENAME eq python.exe" | grep -q python; do sleep 10; done
run() { local name="$1" dir="$2"; shift 2
  f=$(free_gb); if awk "BEGIN{exit !($f < 2)}"; then echo "STOP low memory $f GB before $name" >> "$SL"; exit 1; fi
  echo "=== $name" >> "$SL"; (cd "$dir" && "$@" >> "$SL" 2>&1); echo "--- $name exit $?" >> "$SL"; }
[ -f "$D0/out/forces/fit_upto2013.npz" ] || run "fit upto2013" "$D0" "$PY" -u scripts/fit_forces.py data/iceberg_tracks.csv out/forces subset=upto2013
run "fit upto2013 hf300" "$D0" "$PY" -u scripts/fit_forces.py data/iceberg_tracks.csv out/forces subset=upto2013 hf=300
run "fit r0413" "$D0" "$PY" -u scripts/fit_forces.py data/iceberg_tracks.csv out/forces subset=r0413
for s in DJF MAM JJA SON; do run "fit $s+upto2013" "$D0" "$PY" -u scripts/fit_forces.py data/iceberg_tracks.csv out/forces subset=$s+upto2013; done
run "score base/seasonal/filtered/heavy" "$D0/scripts" "$PY" -u spread_experiments.py ../out/forces ../raw 8a 8b 8e 8f sel noise
run "score sharper map" "$D0/scripts" "$PY" -u spread_experiments.py ../out/forces ../raw 8a sel noise fit=upto2013_hf300
run "score recent decade" "$D0/scripts" "$PY" -u spread_experiments.py ../out/forces ../raw 8a sel noise fit=r0413
echo "=== ALL DONE" >> "$SL"
