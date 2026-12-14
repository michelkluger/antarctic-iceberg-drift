#!/usr/bin/env bash
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'
R="$O/past_wind.txt"; echo "two-stage wind started $(date)" > "$R"
for w in A B; do
  for v in nowind wind; do
    n=${w}_fix_${v}_past; X=""; [ $v = wind ] && X="wind wmodes=lead7,clim"
    echo "== $n $(date +%H:%M)" >> "$R"
    ( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w basis=fixed fixfrom=${w}_ae_fine100 isobath shalfric sisobath ground groundv allends starts=past twostate $X > "$O/xlogs/$n.log" 2>&1 )
    grep -a -E "fixed drift|terms|^fit|wind matrix|  wind|^wind|Traceback|Error" "$O/xlogs/$n.log" | cut -c1-300 >> "$R"
  done
done
echo "DONE $(date)" >> "$R"
