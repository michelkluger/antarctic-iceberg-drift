#!/usr/bin/env bash
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'
R="$O/past_stuck0.txt"; echo "stuck0 started $(date)" > "$R"
while pgrep -f run_rescore.sh >/dev/null 2>&1 || ps -ef | grep -q "[r]un_rescore"; do sleep 20; done
FL="basis=bumps hf=200 isobath shalfric sisobath ridgeabs ground allends ridge=1 fine=100 starts=past stuck0"
for w in A B F; do
  echo "== $w $(date +%H:%M)" >> "$R"; ( cd "$S" && "$PY" -u experiments.py ../out/forces ${w}_ae_fine100_s0_past win=$w $FL reuse=${w}_ae_fine100 f32 > "$O/xlogs/${w}_ae_fine100_s0_past.log" 2>&1 )
  grep -a -E "^wind|Traceback|Error" "$O/xlogs/${w}_ae_fine100_s0_past.log" | cut -c1-200 >> "$R"
done
echo "== mobility $(date +%H:%M)" >> "$R"; ( cd "$S" && "$PY" -I mobility.py ../out/forces ae_fine100_s0_past A,B,F 0.25 ) >> "$R" 2>&1
echo "DONE $(date)" >> "$R"
