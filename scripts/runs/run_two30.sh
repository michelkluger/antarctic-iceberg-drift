#!/usr/bin/env bash
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'
FL="basis=bumps hf=200 isobath shalfric sisobath ridgeabs ground groundv allends ridge=1 fine=100 starts=past twostate h30 f32"
w=$1; n=${w}_ae_fine100_two30_past
( cd "$S" && "$PY" -u experiments.py ../out/forces $n win=$w $FL reuse=${w}_ae_fine100 > "$O/xlogs/$n.log" 2>&1 )
echo "$w exit $?" >> "$O/past_two.txt"; grep -a -E "P0|free/day|^wind|Traceback|Error" "$O/xlogs/$n.log" | cut -c1-400 >> "$O/past_two.txt"
