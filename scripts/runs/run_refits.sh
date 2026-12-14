#!/usr/bin/env bash
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'
R="$O/past_refits.txt"; echo "refits started $(date)" > "$R"
FL="basis=bumps hf=200 isobath shalfric sisobath ridgeabs ground allends ridge=1 fine=100 starts=past"
echo "== refit A float64 $(date +%H:%M)" >> "$R"; ( cd "$S" && "$PY" -u experiments.py ../out/forces A_ae_fine100_x64_past win=A $FL > "$O/xlogs/A_ae_fine100_x64_past.log" 2>&1 )
grep -a -E "Warning|ridge|^fit|^wind|Traceback|Error" "$O/xlogs/A_ae_fine100_x64_past.log" | cut -c1-250 >> "$R"
echo "== refit A float32, lanes shuffled $(date +%H:%M)" >> "$R"; ( cd "$S" && LANE_SEED=1 "$PY" -u experiments.py ../out/forces A_ae_fine100_shuf_past win=A $FL f32 > "$O/xlogs/A_ae_fine100_shuf_past.log" 2>&1 )
grep -a -E "Warning|ridge|^fit|^wind|Traceback|Error" "$O/xlogs/A_ae_fine100_shuf_past.log" | cut -c1-250 >> "$R"
echo "== eval $(date +%H:%M)" >> "$R"; ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces A A_ae_fine100_past A_ae_fine100_x64_past A_ae_fine100_shuf_past ) >> "$R" 2>&1
echo "DONE $(date)" >> "$R"
