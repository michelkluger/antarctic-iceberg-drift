#!/usr/bin/env bash
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
cd C:/Users/miche/iceberg-drift/scripts
for w in A B C; do
  C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python -u experiments.py C:/Users/miche/iceberg-drift/out/forces/stopgo ${w}_cur_fine100 win=$w basis=bumps hf=200 isobath shalfric sisobath ridgeabs ground allends ridge=1 fine=100 drifter dump fitonly > C:/Users/miche/iceberg-drift/out/forces/stopgo/logs/s1_$w.log 2>&1
  echo "$w exit $? $(date +%H:%M)" >> C:/Users/miche/iceberg-drift/out/forces/stopgo/logs/s1.txt
done
