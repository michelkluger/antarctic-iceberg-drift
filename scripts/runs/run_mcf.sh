#!/usr/bin/env bash
# Friction-only mobility classes on 2014-17 and 2010-13; results to C:/Users/miche/iceberg-drift/out/forces/mobcls_fric_results.txt
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
R='C:/Users/miche/iceberg-drift/out/forces/mobcls_fric_results.txt'; echo "Friction-only mobility classes (fine100, memtau=10) - started $(date)" > "$R"
for w in A B; do
  n=${w}_ae_fine100_mcf
  ( cd 'C:/Users/miche/iceberg-drift/scripts' && 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python' -u experiments.py ../out/forces $n win=$w basis=bumps hf=200 isobath shalfric sisobath ridgeabs ground allends ridge=1 fine=100 memtau=10 mobcls=fric > 'C:/Users/miche/iceberg-drift/out/forces/xlogs/'$n.log 2>&1 )
  echo "== $w: exit $? at $(date)" >> "$R"
  grep -a -E "mobility classes|^fit |^wind |Traceback|Error" 'C:/Users/miche/iceberg-drift/out/forces/xlogs/'$n.log | cut -c1-200 >> "$R"
  ( cd 'C:/Users/miche/iceberg-drift/out/forces' && 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python' -I 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/dmed.py' . x_${w}_${w}_ae_fine100 x_${w}_${w}_ae_fine100_mcf; 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python' -I 'C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/dmed.py' . x_${w}_${w}_ae_fine100_mob25 x_${w}_${w}_ae_fine100_mcf ) >> "$R" 2>&1
done
echo "done $(date)" >> "$R"
