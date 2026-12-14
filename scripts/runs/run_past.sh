#!/usr/bin/env bash
# Honest re-scoring (starts chosen without future knowledge) + new checks. One job at a time.
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; S='C:/Users/miche/iceberg-drift/scripts'; O='C:/Users/miche/iceberg-drift/out/forces'
R="$O/past_results.txt"; echo "past-starts run started $(date)" > "$R"
FL="basis=bumps hf=200 isobath shalfric sisobath ridgeabs ground allends ridge=1 fine=100 starts=past"
step() { echo "== $1 $(date +%H:%M)" >> "$R"; }
for w in A B F; do
  step "rescore $w"; ( cd "$S" && "$PY" -u experiments.py ../out/forces ${w}_ae_fine100_past win=$w $FL reuse=${w}_ae_fine100 f32 > "$O/xlogs/${w}_ae_fine100_past.log" 2>&1 )
  grep -a -E "reuse|all-ends|^wind|Traceback|Error" "$O/xlogs/${w}_ae_fine100_past.log" | cut -c1-200 >> "$R"
done
step "mobility"; ( cd "$S" && "$PY" -I mobility.py ../out/forces ae_fine100_past A,B,F 0,0.25,0.5 ) >> "$R" 2>&1
for w in A B F; do step "trees $w"; ( cd "$S" && uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch python models_compare.py ../out/forces $w past 2>&1 | grep -v -i warn ) >> "$R" 2>&1; done
for w in A B F; do
  step "eval $w"; ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces $w stays-put15_past ${w}_ae_fine100_past ${w}_ae_fine100_past_mob25 persist15_past dpersist15_past mc_trees_past mc_forest_past mc_analogs_past hybrid=${w}_ae_fine100_past_mob25 ) >> "$R" 2>&1
done
step "refit A float64"; ( cd "$S" && "$PY" -u experiments.py ../out/forces A_ae_fine100_x64_past win=A $FL > "$O/xlogs/A_ae_fine100_x64_past.log" 2>&1 )
grep -a -E "Warning|ridge|^fit|^wind|Traceback|Error" "$O/xlogs/A_ae_fine100_x64_past.log" | cut -c1-250 >> "$R"
step "refit A float32, lanes shuffled"; ( cd "$S" && LANE_SEED=1 "$PY" -u experiments.py ../out/forces A_ae_fine100_shuf_past win=A $FL f32 > "$O/xlogs/A_ae_fine100_shuf_past.log" 2>&1 )
grep -a -E "Warning|ridge|^fit|^wind|Traceback|Error" "$O/xlogs/A_ae_fine100_shuf_past.log" | cut -c1-250 >> "$R"
step "eval refits"; ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces A A_ae_fine100_past A_ae_fine100_x64_past A_ae_fine100_shuf_past ) >> "$R" 2>&1
echo "ALL DONE $(date)" >> "$R"
