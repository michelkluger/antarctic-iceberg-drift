#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; O="$D/out/forces"; S="$D/scripts"
PY='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi/.venv/Scripts/python'; export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/AppData/Local/Temp/claude/s/567796787520/scratchpad/sfi-pastis'
# Fair best-ML vs best-SFI (pre-registered in notes/adversarial-review-2026-12-12.md). Three queues on window A, then the automated pick, then one shot on C (1992-1999).
L="$O/fair_run.log"; echo "== fair $(date)" > "$L"
UV='uv run --no-project --python 3.13 --with numpy --with pandas --with pyarrow --with scikit-learn --with scipy --with torch --with xarray --with netCDF4 python'
FL="basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30"
dd() { [ $1 = 30 ] && echo "" || echo "_d$1"; }
sfi() {  # win name days extra-flags  (fixfrom + reuse in extra)
  ( cd "$S" && "$PY" -u experiments.py ../out/forces $2 win=$1 $FL days=$3 $4 > "$O/xlogs/$2.log" 2>&1 ); echo "$2 exit $? $(date +%H:%M): $(grep -a '"err_km"' "$O/xlogs/$2.log" | cut -c1-120)" >> "$L"
  ( cd "$S" && "$PY" -I point_swap.py ../out/forces $1 $2 ) >> "$L" 2>&1; }
ml() {  # win family days tags...
  ( cd "$S" && $UV models_compare.py ../out/forces $1 past plus $4 cloud "only=$2" days=$3 2>&1 | grep -v -i "warn\|clim = " ) >> "$L" 2>&1; echo "ml $1 $2 $3 $4 exit $? $(date +%H:%M)" >> "$L"; }
# --- queue 1: SFI candidates on A
( sfi A A_mtc10_v4_d90_past 90 "v4 memtau=10 mobcls fixfrom=A_ae_fine100 reuse=A_mtc10_v4_past"
  for N in 7 30 90; do sfi A A_mtc10h$(dd $N)_past $N "v4 memtau=10 mobcls hdur fixfrom=A_ae_fine100 reuse=A_mtc10_v4_past"; done
  echo "Q1 DONE" >> "$L" ) &
# --- queues 2 and 3: ML candidates on A
( for N in 30 7 90; do for f in trees forest; do ml A $f $N ""; ml A $f $N hist; done; done; echo "Q2 DONE" >> "$L" ) &
( for N in 30 7 90; do for f in analogs "torch net"; do ml A "$f" $N ""; ml A "$f" $N hist; done; done; echo "Q3 DONE" >> "$L" ) &
wait
( cd "$S" && "$PY" -I select_best.py ../out/forces ) >> "$L" 2>&1
CS=$(grep -o '"sfi": "[a-z0-9]*"' "$O/choice.json" | cut -d'"' -f4); CM=$(grep -o '"ml": "[a-z]*"' "$O/choice.json" | cut -d'"' -f4)
echo "PICK sfi=$CS ml=$CM $(date +%H:%M)" >> "$L"
# --- one shot on C: retrain on 2000-2017
FAM=${CM%plus*}; FAM=${FAM%plushist}; [ "$FAM" = torchnet ] && FAM="torch net"; TAG=""; case $CM in *hist) TAG=hist;; esac
( for N in 30 7 90 180; do ml C "$FAM" $N "$TAG"; done; echo "QC-ML DONE" >> "$L" ) &
( ( cd "$S" && "$PY" -u experiments.py ../out/forces C_ae_fine100 win=C basis=bumps hf=200 isobath shalfric sisobath ridgeabs ground allends ridge=1 fine=100 > "$O/xlogs/C_ae_fine100.log" 2>&1 ); echo "C_ae_fine100 exit $?" >> "$L"
  case $CS in 2b) X="fixfrom=C_ae_fine100"; B=C_full_nowind;; mtc10) X="v4 memtau=10 mobcls fixfrom=C_ae_fine100"; B=C_mtc10_v4;; mtc10h) X="v4 memtau=10 mobcls hdur fixfrom=C_ae_fine100"; B=C_mtc10h;; esac
  sfi C ${B}_past 30 "$X"
  for N in 7 90 180; do sfi C ${B}$(dd $N)_past $N "$X reuse=${B}_past"; done; echo "QC-SFI DONE" >> "$L" ) &
wait
case $CS in 2b) B=C_full_nowind;; mtc10) B=C_mtc10_v4;; mtc10h) B=C_mtc10h;; esac; MLN=mc_$(echo "$FAM" | tr -d ' ')plus$TAG
for N in 7 30 90 180; do d=$(dd $N)
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces C stays-put15_ae_past$d dpersist15_past$d ${MLN}_past$d ${B}${d}_past_gm ) > "$O/fairC_$N.txt" 2>&1
  ( cd "$S" && "$PY" -I pair_ci.py ../out/forces C ${MLN}_past$d ${B}${d}_past_gm stays-put15_ae_past$d ) >> "$O/fairC_pairs.txt" 2>&1
  echo "eval C $N exit $?" >> "$L"; done
echo "PRIMARY DONE $(date)" >> "$L"; touch "$O/FAIR_PRIMARY_DONE"
# --- secondary (reported separately, not used for any pick): the same picks on A with clouds scored, and pairs on A
for N in 7 30 90; do d=$(dd $N); case $CS in 2b) BA=A_full_nowind;; mtc10) BA=A_mtc10_v4;; mtc10h) BA=A_mtc10h;; esac
  ( cd "$S" && "$PY" -I eval_blocks.py ../out/forces A stays-put15_ae_past$d mc_trees_past$d ${MLN}_past$d A_full_nowind${d}_past_gm ${BA}${d}_past_gm ) > "$O/fairA_$N.txt" 2>&1
  ( cd "$S" && "$PY" -I pair_ci.py ../out/forces A ${MLN}_past$d ${BA}${d}_past_gm stays-put15_ae_past$d ) >> "$O/fairA_pairs.txt" 2>&1; done
echo "ALL DONE $(date)" >> "$L"; touch "$O/FAIR_DONE"
