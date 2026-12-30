#!/bin/bash
# usage: multnoise.sh SFI_CLONE FOLD VARIANT [short]  (rule: stopgo/PREREG.md, 2026-12-29)
set -e
SFI=$1; W=$2; K=$3; cd "$(dirname "$0")/.."; R=C:/Users/miche/iceberg-drift/out/forces/cov
if [ $W = I ]; then C="fixfrom=I_bm reuse=I_m_25edf679 cov=$R/fit_I_wc.npz:typical pgm=0.621,0.936 p0cal=4883d43fp0x"; else C="fixfrom=J_bm reuse=J_m_25edf679 cov=$R/fit_J_wc.npz:typical pgm=0.531,0.806 p0cal=ncfx_wcp0x"; fi
case $K in
  A) N="";; B) N="kick=2 aniso=0.64,1.16,0.64,1.16";;
  C) N="covd=$R/diff_${W}_all.npz";; S) N="covd=$R/diff_${W}_all.npz,mix";;
  E) N="covd=$R/diff_${W}_clean.npz";;                                 # C with D fitted without suspect positions
  P) N="covd=$R/diff_${W}_place.npz";; V) N="covd=$R/diff_${W}_speed.npz";;
  H) N="kick=2 aniso=0.64,1.16,0.64,1.16"; C=${C/fit_${W}_wc.npz/fit_${W}_wcfresh.npz};;   # B with the force fitted without held days
  *) echo "unknown variant $K"; exit 1;;
esac
T="days=90 hz=30"; O=m_mult_$K; if [ "$4" = short ]; then T="days=30 hz=3,7,14"; O=m_mults_$K; fi
export PYTHONUTF8=1 PYTHONPATH=$SFI
uv run --no-project --python 3.13 --with $SFI --with pandas --with pyarrow --with scipy --with pyproj --with shapely python -u experiments_blind.py ../out/forces/cov $O win=$W basis=fixed ground groundv allends starts=past twostate h30 v4 memtau=10 batch bch=100 hdur relseason relreal=0 isobath sisobath shalfric iced deepseas=shal stops pastmove relslow=0.5 $N $C $T np=100 step=30 > ../out/forces/cov/logs/${W}_$O.log 2>&1
