#!/bin/bash
# wc and its control on 2020 - April 2026, once. Rule in stopgo/PREREG.md, 2026-12-27. Recipe of confirm.sh, starts and paths of blind/final.py.  usage: test2020.sh SFI_CLONE
SFI=$1; W=G; END=2019; V=wc; R=C:/Users/miche/iceberg-drift; O=$R/out/forces/cov_test; export PYTHONUTF8=1 PYTHONPATH=$SFI; set -e; mkdir -p $O/logs
for f in fixes.parquet exp_G_G_bm.npz exp_G_G_m_fit.npz; do [ -f $O/$f ] || cp $R/out/forces/blind_test/$f $O/; done
U="uv run --no-project --python 3.13 --with $SFI --with pandas --with pyarrow --with scipy --with pyproj --with shapely python -u"; F="basis=fixed ground groundv allends starts=past twostate h30 v4 memtau=10 batch bch=100 hdur relseason relreal=0 fixfrom=G_bm isobath sisobath shalfric iced deepseas=shal stops pastmove relslow=0.5 kick=2 aniso=0.64,1.16,0.64,1.16"
fit(){ [ -f $O/fit_G_$1.npz ] || (cd $R/scripts/covbasis && $U fit_val.py $O/fit_G_$1.npz $END $1 > $O/logs/fit_G_$1.log 2>&1); echo "$(date +%H:%M) fit $1 $(grep -h kept $O/logs/fit_G_$1.log)"; }
fc(){ v=$1; t=$2; shift 2; [ -f $O/detail_x_G_G_m_$t.npz ] || (cd $R/scripts && $U experiments_blind.py ../out/forces/cov_test G_m_$t win=G $F reuse=G_m_fit cov=$O/fit_G_$v.npz:typical "$@" > $O/logs/G_$t.log 2>&1); echo "$(date +%H:%M) $t"; }
T=ncf_$V; fit wc; fit wc180
P="testyr=2000-2009 days=30 np=100 step=30"; fc $V ${T}p0t0 $P p0set=0 & fc $V ${T}p0t1 $P p0set=1 & wait
for g in 1 0.5 0.2; do fc $V ${T}cal$g testyr=2000-2009 days=90 hz=60 np=100 step=30 p0cal=${T}p0t pgm=$g,$g; done
[ -s $O/pgm_G_$V.txt ] || (cd $R/scripts/blind && $U cal.py $O/ G $T > $O/pgm_G_$V.txt 2> $O/logs/${T}cal.log); G=$(tail -1 $O/pgm_G_$V.txt); echo "stop multipliers $G"
fc $V ${T}p0x0 days=30 step=15 p0set=0 & fc $V ${T}p0x1 days=30 step=15 p0set=1 & wait
for v in wc wc180; do for h in 30 90; do fc $v final_${v}_d$h days=$h step=15 pgm=$G p0cal=${T}p0x; done; done; echo ALL DONE
