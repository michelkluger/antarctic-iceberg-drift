#!/bin/bash
# x = stop multipliers from 2000-2009 (before 2026-12-27 they were measured on the scored years by mistake; those files have no x).
# Full recipe on one fold: fit, start states, stop multipliers (blind/cal.py), forecast.  usage: confirm.sh SFI_CLONE W TRAIN_END VERSION [control versions scored with the same settings]
SFI=$1; W=$2; END=$3; V=$4; shift 4; R=C:/Users/miche/iceberg-drift; O=$R/out/forces/cov; export PYTHONUTF8=1 PYTHONPATH=$SFI; set -e
U="uv run --no-project --python 3.13 --with $SFI --with pandas --with pyarrow --with scipy --with pyproj --with shapely python -u"; F="basis=fixed ground groundv allends starts=past twostate h30 v4 memtau=10 batch bch=100 hdur relseason relreal=0 fixfrom=@_bm isobath sisobath shalfric iced deepseas=shal stops pastmove relslow=0.5 kick=2 aniso=0.64,1.16,0.64,1.16"; F=${F//@/$W}
fit(){ [ -f $O/fit_${W}_$1.npz ] || (cd $R/scripts/covbasis && $U fit_val.py $O/fit_${W}_$1.npz $END $1 > $O/logs/fit_${W}_$1.log 2>&1); echo "$(date +%H:%M) fit $1 $(grep -h kept $O/logs/fit_${W}_$1.log)"; }
fc(){ v=$1; t=$2; shift 2; [ -f $O/detail_x_${W}_${W}_m_$t.npz ] || (cd $R/scripts && $U experiments_blind.py ../out/forces/cov ${W}_m_$t win=$W $F reuse=${W}_m_25edf679 cov=$O/fit_${W}_$v.npz:typical "$@" > $O/logs/${W}_$t.log 2>&1); echo "$(date +%H:%M) $t"; }
T=ncfx_$V; fit $V
P="testyr=2000-2009 days=30 np=100 step=30"; fc $V ${T}p0t0 $P p0set=0 & fc $V ${T}p0t1 $P p0set=1 & wait
for g in 1 0.5 0.2; do fc $V ${T}cal$g testyr=2000-2009 days=90 hz=60 np=100 step=30 p0cal=${T}p0t pgm=$g,$g; done
[ -s $O/pgmx_${W}_$V.txt ] || (cd $R/scripts/blind && $U cal.py $O/ $W $T > $O/pgmx_${W}_$V.txt 2> $O/logs/${T}cal.log); G=$(tail -1 $O/pgmx_${W}_$V.txt); echo "stop multipliers $G"
fc $V ${T}p0x0 days=30 np=100 step=30 p0set=0 & fc $V ${T}p0x1 days=30 np=100 step=30 p0set=1 & wait
for v in $V "$@"; do fit $v; fc $v dev_${v}x_typical days=90 hz=30 np=100 step=30 pgm=$G p0cal=${T}p0x; done; echo ALL DONE
