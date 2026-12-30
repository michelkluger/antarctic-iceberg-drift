#!/bin/bash
# Development runs: fit a version, then forecast fold W. Skips finished steps, two versions at a time.  usage: dev.sh SFI_CLONE W TRAIN_END "ver[:mode] ..."
SFI=$1; W=$2; END=$3; R=C:/Users/miche/iceberg-drift; O=$R/out/forces/cov; export PYTHONUTF8=1 PYTHONPATH=$SFI SFI W END R O
export FLAGS="basis=fixed ground groundv allends starts=past twostate h30 v4 memtau=10 batch bch=100 hdur relseason relreal=0 fixfrom=@_bm isobath sisobath shalfric iced deepseas=shal stops pastmove relslow=0.5 kick=2 aniso=0.64,1.16,0.64,1.16"; [ $W = I ] && export CAL="pgm=0.621,0.936 p0cal=4883d43fp0x"; [ $W = J ] && export CAL="pgm=0.603,1.000 p0cal=4883d43fp0x"
one(){ v=${1%%:*}; m=typical; [[ $1 == *:* ]] && m=${1##*:}; U="uv run --no-project --python 3.13 --with $SFI --with pandas --with pyarrow --with scipy --with pyproj --with shapely python -u"; f=$O/fit_${W}_$v.npz; t=${W}_m_dev_${v}_$m
 [ -f $f ] || (cd $R/scripts/covbasis && $U fit_val.py $f $END $v > $O/logs/fit_${W}_$v.log 2>&1) || { echo "FAILED fit $v"; return; }
 [ -f $O/detail_x_${W}_$t.npz ] || (cd $R/scripts && $U experiments_blind.py ../out/forces/cov $t win=$W ${FLAGS//@/$W} reuse=${W}_m_25edf679 cov=$f:$m $CAL days=90 hz=30 np=100 step=30 > $O/logs/${W}_dev_${v}_$m.log 2>&1) || { echo "FAILED run $v $m"; return; }
 echo "$(date +%H:%M) done $v $m $(grep -h kept $O/logs/fit_${W}_$v.log)"; }
export -f one; printf '%s\n' $4 | xargs -P ${JOBS:-2} -I{} bash -c 'one {}'; echo ALL DONE
