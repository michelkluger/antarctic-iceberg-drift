#!/bin/bash
# How much do the tuned stop factors change the forecast? wc on fold I (2010-2014), only pgm differs; flags as dev.sh. Rule in stopgo/PREREG.md, 2026-12-27.  usage: stopfactor.sh SFI_CLONE
SFI=$1; W=I; R=C:/Users/miche/iceberg-drift; O=$R/out/forces/cov; export PYTHONUTF8=1 PYTHONPATH=$SFI; set -e
U="uv run --no-project --python 3.13 --with $SFI --with pandas --with pyarrow --with scipy --with pyproj --with shapely python -u"; F="basis=fixed ground groundv allends starts=past twostate h30 v4 memtau=10 batch bch=100 hdur relseason relreal=0 fixfrom=I_bm isobath sisobath shalfric iced deepseas=shal stops pastmove relslow=0.5 kick=2 aniso=0.64,1.16,0.64,1.16"
for a in rerun:0.621,0.936 final:0.485,0.694 one:1,1; do n=${a%%:*}; g=${a##*:}; t=I_m_dev_wc_sf-$n
 [ -f $O/detail_x_I_$t.npz ] || (cd $R/scripts && $U experiments_blind.py ../out/forces/cov $t win=I $F reuse=I_m_25edf679 cov=$O/fit_I_wc.npz:typical pgm=$g p0cal=4883d43fp0x days=90 hz=30 np=100 step=30 > $O/logs/I_dev_wc_sf-$n.log 2>&1)
 echo "$(date +%H:%M) done $n $g"; done; echo ALL DONE
