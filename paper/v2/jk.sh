#!/usr/bin/env bash
# v14's force fit C without one twelfth of the families at a time; writes only to out/forces/jk/
export PYTHONIOENCODING=utf-8 PYTHONPATH='C:/Users/miche/sfi-pastis'
R=C:/Users/miche/iceberg-drift; J=$R/out/forces/jk; P=C:/Users/miche/.venvs/iceberg-sfi/Scripts/python.exe; cd $R/scripts
one(){ g=$1; O=$J/$g; mkdir -p $O/logs; cp $R/out/forces/stopgo/exp_C_C_hy.npz $O/ 2>/dev/null || cp $R/out/forces/nodup/exp_C_C_hy.npz $O/; cp $R/out/forces/nodup/fixgrid_C_C_hy.npz $O/; touch $O/fixgrid_C_C_hy.npz
 "$P" -u experiments.py $O C_m_cf win=C basis=fixed isobath shalfric sisobath ground groundv allends starts=past twostate h30 v4 memtau=10 mobcls batch jax bch=100 fixfrom=C_hy days=30 hdur relseason reground relslow=0.5 iced cleanfree fitonly > $O/logs/C_m_cf.log 2>&1; echo "$g exit $? $(grep -a '^fit ' $O/logs/C_m_cf.log)"; }
for g in "$@"; do one $g; done
