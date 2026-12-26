"""experiments_blind.py = experiments.py with the blind windows and the two leaks closed. The original stays untouched (it is frozen). Rule in stopgo/PREREG.md, 'Blind rebuild'."""
import os, pandas as pd
R="C:/Users/miche/iceberg-drift/"; s=open(R+"scripts/experiments.py",encoding="utf-8").read().replace("\r\n","\n")
def rep(a,b,n=1):
    global s; assert s.count(a)==n,(a,s.count(a)); s=s.replace(a,b)
rep('"ALL": (2100, None, None)}[WIN]','"I": (2009, 2010, 2014), "J": (2014, 2015, 2019), "G": (2019, 2020, 2026), "M": (2019, 2026, 2026), "ALL": (2100, None, None)}[WIN]')
rep('ice = Ice(RAW); assert ice.ok, "no raw/seaice"','ice = Ice(RAW); assert ice.ok, "no raw/seaice"; ice.clim = np.stack([np.nanmean(ice.c[(ice.month % 12 == k) & (ice.month // 12 <= TRAIN_END)], 0) for k in range(12)])')
rep('assert A["relreal"] in ("1", "2") and (A["relreal"] == "1" or "relseason" in A), "relreal=2 needs relseason"','assert A["relreal"] == "0", "blind: no radar share"')
rep('RL = np.array([[.72, .62, .51, .51]] * 3 if A["relreal"] == "1" else [[.65, .48, .31, .31], [.77, .70, .64, .64], [1, 1, 1, 1]])','RL = np.ones((3, 4))')
rep('1 - (1 - P0) * .62','1 - (1 - P0) * 1.0'); rep(' ** 30) * .72) ** (1 / 30)',' ** 30) * 1.0) ** (1 / 30)'); rep('PY[b0_, w0_] / .72','PY[b0_, w0_] / 1.0')
open(R+"scripts/experiments_blind.py","w",encoding="utf-8").write(s)
f=pd.read_parquet(R+"out/forces/fixes.parquet"); y=(pd.Timestamp("1976-01-01")+pd.to_timedelta(f.day,"D")).dt.year
for d,k in (("blind",y<=2019),("blind_test",y<=2100)): os.makedirs(R+f"out/forces/{d}/logs",exist_ok=True); f[k].to_parquet(R+f"out/forces/{d}/fixes.parquet"); print(d,int(k.sum()),"fixes to",int(y[k].max()))
