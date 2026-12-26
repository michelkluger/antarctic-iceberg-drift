"""Day-to-day velocity changes of free bergs by period, with and without repeated positions. Exploratory, 2026-12-23."""
import numpy as np,pandas as pd
from coastal import R
from why_stops import spells
d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); on=spells(d)[0]; X=d[["x","y"]].values; s=d.seg.values; t=d.day.values; yr=pd.to_datetime(d.day,unit="D",origin="1976-01-01").dt.year.values
i=np.flatnonzero((s[3:]==s[:-3])&(t[3:]-t[:-3]==3)); u=[X[i+k+1]-X[i+k] for k in range(3)]; ok=~(on[i]|on[i+3])&(~d.grounded.values[i].astype(bool)); sp=np.hypot(*u[1].T); mv=np.minimum.reduce([np.hypot(*q.T) for q in u])>.2
print("free days; daily speed, change of velocity from day to day (rms km/day), its match between successive changes (-0.5 = pure position error, ~0 = real pushes); then only runs without a repeated position")
for a,b in ((2000,2009),(2010,2013),(2014,2017),(2018,2026)):
    for l,m in (("all",ok),("no repeats",ok&mv)):
        k=m&(yr[i]>=a)&(yr[i]<=b)&(sp<60); a1,a2=(u[1]-u[0])[k],(u[2]-u[1])[k]; print(f"{a}-{b} {l:10s} n={k.sum():6d} speed {np.median(sp[k]):.1f} rms change {np.sqrt((a1**2).sum(1).mean()/2):.2f} match {(a1*a2).sum()/np.sqrt((a1**2).sum()*(a2**2).sum()):+.2f}")
print(pd.crosstab(yr[(yr>=2008)&(yr<=2016)],[d.source[(yr>=2008)&(yr<=2016)],d.sensor[(yr>=2008)&(yr<=2016)]]).to_string())
