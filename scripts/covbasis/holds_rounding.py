import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/covbasis")
import numpy as np,pandas as pd
R="C:/Users/miche/iceberg-drift/"
d=pd.read_parquet(R+"out/forces/blind/fixes.parquet"); d=d[~d.grounded].drop_duplicates(["seg","day"]).sort_values(["seg","day"]); d["yr"]=(pd.Timestamp("1976-01-01")+pd.to_timedelta(d.day,"D")).dt.year; d=d[(d.yr>=1992)&(d.yr<=2014)]
X=d[["x","y"]].values; I=pd.MultiIndex.from_arrays([d.seg,d.day]); at=lambda q: np.where((j:=I.get_indexer(pd.MultiIndex.from_arrays([d.seg,d.day+q])))[:,None]>=0,X[j],np.nan)
step=np.hypot(*(X-at(-1)).T); prev=np.hypot(*(at(-1)-at(-2)).T); span=np.hypot(*(at(5)-at(-5)).T); held=(step<.2)&(span>20)
# rounding alone, or a stale report? after a zero day a rounded slow track moves one grid cell, a stale one moves two days' worth
mean=span/10; af=held[np.maximum(np.arange(len(d))-1,0)]&(prev<.2)&(step>=.2)
for a,b in ((2,3),(3,5),(5,8),(8,15)):
    m=(mean>=a)&(mean<b); q=m&af; r=m&(prev>=.2)&(step>=.2); print(f"mean speed {a}-{b} km/day: zero days {np.mean(step[m]<.2):.1%} | step after a zero day / mean speed: median {np.median(step[q]/mean[q]):.2f} (n {q.sum()}) | after a moving day {np.median(step[r]/mean[r]):.2f}")
    rng=np.random.default_rng(0); n=int(m.sum()); th=rng.uniform(0,2*np.pi,n); sp=mean[m]; g=4.46; p=np.array([rng.uniform(0,g,(n,2))+k*np.stack([sp*np.cos(th),sp*np.sin(th)],1) for k in range(3)]); p=np.round(p/g)*g; s1,s2=np.hypot(*(p[1]-p[0]).T),np.hypot(*(p[2]-p[1]).T); z=s1<.2; print(f"      steady motion rounded to 4.46 km: zero days {np.mean(z):.1%} | after a zero day {np.median(s2[z&(s2>.2)]/sp[z&(s2>.2)]) if (z&(s2>.2)).any() else float('nan'):.2f}")
def D(e):
    X=e[["x","y"]].values; s,q=e.seg.values,e.day.values; ok=(s[3:]==s[:-3])&(q[3:]-q[:-3]==3); A=X[2:]-2*X[1:-1]+X[:-2]; a,b=A[:-1][ok],A[1:][ok]; return ((2*(a**2).sum(1)+3*(a*b).sum(1))/2).mean()/(11/3),(-(a*b).sum(1)/2).mean(),int(ok.sum())
print("noise-cancelling 4-day estimate of D: all",D(d),"held days out",D(d[~held]),"held share",held.mean()); print(d[held].groupby("yr").size().to_dict())
