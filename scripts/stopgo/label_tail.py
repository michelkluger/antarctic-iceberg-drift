"""Does the forward-looking stuck flag leave the end of every stop inside the free-drift data? See PREREG.md, 2026-12-23 (label_tail)."""
import numpy as np, pandas as pd
from why_stops import spells,grid_at,R
from coastal import FAM
G={k:v.astype(float) for k,v in np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz").items()}
d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); dt=pd.to_datetime(d.day,unit="D",origin="1976-01-01").dt; d=d[dt.year<=2013].reset_index(drop=True); mon=pd.to_datetime(d.day,unit="D",origin="1976-01-01").dt.month.values
on,beg=spells(d); g=d.grounded.values.astype(bool); s=d.seg.to_numpy(object); t=d.day.values.astype(float); X=d[["x","y"]].values.astype(float); h=grid_at(np,G,"hs",X); fam=FAM.reindex(s).to_numpy(object).astype(str); n=len(d)
same=lambda k:np.r_[s[k:]==s[:-k],np.zeros(k,bool)]
nx=same(1)&np.r_[np.diff(t)==1,False]; sp=np.full(n,np.nan); sp[:-1]=np.hypot(*(X[1:]-X[:-1]).T); V=np.full((n,2),np.nan); V[:-1]=X[1:]-X[:-1]
key=pd.Series(np.arange(n),index=pd.MultiIndex.from_arrays([s,t])); key=key[~key.index.duplicated()]
j=key.reindex(pd.MultiIndex.from_arrays([s,t+30])).to_numpy(float); ok=np.isfinite(j); d30=np.full(n,np.nan); d30[ok]=np.hypot(*(X[j[ok].astype(int)]-X[ok]).T)
rng=np.random.default_rng(0)
B=((0,350),(350,600),(600,1000),(1000,2000),(2000,9999))
print("free-labelled days that lie inside a stop, and mean daily move of free days with / without them")
for a,b in B:
    k=~g&nx&(h>=a)&(h<b); q=k&~on; m=np.hypot(*V[k].mean(0)),np.hypot(*V[q].mean(0)); print(f"  {a}-{b} m: {np.mean(on[k]):.1%} of {k.sum()} | mean speed {sp[k].mean():.2f} -> {sp[q].mean():.2f} km/day (x{sp[q].mean()/sp[k].mean():.2f}); median 30-day distance {np.nanmedian(d30[k]):.0f} -> {np.nanmedian(d30[q]):.0f} km")
warm=(mon>=10)|(mon<=3); cell=np.digitize(h,[200,400,600,1000,2000])*2+warm
flag=np.flatnonzero(nx[:-1]&g[:-1]&~g[1:])+1                                          # first free-labelled day after a stuck day
true=np.flatnonzero(nx[:-1]&on[:-1]&~on[1:])+1                                        # first day 15 km away from where it stopped
def since(ev):
    o=np.full(n,np.inf); last=-1; e=np.zeros(n,bool); e[ev]=True
    for i in range(n):
        if i==0 or s[i]!=s[i-1]: last=np.inf
        if e[i]: last=t[i]
        o[i]=t[i]-last if np.isfinite(last) else np.inf
    return o
def ratio(ev,free,lab):
    a=since(ev); u=free&np.isfinite(d30)&(a>120); med={c:np.nanmedian(d30[u&(cell==c)]) for c in np.unique(cell) if (u&(cell==c)).sum()>50}; e=np.array([i for i in ev if np.isfinite(d30[i]) and cell[i] in med]); r=np.array([d30[i] for i in e]); q=np.array([med[cell[i]] for i in e]); f=np.unique(fam[e],return_inverse=True)[1]; J=[np.concatenate([np.flatnonzero(f==c) for c in rng.integers(0,f.max()+1,f.max()+1)]) for _ in range(500)]
    st=lambda k:(np.median(r[k]/q[k]),r[k].mean()/q[k].mean()); b=np.array([st(k) for k in J]); lo,hi=np.percentile(b,[2.5,97.5],axis=0); m=st(np.arange(len(e))); print(f"  {lab}: n={len(e)} families={f.max()+1} | 30-day distance after release / usual: median ratio {m[0]:.2f} [{lo[0]:.2f}, {hi[0]:.2f}], ratio of means {m[1]:.2f} [{lo[1]:.2f}, {hi[1]:.2f}]")
print("distance in the 30 days after a release (usual: free days more than 120 days after one, same depth and half-year)")
ratio(flag,~g,"dated by the flag, usual = free-labelled days      "); ratio(flag,~g&~on,"dated by the flag, usual = days outside stops       "); ratio(true,~g&~on,"dated by the first day 15 km away, outside stops    ")
i=[int(np.searchsorted(true,q)) for q in flag]; lag=[t[true[a]]-t[q] for a,q in zip(i,flag) if a<len(true) and s[true[a]]==s[q] and t[true[a]]-t[q]<=60]; print("days from the flag's release to being 15 km away: median",np.median(lag),"quartiles",np.percentile(lag,[25,75]),"n",len(lag))
