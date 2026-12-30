"""How long does an unusual ice state last where the icebergs are? Training years only (rule in PREREG)."""
import numpy as np, pandas as pd
R="C:/Users/miche/iceberg-drift/"; m=np.load(R+"raw/icemotion.npz"); day=m["day"]; v=m["v"]; K=10
last=(pd.Timestamp("2009-12-31")-pd.Timestamp("1976-01-01")).days; keep=day<=last; day=day[keep]; v=v[keep].astype(np.float32); n=len(day)//K; assert (np.diff(day)==1).all()
c=np.stack([np.isfinite(v[k*K:k*K+K,...,0]).mean(0) for k in range(n)]).astype(np.float32); u=np.stack([np.nansum(v[k*K:k*K+K],0)/K for k in range(n)])
Y=365.25/K
def anom(G):
    o=np.empty_like(G)
    for k in range(n):
        j=np.array([q for q in np.round(k+Y*np.arange(-40,41)).astype(int) if 0<=q<n and q!=k]); o[k]=G[k]-G[j].mean(0)   # the year itself is left out
    return o
c,u=anom(c)[:,::-1],anom(u)[:,::-1]
d=pd.read_parquet(R+"out/forces/fixes.parquet"); d=d[~d.grounded&(d.day<=last)&(d.day>=day[0])]
d["k"]=((d.day-day[0])//K).astype(int); d=d.groupby(["seg","k"],as_index=False)[["x","y"]].mean(); ix,iy=[np.round((d[a]+5362.5)/75).astype(int).values for a in "xy"]
yr=int(round(Y))
print("icebergs x 10-day blocks:",len(d)); print("days ahead | motion corr, slope, control | cover corr, slope, control")
for L in range(1,10):
    row=[]
    for G in (u,c):
        def st(l):
            k=d.k.values; g=(k+l<n)&(k<n); a,b=G[k[g],iy[g],ix[g]].ravel(),G[k[g]+l,iy[g],ix[g]].ravel(); return np.corrcoef(a,b)[0,1],(a*b).sum()/(a*a).sum()
        r,s=st(L); row+=[r,s,st(L+yr)[0]]
    print(f"{L*10-9:3d}-{L*10:3d} | "+" ".join(f"{q:+.2f}" for q in row[:3])+" | "+" ".join(f"{q:+.2f}" for q in row[3:]))
