"""Exploratory: slope of giants on nearby ice when only the part of ice motion shared with a second, independent record (wind, or ice-motion maps) is used. Not diluted by scatter in the nearby-ice measurement."""
import numpy as np,pandas as pd
z=pd.read_parquet("C:/Users/miche/iceberg-drift/raw/s1/giants/pace_wind.parquet"); rg=np.random.default_rng(3); V=lambda q,a,b:np.r_[q[a],q[b]]
def des(q,*c): n=len(q); return np.stack([V(q,*k) for k in c]+[np.r_[np.ones(n),np.zeros(n)],np.r_[np.zeros(n),np.ones(n)]],1)
def ols(q,b): return np.linalg.lstsq(des(q,("cx"+b,"cy"+b)),V(q,"bx","by"),rcond=None)[0][0]
def iv(q,b,ins): Z=des(q,*ins); x=V(q,"cx"+b,"cy"+b); xh=Z@np.linalg.lstsq(Z,x,rcond=None)[0]; n=len(q); return np.linalg.lstsq(np.c_[xh,Z[:,-2:]],V(q,"bx","by"),rcond=None)[0][0]
z["wxr"],z["wyr"]=-z.wy,z.wx; w=[("wx","wy"),("wxr","wyr")]; rn=[("cxr","cyr")]
for b,lab in (("b","20-45 km"),("a","5-20 km")):
    q=z[z["cx"+b].notna()&z.cxr.notna()].reset_index(drop=True); ix=[np.flatnonzero(q.family.values==k) for k in q.family.unique()]; D=[np.concatenate([ix[a] for a in rg.integers(0,len(ix),len(ix))]) for _ in range(2000)]
    for n,f in (("plain",lambda h:ols(h,b)),("part shared with wind",lambda h:iv(h,b,w)),("part shared with ice maps",lambda h:iv(h,b,rn)),("shared with ice maps, over 3000 m",lambda h:iv(h[h.dc==2],b,rn)),("shared with ice maps, under 1000 m",lambda h:iv(h[h.dc==0],b,rn))): v=[f(q.iloc[d]) for d in D]; print(f"ice {lab} {n:36s} {f(q):.2f} [{np.nanpercentile(v,2.5):.2f}, {np.nanpercentile(v,97.5):.2f}] pairs {len(q)}")
