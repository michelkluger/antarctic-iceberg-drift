"""Refit on the years almost without frozen positions (2010-2013), and with freezes added. usage: clean_years.py make | read. Rule in PREREG.md, 2026-12-23."""
import os, sys, shutil, numpy as np, pandas as pd
from coastal import R
from clean_freeze import frozen
if sys.argv[1]=="make":
    d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); X=d[["x","y"]].values; I=pd.MultiIndex.from_arrays([d.seg,d.day]); at=lambda q:np.where((j:=I.get_indexer(pd.MultiIndex.from_arrays([d.seg,d.day+q])))[:,None]>=0,X[j],np.nan)
    w=np.hypot(*(at(5)-at(-5)).T); yr=pd.to_datetime(d.day,unit="D",origin="1976-01-01").dt.year.values; b=np.digitize(w,[40,80]); go=(w>20)&np.isfinite(at(-1)[:,0]); f=frozen(d); pv=np.r_[False,(d.seg.values[1:]==d.seg.values[:-1])&(np.diff(d.day.values)==1)]; pf=np.r_[False,f[:-1]]&pv
    old=go&(yr>=2000)&(yr<2010); C=np.array([[f[old&(b==i)&(pf==s)].mean() for s in (False,True)] for i in range(3)]); print("chance of a frozen day in 2000-09, by distance (rows 20-40, 40-80, 80+ km), after a moving / a frozen day:",C.round(2).tolist())
    m=(yr>=2010)&(yr<2014); print(f"2010-13: {m.sum()} days, {d.seg[m].nunique()} tracks, {d.family[m].nunique()} families")
    for v,seed in (("clean",None),("cfroz0",0),("cfroz1",1)):
        e=d.copy()
        if seed is not None:
            r=np.random.default_rng(seed).random(len(d)); Y=X.copy(); s=False; n=0
            for i in np.flatnonzero(m):
                s=bool(pv[i] and go[i] and r[i]<C[b[i],int(s and pv[i])])
                if s: Y[i]=Y[i-1]; n+=1
            e[["x","y"]]=Y; print(f"  {v}: {n/(m&go).sum():.0%} of travelling days frozen")
        D=f"{R}fake_{v}/"; os.makedirs(D,exist_ok=True); e.to_parquet(D+"fixes.parquet"); shutil.copy(R+"stopgo/exp_A_A_hy.npz",D)
else:
    def key(p): z=np.load(p,allow_pickle=True); n=int(z["NF"]); c=z["c"].astype(float); return np.array([np.diag(z["D"].astype(float)).mean(),(-1/np.real(np.linalg.eigvals(c[n:n+4].reshape(2,2)))).mean(),c[0]])
    t=key(R+"fake_clean/exp_A_A_m_cf.npz")
    for l,p in [("v14, fit A",R+"stopgo/exp_A_A_m_cf.npz"),("v14, fit B",R+"stopgo/exp_B_B_m_cf.npz")]+[(v,f"{R}fake_{v}/exp_A_A_m_cf.npz") for v in ("clean","cfroz0","cfroz1")]:
        q=key(p); print(f"{l:12s} D {q[0]:.1f} ({100*(q[0]/t[0]-1):+.0f}%) memory {q[1]:.2f} ({100*(q[1]/t[1]-1):+.0f}%) map {q[2]:.3f} ({100*(q[2]/t[2]-1):+.0f}%)")
