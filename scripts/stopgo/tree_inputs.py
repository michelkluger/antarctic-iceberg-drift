"""Which input gives the trees the position knowledge that v14 lacks? Leave-one-group-out. Rule in PREREG.md, 2026-12-23."""
import sys, os, numpy as np, pandas as pd
from coastal import R,FAM
from missmap import es
from weak_sectors import sector
HERE=os.path.dirname(os.path.abspath(__file__)); src=open(os.path.join(HERE,"..","models_compare.py"),encoding="utf-8").read().split('print(f"[{WIN}] train')[0].replace(", torch\n","\n",1)
GR=dict(motion=[2,3,7,8,9,10,11]+list(range(13,21)),place=[0,1],depth=[6],month=[4,5],ice=[12]); assert sorted(sum(GR.values(),[]))==list(range(21))
rng=np.random.default_rng(0); O={}
for w in "ABC":
    sys.argv=["models_compare.py",R.rstrip("/"),w,"past","plus","hist","only=trees"]; N={"__name__":"mc"}; exec(src,N); Ftr,Fte,Ytr,tea,Xv=N["Ftr"],N["Fte"],N["Ytr"],N["tea"],N["Xv"]; assert Ftr.shape[1]==21
    z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v14.npz",allow_pickle=True)); T=np.load(f"{R}detail_x_{w}_mc_treesplushist_past.npz",allow_pickle=True); assert np.allclose(z["x0"],Xv[tea]) and np.allclose(T["x0"],z["x0"]) and np.allclose(T["xe"],z["xe"])
    k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); mc=c.mean(1); y=z["xe"][k]; x=z["x0"][k]; best=None
    for i,mk in enumerate(N["grids"]["trees"]):
        P=Xv[tea]+mk().fit(Ftr,Ytr).predict(Fte); d=float(np.median(np.hypot(*(P-T["mu"]).T)))
        if best is None or d<best[0]: best=(d,i,mk,P)
        if d<.01: break
    print(f"window {w}: {len(Ftr)} training pairs, settings #{best[1]}, median distance from the saved forecast {best[0]:.3f} km",flush=True); mk=best[2]
    def fit(cols,extra=False):
        a,b=Ftr[:,cols],Fte[:,cols]
        if extra: a,b=np.c_[a,rng.normal(size=len(a))],np.c_[b,rng.normal(size=len(b))]
        return Xv[tea]+mk().fit(a,Ytr).predict(b)
    PR={"full":best[3],"noise column":fit(list(range(21)),True)}|{"without "+g:fit([i for i in range(21) if i not in q]) for g,q in GR.items()}
    mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"][k].astype(float),"D")).month.values
    r=dict(f=FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),sc=sector(x),mo=mo,w=np.full(len(x),w),e0=es(c,y))
    for n,P in PR.items(): r["E "+n]=es(c+.5*(P[k]-mc)[:,None],y); r["m "+n]=np.hypot(*(P[k]-y).T)
    for a,b in r.items(): O.setdefault(a,[]).append(b)
O={a:np.concatenate(b) for a,b in O.items()}; f=O["f"]; V=[n[2:] for n in O if n.startswith("E ")]
def pct(a,b,base,f):
    u,i=np.unique(f,return_inverse=True); p,q,s=np.bincount(i,a),np.bincount(i,b),np.bincount(i,base); J=rng.integers(0,len(u),(4000,len(u))); r=100*(q-p)[J].sum(1)/s[J].sum(1); return 100*(q-p).sum()/s.sum(),f"{100*(q-p).sum()/s.sum():+.1f} [{np.percentile(r,2.5):+.1f}, {np.percentile(r,97.5):+.1f}]"
for lab,j in (("NORTH OF 60S (the rule)",O["sc"]==4),("ALL",f!=""),("Amundsen-Bellingshausen",O["sc"]==3),("December-February",np.isin(O["mo"],[12,1,2])),("south of 60S, December-February",np.isin(O["mo"],[12,1,2])&(O["sc"]<4))):
    g=pct(O["e0"][j],O["E full"][j],O["e0"][j],f[j]); print(f"\n{lab}: n={j.sum()}, {len(set(f[j]))} families")
    for n in V:
        v=pct(O["e0"][j],O["E "+n][j],O["e0"][j],f[j]); l=pct(O["E full"][j],O["E "+n][j],O["e0"][j],f[j]); q=j&~np.isin(f,["B15","B09"]); l2=pct(O["E full"][q],O["E "+n][q],O["e0"][q],f[q])
        print(f"   {n:16s} vs v14 {v[1]} % | loss against full {l[1]} pts, {-100*l[0]/g[0]:4.0f}% of the gain; without B15, B09 {l2[1]} | trees' own median miss {np.median(O['m '+n][j]):.0f} km")
