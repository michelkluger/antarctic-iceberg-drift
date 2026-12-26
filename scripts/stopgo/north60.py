"""v14, trees and a 50/50 pool by region. Exploratory, saved clouds. PREREG.md 2026-12-23."""
import os, numpy as np
from scipy.spatial import cKDTree
from coastal import R,FAM,past,G,grid_at
from missmap import es
from miss_shape import gm
a=np.arange(-5000,5001,10.); gg=np.stack(np.meshgrid(a,a,indexing="ij"),-1).reshape(-1,2); land=cKDTree(gg[(grid_at(np,G,"hs",gg)<=1)&(np.hypot(*gg.T)<3000)])
rng=np.random.default_rng(0)
def pct(A,B,f):
    u,i=np.unique(f,return_inverse=True); p,q=np.bincount(i,A),np.bincount(i,B); J=rng.integers(0,len(u),(4000,len(u))); r=100*(q[J].sum(1)/p[J].sum(1)-1); return f"{100*(q.sum()/p.sum()-1):+.1f}% [{np.percentile(r,2.5):+.1f}, {np.percentile(r,97.5):+.1f}]"
def tree(w,s):
    for d in (R,R+"stopgo/"):
        for n in ("mc_treesplushistcloud_past","mc_treesplushist_past"):
            p=f"{d}detail_x_{w}_{n}{s}.npz"
            if os.path.exists(p):
                z=dict(np.load(p,allow_pickle=True))
                if "cl" in z: return z
d2=lambda c:np.hypot(*(c-gm(c)[:,None]).transpose(2,0,1))
for h,s in ((30,""),(90,"_d90")):
    o=[]
    for w in "ABC":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v14{s}.npz",allow_pickle=True)); T=tree(w,s); assert np.allclose(z["x0"],T["x0"]) and np.allclose(z["xe"],T["xe"]); k=~z["gpast"].astype(bool); x,y=z["x0"][k],z["xe"][k]; c,t=z["cl"][k].astype(float),T["cl"][k].astype(float); m=min(c.shape[1],t.shape[1])//2; p=np.concatenate([c[:,::2][:,:m],t[:,::2][:,:m]],1); row=[np.full(len(x),w),FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),x,np.hypot(*past(z["seg"],z["day0"],z["x0"])[k].T),np.hypot(*(y-x).T)]
        for q in (c,t,p): g=gm(q); e=np.hypot(*(y-g).T); r9=np.percentile(d2(q),90,axis=1); row+=[e,es(q,y),r9,e<=r9]
        o.append(row+[es(x[:,None]+rng.normal(0,.01,(len(x),20,2)),y)])
    v=[np.concatenate(q) for q in zip(*o)]; w,f,x,pm,real=v[:5]; M={n:v[5+4*i:9+4*i] for i,n in enumerate(("v14","trees","pool"))}; e0=v[17]; n60=np.hypot(*x.T)>3340; cd=land.query(x)[0]
    print(f"\n===== {h} days, moving, n={len(w)}")
    for lab,j in (("north of 60S",n60),("south, over 300 km off",~n60&(cd>300)),("coastal belt",~n60&(cd<=300)),("ALL",w!="")):
        print(f"{lab}: n={j.sum()} families={len(set(f[j]))} past month {np.nanmean(pm[j]):.0f} km, real move {real[j].mean():.0f} km"); 
        for n,(e,E,r9,i9) in M.items(): print(f"   {n:5s} median {np.median(e[j]):5.0f} average {e[j].mean():5.0f} | average miss / real move {e[j].mean()/real[j].mean():.2f} | radius of 90% area {np.median(r9[j]):4.0f}, holds {i9[j].mean():.0%} | energy vs stays put {100*(E[j].sum()/e0[j].sum()-1):+.0f}%")
        print("   energy: trees vs v14",pct(M["v14"][1][j],M["trees"][1][j],f[j]),"| pool vs v14",pct(M["v14"][1][j],M["pool"][1][j],f[j]),"| by window",{q:pct(M["v14"][1][j&(w==q)],M["pool"][1][j&(w==q)],f[j&(w==q)]) if (j&(w==q)).sum()>9 else "few" for q in "ABC"})
        L=j&~np.isin(f,["B15","B09"]); print("   pool vs v14 without B15 and B09",pct(M["v14"][1][L],M["pool"][1][L],f[L]))
    print("same past speed, 60-250 km a month:")
    for lab,j in (("north of 60S",n60),("coastal belt",~n60&(cd<=300))): q=j&(pm>=60)&(pm<250); print(f"   {lab}: n={q.sum()} past {pm[q].mean():.0f} real {real[q].mean():.0f} v14 median {np.median(M['v14'][0][q]):.0f} average {M['v14'][0][q].mean():.0f}")
