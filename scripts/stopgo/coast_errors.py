"""What do v14's lasting errors near the coast look like, and does a place correction help on unseen years? Rule in PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from coastal import R,G,grid_at,rot,inv
from missmap import es
import steady_side_load as S
from weak_sectors import SEC,sector
O=R+"stopgo/"; FX=R+"fixes.parquet"
def get(p,src,fam=None):
    e=S.load(p,src,fam); z=dict(np.load(p,allow_pickle=True)); ix={(s,int(q)):i for i,(s,q) in enumerate(zip(z["seg"],z["day0"]))}; j=np.array([ix[(s,q)] for s,q in zip(e.seg,e.day)]); x=z["x0"][j]; g=np.stack([grid_at(np,G,"gx",x),grid_at(np,G,"gy",x)],-1); L=np.hypot(*g.T); h=grid_at(np,G,"hs",x); k=(h<2000)&(L>0)
    c=z["cl"][j].astype(float); return dict(x=x[k],xe=z["xe"][j][k].astype(float),c=c[k],m=c[k].mean(1)-x[k],r=z["xe"][j][k]-c[k].mean(1),e=(g/np.maximum(L,1e-9)[:,None])[k],h=h[k],f=e.fam.values[k])
def ci(v,f):
    u,i=np.unique(f,return_inverse=True); N,Z=np.bincount(i),np.bincount(i,v); J=np.random.default_rng(1).integers(0,len(u),(4000,len(u))); b=Z[J].sum(1)/N[J].sum(1); q=np.percentile(b,[2.5,97.5]); return f"{v.mean():+.1f} [{q[0]:+.1f}, {q[1]:+.1f}]{'*' if q[0]*q[1]>0 else ''}"
B,A,T=get(O+"detail_x_B_B_m_sp.npz",FX),get(O+"detail_x_A_A_m_sp.npz",FX),get(O+"detail_x_A_A_m_spt.npz",FX); F=get(R+"fake_exact0/detail_x_A_A_m_sp.npz",R+"fake_exact0/fixes.parquet",1)
print("PART 1, km per 10 days")
for l,d in (("CONTROL fake",F),("2010-13 (main)",B),("2014-17",A),("2000-09",T)):
    sec=sector(d["x"]); sets=[("all",np.ones(len(d["f"]),bool)),("<500 m",d["h"]<500),("500-2000 m",d["h"]>=500)]+([(SEC[q],sec==q) for q in range(4)] if l!="CONTROL fake" else [])
    for n,k in sets:
        if len(set(d["f"][k]))<6: print(f"  {l}, {n}: too few ({k.sum()}, {len(set(d['f'][k]))} fam)"); continue
        r,m,e,f=(d[q][k] for q in ("r","m","e","f")); s,sm=rot(r,e),rot(m,e); u=m/np.maximum(np.hypot(*m.T),1e-9)[:,None]
        print(f"  {l}, {n} (n={k.sum()}, {len(set(f))} fam): along slope {ci(s[:,1],f)} (forecast {sm[:,1].mean():+.1f}); down slope {ci(s[:,0],f)} (forecast {sm[:,0].mean():+.1f}); along the forecast direction {ci((r*u).sum(1),f)} (forecast {np.hypot(*m.T).mean():.1f}); without B15, B09 along slope {ci(s[~np.isin(f,['B15','B09']),1],f[~np.isin(f,['B15','B09'])])}",flush=True)
print("\nPART 2, 10-day energy score, change by the correction (minus = better)"); tr=cKDTree(T["x"])
def place(x):
    o=np.zeros((len(x),2))
    for i,j in enumerate(tr.query_ball_point(x,100)):
        if len(j): u=np.unique(T["f"][j]); j=np.array(j); o[i]=np.mean([T["r"][j[T["f"][j]==q]].mean(0) for q in u],0)*len(u)/(len(u)+2)
    return o
s=rot(T["r"],T["e"]); BD=[(0,500),(500,2000)]; two=[np.mean([s[(T["h"]>=a)&(T["h"]<b)&(T["f"]==q)].mean(0) for q in np.unique(T["f"][(T["h"]>=a)&(T["h"]<b)])],0) for a,b in BD]; print("depth-band numbers (down, along):",np.round(two,1).tolist())
for l,d in (("2010-13",B),("2014-17",A)):
    e0=es(d["c"],d["xe"]); p=place(d["x"]); q=np.zeros_like(p)
    for (a,b),v in zip(BD,two): k=(d["h"]>=a)&(d["h"]<b); q[k]=inv(np.tile(v,(k.sum(),1)),d["e"][k])
    for n,v in (("place map",p),("two numbers per depth",q),("CONTROL place map turned 90",np.stack([-p[:,1],p[:,0]],-1))):
        e1=es(d["c"]+v[:,None],d["xe"]); u,i=np.unique(d["f"],return_inverse=True); X,Y=np.bincount(i,e1),np.bincount(i,e0); J=np.random.default_rng(1).integers(0,len(u),(4000,len(u))); z=100*(X[J].sum(1)/Y[J].sum(1)-1); g=~np.isin(d["f"],["B15","B09"])
        print(f"  {l}, {n}: {100*(e1.sum()/e0.sum()-1):+.2f}% [{np.percentile(z,2.5):+.2f}, {np.percentile(z,97.5):+.2f}]; without B15, B09 {100*(e1[g].sum()/e0[g].sum()-1):+.2f}%; families equal {100*(X/Y-1).mean():+.2f}%; mean size of the shift {np.hypot(*v.T).mean():.1f} km",flush=True)
