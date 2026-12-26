"""Which share of trees is best in the mixture with v14? Shares learned on other windows and families. Rule in PREREG.md, 2026-12-23."""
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
WS=np.linspace(0,1,21); N=lambda a:np.hypot(a[...,0],a[...,1])
def parts(c,t,y):                                      # mixture energy is exact from five mean distances
    n=min(150,c.shape[1],t.shape[1]); c,t=c[:,:n],t[:,:n]; u=n/(n-1); D=lambda a,b:np.stack([N(a[i][:,None]-b[i][None]).mean() for i in range(len(a))])
    return np.stack([N(c-y[:,None]).mean(1),N(t-y[:,None]).mean(1),D(c,c)*u,D(t,t)*u,D(c,t)],1)
def mix(p,q): return (1-q)*p[:,0]+q*p[:,1]-.5*((1-q)**2*p[:,2]+q*q*p[:,3]+2*q*(1-q)*p[:,4])
for h,s in ((30,""),(90,"_d90")):
    o=[]
    for w in "ABC":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v14{s}.npz",allow_pickle=True)); T=tree(w,s); assert np.allclose(z["x0"],T["x0"]) and np.allclose(z["xe"],T["xe"]); k=~z["gpast"].astype(bool); x,y=z["x0"][k],z["xe"][k]
        o.append([np.full(len(x),w),FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),np.where(np.hypot(*x.T)>3340,0,np.where(land.query(x)[0]>300,1,2)),parts(z["cl"][k].astype(float),T["cl"][k].astype(float),y)])
    w,f,reg,p=[np.concatenate(v) for v in zip(*o)]; M=np.stack([mix(p,q) for q in WS],1); assert np.allclose(M[:,0],p[:,0]-.5*p[:,2]); e5=M[:,10]; one=np.zeros(len(w)); per=np.zeros(len(w)); C={}
    for v in "ABC":
        j=w==v; tr=~j&~np.isin(f,np.unique(f[j])); b=M[tr].sum(0).argmin(); one[j]=M[j,b]; C[v]=[round(float(WS[b]),2)]
        for r in range(3): q=j&(reg==r); b=M[tr&(reg==r)].sum(0).argmin(); per[q]=M[q,b]; C[v].append(round(float(WS[b]),2))
    print(f"\n===== {h} days, n={len(w)}; tree share learned for each window [one, north of 60S, open, coast]: {C}")
    print("50/50 vs v14",pct(M[:,0],e5,f),"| one learned share vs 50/50",pct(e5,one,f),"| share per region vs 50/50",pct(e5,per,f),"| one learned share vs v14",pct(M[:,0],one,f))
    print("hindsight, all:",{f"{q:.0%}":f"{100*(M[:,i].sum()/M[:,0].sum()-1):+.1f}%" for i,q in enumerate(WS) if i%2==0})
    for r,lab in enumerate(("north of 60S","open water south","coastal belt")): j=reg==r; b=M[j].sum(0).argmin(); print(f"  {lab}: best share in hindsight {WS[b]:.0%}, against 50/50 {pct(e5[j],M[j,b],f[j])}; per-region learned vs 50/50 {pct(e5[j],per[j],f[j])}")
    u,i=np.unique(f,return_inverse=True); S=np.stack([np.bincount(i,M[:,q]) for q in range(21)],1); J=rng.integers(0,len(u),(4000,len(u))); print("  range of the best share when families are redrawn (95%):",np.percentile(WS[S[J].sum(1).argmin(1)],[2.5,97.5]))
