"""Why does pooling v14 with trees help: wider cloud or knowledge of position? Rule in PREREG.md, 2026-12-23."""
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
FS=np.arange(.8,2.51,.1); RL=("north of 60S","south, over 300 km off","coastal belt")
for h,s in ((30,""),(90,"_d90")):
    o=[]
    for w in "ABC":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v14{s}.npz",allow_pickle=True)); T=tree(w,s); assert np.allclose(z["x0"],T["x0"]) and np.allclose(z["xe"],T["xe"]); k=~z["gpast"].astype(bool); x,y=z["x0"][k],z["xe"][k]; c,t=z["cl"][k].astype(float),T["cl"][k].astype(float); mc,mt=c.mean(1,keepdims=True),t.mean(1,keepdims=True); m=min(c.shape[1],t.shape[1])//2
        pool=lambda a,b:np.concatenate([a[:,::2][:,:m],b[:,::2][:,:m]],1); f_=pool(c,t); half=pool(c,c[:,1:]) ; st=np.stack([es(mc+q*(c-mc),y) for q in FS],1)
        reg=np.where(np.hypot(*x.T)>3340,0,np.where(land.query(x)[0]>300,1,2)); E=[es(c,y),es(f_,y),es(pool(c,t-mt+mc),y),es(c-mc+f_.mean(1,keepdims=True),y),es(half,y)]; o.append([np.full(len(x),w),FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),reg,st]+E+[np.hypot(*(mt-mc)[:,0].T)])
    w,f,reg,st,e0,eP,eS,eM,eH,dm=[np.concatenate(v) for v in zip(*o)]; eW=np.zeros(len(w)); F={}
    for q in "ABC":
        j=w==q; tr=~j&~np.isin(f,np.unique(f[j]))
        for r in range(3): b=st[tr&(reg==r)].sum(0).argmin(); eW[j&(reg==r)]=st[j&(reg==r),b]; F[q,r]=round(float(FS[b]),1)
    print(f"\n===== {h} days, n={len(w)}; stretch factors learned (window, region 0 north / 1 open / 2 coast): {F}"); print("self-check, v14 cloud of the pool's size against the full v14 cloud:",pct(e0,eH,f))
    for r,lab in list(enumerate(RL))+[(-1,"ALL")]:
        j=(reg==r)|(r<0); print(f"{lab} (n={j.sum()}, {len(set(f[j]))} families; tree and v14 centres {np.median(dm[j]):.0f} km apart)")
        for n,e in (("full pool",eP),("W v14 stretched",eW),("S trees' spread only",eS),("P trees' position only",eM)): print(f"   {n:24s} vs v14 {pct(e0[j],e[j],f[j])}")
        print("   full pool vs W",pct(eW[j],eP[j],f[j]),"| full pool vs S",pct(eS[j],eP[j],f[j]),"| full pool vs P",pct(eM[j],eP[j],f[j]),"| best single stretch in hindsight",round(float(FS[st[j].sum(0).argmin()]),1),pct(e0[j],st[j][:,st[j].sum(0).argmin()],f[j]))
