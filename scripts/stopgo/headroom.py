"""Exploratory, no new model: where does v14 lose, and is the loss learnable? Saved clouds only (A,B,C; F for v14 alone)."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts"); sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/stopgo"); os.chdir("C:/Users/miche/iceberg-drift/scripts/stopgo")
from coastal import R,FAM,past,G,grid_at
from missmap import es
from miss_shape import gm
rng=np.random.default_rng(0)
def fams(s): return FAM.reindex(s).to_numpy(object).astype(str)
def boot(f,n=2000):
    u,i=np.unique(f,return_inverse=True); return i,rng.integers(0,len(u),(n,len(u)))
def ratio(a,b,f):   # % change of mean b vs a, family blocks
    i,J=boot(f); A,B=np.bincount(i,a),np.bincount(i,b); r=100*(B[J].sum(1)/A[J].sum(1)-1); return f"{100*(b.sum()/a.sum()-1):+.1f}% [{np.percentile(r,2.5):+.1f}, {np.percentile(r,97.5):+.1f}]"
def slope(X,y,f):   # y,X (n,2) and (n,p,2): shared coefs, family-block CI
    i,J=boot(f); p=X.shape[1]; n=i.max()+1; g=np.zeros((n,p,p)); m=np.zeros((n,p)); np.add.at(g,i,np.einsum("npk,nqk->npq",X,X)); np.add.at(m,i,np.einsum("npk,nk->np",X,y))
    c=np.linalg.solve(g.sum(0),m.sum(0)); b=np.linalg.solve(g[J].sum(1),m[J].sum(1)[...,None])[...,0]; return " ".join(f"{c[k]:+.2f} [{np.percentile(b[:,k],2.5):+.2f}, {np.percentile(b[:,k],97.5):+.2f}]" for k in range(p))
def tree(w,s):
    for d in (R,R+"stopgo/"):
        for n in ("mc_treesplushistcloud_past","mc_treesplushist_past"):
            p=f"{d}detail_x_{w}_{n}{s}.npz"
            if os.path.exists(p):
                z=dict(np.load(p,allow_pickle=True))
                if "cl" in z: return z
for h,s in ((30,""),(90,"_d90")):
    o=[]
    for w in "ABCF":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v14{s}.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); x=z["x0"][k]; y=z["xe"][k]; c=z["cl"][k].astype(float); T=tree(w,s) if w!="F" else None
        P30=past(z["seg"],z["day0"],z["x0"])[k]; g=gm(c); e0=es(c,y); et=ep=np.full(len(x),np.nan); t=gp=np.full_like(x,np.nan)
        if T is not None:
            assert np.allclose(z["x0"],T["x0"]) and np.allclose(z["xe"],T["xe"]); tc=T["cl"][k].astype(float); t=gm(tc); m=min(c.shape[1],tc.shape[1])//2; pc=np.concatenate([c[:,::2][:,:m],tc[:,::2][:,:m]],1); et,ep,gp=es(tc,y),es(pc,y),gm(pc)
        else: print("no trees for",w)
        o.append((np.full(len(x),w),fams(z["seg"][k]),x,y,g,t,gp,P30,grid_at(np,G,"hs",x),e0,et,ep,z["day0"][k].astype(float)))
    w,f,x,y,g,t,gp,P,hs,e0,et,ep,day=[np.concatenate(v) for v in zip(*o)]; pm=np.hypot(*P.T); real,fc=y-x,g-x; rd,fd=np.hypot(*real.T),np.hypot(*fc.T); miss=np.hypot(*(y-g).T); q=w!="F"
    print(f"\n===== {h} d, moving, n={len(w)} families={len(set(f))}; v14 mean miss {miss.mean():.1f} median {np.median(miss):.1f}")
    print("perfect distance, forecast direction: mean miss",round(np.hypot(*(real-fc/np.maximum(fd,1e-6)[:,None]*rd[:,None]).T).mean(),1),"| perfect direction, forecast distance:",round(np.hypot(*(real-real/np.maximum(rd,1e-6)[:,None]*fd[:,None]).T).mean(),1))
    print("POOL v14+trees 50/50 energy vs v14",ratio(e0[q],ep[q],f[q]),"| vs trees",ratio(et[q],ep[q],f[q]),"| trees vs v14",ratio(e0[q],et[q],f[q]))
    for v in "ABC": j=w==v; print("  ",v,"pool vs v14",ratio(e0[j],ep[j],f[j]),"| median v14/trees/pool",*[round(float(np.median(np.hypot(*(y-a)[j].T))),1) for a in (g,t,gp)])
    print("residual (truth - v14) on (trees - v14): b",slope((t-g)[q][:,None],(y-g)[q],f[q]))
    pp=np.nan_to_num(P); print("residual on own past 30-day move x h/30: b",slope((pp*h/30)[:,None],(y-g),f))
    order=np.argsort(-miss); print("worst 10% hold",f"{(miss**2)[order[:len(w)//10]].sum()/(miss**2).sum():.0%} of squared miss; of them too short (real>1.5x forecast): {np.mean(rd[order[:len(w)//10]]>1.5*fd[order[:len(w)//10]]):.0%}, too long: {np.mean(rd[order[:len(w)//10]]*1.5<fd[order[:len(w)//10]]):.0%}")
    top=pd.Series(miss**2).groupby(f).sum().sort_values(ascending=False); print("families holding half of squared miss:",int((top.cumsum()<top.sum()/2).sum()+1),"of",len(top),"| top 5:",dict((top/top.sum()).head(5).round(2)))
    cuts={"depth <500":hs<500,"500-2000":(hs>=500)&(hs<2000),"2000-3500":(hs>=2000)&(hs<3500),">3500":hs>=3500,"past <30 km":pm<30,"30-60":(pm>=30)&(pm<60),"60-150":(pm>=60)&(pm<150),">150":pm>=150,"East x>0":x[:,0]>0,"West x<0":x[:,0]<=0}
    for n,j in cuts.items():
        jq=j&q; print(f"  {n:12s} {j.mean():4.0%} of starts, {e0[j].sum()/e0.sum():4.0%} of energy, {(miss**2)[j].sum()/(miss**2).sum():4.0%} of sq miss | real/forecast mean distance {rd[j].mean():.0f}/{fd[j].mean():.0f} | trees vs v14 {ratio(e0[jq],et[jq],f[jq])} | pool vs v14 {ratio(e0[jq],ep[jq],f[jq])} | past-move b {slope((pp*h/30)[j][:,None],(y-g)[j],f[j])}")
