"""Does v14 underuse a berg's own past 30-day move? Shift of saved clouds, strengths from the other windows and other families. Rule in PREREG.md, 2026-12-23 (reviewer check)."""
import numpy as np
from coastal import R,FAM,past
from missmap import es
rng=np.random.default_rng(0); ED=[30,60,150]
def pct(a,b,f):
    u,i=np.unique(f,return_inverse=True); J=rng.integers(0,len(u),(3000,len(u))); A,B=np.bincount(i,a),np.bincount(i,b); r=100*(B[J].sum(1)/A[J].sum(1)-1); return f"{100*(b.sum()/a.sum()-1):+.2f}% [{np.percentile(r,2.5):+.2f}, {np.percentile(r,97.5):+.2f}]"
for h,s in ((30,""),(90,"_d90")):
    o=[]
    for w in "ABCF":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v14{s}.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); o.append((np.full(k.sum(),w),FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),past(z["seg"],z["day0"],z["x0"])[k]*h/30,z["cl"][k].astype(float),z["xe"][k]))
    w,f,P,c,y=[np.concatenate(v) for v in zip(*o)]; ok=np.isfinite(P).all(1); P=np.nan_to_num(P); K=np.digitize(np.hypot(*P.T)*30/h,ED); r=y-c.mean(1); e0=es(c,y)
    Q=P.copy()
    for k in range(4): j=np.flatnonzero((K==k)&ok); Q[j]=P[rng.permutation(j)]
    print(f"\n== {h} days, moving, n={len(w)}, with past move {ok.mean():.0%}, families={len(set(f))}")
    for lab,X in (("own past move",P),("CONTROL other berg's past move",Q)):
        sh=np.zeros_like(P); B=[]
        for v in "ABCF":
            t=(w!=v)&ok&~np.isin(f,np.unique(f[w==v])); b=np.array([(X[t&(K==k)]*r[t&(K==k)]).sum()/max((X[t&(K==k)]**2).sum(),1e-9) for k in range(4)]); B.append(b.round(2).tolist()); j=(w==v)&ok; sh[j]=b[K[j]][:,None]*X[j]
        assert not sh[~ok].any(); e=es(c+sh[:,None],y); m0,m1=np.hypot(*r.T),np.hypot(*(r-sh).T)
        print(f"{lab}: energy {pct(e0,e,f)} | "+" ".join(f"{v} {pct(e0[w==v],e[w==v],f[w==v])}" for v in "ABCF")); print("   mean miss of cloud mean",pct(m0,m1,f),"| by class",[pct(e0[(K==k)&ok],e[(K==k)&ok],f[(K==k)&ok]) for k in range(4)]); print("   strengths <30, 30-60, 60-150, >150 km, for A B C F:",B)
