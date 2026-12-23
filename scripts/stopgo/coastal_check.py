"""Follow-up of coastal.py (exploratory, see PREREG.md): is the ocean model's coastal current any good there, and does a current measured from other bergs explain the shortfall?"""
import numpy as np
from scipy.spatial import cKDTree
import coastal as K
d=K.fx[~K.fx.grounded.astype(bool)].copy(); g=d.groupby("seg"); dt=g.day.shift(-1)-d.day
for c in "xy": d["v"+c]=(g[c].shift(-1)-d[c])/dt
yr=(np.datetime64("1976-01-01")+d.day.values.astype("timedelta64[D]")).astype("datetime64[Y]").astype(int)+1970
V=d.assign(yr=yr)[(dt==1).values&(np.hypot(d.vx,d.vy)<60).values]; SP={"A":(0,2013),"B":(0,2009),"C":(2000,2017),"F":(2000,2017)}
def bergs(q):                                         # mean velocity of other families' moving bergs within 60 km, training years
    out=np.full((len(q["w"]),2),np.nan)
    for w,(a,b) in SP.items():
        t=V[(V.yr>=a)&(V.yr<=b)]; X=t[["x","y"]].values; U=t[["vx","vy"]].values; F=t.family.astype(str).values; T=cKDTree(X)
        for n in np.flatnonzero(q["w"]==w):
            j=np.array(T.query_ball_point(q["x"][n],60),int); j=j[F[j]!=q["f"][n]] if len(j) else j
            if len(j)>=30 and len(np.unique(F[j]))>=3: out[n]=np.mean([U[j[F[j]==k]].mean(0) for k in np.unique(F[j])],0)      # each family counts once
    return out
def mean_ci(v,f): u,i=np.unique(f,return_inverse=True); s=np.bincount(i,v); n=np.bincount(i); J=np.random.default_rng(0).integers(0,len(u),(4000,len(u))); b=s[J].sum(1)/n[J].sum(1); return f"{v.mean():+.1f} [{np.percentile(b,2.5):+.1f}, {np.percentile(b,97.5):+.1f}]"
for h in (30,90):
    q=K.load(h); q["go"]=q["y"]-q["x"]; q["Z"]=np.zeros_like(q["go"]); ok=q["d"]<=50; fast=ok&(q["s"]>60); mid=ok&(q["s"]<=60); print(f"\n== {h} days")
    al=K.rot(q["r"],q["e"]); go=K.rot(q["go"],q["e"]); mo=go-al
    for lab,k in (("fast",fast),("moved 15-60 km",mid)): print(f"(3) {lab} n={k.sum()}: along the coast real {mean_ci(go[k,1],q['f'][k])}, model {mean_ci(mo[k,1],q['f'][k])}, shortfall {mean_ci(al[k,1],q['f'][k])} km; "+" ".join(w+" "+mean_ci(al[k&(q['w']==w),1],q['f'][k&(q['w']==w)]) for w in "ABCF"))
    def one(k,lab,key):
        r,C,f,e=(q[a][k] for a in (key,"C","f","e")); b=K.fit(r,C)[0]; B=K.boot(r,(C,),f)[:,0]; rng=np.random.default_rng(1); L=K.rot(C,e); pb=np.array([K.fit(r,K.inv(L[rng.permutation(len(L))],e))[0] for _ in range(1000)])
        c1,r1=K.rot(C,e)[:,1],K.rot(r,e)[:,1]; print(f"{lab} n={k.sum()}: b={b:+.2f} [{np.percentile(B,2.5):+.2f}, {np.percentile(B,97.5):+.2f}], wrong place 95th {np.percentile(pb,95):+.2f}, beats {np.mean(b>pb):.1%}; along-coast match {np.corrcoef(c1,r1)[0,1]:+.2f}")
    one(fast,"(1) REAL move on ocean-model current, fast","go"); one(ok,"(1) REAL move on ocean-model current, all moving","go")
    E=bergs(q); has=np.isfinite(E).all(1); k=fast&has; al2=K.rot(np.nan_to_num(E),q["e"])[:,1]; print(f"(2) current from other bergs known for {has[fast].mean():.0%} of fast starts; speed along coast {al2[k].mean():+.1f} km/day, ocean model {K.rot(q['C'],q['e'])[k,1].mean()/h:+.1f}, match between the two {np.corrcoef(al2[k],K.rot(q['C'],q['e'])[k,1])[0,1]:+.2f}")
    q["C"]=np.nan_to_num(E)*h; one(k,"(2) REAL move on other bergs' speed, fast","go"); K.report(q,k,"(2) SHORTFALL, fast"); K.report(q,ok&has,"(2) SHORTFALL, all moving under 500 m")
