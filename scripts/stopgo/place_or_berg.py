"""Is the leftover speed at 500-2000 m a property of the place or of the berg? Training starts, runs *_m_sk0. Exploratory, PREREG.md 2026-12-23."""
import numpy as np
from coastal import R,FAM,past,G,grid_at,boot,rot,inv
ci=lambda v:"[%+.2f, %+.2f]"%tuple(np.percentile(v,[2.5,97.5]))
for w in "AC":
    z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_sk0.npz",allow_pickle=True)); x=z["x0"]; P=past(z["seg"],z["day0"],x)/30; hs=grid_at(np,G,"hs",x); k=(np.hypot(*P.T)*30>=15)&(hs>=500)&(hs<2000); x,P=x[k],P[k]; M=(z["cl"][k].astype(float).mean(1)-x)/14; r=(z["xe"][k]-x)/14-M; f=FAM.reindex(z["seg"][k]).to_numpy(object).astype(str)
    g=np.stack([grid_at(np,G,"gx",x),grid_at(np,G,"gy",x)],-1); e=g/np.maximum(np.hypot(*g.T),1e-9)[:,None]; d=np.hypot(x[:,None,0]-x[None,:,0],x[:,None,1]-x[None,:,1]); nb=(d<100)&(f[:,None]!=f[None]); W=np.zeros(nb.shape)
    for q in np.unique(f): W[:,f==q]=nb[:,f==q]/np.maximum(nb[:,f==q].sum(1),1)[:,None]                # each other family counts once
    n=(W.sum(1)); ok=n>1.5; Q=(W@P)/np.maximum(n,1e-9)[:,None]                                        # at least 2 other families
    lo=rot(P,e); rng=np.random.default_rng(0)
    for lab,s in (("all",np.ones(len(x),bool)),("East",x[:,0]>=0),("x<0",x[:,0]<0)):
        j=s&ok; T=(P[j]-M[j],Q[j]-M[j]); B=boot(r[j],T,f[j]); A=np.stack([t.ravel() for t in T],1); b=np.linalg.lstsq(A,r[j].ravel(),rcond=None)[0]; q1=boot(r[j],(Q[j]-M[j],),f[j])[:,0]; o1=boot(r[j],(P[j]-M[j],),f[j])[:,0]; c=[]
        for _ in range(200): C=inv(lo[rng.permutation(len(x))],e)[j]; c.append(np.linalg.lstsq(np.stack([(P[j]-M[j]).ravel(),(C-M[j]).ravel()],1),r[j].ravel(),rcond=None)[0][1])
        u=P[j]/np.hypot(*P[j].T)[:,None]; print(f"{w} {lab}: n={j.sum()} of {s.sum()} families={len(np.unique(f[j]))} | together: own {b[0]:+.2f} {ci(B[:,0])}, place {b[1]:+.2f} {ci(B[:,1])} | alone: own {np.median(o1):+.2f} {ci(o1)}, place {np.median(q1):+.2f} {ci(q1)} | control place {np.median(c):+.2f}, 95th {np.percentile(c,95):+.2f} | leftover along path {(r[j]*u).sum(1).mean():+.2f} km/day")
