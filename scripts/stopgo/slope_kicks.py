"""Spread of real and simulated bergs across and along the slope, on training starts (runs *_m_NAME, 14 days with hz=7). Rule in PREREG.md, 2026-12-23. usage: slope_kicks.py [NAME]"""
import sys, numpy as np
from coastal import R,FAM,past,G,grid_at
N=sys.argv[1] if len(sys.argv)>1 else "sk0"; B=((0,350),(350,500),(500,2000),(2000,3500),(3500,9999))
def load(w,h,turn=False):
    z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{N}{'' if h==14 else '_h7'}.npz",allow_pickle=True)); x=z["x0"]; s=np.hypot(*past(z["seg"],z["day0"],x).T); g=np.stack([grid_at(np,G,"gx",x),grid_at(np,G,"gy",x)],-1); L=np.hypot(*g.T); k=(s>=15)&(L>0); e=g[k]/L[k][:,None]
    if turn: a=np.random.default_rng(3).uniform(0,2*np.pi,len(e)); e=np.stack([np.cos(a),np.sin(a)],-1)
    c=z["cl"][k].astype(float); m=c.mean(1); d=z["xe"][k]-m; q=c-m[:,None]; rot=lambda v,e: np.stack([(v*e).sum(-1),v[...,1]*e[...,0]-v[...,0]*e[...,1]],-1)
    return rot(d,e),rot(q,e[:,None]),grid_at(np,G,"hs",x[k]),L[k],FAM.reindex(z["seg"][k]).to_numpy(object).astype(str)
def scale(D,Q):                                       # needed variance factor: trimmed mean square and median abs, real miss over cloud
    o=[]
    for a in (0,1):
        t=np.quantile(np.abs(Q[...,a]),.98); r=np.abs(D[:,a]); q=np.abs(Q[...,a]); o+=[(np.minimum(r,t)**2).mean()/(np.minimum(q,t)**2).mean(),(np.median(r)/np.median(q))**2]
    return o                                          # across trimmed, across median, along trimmed, along median
if __name__=="__main__":
    for w in "ABC":
        for h in (7,14):
            for lab,turn in (("",False),(" CONTROL random frame",True)):
                D,Q,hs,L,f=load(w,h,turn)
                for a,b in B:
                    k=(hs>=a)&(hs<b); u,i=np.unique(f[k],return_inverse=True); d,q=D[k],Q[k]; m=scale(d,q); ix=[np.flatnonzero(i==j) for j in range(len(u))]; r=np.random.default_rng(0); S=[]
                    for _ in range(200): j=np.concatenate([ix[v] for v in r.integers(0,len(u),len(u))]); S.append(scale(d[j],q[j]))
                    S=np.log(np.array(S)); lo,hi=np.exp(np.percentile(S[:,[0,1]]-S[:,[2,3]],[2.5,97.5],0))
                    print(f"{w} {h}d {a}-{b} m{lab}: n={k.sum()} fam={len(u)} | variance factor needed across {m[0]:.2f} along {m[2]:.2f}, ratio {m[0]/m[2]:.2f} [{lo[0]:.2f}, {hi[0]:.2f}] | by medians {m[1]:.2f} / {m[3]:.2f}, ratio {m[1]/m[3]:.2f} [{lo[1]:.2f}, {hi[1]:.2f}]",flush=True)
