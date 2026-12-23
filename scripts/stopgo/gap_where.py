"""When does the 500-2000 m shortfall build up, and do simulated bergs leave the slope current too easily? Exploratory, see PREREG.md, 2026-12-23 (gap_where)."""
import sys, numpy as np
from coastal import R,FAM,past,G,grid_at
V=sys.argv[1] if len(sys.argv)>1 else "v14"; H=(7,14,30,60,90); T=(0,)+H; hs=lambda x: np.maximum(grid_at(np,G,"hs",x),1.)
def Z(w,h): return dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{V}_d90{'' if h==90 else f'_h{h}'}.npz",allow_pickle=True))
o=[]
for w in "ABCF":
    z={h:Z(w,h) for h in H}; ix={h:{(s,int(d)):i for i,(s,d) in enumerate(zip(q["seg"],q["day0"]))} for h,q in z.items()}; ks=[k for k in ix[90] if all(k in ix[h] for h in H)]; I={h:[ix[h][k] for k in ks] for h in H}; q=z[90]; i=I[90]; x=q["x0"][i]
    Y=np.stack([x]+[z[h]["xe"][I[h]] for h in H],1).astype(float); C=np.stack([np.repeat(x[:,None],q["cl"].shape[1],1)]+[z[h]["cl"][I[h]].astype(float) for h in H],2)   # start, path, day, xy
    o.append((past(q["seg"][i],q["day0"][i],x),Y,C,FAM.reindex(q["seg"][i]).to_numpy(object).astype(str),np.full(len(i),w)))
P,Y,C,f,W=[np.concatenate(a) for a in zip(*o)]; s=np.hypot(*P.T); e=P/np.maximum(s,1e-9)[:,None]; h0=hs(Y[:,0]); hY=hs(Y.reshape(-1,2)).reshape(Y.shape[:2]); hC=hs(C.reshape(-1,2)).reshape(C.shape[:3])
def ci(v,k,n=2000):
    v,g=v[k],f[k]; u,i=np.unique(g,return_inverse=True); S=np.zeros((len(u),v.shape[1])); np.add.at(S,i,v); m=np.bincount(i).astype(float); J=np.random.default_rng(0).integers(0,len(u),(n,len(u))); b=S[J].sum(1)/m[J].sum(1)[:,None]; return v.mean(0),*np.percentile(b,[2.5,97.5],0)
dt=np.diff(T); vr=(np.diff(np.einsum("nhk,nk->nh",Y,e),axis=1))/dt; Al=np.einsum("nphk,nk->nph",C,e); vm=np.diff(Al.mean(1),axis=1)/dt
band=lambda h,a,b:(h>=a)&(h<b)
for lab,a,b in (("500-2000 m",500,2000),("CONTROL 2000-3500 m",2000,3500)):
    K=(s>=15)&band(h0,a,b); print(f"\n== {lab}: n={K.sum()} families={len(np.unique(f[K]))}")
    for l2,k in (("all",K),("past month 15-60 km",K&(s<60)),("60-150",K&(s>=60)&(s<150)),("over 150",K&(s>=150))):
        m,lo,hi=ci(vr-vm,k); print(f"  speed along path, km/day, {l2} (n={k.sum()}): "+" | ".join(f"d{T[j]}-{T[j+1]} real {vr[k][:,j].mean():.2f} model {vm[k][:,j].mean():.2f} gap {m[j]:+.2f} [{lo[j]:+.2f}, {hi[j]:+.2f}]" for j in range(5)))
    inR,inC=band(hY[:,1:],a,b).astype(float),band(hC[:,:,1:],a,b).mean(1); m,lo,hi=ci(inC-inR,K); print("  still in this depth band: "+" | ".join(f"d{H[j]} real {inR[K][:,j].mean():.0%} model {inC[K][:,j].mean():.0%} diff [{lo[j]:+.0%}, {hi[j]:+.0%}]" for j in (0,2,4)))
    dR,dC=np.abs(np.log(hY[:,1:]/h0[:,None])),np.abs(np.log(hC[:,:,1:]/h0[:,None,None])).mean(1); m,lo,hi=ci(dC-dR,K); print("  mean |ln depth change|: "+" | ".join(f"d{H[j]} real {dR[K][:,j].mean():.2f} model {dC[K][:,j].mean():.2f} diff {m[j]:+.2f} [{lo[j]:+.2f}, {hi[j]:+.2f}]" for j in (0,2,4)))
    for l2,q in (("shallower",lambda h:h<a),("deeper",lambda h:h>=b)): print(f"  gone {l2} at d30/d90: real {q(hY[K][:,3]).mean():.0%}/{q(hY[K][:,5]).mean():.0%} model {q(hC[K][:,:,3]).mean():.0%}/{q(hC[K][:,:,5]).mean():.0%}")
    dist=np.hypot(*(Y[:,5]-Y[:,0]).T); st=band(hY[:,5],a,b); mst=band(hC[:,:,5],a,b); ax=Al[:,:,5]-Al[:,:,0]; ar=np.einsum("nk,nk->n",Y[:,5]-Y[:,0],e)
    print(f"  90 d km along path, stayed in band: real {ar[K&st].mean():.0f} model {ax[K][mst[K]].mean():.0f} | left it: real {ar[K&~st].mean():.0f} model {ax[K][~mst[K]].mean():.0f}")
    if a==500:
        for l2,k in (("Weddell side, west drift and peninsula (x<0)",K&(Y[:,0,0]<0)),("East (x>=0)",K&(Y[:,0,0]>=0)))+tuple((f"window {w}",K&(W==w)) for w in "ABCF"): m,lo,hi=ci((vr-vm)@dt[:,None],k); print(f"  90 d gap, {l2} (n={k.sum()}): {m[0]:+.0f} km [{lo[0]:+.0f}, {hi[0]:+.0f}]")
