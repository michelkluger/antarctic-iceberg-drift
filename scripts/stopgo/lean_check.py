"""Is the forward lean of the misses a real slowness, or the skew of the cloud? See PREREG.md, 2026-12-23 (lean_check)."""
import numpy as np
from coastal import R,FAM,past,G,grid_at
from miss_shape import gm
def load(V,h):
    o=[]
    for w in "ABCF":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{V}{'' if h==30 or V=='fwn' else '_d90'}.npz",allow_pickle=True)); P=past(z["seg"],z["day0"],z["x0"]); s=np.hypot(*P.T); k=s>=15; e=P[k]/s[k][:,None]; c=z["cl"][k].astype(float); al=lambda q:(q*e).sum(1)
        x=z["x0"][k]; o.append(np.c_[al(z["xe"][k]-x),al(c.mean(1)-x),al(gm(c)-x),s[k],grid_at(np,G,"hs",x),np.full(k.sum(),ord(w))]); F.append(FAM.reindex(z["seg"][k]).to_numpy(object).astype(str))
    return np.concatenate(o)
def row(lab,D,f,k,rng=np.random.default_rng(0)):
    u,i=np.unique(f[k],return_inverse=True); q=D[k]; cols=np.c_[q[:,0]-q[:,1],q[:,0]-q[:,2],q[:,1]-q[:,2],q[:,0],q[:,1]]; S=np.zeros((len(u),5)); np.add.at(S,i,cols); n=np.bincount(i).astype(float); J=rng.integers(0,len(u),(2000,len(u))); b=S[J].sum(1)/n[J].sum(1)[:,None]; lo,hi=np.percentile(b[:,0],[2.5,97.5])
    m=cols.mean(0); print(f"  {lab:<26} n={k.sum():<5} fam={len(u):<4} real {m[3]:+6.1f} cloud mean {m[4]:+6.1f} | real-mean {m[0]:+6.1f} [{lo:+.1f}, {hi:+.1f}] | real-median {m[1]:+6.1f}, of which skew {m[2]:+5.1f}")
if __name__=="__main__":
    for V,h in (("v8",30),("v10",30),("v8",90),("v10",90),("fwn",90)):
        F=[]; D=load(V,h); f=np.concatenate(F); s,hs,w=D[:,3],D[:,4],D[:,5]; print(f"\n== {V}{' (sticking off)' if V=='fwn' else ''}, {h} days, km along the past path"); row("all moving",D,f,s>0)
        if V=="v8": continue
        for a in "ABCF": row("window "+a,D,f,w==ord(a))
        for a,b in ((0,500),(500,2000),(2000,3500),(3500,9999)): row(f"depth {a}-{b} m",D,f,(hs>=a)&(hs<b))
        for a,b in ((15,60),(60,150),(150,250),(250,9999)): row(f"past month {a}-{b} km",D,f,(s>=a)&(s<b))
