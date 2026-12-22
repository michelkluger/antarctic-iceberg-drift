"""Follow-up of missmap.py (tp=hykg): pooled 30-day result, and the same shift carried to 90 days. Rule in PREREG.md."""
import numpy as np
from missmap import R,FAM,es,gm
def fam(z,k): return FAM.reindex(z["seg"][k]).fillna("?").to_numpy(object).astype(str)
def boot(sets,fn,n=2000):                 # sets: [(a,b,fam)] per window, families resampled inside each window
    r=np.random.default_rng(0); G=[[np.flatnonzero(f==u) for u in np.unique(f)] for _,_,f in sets]; v=[]
    for _ in range(n):
        A,B=[],[]
        for (a,b,_),g in zip(sets,G): j=np.concatenate([g[i] for i in r.integers(0,len(g),len(g))]); A.append(a[j]); B.append(b[j])
        v.append(fn(A,B))
    return "%+.1f [%+.1f, %+.1f]"%(fn([s[0] for s in sets],[s[1] for s in sets]),*np.percentile(v,[2.5,97.5]))
en=lambda A,B: 100*np.mean([b.mean()/a.mean()-1 for a,b in zip(A,B)]); md=lambda A,B: np.mean([np.median(b)-np.median(a) for a,b in zip(A,B)]); rm=lambda A,B: 100*np.mean([((b**2).mean()/(a**2).mean())**.5-1 for a,b in zip(A,B)])
for H in ((30,90) if __name__=="__main__" else ()):
    E,M=[],[]
    for w in "ABC":
        z3=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_hykg.npz",allow_pickle=True)); q=np.load(f"{R}stopgo/missmap2_{w}.npz"); sh=dict(zip(zip(z3["seg"][q["k0"]].astype(str),z3["day0"][q["k0"]].astype(int)),q["all_parts"])); T=np.exp(q["p"][2]); fac=1. if H==30 else (1-np.exp(-90/T))/(1-np.exp(-30/T))
        z=z3 if H==30 else dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_hykg_d90.npz",allow_pickle=True)); key=list(zip(z["seg"].astype(str),z["day0"].astype(int))); k=~z["gpast"].astype(bool)&np.array([c in sh for c in key]); s=np.array([sh[c] for c,o in zip(key,k) if o])*fac
        c=z["cl"][k].astype(float); y=z["xe"][k]; f=fam(z,k); e0,e1=es(c,y),es(c+s[:,None],y); m0,m1=np.hypot(*(y-gm(c)).T),np.hypot(*(y-gm(c+s[:,None])).T); E.append((e0,e1,f)); M.append((m0,m1,f))
        print(f"{H} d {w}: n={k.sum()} of {(~z['gpast'].astype(bool)).sum()} factor {fac:.2f} | energy % {boot(E[-1:],en)} | median miss {np.median(m0):.0f} -> {np.median(m1):.0f} km, {boot(M[-1:],md)} | rms % {boot(M[-1:],rm)}",flush=True)
    print(f"{H} d pooled: energy % {boot(E,en)} | median miss km {boot(M,md)} | rms % {boot(M,rm)}",flush=True)
