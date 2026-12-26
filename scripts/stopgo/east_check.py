"""Is v14 too slow along the slope in East Antarctica in periods not used to find it? Rule in PREREG.md, 2026-12-23."""
import numpy as np
from coastal import R,rot
from missmap import es
from weak_sectors import sector
import re
src=open(__file__.replace("east_check","coast_errors"),encoding="utf-8").read(); exec(src[src.index("import numpy"):src.index("B,A,T=get(")])
W={l:get(f"{O}detail_x_{w}_{w}_m_{n}.npz",FX) for l,w,n in (("1992-99 NEW","C","sp"),("2018-26 NEW","F","sp"),("2010-13","B","sp"),("2014-17","A","sp"),("2000-09","A","spt"))}; pool=[[],[],[]]
for l,d in W.items():
    for n,q in (("East Antarctica",1),("Weddell",0)):
        k=sector(d["x"])==q; r,m,e,f=(d[a][k] for a in ("r","m","e","f")); s,sm=rot(r,e),rot(m,e); g=~np.isin(f,["B15","B09"])
        if len(set(f))<5: print(f"{l}, {n}: too few ({k.sum()}, {len(set(f))} fam)"); continue
        print(f"{l}, {n} (n={k.sum()}, {len(set(f))} fam): along slope {ci(s[:,1],f)} km per 10 d (forecast {sm[:,1].mean():+.1f}); without B15, B09 {ci(s[g,1],f[g]) if len(set(f[g]))>4 else 'too few'}; down slope {ci(s[:,0],f)}",flush=True)
        if q==1:
            a,b=es(d["c"][k]+.11*m[:,None],d["xe"][k]),es(d["c"][k],d["xe"][k]); u,i=np.unique(f,return_inverse=True); X,Y=np.bincount(i,a),np.bincount(i,b); J=np.random.default_rng(1).integers(0,len(u),(4000,len(u))); z=100*(X[J].sum(1)/Y[J].sum(1)-1); print(f"    11% longer: energy {100*(a.sum()/b.sum()-1):+.2f}% [{np.percentile(z,2.5):+.2f}, {np.percentile(z,97.5):+.2f}]; families equal {100*(X/Y-1).mean():+.2f}%",flush=True)
            if "NEW" in l: [p.append(v) for p,v in zip(pool,(a,b,np.array([l+x for x in f])))]
a,b,f=(np.concatenate(p) for p in pool); u,i=np.unique(f,return_inverse=True); X,Y=np.bincount(i,a),np.bincount(i,b); J=np.random.default_rng(1).integers(0,len(u),(4000,len(u))); z=100*(X[J].sum(1)/Y[J].sum(1)-1); print(f"NEW periods together, 11% longer: {100*(a.sum()/b.sum()-1):+.2f}% [{np.percentile(z,2.5):+.2f}, {np.percentile(z,97.5):+.2f}]")
