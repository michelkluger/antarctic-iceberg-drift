"""v14 with East Antarctica's own seasons (es) and its control (et) against v14 (v14q), quick screen. Rule in PREREG.md, 2026-12-23. usage: east_season.py coef | score"""
import sys, numpy as np
from coastal import R,FAM,past,G,grid_at,rot
from missmap import es
from weak_sectors import sector
O=R+"stopgo/"; SE="Dec-Feb Mar-May Jun-Aug Sep-Nov".split()
if sys.argv[1]=="coef":
    for w in "ABC":
        for v in ("cf","es","et"):
            z=np.load(f"{O}exp_{w}_{w}_m_{v}.npz",allow_pickle=True); u=[str(x) for x in z["units"]]; c=z["c"].astype(float); NF=int(z["NF"]); o=int(z["SISO_OFF"]); base=c[NF-1]; sh=[0]+[c[o+2*s+1] for s in range(3)]; ex=[c[o+6+2*s+1] for s in range(4)] if v!="cf" else [0]*4
            print(f"{w} {v}: D {np.diag(z['D'].astype(float)).mean():.1f}; along-slope strength "+("everywhere" if v=="cf" else "that half")+": "+", ".join(f"{SE[s]} {base+sh[s]+ex[s]:.2f}" for s in range(4))+("" if v=="cf" else "; other half: "+", ".join(f"{base+sh[s]:.2f}" for s in range(4))))
else:
    rng=np.random.default_rng(0)
    def pc(a,b,f,eq=False):
        u,i=np.unique(f,return_inverse=True)
        if len(u)<5: return "too few"
        a,b=np.bincount(i,a),np.bincount(i,b); J=rng.integers(0,len(u),(4000,len(u))); v,r=(100*(a/b-1).mean(),100*(a/b-1)[J].mean(1)) if eq else (100*(a.sum()/b.sum()-1),100*(a[J].sum(1)/b[J].sum(1)-1)); q=np.percentile(r,[2.5,97.5]); return f"{v:+.2f}% [{q[0]:+.2f}, {q[1]:+.2f}]{'*' if q[0]*q[1]>0 else ''}"
    for h,s in ((30,""),(90,"_d90")):
        for N in (sys.argv[2].split(",") if len(sys.argv)>2 else ("es","et")):
            o=[]
            for w in "ABCF":
                a,b=(dict(np.load(f"{O}detail_x_{w}_{w}_m_{v}{s}.npz",allow_pickle=True)) for v in (N,"v14q")); assert np.allclose(a["x0"],b["x0"]) and np.allclose(a["xe"],b["xe"]); k=~a["gpast"].astype(bool); x=a["x0"][k]; g=np.stack([grid_at(np,G,"gx",x),grid_at(np,G,"gy",x)],-1); L=np.hypot(*g.T); e=g/np.maximum(L,1e-9)[:,None]; y=a["xe"][k]; al=lambda c:rot(y-c.astype(float).mean(1),e)[:,1]
                o.append((es(a["cl"][k].astype(float),y),es(b["cl"][k].astype(float),y),FAM.reindex(a["seg"][k]).to_numpy(object).astype(str),(sector(x)==1)&(grid_at(np,G,"hs",x)<2000)&(L>0),al(a["cl"][k]),al(b["cl"][k]),np.full(k.sum(),w)))
            a,b,f,E,sa,sb,W=[np.concatenate(q) for q in zip(*o)]; k=~np.isin(f,["B15","B09"])
            print(f"{h} d {N} vs v14, moving n={len(a)}: all {pc(a,b,f)} | without B15, B09 {pc(a[k],b[k],f[k])} | families equal {pc(a,b,f,True)}\n     windows "+", ".join(f"{w} {100*(a[W==w].sum()/b[W==w].sum()-1):+.2f}" for w in "ABCF")+f" | East under 2000 m n={E.sum()}: {pc(a[E],b[E],f[E])}, falls short along the slope {sa[E].mean():+.0f} km (v14 {sb[E].mean():+.0f})",flush=True)
