"""Energy score of one version against another, three ways: all bergs, without B15 and B09, every family counted equally. usage: three_ways.py NEW OLD"""
import sys, numpy as np
from coastal import R,FAM
from missmap import es
N,O=sys.argv[1:3]; rng=np.random.default_rng(0)
def pc(a,b,f,eq=False):
    u,i=np.unique(f,return_inverse=True); a,b=np.bincount(i,a),np.bincount(i,b); J=rng.integers(0,len(u),(4000,len(u))); v,r=(100*(a/b-1).mean(),100*(a/b-1)[J].mean(1)) if eq else (100*(a.sum()/b.sum()-1),100*(a[J].sum(1)/b[J].sum(1)-1)); return f"{v:+.2f}% [{np.percentile(r,2.5):+.2f}, {np.percentile(r,97.5):+.2f}]"
for h,s in ((30,""),(90,"_d90")):
    o=[]
    for w in "ABCF":
        a,b=(dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{v}{s}.npz",allow_pickle=True)) for v in (N,O)); assert np.allclose(a["x0"],b["x0"]) and np.allclose(a["xe"],b["xe"]); k=~a["gpast"].astype(bool); o.append((es(a["cl"][k].astype(float),a["xe"][k]),es(b["cl"][k].astype(float),b["xe"][k]),FAM.reindex(a["seg"][k]).to_numpy(object).astype(str)))
    a,b,f=[np.concatenate(q) for q in zip(*o)]; k=~np.isin(f,["B15","B09"]); print(f"{h} d {N} vs {O}, moving: all {pc(a,b,f)} | without B15, B09 {pc(a[k],b[k],f[k])} | families equal {pc(a,b,f,True)}")
