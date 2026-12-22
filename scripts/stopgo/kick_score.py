"""Score stronger offshore kicks against hykg: far starts (primary), all moving, stuck. Rule in PREREG.md (kick=). usage: kick_score.py [NAME]"""
import sys, os, numpy as np
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from missmap import R,es,gm
from missmap90 import boot,en,md,fam
from bathy import grid_at
Bz=np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}; N=sys.argv[1] if len(sys.argv)>1 else "m_kk"
for d,s in ((30,""),(90,"_d90")):
    E={}
    for w in "ABCF":
        p=[f"{R}stopgo/detail_x_{w}_{w}_{n}{s}.npz" for n in ("m_hykg",N)]
        if not os.path.exists(p[1]): continue
        a,b=(dict(np.load(q,allow_pickle=True)) for q in p); assert np.allclose(a["x0"],b["x0"]); y=a["xe"]; ca,cb=a["cl"].astype(float),b["cl"].astype(float); f=fam(a,np.ones(len(y),bool)); mv=~a["gpast"].astype(bool); far=mv&(grid_at(np,G,"hs",a["x0"])>=3000)&(np.hypot(*a["x0"].T)>3000)
        chg=mv&~far&(np.abs(ca-cb).max((1,2))>1)
        e0,e1=es(ca,y),es(cb,y); m0,m1=(np.hypot(*(y-gm(c)).T) for c in (ca,cb))
        for nm,q in (("far starts",far),("other starts whose paths reach it",chg),("all moving",mv),("stuck",~mv)):
            E.setdefault(nm,[]).append(((e0[q],e1[q],f[q]),(m0[q],m1[q],f[q]),(a["d2"][q]<=4.605).sum(),(b["d2"][q]<=4.605).sum(),q.sum(),w))
    for nm,v in E.items():
        n=sum(x[4] for x in v); print(f"{d} d {nm}: n={n} | energy % {boot([x[0] for x in v],en)} | median km {boot([x[1] for x in v],md)} | in 90% area {sum(x[2] for x in v)/n:.0%} -> {sum(x[3] for x in v)/n:.0%} | "+" ".join(f"{x[5]} {100*(x[0][1].sum()/x[0][0].sum()-1):+.1f}% (n={x[4]})" for x in v),flush=True)
