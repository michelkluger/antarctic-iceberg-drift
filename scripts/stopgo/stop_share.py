"""Do simulated training bergs stop as often as recorded ones? usage: stop_share.py RUN [RUN ...] (runs with testyr=2000-2009 days=90 hz=60)"""
import sys, numpy as np
from coastal import R,past,G,grid_at
for n in sys.argv[1:]:
    for w in "ABC":
        z={h:dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{n}{'' if h==90 else '_h60'}.npz",allow_pickle=True)) for h in (60,90)}
        ix={(s,int(d)):i for i,(s,d) in enumerate(zip(z[60]["seg"],z[60]["day0"]))}; q=z[90]; a,b=np.array([(ix[(s,int(d))],i) for i,(s,d) in enumerate(zip(q["seg"],q["day0"])) if (s,int(d)) in ix]).T
        s=np.hypot(*past(q["seg"][b],q["day0"][b],q["x0"][b]).T); hs=grid_at(np,G,"hs",q["x0"][b]); mv=(np.hypot(*(q["cl"][b].astype(float)-z[60]["cl"][a]).transpose(2,0,1))<15).mean(1); rv=np.hypot(*(q["xe"][b]-z[60]["xe"][a]).T)<15; o=[]
        for l,k in (("under 500 m",(s>=15)&(hs<500)),("500-2000 m",(s>=15)&(hs>=500)&(hs<2000)),("over 2000 m",(s>=15)&(hs>=2000))): o.append(f"{l} model {mv[k].mean():.1%} recorded {rv[k].mean():.1%} (n={k.sum()})")
        print(n,w," | ".join(o),flush=True)
