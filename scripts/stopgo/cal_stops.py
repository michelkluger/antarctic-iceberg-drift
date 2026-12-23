"""Multipliers on the daily stop chance (under / over 600 m) that make simulated training bergs stop as often as recorded ones. Reads the cal1, cal0.5, cal0.2 runs (testyr=2000-2009). Prints 'W a,b'."""
import sys, numpy as np
from coastal import R,past,G,grid_at
K=(.2,.5,1.); PRE=sys.argv[1] if len(sys.argv)>1 else ""
for w in "ABC":
    sh={}
    for g in K:
        n=PRE+("cal1" if g==1 else f"cal{g}"); z={h:dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{n}{'' if h==90 else '_h60'}.npz",allow_pickle=True)) for h in (60,90)}
        ix={(s,int(d)):i for i,(s,d) in enumerate(zip(z[60]["seg"],z[60]["day0"]))}; q=z[90]; a,b=np.array([(ix[(s,int(d))],i) for i,(s,d) in enumerate(zip(q["seg"],q["day0"])) if (s,int(d)) in ix]).T
        s=np.hypot(*past(q["seg"][b],q["day0"][b],q["x0"][b]).T); hs=grid_at(np,G,"hs",q["x0"][b]); mv=(np.hypot(*(q["cl"][b].astype(float)-z[60]["cl"][a]).transpose(2,0,1))<15).mean(1); rv=np.hypot(*(q["xe"][b]-z[60]["xe"][a]).T)<15
        for j,k in enumerate(((s>=15)&(hs<500),(s>=15)&(hs>=500)&(hs<2000))): sh[g,j]=(mv[k].mean(),rv[k].mean(),k.sum())
    out=[]
    for j in (0,1):
        m=[sh[g,j][0] for g in K]; r=sh[1.,j][1]; x=np.interp(r,m,np.log(K)) if m[0]<=r<=m[-1] else np.log(K[0])+(r-m[0])/(m[1]-m[0])*np.log(K[1]/K[0]) if r<m[0] else 0.
        out.append(max(float(np.exp(x)),.05)); print(f"# {w} {'under 500 m' if j==0 else '500-2000 m'} n={sh[1.,j][2]}: model at x0.2 {m[0]:.1%}, x0.5 {m[1]:.1%}, x1 {m[2]:.1%}; recorded {r:.1%} -> x{out[-1]:.2f}",file=sys.stderr)
    print(w,",".join(f"{v:.3f}" for v in out))
