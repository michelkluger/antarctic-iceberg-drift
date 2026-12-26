"""Multipliers on the daily stop chance (under / over 600 m) so that simulated training bergs stop as often as recorded ones; as stopgo/cal_stops.py, for one fold. usage: cal.py DIR WIN TAG"""
import sys, numpy as np
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts"); sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/stopgo")
from coastal import past,G,grid_at
O,w,t=sys.argv[1:4]; K=(.2,.5,1.); sh={}
for g in K:
    n=f"{t}cal{g:g}"; z={h:dict(np.load(f"{O}detail_x_{w}_{w}_m_{n}{'' if h==90 else '_h60'}.npz",allow_pickle=True)) for h in (60,90)}
    ix={(s,int(d)):i for i,(s,d) in enumerate(zip(z[60]["seg"],z[60]["day0"]))}; q=z[90]; a,b=np.array([(ix[(s,int(d))],i) for i,(s,d) in enumerate(zip(q["seg"],q["day0"])) if (s,int(d)) in ix]).T
    s=np.hypot(*past(q["seg"][b],q["day0"][b],q["x0"][b]).T); hs=grid_at(np,G,"hs",q["x0"][b]); mv=(np.hypot(*(q["cl"][b].astype(float)-z[60]["cl"][a]).transpose(2,0,1))<15).mean(1); rv=np.hypot(*(q["xe"][b]-z[60]["xe"][a]).T)<15
    for j,k in enumerate(((s>=15)&(hs<500),(s>=15)&(hs>=500)&(hs<2000))): sh[g,j]=(mv[k].mean(),rv[k].mean(),k.sum())
out=[]
for j in (0,1):
    m=[sh[g,j][0] for g in K]; r=sh[1.,j][1]; x=np.interp(r,m,np.log(K)) if m[0]<=r<=m[-1] else np.log(K[0])+(r-m[0])/(m[1]-m[0])*np.log(K[1]/K[0]) if r<m[0] else 0.
    out.append(max(float(np.exp(x)),.05)); print(f"{'under 500 m' if j==0 else '500-2000 m'} n={sh[1.,j][2]}: model {m[0]:.0%} {m[1]:.0%} {m[2]:.0%}, recorded {r:.0%}",file=sys.stderr)
print(",".join(f"{v:.3f}" for v in out))
