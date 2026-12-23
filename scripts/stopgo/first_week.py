"""Exploratory: where do simulated fast coastal bergs lose their speed? v10 as is (fw) and with sticking off (fwn). See PREREG.md, 2026-12-23."""
import numpy as np
from coastal import R,FAM,past,G,grid_at
from memory_coast import slopes,ci
def Z(w,v,h,D): return dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{v}{'' if h==D else f'_h{h}'}.npz",allow_pickle=True))
def run(v,H,D,lab,sel):
    o=[]
    for w in "ABCF":
        z={h:Z(w,v,h,D) for h in H}; ix={h:{(s,int(d)):i for i,(s,d) in enumerate(zip(q["seg"],q["day0"]))} for h,q in z.items()}; ks=[k for k in ix[H[-1]] if all(k in ix[h] for h in H)]; I={h:[ix[h][k] for k in ks] for h in H}
        q=z[H[-1]]; i=I[H[-1]]; x=q["x0"][i]; P=past(q["seg"][i],q["day0"][i],x)/30; hs=grid_at(np,G,"hs",x); k=sel(np.hypot(*P.T)*30,hs)
        o.append((P[k],np.stack([x[k]]+[z[h]["xe"][I[h]][k] for h in H],1),np.stack([x[k]]+[z[h]["cl"][I[h]][k].astype(float).mean(1) for h in H],1),FAM.reindex(q["seg"][i][k]).to_numpy(object).astype(str),(np.hypot(*(z[H[-1]]["cl"][I[H[-1]]][k].astype(float)-z[H[-2]]["cl"][I[H[-2]]][k]).transpose(2,0,1))/(H[-1]-H[-2])<.5).mean(1),np.hypot(*(z[H[-1]]["xe"][I[H[-1]]][k]-z[H[-2]]["xe"][I[H[-2]]][k]).T)/(H[-1]-H[-2])<.5))
    P,Y,M,f,sm,sr=[np.concatenate(a) for a in zip(*o)]; T=(0,)+tuple(H); U=[(A[:,j+1]-A[:,j])/(T[j+1]-T[j]) for A in (Y,M) for j in range(len(H))]; S=slopes(P,U,f); n=len(H)
    print(f"\n== {lab}, {v}: n={len(P)} families={len(np.unique(f))}"); print("  days     "+" ".join(f"{T[j]}-{T[j+1]:<5}" for j in range(n))); print("  real     "+" ".join(f"{S[j][0]:+.2f}  " for j in range(n))); print("  model    "+" ".join(f"{S[j+n][0]:+.2f}  " for j in range(n))); print("  gap CI   "+" ".join(ci(S[j][1]-S[j+n][1]) for j in range(n))); print(f"  slow (under 0.5 km/day) days {H[-2]}-{H[-1]}: real {sr.mean():.0%} model {sm.mean():.0%}")
if __name__=="__main__":
    for lab,sel in (("fast, under 500 m",lambda s,h:(s>60)&(h<500)),("fast, 500-2000 m",lambda s,h:(s>60)&(h>=500)&(h<2000)),("fast, over 2000 m",lambda s,h:(s>60)&(h>=2000)),("moved 15-60 km, under 500 m",lambda s,h:(s>=15)&(s<=60)&(h<500))):
        run("fw",(1,2,3,5,7,10,14,21,30),30,lab,sel); run("fwn",(7,14,30,60,90),90,lab,sel)
