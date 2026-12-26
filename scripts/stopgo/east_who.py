"""Exploratory: for which bergs in East Antarctica is v14 too slow along the slope? 10-day forecasts, five periods."""
import numpy as np, pandas as pd
src=open(__file__.replace("east_who","coast_errors"),encoding="utf-8").read(); exec(src[src.index("import numpy"):src.index("B,A,T=get(")])
from coastal import past
def rows(w,n):
    p=f"{O}detail_x_{w}_{w}_m_{n}.npz"; e=S.load(p,FX); z=dict(np.load(p,allow_pickle=True)); ix={(s,int(q)):i for i,(s,q) in enumerate(zip(z["seg"],z["day0"]))}; j=np.array([ix[(s,q)] for s,q in zip(e.seg,e.day)]); x=z["x0"][j]; g=np.stack([grid_at(np,G,"gx",x),grid_at(np,G,"gy",x)],-1); L=np.hypot(*g.T); u=g/np.maximum(L,1e-9)[:,None]; m=z["cl"][j].astype(float).mean(1)-x; r=z["xe"][j]-x-m
    return pd.DataFrame(dict(r=rot(r,u)[:,1],m=rot(m,u)[:,1],pm=rot(past(z["seg"][j],z["day0"][j],x),u)[:,1],h=grid_at(np,G,"hs",x),s=sector(x),L=L,f=e.fam.values,mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(e.day.values.astype(float),"D")).month.values))
D={l:rows(w,n) for l,w,n in (("1992-99","C","sp"),("2000-09","A","spt"),("2010-13","B","sp"),("2014-17","A","sp"),("2018-26","F","sp"))}
def line(lab,k): print(f"{lab:32s}",*[(lambda d:f"{l}: {d.m.mean()+d.r.mean():.0f}/{d.m.mean():.0f} {ci(d.r.values,d.f.values)} n={len(d)}" if len(d)>=30 and d.f.nunique()>=5 else f"{l}: too few")(d[(d.s==1)&(d.h<2000)&(d.L>0)&k(d)]) for l,d in D.items()],sep=" | ",flush=True)
print("along slope, km per 10 days: real/model, difference")
for a,b in ((-9999,60),(60,150),(150,250),(250,9999)): line(f"past 30 d along slope {a}..{b}",lambda d:(d.pm>=a)&(d.pm<b))
for n,q in (("Dec-Feb",[12,1,2]),("Mar-May",[3,4,5]),("Jun-Aug",[6,7,8]),("Sep-Nov",[9,10,11])): line(n,lambda d:d.mo.isin(q))
for a,b in ((0,500),(500,1000),(1000,2000)): line(f"depth {a}-{b} m",lambda d:(d.h>=a)&(d.h<b))
