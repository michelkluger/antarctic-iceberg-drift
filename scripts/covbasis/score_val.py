"""Covariate force against the current model on 2015-2019, same starts. Rule in stopgo/PREREG.md, 'covariate-only force'."""
import numpy as np, pandas as pd
R="C:/Users/miche/iceberg-drift/out/forces/"; O=R+"cov/"; fx=pd.read_parquet(O+"fixes.parquet"); ROW={(s,int(d)):i for i,(s,d) in enumerate(zip(fx.seg,fx.day))}; XY=fx[["x","y"]].values; FAM=fx.family.values
def es(c,y):                                      # as blind/choose.py
    a=np.hypot(*(c-y[:,None]).transpose(2,0,1)).mean(1); s=np.zeros(len(c)); g=np.random.default_rng(1)
    for _ in range(20): p=g.permutation(c.shape[1]); q=np.roll(p,1); s+=np.hypot(*(c[:,p]-c[:,q]).transpose(2,0,1)).mean(1)
    return a-s/40
def ev(f):
    o={}
    for h,x in ((30,"_h30"),(90,"")):
        z=np.load(f"{f}{x}.npz",allow_pickle=True); c,y=z["cl"].astype(float),z["xe"].astype(float); j=np.array([next((ROW[s,int(d)-30-q] for q in (0,1,2) if (s,int(d)-30-q) in ROW),-1) for s,d in zip(z["seg"],z["day0"])])
        fam=np.array([FAM[ROW[s,int(d)]] for s,d in zip(z["seg"],z["day0"])]); o[h]=pd.DataFrame(dict(seg=z["seg"],day=z["day0"],fam=fam,ok=j>=0,mv=np.hypot(*(z["x0"]-XY[j]).T)>=15,e=es(c,y),miss=np.hypot(*(np.median(c,1)-y).T),in90=z["d2"]<=4.605,dead=z["err"]>=1e4,move=np.hypot(*(y-z["x0"]).T),sim=np.hypot(*(c-z["x0"][:,None]).transpose(2,0,1)).mean(1)))
    return o
def boot(a,b,fam,n=4000):                         # % change of the mean energy, whole families resampled
    u,k=np.unique(fam,return_inverse=True); A,B=np.bincount(k,a),np.bincount(k,b); w=np.random.default_rng(0).multinomial(len(u),np.ones(len(u))/len(u),n); q=100*((w@B)/(w@A)-1); return np.percentile(q,[2.5,97.5])
M={"current":ev(R+"blind/detail_x_J_J_m_9a7fa2b9"),**{n:ev(f"{O}detail_x_J_J_m_cov_{n}") for n in ("typical","real","wrong-1","wrong-2")}}
def table(a,b):
    r={}
    for mv in (True,False):
        for h in (30,90):
            x,y=M[a][h],M[b][h]; assert (x.seg.values==y.seg.values).all() and (x.day.values==y.day.values).all(); k=(x.ok&(x.mv==mv)).values; p,q=x.e.values[k],y.e.values[k]; lo,hi=boot(p,q,x.fam.values[k]); r[h,mv]=(100*(q.mean()/p.mean()-1),q.mean()-p.mean(),hi)
            print(f"{b:8s} vs {a:8s} {h} d {'moving' if mv else 'stuck '} n={k.sum():4d} fam={x.fam[k].nunique():3d}: {p.mean():6.1f} -> {q.mean():6.1f} km  {r[h,mv][0]:+6.1f}% [{lo:+.1f}, {hi:+.1f}]")
    return r
for n,o in M.items(): print(n,{h:dict(median_miss=round(float(q.miss[q.ok&q.mv].median()),1),in90=round(float(q.in90[q.ok&q.mv].mean()),2),real_move=round(float(q.move[q.ok&q.mv].mean()),0),sim_move=round(float(q.sim[q.ok&q.mv].mean()),0),blown_up=int(q.dead.sum())) for h,q in o.items()})
T={n:table("current",n) for n in ("typical","real")}; W={n:table(n,"real") for n in ("wrong-1","wrong-2")}; table("wrong-1","typical")
t=T["typical"]; gain=np.mean([t[h,True][0] for h in (30,90)]); km=[np.mean([t[h,m][1] for h in (30,90)]) for m in (True,False)]
print(f"RULE: gain {gain:+.2f}% (needs <= -0.3), km moving {km[0]:+.2f}, stuck {km[1]:+.2f} ->","PASS" if gain<=-.3 and km[1]<=-km[0] else "FAIL")
print("ICE OF THE YEAR MATTERS:",all(W[n][h,True][2]<0 for n in W for h in (30,90)))
