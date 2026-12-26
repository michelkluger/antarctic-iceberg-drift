"""Reviewer check on paper v2: '467 of 532 departures contain a recorded step over 10 km'. How often do ordinary drifting bergs show one?"""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2")
from common import *
f=pd.read_parquet(OUT+"tracks.parquet"); T=Tracks(f); d=f.day.values; g=f.groupby("seg")
gap=g.day.diff().values; st=np.hypot(g.x.diff(),g.y.diff()).values; print("rows",len(f),"= 314814 minus 1556?",len(f)==314814-1556)
E=T.at(T.id,d+30); D=np.hypot(*(E-T.P).T); past=f.past30.values; P90=T.at(T.id,d-90,2)
key=T.id.astype(np.int64)*100000+d
def big(k,lim,one):
    out=np.zeros(len(k),bool)
    for n,i in enumerate(k):
        j=np.searchsorted(T.key,key[i]+30,side="right"); s=st[i+1:j]; q=s>lim
        if one: q&=gap[i+1:j]==1
        out[n]=q.any()
    return out
s5=d%5==0; r=np.random.default_rng(0)
for lab,z in (("moving, all",past>=15),("moving, 30-day move 25-60 km",(past>=15)&(D<60)),("moving, 60-120 km",(past>=15)&(D>=60)&(D<120)),("moving, over 120 km",(past>=15)&(D>=120))):
    k=np.flatnonzero(s5&z&(D>25)); k=r.choice(k,min(6000,len(k)),replace=False); k.sort(); fm=f.family.values[k]
    for one in (False,True):
        b=big(k,10,one); c=boot(fm,lambda q:b[q].mean(),300); print(lab,"n",len(k),"families",len(set(fm)),"| any 1-day step" if one else "| any recorded step","over 10 km:",f"{b.mean():.0%} [{c[0]:.0%}, {c[1]:.0%}]","over 20 km:",f"{big(k,20,one).mean():.0%}")
ex=pd.read_csv(OUT+"releases.csv"); print("releases, second definition:",len(ex),"step over 10:",f"{(ex.step>10).mean():.0%}","median step",ex.step.median().round(1),"median gap",ex.gap.median())
