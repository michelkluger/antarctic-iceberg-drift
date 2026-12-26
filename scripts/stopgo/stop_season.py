"""Do real bergs begin fewer stops in winter? Rule in PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
from why_stops import spells,R
from coastal import G,grid_at
from weak_sectors import SEC,sector
d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); dt=pd.to_datetime(d.day,unit="D",origin="1976-01-01"); y,mo=dt.dt.year.values,dt.dt.month.values
sg=d.seg.to_numpy(object); t=d.day.values; X=d[["x","y"]].values; F=d.family.to_numpy(object).astype(str); on,beg=spells(d); last=pd.Series(t).groupby(sg).transform("max").values
du=np.full(len(d),0.); k=np.flatnonzero(on); du[k]=pd.Series(t[k]).groupby([sg[k],beg[k]]).transform("max").values-beg[k]+1
b=d[["seg","day","x","y"]].copy(); b["day"]+=30; q=d[["seg","day"]].merge(b,on=["seg","day"],how="left"); pm=np.hypot(q.x.values-X[:,0],q.y.values-X[:,1]); hs=grid_at(np,G,"hs",X); se=sector(X)
free=np.r_[(sg[1:]==sg[:-1])&(np.diff(t)==1)&~on[:-1],False]&np.isfinite(pm)&(last-t>=31); cell=np.digitize(hs,[200,350,600,1000,2000])*5+np.digitize(np.nan_to_num(pm),[15,30,60,120]); ent=np.r_[on[1:],False]; ld=np.r_[du[1:],0.]
def ratio(k,win,e):                                                               # winter / summer rate at equal cell (Mantel-Haenszel), family interval
    U,i=np.unique(F[k],return_inverse=True); nw=np.zeros((len(U),30)); ns=nw.copy(); ew=nw.copy(); es=nw.copy(); w=win[k]; c=cell[k]; v=e[k]*1.
    np.add.at(nw,(i,c),w*1.); np.add.at(ns,(i,c),~w*1.); np.add.at(ew,(i,c),v*w); np.add.at(es,(i,c),v*~w)
    def f(J): a,b_,p,s=(m[J].sum(-2) for m in (nw,ns,ew,es)); n=np.maximum(a+b_,1); return (p*b_/n).sum(-1)/np.maximum((s*a/n).sum(-1),1e-9)
    J=np.random.default_rng(0).integers(0,len(U),(4000,len(U))); B=f(J); return "%.2f [%.2f, %.2f] (%d winter, %d summer stops, %d fam)"%(f(np.arange(len(U))),*np.percentile(B,[2.5,97.5]),ew.sum(),es.sum(),len(U))
W=np.isin(mo,range(4,10)); H1=mo<=6; P={"2000-2009":(y>=2000)&(y<=2009),"before 1992":y<1992}
for l,p in P.items():
    k=free&p; print(f"{l}: winter/summer chance to begin a stop"); 
    for a,e in (("all stops",ent),("20+ days",ent&(ld>=20)),("under 10 days",ent&(ld<10))): print(f"  {a}: {ratio(k,W,e)} | control Jan-Jun / Jul-Dec {ratio(k,H1,e).split(' (')[0]}")
k=free&P["2000-2009"]; e=ent&(ld>=20); print("2000-2009, stops of 20+ days, by group")
for l,m in [("<350 m",hs<350),("350-600 m",(hs>=350)&(hs<600)),("600-2000 m",(hs>=600)&(hs<2000)),(">2000 m",hs>=2000)]+[(SEC[i],se==i) for i in range(len(SEC))]:
    if (e&k&m).sum()>=20: print(f"  {l}: {ratio(k&m,W,e)}")
print("  by month, stops of 20+ days per 1000 free days under 2000 m:",[f"{m}: {1000*(e&k&(hs<2000)&(mo==m)).sum()/max((k&(hs<2000)&(mo==m)).sum(),1):.1f}" for m in range(1,13)])
