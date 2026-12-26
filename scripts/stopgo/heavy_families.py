"""Exploratory: who are the families that hold half the squared miss of v14, where, and why? Saved clouds, no new model."""
import numpy as np, pandas as pd
from coastal import R,FAM,past,G,grid_at
from missmap import es
from miss_shape import gm
def load(v,s):
    o=[]
    for w in "ABCF":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{v}{s}.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); x,y,c=z["x0"][k],z["xe"][k],z["cl"][k].astype(float); g=gm(c); P=past(z["seg"],z["day0"],z["x0"])[k]
        o.append(pd.DataFrame(dict(w=w,seg=z["seg"][k].astype(str),fam=FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),day=z["day0"][k].astype(float),x=x[:,0],y=x[:,1],h=grid_at(np,G,"hs",x),pm=np.hypot(*P.T),real=np.hypot(*(y-x).T),fc=np.hypot(*(g-x).T),miss=np.hypot(*(y-g).T),es=es(c,y),spread=np.hypot(*(c-c.mean(1,keepdims=True)).transpose(2,0,1)).mean(1))))
    return pd.concat(o,ignore_index=True)
def sector(x,y):
    L=np.degrees(np.arctan2(x,y))
    return np.select([(L>=-60)&(L<0),(L>=0)&(L<60),(L>=60)&(L<160),(L>=160)|(L<-150)],["Weddell","Dronning Maud","East (60-160E)","Ross"],"Amundsen/Bell.")
for h,s in ((30,""),(90,"_d90")):
    d=load("v14",s); d["sq"]=d.miss**2; d["sec"]=sector(d.x,d.y); T=d.sq.sum(); a=d.groupby("fam").agg(n=("sq","size"),bergs=("seg","nunique"),wins=("w",lambda q:"".join(sorted(set(q)))),sq=("sq","sum"),es=("es","sum"),miss=("miss","mean"),real=("real","mean"),fc=("fc","mean"),spread=("spread","mean"),h=("h","median"),pm=("pm","mean")).sort_values("sq",ascending=False)
    a["sq%"]=100*a.sq/T; a["n%"]=100*a.n/len(d); a["es%"]=100*a.es/d.es.sum(); a["times"]=a["sq%"]/a["n%"]; a["miss/spread"]=a.miss/a.spread; cum=a["sq%"].cumsum(); k=int((cum<50).sum()+1); top=a.index[:k]
    print(f"\n== {h} d: {len(d)} forecasts, {len(a)} families; top {k} = {cum.iloc[k-1]:.0f}% of squared miss, {a['n%'][:k].sum():.0f}% of forecasts, {a['es%'][:k].sum():.0f}% of energy"); print(a.iloc[:k][["n","bergs","wins","n%","sq%","es%","times","miss","real","fc","spread","miss/spread","h","pm"]].round(1).to_string())
    ns=np.sort(a.n.values)[::-1]; print("fewest families holding half of the FORECASTS:",int((ns.cumsum()<len(d)/2).sum()+1),"| all: miss",d.miss.mean().round(1),"real",d.real.mean().round(1),"miss/spread",round((a.miss/a.spread).mean(),2),"depth",d.h.median().round(0),"past",d.pm.mean().round(0))
    t=d.fam.isin(top)
    for n,q in (("top",t),("rest",~t)):
        print(n,"sectors % of forecasts:",(100*d[q].sec.value_counts(normalize=True)).round(0).to_dict(),"| of sq miss:",(100*d[q].groupby("sec").sq.sum()/d[q].sq.sum()).round(0).to_dict()); print(n,"north of 60S (r>3340 km):",f"{(np.hypot(d.x,d.y)[q]>3340).mean():.0%}","of forecasts,",f"{d.sq[q&(np.hypot(d.x,d.y)>3340)].sum()/d.sq[q].sum():.0%}","of sq miss | deep >3500 m",f"{(d.h[q]>3500).mean():.0%} / {d.sq[q&(d.h>3500)].sum()/d.sq[q].sum():.0%}","| past month over 150 km",f"{(d.pm[q]>150).mean():.0%}")
    for f in top:
        q=d[d.fam==f]; b=q.groupby("seg").sq.sum().sort_values(ascending=False); e=q[["day"]].copy(); e["yr"]=pd.to_datetime(q.day,unit="D",origin="1976-01-01").dt.year; e["sq"]=q.sq; yy=e.groupby("yr").sq.sum()/q.sq.sum(); r=q.sort_values("sq",ascending=False)
        print(f"  {f}: worst bergs",{i:f"{v/b.sum():.0%}" for i,v in b.head(3).items()},"| years",{int(i):f"{v:.0%}" for i,v in yy.sort_values(ascending=False).head(3).items()},"| sectors",(q.groupby("sec").sq.sum()/q.sq.sum()).round(2).sort_values(ascending=False).head(3).to_dict(),f"| north of 60S {q.sq[np.hypot(q.x,q.y)>3340].sum()/q.sq.sum():.0%} | worst 10% of its forecasts hold {r.sq.head(max(1,len(q)//10)).sum()/q.sq.sum():.0%}")
    lx,lr=np.log(a.pm.clip(1)),np.log(a.miss.clip(.1)); big=a.n>=15; print("across families (15+ forecasts): corr of log mean miss with log past speed",np.corrcoef(lx[big],lr[big])[0,1].round(2),"| with log real distance",np.corrcoef(np.log(a.real[big].clip(1)),lr[big])[0,1].round(2))
    o=load("v10",s); assert len(o)==len(d); rng=np.random.default_rng(0)
    for n,q in (("all",np.ones(len(d),bool)),("without the two heaviest",~d.fam.isin(a.index[:2]).values),("without the top "+str(k),~t.values)):
        fu,i=np.unique(d.fam[q],return_inverse=True); A,B=np.bincount(i,o.es[q]),np.bincount(i,d.es[q]); J=rng.integers(0,len(fu),(4000,len(fu))); r=100*(B[J].sum(1)/A[J].sum(1)-1); eq=100*np.mean(np.log(B/A)); print(f"  v14 vs v10 energy, {n}: {100*(B.sum()/A.sum()-1):+.1f}% [{np.percentile(r,2.5):+.1f}, {np.percentile(r,97.5):+.1f}] | every family counted equally {eq:+.1f}%, better in {(B<A).mean():.0%} of {len(fu)}")
