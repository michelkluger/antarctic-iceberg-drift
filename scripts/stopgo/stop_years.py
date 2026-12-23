"""Real share of moving bergs that have stopped 60-90 days later, by period and depth. See PREREG.md, 2026-12-23 (stop_years)."""
import numpy as np, pandas as pd
from coastal import R,FAM,past,G,grid_at
from missmap import fxa
yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(fxa.day,"D")).dt.year.values
seg=fxa.seg.astype(str).values; day=fxa.day.values.astype(float); X=fxa[["x","y"]].values.astype(float); gr=fxa.grounded.values.astype(bool)
key=pd.Series(np.arange(len(seg)),index=pd.MultiIndex.from_arrays([seg,day]))
key=key[~key.index.duplicated()]
def at(d):
    j=key.reindex(pd.MultiIndex.from_arrays([seg,day+d])).to_numpy(float); ok=np.isfinite(j); Y=np.full((len(seg),2),np.nan); Y[ok]=X[j[ok].astype(int)]; return Y
Z=lambda d:np.where(np.isfinite(at(d)),at(d),np.where(np.isfinite(at(d+1)),at(d+1),at(d-1)))
m0=np.hypot(*(X-Z(-30)).T); x60,x90=Z(60),Z(90); slow=np.hypot(*(x90-x60).T)<15; ok=np.isfinite(m0)&np.isfinite(x60).all(1)&np.isfinite(x90).all(1)&~gr; hs=grid_at(np,G,"hs",X); fam=FAM.reindex(fxa.seg.values).to_numpy(object).astype(str)
rng=np.random.default_rng(0)
def sh(k):
    u,i=np.unique(fam[k],return_inverse=True); 
    if len(u)<4: return "      -      "
    a=np.bincount(i,slow[k].astype(float)); n=np.bincount(i).astype(float); J=rng.integers(0,len(u),(2000,len(u))); lo,hi=np.percentile(a[J].sum(1)/n[J].sum(1),[2.5,97.5]); return f"{a.sum()/n.sum():4.0%} [{lo:.0%}, {hi:.0%}] f{len(u)}"
P=((1978,1991),(1992,1999),(2000,2009),(2010,2013),(2014,2017),(2018,2026))
for lab,a,b in (("moved 60+",60,9e9),("moved 15-60",15,60)):
    for h0,h1 in ((0,500),(500,2000),(2000,9999)):
        k=ok&(m0>=a)&(m0<b)&(hs>=h0)&(hs<h1); print(f"{lab}, {h0}-{h1} m: "+" | ".join(f"{p}-{str(q)[2:]} {sh(k&(yr>=p)&(yr<=q))}" for p,q in P))
print("\nmodel v10, same share (15 km over days 60-90), and real at the same starts")
for w in "ABCF":
    z={h:dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v10_d90{'' if h==90 else '_h60'}.npz",allow_pickle=True)) for h in (60,90)}; ix={(s,int(d)):i for i,(s,d) in enumerate(zip(z[60]["seg"],z[60]["day0"]))}; q=z[90]; I=[(ix[(s,int(d))],i) for i,(s,d) in enumerate(zip(q["seg"],q["day0"])) if (s,int(d)) in ix]; a,b=np.array(I).T
    s=np.hypot(*past(q["seg"][b],q["day0"][b],q["x0"][b]).T); h=grid_at(np,G,"hs",q["x0"][b]); mv=np.hypot(*(q["cl"][b].astype(float)-z[60]["cl"][a]).transpose(2,0,1))<15; rv=np.hypot(*(q["xe"][b]-z[60]["xe"][a]).T)<15
    print(w,"60+ km: "+" | ".join(f"{h0}-{h1} m model {mv[k].mean():.0%} real {rv[k].mean():.0%} n{k.sum()}" for h0,h1 in ((0,500),(500,2000),(2000,9999)) for k in [(s>=60)&(h>=h0)&(h<h1)]))
