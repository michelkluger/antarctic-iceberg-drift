"""Share of frozen days (position repeats although the berg travels) by period and season, matched on speed, region and sensor. Exploratory, 2026-12-23."""
import numpy as np,pandas as pd
from clean_freeze import frozen
from coastal import R,FAM
from weak_sectors import SEC,sector
d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); X=d[["x","y"]].values; I=pd.MultiIndex.from_arrays([d.seg,d.day]); at=lambda q:np.where((j:=I.get_indexer(pd.MultiIndex.from_arrays([d.seg,d.day+q])))[:,None]>=0,X[j],np.nan)
w=np.hypot(*(at(5)-at(-5)).T); st=np.hypot(*(X-at(-1)).T); f=frozen(d); D=pd.to_datetime(d.day,unit="D",origin="1976-01-01"); yr=D.dt.year.values; su=np.isin(D.dt.month,[12,1,2]); j=(w>20)&np.isfinite(st)
print("exact repeats among frozen",f"{(st[f]==0).mean():.1%}")
for l,m in (("1992-99",(yr>=1992)&(yr<2000)),("2000-26",yr>=2000),("2000-09",(yr>=2000)&(yr<2010)),("2010-13",(yr>=2010)&(yr<2014)),("2014-17",(yr>=2014)&(yr<2018)),("2018-26",yr>=2018)):
    q=j&m; s=np.digitize(w,[40,80])*100+sector(X)*10; g=pd.DataFrame(dict(f=f[q],s=su[q],c=[f"{a}{b}" for a,b in zip(s[q],d.sensor.values[q])],fam=FAM.reindex(d.seg[q]).astype(str).values)); 
    def dif(g): t=g.groupby(["c","s"]).f.agg(["mean","size"]).unstack(); t=t.dropna(); n=t["size"][True]; return (100*(t["mean"][True]-t["mean"][False])*n).sum()/n.sum()
    P=[x for _,x in g.groupby("fam")]; r=np.random.default_rng(0); b=[dif(pd.concat([P[i] for i in r.integers(0,len(P),len(P))])) for _ in range(300)]
    print(f"{l}: judged {q.sum()} frozen {f[q].mean():.1%}; summer {f[q&su].mean():.1%} rest {f[q&~su].mean():.1%}; matched summer-rest {dif(g):+.1f} [{np.percentile(b,2.5):+.1f}, {np.percentile(b,97.5):+.1f}]",flush=True)
print(pd.Series(f[j]).groupby(yr[j]).agg(["mean","size"]).round(3).T.to_string())
