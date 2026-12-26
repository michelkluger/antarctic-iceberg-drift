"""Counts behind the blind model's stop and leave chances (tracks to 2019), checked against the model's own log."""
import re,json,numpy as np,pandas as pd,sys
sys.path[:0]=["C:/Users/miche/iceberg-drift/scripts","C:/Users/miche/iceberg-drift/scripts/stopgo"]
from bathy import grid_at
from why_stops import spells
R="C:/Users/miche/iceberg-drift/"; L=open(R+"out/forces/blind_test/logs/G_m_final_d90.log",encoding="utf-8",errors="replace").read(); g_=lambda p: np.array(json.loads(re.search(p,L).group(1)))
f=pd.read_parquet(R+"out/forces/fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); G={k:v.astype(float) for k,v in np.load(R+"raw/bathy/depth_3031_10km.npz").items()}
yr=pd.to_datetime(f.day,unit="D",origin="1976-01-01").dt; b=np.digitize(grid_at(np,G,"hs",f[["x","y"]].values),[200,400,600,1000,2000]); on,beg=spells(f); s=f.seg.to_numpy(object); t=f.day.values
nx=(s[1:]==s[:-1])&(np.diff(t)==1)&(yr.year.values[:-1]<=2019)&(yr.year.values[:-1]>=int(sys.argv[1]) if len(sys.argv)>1 else (s[1:]==s[:-1])&(np.diff(t)==1)&(yr.year.values[:-1]<=2019)); g0=(on[1:]&on[:-1]&(beg[1:]==beg[:-1]))[nx]; g1=on[1:][nx]; b0=b[:-1][nx]; yng=on[:-1][nx]&((t-beg)[:-1][nx]<60)
q=f.groupby("seg"); sp=lambda k: np.hypot(q.x.diff(k).values,q.y.diff(k).values)/q.day.diff(k).values
v=sp(4); v=np.nan_to_num(np.where(np.isfinite(v),v,sp(1)),nan=5.); sb=np.digitize(v,[1,2,4,8])[:-1][nx]; w=np.isin(yr.month.values,[10,11,12,1,2,3])[:-1][nx]
n=np.array([((~g0)&(b0==k)).sum() for k in range(6)]); e=np.array([((~g0)&g1&(b0==k)).sum() for k in range(6)]); print("moving days",n.tolist(),"stops",e.tolist(),"icebergs",f.seg[:-1][nx].astype(str).str.split("/").str[0].str.lower().nunique())
print("chance %",(100*e/n).round(2).tolist(),"| model",(100*g_(r"ground/day (\[.*?\]) free")).round(2).tolist()); assert np.allclose(e/n,g_(r"ground/day (\[.*?\]) free"),atol=6e-5)
for h,l in ((0,"Apr-Sep"),(1,"Oct-Mar")):
    m=np.array([(yng&(b0==k)&(w==h)).sum() for k in range(6)]); x=np.array([(yng&(b0==k)&(w==h)&~g0).sum() for k in range(6)]); print(l,"days at rest",m.tolist(),"departures",x.tolist(),"daily %",(100*x/m).round(2).tolist(),"| model",(100*g_(r"depth x half-year (\[\[.*?\]\])")[:,h]).round(2).tolist())
print("cells: moving days, depth x speed",[[int(((~g0)&(b0==k)&(sb==j)).sum()) for j in range(5)] for k in range(6)]); print("cells: stops",[[int(((~g0)&g1&(b0==k)&(sb==j)).sum()) for j in range(5)] for k in range(6)])
fam=f.seg.astype(str).str.split("/").str[0].str.lower().str.replace(r"[a-z]+$","",regex=True).values[:-1][nx]; u,fi=np.unique(fam,return_inverse=True); rng=np.random.default_rng(0); W=rng.multinomial(len(u),np.ones(len(u))/len(u),4000); out={}
for nm,den,num in (("stop",~g0,(~g0)&g1),("leave",yng,yng&~g0)):
    r=[]
    for k in range(6):
        d_=np.bincount(fi,den&(b0==k),len(u)); n_=np.bincount(fi,num&(b0==k),len(u)); z=(W@n_)/np.maximum(W@d_,1); r.append([100*n_.sum()/d_.sum(),*(100*np.percentile(z,[2.5,97.5])),int(n_.sum()),int(d_.sum()),int((n_>0).sum())])
    out[nm]=r; print(nm,[[round(q,2) for q in a] for a in r])
json.dump(out,open(R+"paper/v3/out/stop_leave.json","w"))
