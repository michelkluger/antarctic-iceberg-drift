"""Does the arrival season off the Brunt Ice Shelf decide the route of icebergs from the East (Lichey & Hellmer 2001)? Rule in PREREG."""
import numpy as np,pandas as pd
R="C:/Users/miche/iceberg-drift/"; D0=pd.Timestamp("1976-01-01"); rg=np.random.default_rng(8); t=pd.read_parquet(R+"paper/v2/out/tracks.parquet").sort_values(["berg","day"]); E=pd.read_parquet(R+"paper/v3/out/nic_extra.parquet").rename(columns={"b":"berg"}); E["family"]=E.berg.str[:3]; t=pd.concat([t,E]).sort_values(["berg","day"]).reset_index(drop=True); t["date"]=D0+pd.to_timedelta(t.day,"D"); t["lo"]=(t.lon+180)%360-180; b=np.load(R+"raw/bathy/depth_3031_10km.npz"); h=b["hs"].astype(float); print("bathy keys",b.files,h.shape,"tracks",t.date.min().date(),t.date.max().date(),"bergs",t.berg.nunique())
i,j=np.round((t.y+5000)/10).astype(int).clip(0,h.shape[0]-1),np.round((t.x+5000)/10).astype(int).clip(0,h.shape[1]-1); t["dep"]=np.abs(h[i,j])
for q in ("c07","c7","b04","b4"): 
    g=t[t.berg.str.fullmatch(q+"[a-z]?")]
    if len(g): print("in their paper:",q,len(g),"days",g.date.min().date(),g.date.max().date(),"lon",g.lo.iloc[[0,-1]].round(1).tolist(),"in 60W-0:",g.lo.between(-60,0).sum())
print("names near:",sorted(k for k in t.berg.unique() if k[:2] in("c0","b0","c7","b4"))); o=[]
for k,g in t.groupby("berg"):
    g=g.reset_index(drop=True); w=g[(g.lat<-60)]; e=w.index[(w.lo>-15)&(w.lo<170)]
    if not len(e): continue
    c=[n for n in w.index[(w.lo<=-27)&(w.lo>-60)&(w.lat<-70)] if n>e[0]]
    if not c: continue
    c=c[0]; p=g.loc[:c-1]; p=p[p.lo.between(-27,-15)]
    if not len(p): gap=True
    else: gap=(g.day[c]-p.day.iloc[-1])>60
    f=g[(g.index>=c)&(g.day<=g.day[c]+730)]; sh=(f.lo.between(-60,-30)&(f.lat<-75.5)&(f.dep<1000)).any(); wv=(f.lo<=-45).any(); o.append((k,g.family[0],g.date[c],round(g.lat[c],1),gap,"shelf" if sh else "slope" if wv else "unknown"))
A=pd.DataFrame(o,columns=["berg","family","date","lat27","gap","route"]); A["early"]=A.date.dt.month.between(4,7); print("arrivals",len(A),"families",A.family.nunique(),A.route.value_counts().to_dict(),"gap over 60 d",A.gap.sum()); print(A.sort_values("date").to_string()); A.to_parquet(R+"paper/v3/out/brunt.parquet"); K=A[(A.route!="unknown")&~A.gap].copy(); K["s"]=K.route=="shelf"
print(K.groupby("early").s.agg(["size","sum","mean"]).round(2).to_string()); print("by quarter",K.groupby((K.date.dt.month%12)//3).s.agg(["size","mean"]).round(2).T.to_dict()); F=list(K.family.unique()); G={f:g for f,g in K.groupby("family")}; v=[]
for _ in range(4000): s=pd.concat([G[f] for f in rg.choice(F,len(F))]); v.append(s.s[s.early].mean()-s.s[~s.early].mean())
print("DIFFERENCE April-July minus rest",round(K.s[K.early].mean()-K.s[~K.early].mean(),2),np.nanpercentile(v,[2.5,97.5]).round(2))
