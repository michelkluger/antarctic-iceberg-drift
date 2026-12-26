"""Where giants break, against where they spend their time. Rule in PREREG."""
import pandas as pd,numpy as np,re
R="C:/Users/miche/iceberg-drift/"; t=pd.read_parquet(R+"paper/v2/out/tracks.parquet").sort_values(["berg","day","fresh"],ascending=[True,True,False]).drop_duplicates(["berg","day"]); D0=pd.Timestamp("1976-01-01"); rg=np.random.default_rng(4)
mv=pd.read_parquet(R+"paper/v2/out/moves.parquet")[["berg","day","depth","ice"]].sort_values("day").drop_duplicates(["berg","day"]); t=pd.merge_asof(t.sort_values("day"),mv,on="day",by="berg",direction="nearest",tolerance=15).sort_values(["berg","day"])
par=lambda b:(lambda m:m[1]+m[2][:-1] if m and m[2] else None)(re.match(r"^([a-d]\d+)([a-z]*)$",b)); T={b:g for b,g in t.groupby("berg")}; born=t.groupby("family").day.min(); t["age"]=t.day-t.family.map(born); ev=[]
for b,g in T.items():
    p=par(b)
    if not p: continue
    f=g.iloc[0]
    for q in [p]+[k for k in T if k!=b and par(k)==p]:
        if q not in T: continue
        h=T[q]; i=np.abs(h.day.values-f.day).argmin()
        if abs(h.day.values[i]-f.day)<=20 and np.hypot(h.x.values[i]-f.x,h.y.values[i]-f.y)<100: ev.append(b); break
E=t[t.berg.isin(ev)].groupby("berg").head(1).sort_values("day"); k=[]
for r in E.itertuples():
    if not any(r.family==s.family and r.day-s.day<=30 and np.hypot(r.x-s.x,r.y-s.y)<100 for s in k): k.append(r)
E=pd.DataFrame(k).drop(columns="Index"); q=[]
for r in E.itertuples():       # recent motion of the parent or siblings just before, not of the newborn
    h=t[(t.family==r.family)&(t.day<r.day)&(t.day>=r.day-20)&(np.hypot(t.x-r.x,t.y-r.y)<100)]; q.append(h.past30.dropna().iloc[-1] if h.past30.notna().any() else np.nan)
E["past30"]=q; print("breaks",len(E),"families",E.family.nunique(),"berg-years",round(len(t)/365.25),"rate per 100 berg-years",round(len(E)/len(t)*36525,1))
fam=np.array(sorted(t.family.unique())); FB=[pd.Series(rg.choice(fam,len(fam))).value_counts() for _ in range(2000)]
def rate(lab,c):
    e=E[c(E)].groupby("family").size().reindex(fam,fill_value=0); n=t[c(t)].groupby("family").size().reindex(fam,fill_value=0); return lab,e,n
def rows(title,cs):
    print(title); W=np.stack([f.reindex(fam,fill_value=0).values for f in FB])
    for lab,e,n in [rate(*c) for c in cs]: v=W@e.values/np.maximum(W@n.values,1)*36525; print(f"   {lab:22s} breaks {e.sum():3d} berg-years {n.sum()/365.25:6.0f} rate {e.sum()/n.sum()*36525:5.1f} [{np.percentile(v,2.5):.1f}, {np.percentile(v,97.5):.1f}]")
def ratio(lab,a,b): _,e1,n1=rate("",a); _,e2,n2=rate("",b); W=np.stack([f.reindex(fam,fill_value=0).values for f in FB]); v=(W@e1.values/(W@n1.values))/(W@e2.values/(W@n2.values)); print(f"RATIO {lab}: {(e1.sum()/n1.sum())/(e2.sum()/n2.sum()):.2f} [{np.nanpercentile(v,2.5):.2f}, {np.nanpercentile(v,97.5):.2f}]")
rows("latitude",[("south of 75",lambda d:d.lat<-75),("75-70",lambda d:d.lat.between(-75,-70,"left")),("70-65",lambda d:d.lat.between(-70,-65,"left")),("65-60",lambda d:d.lat.between(-65,-60,"left")),("north of 60",lambda d:d.lat>=-60)]); ratio("north of 65 / south",lambda d:d.lat>=-65,lambda d:d.lat<-65)
rows("motion",[("stuck",lambda d:d.past30<15),("moving",lambda d:d.past30>=15)]); ratio("moving / stuck",lambda d:d.past30>=15,lambda d:d.past30<15)
rows("depth",[("under 500 m",lambda d:d.depth<500),("500-2000 m",lambda d:d.depth.between(500,2000)),("over 2000 m",lambda d:d.depth>2000)])
rows("ice cover",[("under 15%",lambda d:d.ice<.15),("15-85%",lambda d:d.ice.between(.15,.85)),("over 85%",lambda d:d.ice>.85)])
mo=lambda d:(D0+pd.to_timedelta(d.day,"D")).dt.month; rows("season",[("Dec-Feb",lambda d:mo(d).isin([12,1,2])),("Mar-May",lambda d:mo(d).isin([3,4,5])),("Jun-Aug",lambda d:mo(d).isin([6,7,8])),("Sep-Nov",lambda d:mo(d).isin([9,10,11]))]); rows("age of family",[("first year",lambda d:d.age<365),("later",lambda d:d.age>=365)])
def near(x,y,f):
    f=np.unique(np.asarray(f,str),return_inverse=True)[1]; d=np.hypot(x[:,None]-x,y[:,None]-y); m=np.triu(f[:,None]!=f,1); return (d[m]<200).mean()
s=near(E.x.values,E.y.values,E.family.values); v=[]
for _ in range(2000): i=rg.integers(0,len(t),len(E)); v.append(near(t.x.values[i],t.y.values[i],t.family.values[i]))
print(f"PLACES: break pairs within 200 km {s*100:.1f}% | random days {np.mean(v)*100:.1f}% [{np.percentile(v,2.5)*100:.1f}, {np.percentile(v,97.5)*100:.1f}]"); N=[(int(((np.hypot(E.x-r.x,E.y-r.y)<200)&(E.family!=r.family)).sum()),r.berg,round(r.lat,1),round(r.lon,1)) for r in E.itertuples()]; print("densest places",sorted(N,reverse=True)[:14]); E.to_parquet(R+"paper/v3/out/breaks.parquet")
