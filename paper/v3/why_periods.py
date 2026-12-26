"""Why do the periods and origins in weddell_train_origin.png look so different? Rule in stopgo/PREREG.md."""
SET="train"
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
q=pd.read_parquet(R+"out/forces/blind_test/fixes.parquet",columns=["seg","day","x","y"]); q["b"]=q.seg.astype(str).str.split("/").str[0].str.upper(); q=q.sort_values(["b","day"]).drop_duplicates(["b","day"])
lon=np.degrees(np.arctan2(q.x,q.y)).values; lat=Transformer.from_crs(3031,4326,always_xy=True).transform(q.x.values*1000,q.y.values*1000)[1]; q["h"]=bat("hs",q[["x","y"]].values); q["lon"],q["lat"]=lon,lat; D20=(pd.Timestamp("2020-01-01")-pd.Timestamp("1976-01-01")).days
T_={}; rows=[]; EA="#1f77b4"; WE="#b0476f"
for b,g0 in q.groupby("b"):
    g=g0[(g0.day>=D20) if SET=="test" else (g0.day<D20)].reset_index(drop=True)
    if len(g)<10 or not ((g.lon>-62)&(g.lon<-20)&(g.lat<-62)).any() or np.hypot(g.x-g.x[0],g.y-g.y[0]).max()<100: continue
    f0=g0.iloc[0]; east=not (-68<f0.lon<-20); t,h=g.day.values,g.h.values; lv=None
    for i in np.flatnonzero((h>=2000)&(g.lon.values>-68)&(g.lon.values<0)):      # leaves: was under 2,000 m before, now over it and still there at 80% of the positions of the next 60 days, tracked at least 30 of them
        k=(t>=t[i])&(t<=t[i]+60)
        if (h[:i]<2000).any() and t[k][-1]-t[i]>=30 and (h[k]>=2000).mean()>=.8: lv=i; break
    T_[b]=(g,lv,east); w="deep from the start" if lv is None and (h>=2000).mean()>.8 else "not while tracked" if lv is None else ("TIP" if g.lat[lv]>-66 else "SOUTH")+f" {-g.lon[lv]:.0f}W {-g.lat[lv]:.1f}S {dates(int(g.day[lv])):%b %Y}"
    rows.append(("east" if east else "weddell",b,f"first seen {dates(int(f0.day)):%Y} at {f0.lon:.0f}",f"{dates(int(g.day.iloc[0])):%b %Y}-{dates(int(g.day.iloc[-1])):%b %Y}",w))
r_=pd.DataFrame(rows,columns=["origin","berg","first","tracked","left"]).sort_values(["origin","left"]); print(r_.to_string(index=False)); r_["where"]=r_.left.str.split().str[0]; print(r_.groupby(["origin","where"]).size())

fx=pd.read_parquet(R+"out/forces/blind_test/fixes.parquet"); print("COLS",list(fx.columns)); fx["b"]=fx.seg.astype(str).str.split("/").str[0].str.upper(); fa=fx.drop_duplicates("b").set_index("b").family.astype(str).to_dict()
f["b"]=f.seg.astype(str).str.split("/").str[0].str.upper() if "seg" in f else ""; lc=[c for c in f.columns if "length" in c.lower()]; LEN=f.groupby("b")[lc[0]].median().to_dict() if lc else {}; print("length column",lc)
P4=((1978,1999),(2000,2006),(2007,2012),(2013,2019)); per=lambda y:next(f"{a}-{b}" for a,b in P4 if a<=y<=b); rec=[]; trav=[]
for b,(g,lv,east) in T_.items():
    s=(g.lat<-66)&(g.lon>-62)&(g.lon<-20); yr=dates(g.day.values.astype(int)).year.values
    for a_,b_ in P4:
        k=s&(yr>=a_)&(yr<=b_)
        if k.sum()>5: trav.append(("east" if east else "weddell",f"{a_}-{b_}",b,g.h[k].median(),(g.h[k]<1000).mean()))
    if not east: continue
    c=np.flatnonzero((g.lon.values<=-20)&(g.lon.values>-62)&(g.lat.values<-66))
    if not len(c) or not (g.lon.values[:c[0]]>-20).any(): continue
    i=c[0]; n_=np.flatnonzero((g.lat.values>-66)&(np.arange(len(g))>i)); end=n_[0] if len(n_) else len(g)-1
    out_="left before 20 W" if lv is not None and lv<i else "left south" if lv is not None and lv<=end and g.lat[lv]<=-66 else "already deep" if g.h[i]>=2000 else "reached 66 S on the slope" if len(n_) else "lost in the south"
    rec.append((b,fa.get(b),per(yr[i]),g.day[i],dates(int(g.day[i])).month,g.h[i],g.day[end]-g.day[i],LEN.get(b,np.nan),out_))
A=pd.DataFrame(rec,columns=["b","fam","per","day","month","depth","days","km","out"]); print("\nARRIVALS AT 20 W FROM THE EAST"); print(A.sort_values("day").to_string(index=False)); print(A.groupby(["per","out"]).size().unstack(fill_value=0)); A["left"]=A.out.isin(["left south","left before 20 W"])
G_=A.groupby("per").agg(n=("b","size"),families=("fam","nunique"),left=("left","mean"),depth=("depth","median"),month=("month","median"),km=("km","median"),days=("days","median")); print(G_.round(2).to_string())
M=A[A.per!="1978-1999"] ; F1=M.sort_values("day").groupby("fam").agg(per=("per","first"),left=("left","mean")); rng=np.random.default_rng(0)
def sp(d,c="left"): m=d.groupby("per")[c].mean(); n=d.groupby("per").size(); return (n*(m-d[c].mean())**2).sum()
for lab,d_ in (("families, 2000-2019",F1),): o_=sp(d_); s_=[sp(d_.assign(per=rng.permutation(d_.per.values))) for _ in range(5000)]; print(lab,d_.groupby("per").left.agg(["mean","size"]).round(2).to_dict("index"),"shuffle p %.3f"%np.mean(np.array(s_)>=o_-1e-12))
for v_ in ("depth","month","km"): print("left vs stayed, median",v_,A[A.left][v_].median(),A[~A.left][v_].median())
V=pd.DataFrame(trav,columns=["origin","per","b","h","shelf"]); print("\nWHERE THEY TRAVEL SOUTH OF 66 S, 62-20 W: median depth and share of positions in under 1,000 m"); print(V.groupby(["origin","per"]).agg(n=("b","size"),depth=("h","median"),shelf=("shelf","mean")).round(2).to_string()); print(V.groupby("origin").agg(n=("b","size"),depth=("h","median"),shelf=("shelf","mean")).round(2).to_string())
# offshore ice drift along the southern slope, year by year
gx_,gy_=np.meshgrid(np.arange(-2600,-400,25.),np.arange(300,2200,25.)); S=np.c_[gx_.ravel(),gy_.ravel()]; lo=np.degrees(np.arctan2(*S.T)); la=Transformer.from_crs(3031,4326,always_xy=True).transform(S[:,0]*1000,S[:,1]*1000)[1]; hh=bat("hs",S); k=(lo>-62)&(lo<-20)&(la<-66)&(hh>=1000)&(hh<2000); S=S[k]; e=25.; n_=np.c_[bat("hs",S+[e,0])-bat("hs",S-[e,0]),bat("hs",S+[0,e])-bat("hs",S-[0,e])]; n_/=np.maximum(np.hypot(*n_.T),1e-9)[:,None]; al=np.c_[-n_[:,1],n_[:,0]]; print("slope points",len(S))
zi=np.load(R+"raw/icemotion.npz"); x_,y_,D=zi["x"],zi["y"],zi["day"]; VV=zi["v"]; tl=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True); X_,Y_=tl.transform(S[:,0]*1000,S[:,1]*1000); I=np.clip(np.round((y_[0]-Y_)/75).astype(int),0,143); J=np.clip(np.round((X_-x_[0])/75).astype(int),0,143); v=VV[:,I,J].astype("f4"); of=np.nanmean((v*n_).sum(2),1); aw=np.nanmean((v*al).sum(2),1); dd=dates(D); I_=pd.DataFrame(dict(y=dd.year,off=of,along=aw)); yy=I_.groupby("y").mean(); print("\nICE DRIFT ON THE SOUTHERN SLOPE, km/day, offshore by year"); print(" ".join(f"{a}:{b:+.2f}" for a,b in yy.off.items())); I_["per"]=[per(q) if 1978<=q<=2019 else "later" for q in I_.y]; Yp=yy.reset_index(); Yp["per"]=[per(int(q)) if q<=2019 else "later" for q in Yp.y]; print(Yp.groupby("per").agg(offshore=("off","mean"),sd_years=("off","std"),along=("along","mean"),years=("y","size")).round(3).to_string()); print("1997-1999",yy.off.loc[1997:1999].round(2).to_dict())
# which leaving points follow a tracking gap
print("\nGAP BEFORE THE LEAVING POINT (days since the previous position), over 15:"); print({b:(int(g.day[lv]-g.day[lv-1]),str(dates(int(g.day[lv])).date())) for b,(g,lv,e_) in T_.items() if lv and g.day[lv]-g.day[lv-1]>15})
# year by year
MJ=pd.DataFrame(dict(y=dd.year,m=dd.month,off=of)); mj=MJ[MJ.m.isin([3,4,5,6])].groupby("y").off.mean(); u=[]
for b,(g,lv,east) in T_.items():
    if not east: continue
    dt_=dates(g.day.values.astype(int))
    for y in sorted(set(dt_.year)):
        k=np.flatnonzero((dt_.year==y)&(dt_.month==3)&(g.lat.values<-66)&(g.lon.values>-62)&(g.lon.values<-10)&(g.h.values<2000))
        if not len(k): continue
        i=k[0]; e_=(pd.Timestamp(f"{y}-07-31")-pd.Timestamp("1976-01-01")).days; w=(g.day.values>=g.day[i])&(g.day.values<=e_); t_=g.day.values[w]; h_=g.h.values[w]
        if t_[-1]<e_-45: continue
        late=t_>=t_[-1]-30; u.append((b,fa.get(b),y,(h_[late]>=2000).mean()>=.8,mj.get(y,np.nan),mj.get(y-1,np.nan),g.h[i],g.lon[i]))
U=pd.DataFrame(u,columns=["b","fam","y","left","drift","drift_prev","h","lon"]); print("\nYEAR BY YEAR: icebergs from the east on the southern slope in March, share off it by the end of July, offshore ice drift March-June"); print(U.groupby("y").agg(n=("b","size"),fam=("fam","nunique"),left=("left","sum"),drift=("drift","first")).round(2).to_string()); print("March-June drift, all years:"," ".join(f"{a}:{q:+.2f}" for a,q in mj.items()))
W=U[np.isfinite(U.drift)&np.isfinite(U.drift_prev)]
for c in ("drift","drift_prev"):
    for lab,q in (("all",W),("without 2016",W[W.y!=2016])):
        md=q[c].median(); fs=q.fam.unique(); D_=lambda z:z.left[z[c]>md].mean()-z.left[z[c]<=md].mean(); bt=[]
        for s in range(2000):
            z=pd.concat([q[q.fam==x] for x in rng.choice(fs,len(fs))]); bt.append(D_(z))
        print(f"{c:11s} {lab:13s} n {len(q)} fam {len(fs)} years {q.y.nunique()} left: above median {q.left[q[c]>md].mean():.2f}, below {q.left[q[c]<=md].mean():.2f}, difference {D_(q):+.2f} [{np.nanpercentile(bt,2.5):+.2f}, {np.nanpercentile(bt,97.5):+.2f}]")
