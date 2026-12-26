"""The eight arrivals with the fastest ice towards the shelf: tracks of the four that did not go onto it."""
import sys; sys.argv=sys.argv[:1]
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import matplotlib.patheffects as pe
K=pd.read_parquet(R+"paper/v3/out/brunt_vec.parquet"); K=K[K.push.notna()].sort_values("push").reset_index(drop=True); v=K.push.values; s=K.s.values.astype(bool); B,G_="#1f77b4","#a9b1b8"; hl=[pe.withStroke(linewidth=2.2,foreground="white")]
t=pd.read_parquet(R+"paper/v2/out/tracks.parquet")[["berg","day","x","y"]]; E=pd.read_parquet(R+"paper/v3/out/nic_extra.parquet").rename(columns={"b":"berg"})[["berg","day","x","y"]]; t=pd.concat([t,E]).sort_values(["berg","day"]).drop_duplicates(["berg","day"])
lo,la=Transformer.from_crs(3031,4326,always_xy=True).transform(t.x.values*1e3,t.y.values*1e3); t["lo"],t["la"]=lo,la
q=K[K.push>4]; print(len(q),"icebergs over 4 km/day"); CO=dict(zip(q.berg[~q.s.astype(bool)],("#1f77b4","#ff7f0e","#2ca02c","#9467bd"))); L=f.assign(b=f.seg.astype(str).str.split("/").str[0].str.lower()).groupby("b").length.median()
X,Y=(-2250,-250),(480,2150); W=7.2; Hh=W*(Y[1]-Y[0])/(X[1]-X[0]); fig=plt.figure(figsize=(W,Hh+.45)); a=fig.add_axes([0,.42/(Hh+.45),1,Hh/(Hh+.45)]); a.set_facecolor("#e4edf4"); base(a,X,Y); hs=lambda x,y:abs(float(bat("hs",np.array([[x,y]]))[0])); H=[]
for r in q.sort_values("s",ascending=False).itertuples():
    g=t[(t.berg==r.berg)&(t.day>=r.day-60)&(t.day<=r.day+730)]; p=g[["x","y"]].values.astype(float); d=np.diff(g.day.values); cut=np.flatnonzero((d>45)|(np.hypot(*np.diff(p,axis=0).T)/np.maximum(d,1)>60))+1; pp=np.insert(p,cut,np.nan,axis=0); c=CO.get(r.berg,"#a9b1b8")
    a.plot(*pp.T,color=c,lw=1.5 if r.berg in CO else .9,zorder=6 if r.berg in CO else 4,solid_joinstyle="round")
    at=lambda k:g.iloc[(g.day-(r.day+k)).abs().argmin()]; z0,z=at(0),at(30); mv=np.hypot(z.x-z0.x,z.y-z0.y)
    if r.berg in CO: a.scatter(z.x,z.y,s=46,color=c,ec="white",lw=1.2,zorder=9); H.append(Line2D([],[],color=c,lw=2.2,label=f"{r.berg.upper()}, {r.date:%b %Y}"))
    print(r.berg,r.date.date(),"SHELF" if r.s else "not","| ice",round(r.push,1),"km/day | length km",round(float(L.get(r.berg,np.nan)),0),"| depth on arrival",round(hs(z0.x,z0.y)),"day 30",round(hs(z.x,z.y)),"day 60",round(hs(at(60).x,at(60).y)),"| lat",round(z0.la,1),round(z.la,1),round(at(60).la,1),"| lon day 30",round(z.lo,1),"| moved in 30 d",round(mv),"km, towards shelf",round(float(np.dot([z.x-z0.x,z.y-z0.y],(lambda u:u/np.hypot(*u))(np.array(Transformer.from_crs(4326,3031,always_xy=True).transform(-40,-77))/1e3-[z0.x,z0.y])))),"| last day",int(g.day.max()-r.day))
TP=Transformer.from_crs(4326,3031,always_xy=True)
for tx,la_,lo_ in (("Brunt\nIce Shelf",-76.0,-23.5),("Ronne\nIce Shelf",-78.6,-60),("southern shelf",-76.6,-39)): u=np.array(TP.transform(lo_,la_))/1e3; a.text(*u,tx,ha="center",va="center",fontsize=8,color=INK,path_effects=hl,zorder=10)
a.plot([-2170,-1870],[560,560],color=INK,lw=1.5,zorder=9); a.text(-2020,585,"300 km",ha="center",fontsize=7.5,color=INK,zorder=9)
H+=[Line2D([],[],marker="o",lw=0,ms=6.5,mfc="#5d6872",mec="white",label="30 days after arrival"),Line2D([],[],color="#a9b1b8",lw=1.4,label="went onto the shelf (4)")]; fig.legend(handles=H,loc="lower center",ncol=6,fontsize=7.6,frameon=False,columnspacing=1.1,handletextpad=.45); save(fig,D+"brunt_top8")
