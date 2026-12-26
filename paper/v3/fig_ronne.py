"""Real tracks of icebergs first recorded in front of the Filchner-Ronne Ice Shelf, with the place where each left the slope for deep water."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
q=pd.read_parquet(R+"out/forces/blind_test/fixes.parquet",columns=["seg","day","x","y"]); q["b"]=q.seg.astype(str).str.split("/").str[0].str.upper(); q=q.sort_values(["b","day"]).drop_duplicates(["b","day"])
lon=np.degrees(np.arctan2(q.x,q.y)).values; lat=Transformer.from_crs(3031,4326,always_xy=True).transform(q.x.values*1000,q.y.values*1000)[1]; q["h"]=bat("hs",q[["x","y"]].values); q["box"]=(lon>-62)&(lon<-34)&(lat<-74.5)&(q.h<1000)
T_={}
for b,g in q.groupby("b"):
    if not g.box.iloc[0] or np.hypot(g.x-g.x.iloc[0],g.y-g.y.iloc[0]).max()<100: continue
    g=g.reset_index(drop=True); t,h=g.day.values,g.h.values; lv=None
    for i in np.flatnonzero(h>=2000):          # leaves: over 2,000 m and still there at 80% of the positions of the next 60 days, tracked at least 30 of them
        k=(t>=t[i])&(t<=t[i]+60)
        if t[k][-1]-t[i]>=30 and (h[k]>=2000).mean()>=.8: lv=i; break
    T_[b]=(g,lv)
rows=[]
for b,(g,lv) in T_.items(): L_=None if lv is None else (np.degrees(np.arctan2(g.x[lv],g.y[lv])),Transformer.from_crs(3031,4326,always_xy=True).transform(g.x[lv]*1000,g.y[lv]*1000)[1]); rows.append((b,f"{dates(int(g.day.iloc[0])):%Y}" ,f"{dates(int(g.day.iloc[-1])):%Y}",round(np.hypot(g.x-g.x[0],g.y-g.y[0]).max()),"never" if L_ is None else f"{-L_[0]:.0f}W {-L_[1]:.1f}S {dates(int(g.day[lv])):%b %Y}"))
print(len(rows),"icebergs; left the slope:",sum(r[-1]!="never" for r in rows)); [print(*r) for r in rows]
X,Y=(-3050,250),(150,3500); W=5.2; Hh=W*(Y[1]-Y[0])/(X[1]-X[0]); fig=plt.figure(figsize=(W,Hh+.42)); a=fig.add_axes([0,.36/(Hh+.42),1,Hh/(Hh+.42)]); a.set_facecolor("#e4edf4"); base(a,X,Y)
for b,(g,lv) in T_.items():
    p=g[["x","y"]].values.astype(float); t=g.day.values; dt=np.diff(t); st=np.hypot(*np.diff(p,axis=0).T); cut=(dt>10)|(st/np.maximum(dt,1)>60); s=np.where(np.r_[False,cut][:,None],np.nan,1.)
    pp=[]; 
    for n in range(len(p)):
        if n and cut[n-1]: pp.append([np.nan,np.nan])
        pp.append(p[n])
    a.plot(*np.array(pp).T,color=OBS,lw=.6,alpha=.75,zorder=5,solid_joinstyle="round")
    a.scatter(*p[0],s=13,fc="white",ec=OBS,lw=.8,zorder=6)
    if lv is not None: a.scatter(*p[lv],s=26,fc="#b34a00",ec="white",lw=.6,zorder=8)
import matplotlib.patheffects as pe
hl=[pe.withStroke(linewidth=2,foreground="white")]
for tx,la_,lo_ in (("Ronne\nIce Shelf",-78.5,-62),("Antarctic\nPeninsula",-70.5,-65),("South Georgia",-54.0,-36.5)): u=np.array(Transformer.from_crs(4326,3031,always_xy=True).transform(lo_,la_))/1000; a.text(*u,tx,ha="center",va="center",fontsize=7.5,color=INK,path_effects=hl,zorder=9)
a.plot([-2900,-2400],[260,260],color=INK,lw=1.5,zorder=9); a.text(-2650,295,"500 km",ha="center",fontsize=7,zorder=9)
fig.legend(handles=[Line2D([],[],color=OBS,lw=1,label="real track"),Line2D([],[],marker="o",lw=0,ms=4,mfc="white",mec=OBS,label="first position"),Line2D([],[],marker="o",lw=0,ms=5.5,mfc="#b34a00",mec="white",label="left the slope (over 2,000 m)")],loc="lower center",ncol=3,fontsize=7.5,frameon=False,handletextpad=.4)
save(fig,D+"ronne_tracks")
