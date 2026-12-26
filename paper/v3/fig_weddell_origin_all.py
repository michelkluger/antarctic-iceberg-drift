"""Training set (to 2019) of fig_weddell.py in four periods (columns) and by origin (rows): real tracks in the Weddell Sea and where icebergs left the slope, by origin."""
SET="train"
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
q=pd.read_parquet(R+"out/forces/blind_test/fixes.parquet",columns=["seg","day","x","y"]); q["b"]=q.seg.astype(str).str.split("/").str[0].str.upper(); E_=pd.read_parquet(R+"paper/v3/out/nic_extra.parquet"); E_["b"]=E_.b.str.upper(); NEW_=set(E_.b)-set(q.b); q=pd.concat([q,E_[["b","day","x","y"]]]); q=q.sort_values(["b","day"]).drop_duplicates(["b","day"])
lon=np.degrees(np.arctan2(q.x,q.y)).values; lat=Transformer.from_crs(3031,4326,always_xy=True).transform(q.x.values*1000,q.y.values*1000)[1]; q["h"]=bat("hs",q[["x","y"]].values); q["lon"],q["lat"]=lon,lat; D20=(pd.Timestamp("2020-01-01")-pd.Timestamp("1976-01-01")).days
T_={}; rows=[]; EA="#1f77b4"; WE="#b0476f"
for b,g0 in q.groupby("b"):
    g=g0[(g0.day>=D20) if SET=="test" else (g0.day<D20)].reset_index(drop=True)
    if len(g)<10 or not ((g.lon>-62)&(g.lon<-20)&(g.lat<-62)).any() or np.hypot(g.x-g.x[0],g.y-g.y[0]).max()<100: continue
    # B, C and D bergs: the parent was first seen outside the Weddell quadrant
    f0=g0.iloc[0]; east=b[0]!="A" or not (-68<f0.lon<-20); t,h=g.day.values,g.h.values; lv=None
    for i in np.flatnonzero((h>=2000)&(g.lon.values>-68)&(g.lon.values<0)):      # leaves: was under 2,000 m before, now over it and still there at 80% of the positions of the next 60 days, tracked at least 30 of them
        k=(t>=t[i])&(t<=t[i]+60)
        if (h[:i]<2000).any() and t[k][-1]-t[i]>=30 and (h[k]>=2000).mean()>=.8: lv=i; break
    if lv is not None and t[lv]-t[lv-1]>45: lv=None      # after a gap the dot would mark where tracking resumed
    T_[b]=(g,lv,east); w="deep from the start" if lv is None and (h>=2000).mean()>.8 else "not while tracked" if lv is None else ("TIP" if g.lat[lv]>-66 else "SOUTH")+f" {-g.lon[lv]:.0f}W {-g.lat[lv]:.1f}S {dates(int(g.day[lv])):%b %Y}"
    rows.append(("east" if east else "weddell",b,f"first seen {dates(int(f0.day)):%Y} at {f0.lon:.0f}",f"{dates(int(g.day.iloc[0])):%b %Y}-{dates(int(g.day.iloc[-1])):%b %Y}",w))
r_=pd.DataFrame(rows,columns=["origin","berg","first","tracked","left"]).sort_values(["origin","left"]); print(r_.to_string(index=False)); r_["where"]=r_.left.str.split().str[0]; print(r_.groupby(["origin","where"]).size())
from scipy.stats import fisher_exact
fa=pd.read_parquet(R+"out/forces/blind_test/fixes.parquet",columns=["seg","family"]).drop_duplicates("seg"); fa=dict(zip(fa.seg.astype(str).str.split("/").str[0].str.upper(),fa.family.astype(str))); v=r_[r_["where"].isin(["TIP","SOUTH"])].copy(); v["fam"]=v.berg.map(fa); v["t"]=pd.to_datetime(v.left.str.split().str[-2:].str.join(" "),format="%b %Y")
for lab,u in (("icebergs",v),("families, first leaver",v.sort_values("t").drop_duplicates("fam"))): c=[[((u.origin==o_)&(u["where"]==w_)).sum() for w_ in ("SOUTH","TIP")] for o_ in ("east","weddell")]; print(SET,lab,"[south, tip] east",c[0],"weddell",c[1],"Fisher p (east more south) %.4f"%fisher_exact(c,alternative="greater")[1])
import matplotlib.patheffects as pe
PER=[(1978,1999,"#2a6fd6"),(2000,2006,"#2f7a3b"),(2007,2012,"#c2570c"),(2013,2019,"#9a55cf")]; hl=[pe.withStroke(linewidth=2,foreground="white")]
X,Y=(-3050,1050),(150,3700); w=2.75; h_=w*(Y[1]-Y[0])/(X[1]-X[0]); LM=.3; W=LM+4*w+3*.06; Ht=2*h_+.06+.36+.28; fig=plt.figure(figsize=(W,Ht))
def lines(g):
    p=g[["x","y"]].values.astype(float); t=g.day.values; dt=np.diff(t); cut=(dt>45)|(np.hypot(*np.diff(p,axis=0).T)/np.maximum(dt,1)>60); out=[p[0]]
    for n in range(1,len(p)):
        if cut[n-1]: out.append([np.nan,np.nan])
        out.append(p[n])
    return np.array(out)
for n,(ro,(y0,y1,c)) in enumerate([(ro,p) for ro in (True,False) for p in PER]):
    a=fig.add_axes([(LM+(n%4)*(w+.06))/W,(.36+(1-n//4)*(h_+.06))/Ht,w/W,h_/Ht]); a.set_facecolor("#e4edf4"); base(a,X,Y); nb=0; cnt={}
    for b,(g,lv,east) in T_.items():
        if east!=ro: continue
        a.plot(*lines(g).T,color="#8d979f",lw=.3,alpha=.35,zorder=4); yr=dates(g.day.values.astype(int)).year.values; k=(yr>=y0)&(yr<=y1)
        if k.sum()>1: a.plot(*lines(g[k]).T,color=c,lw=.65,alpha=.9,zorder=5); nb+=1
        if lv is not None and y0<=yr[lv]<=y1: a.scatter(g.x[lv],g.y[lv],s=30,marker="o",fc=c,ec="black",lw=.8,zorder=8); q_=("east" if east else "weddell","south" if g.lat[lv]<=-66 else "tip"); cnt[q_]=cnt.get(q_,0)+1
    print("east" if ro else "weddell",f"{y0}-{y1}: icebergs {nb} | left the slope:",cnt); a.text(.975,.97,f"{nb} icebergs\n{sum(cnt.values())} left the slope",transform=a.transAxes,ha="right",va="top",fontsize=8,color=INK,path_effects=hl,zorder=10)
    if n<4: fig.text((LM+n*(w+.06)+w/2)/W,1-.17/Ht,f"{y0}–{y1}",ha="center",va="center",fontsize=11,fontweight="bold",color=c)
    if n%4==0: fig.text(.13/W,(.36+(1-n//4)*(h_+.06)+h_/2)/Ht,"Came from the east" if ro else "Started in the Weddell Sea",rotation=90,ha="center",va="center",fontsize=10,color=INK)
    if n==0:
        for tx,la_,lo_ in (("Ronne\nIce Shelf",-78.5,-62),("Antarctic\nPeninsula",-70.5,-65),("South Georgia",-54.0,-36.5)): u=np.array(Transformer.from_crs(4326,3031,always_xy=True).transform(lo_,la_))/1000; a.text(*u,tx,ha="center",va="center",fontsize=6.8,color=INK,path_effects=hl,zorder=9)
        a.plot([-2900,-2400],[260,260],color=INK,lw=1.5,zorder=9); a.text(-2650,300,"500 km",ha="center",fontsize=6.5,zorder=9)
fig.legend(handles=[Line2D([],[],color="#555",lw=1.3,label="tracks in this period (colour)"),Line2D([],[],color="#b4bbc0",lw=1.3,label="other years, same origin"),Line2D([],[],marker="o",lw=0,ms=5.5,mfc="#9aa3ab",mec="black",label="left the slope")],loc="lower center",ncol=3,fontsize=8.5,frameon=False,handletextpad=.4,columnspacing=1.2)
save(fig,D+"weddell_origin_all"); print("icebergs added",len(NEW_&set(T_)),sorted(NEW_&set(T_)))
