"""Real tracks of all icebergs that crossed the Weddell Sea, by origin, with the place where each left the slope. usage: fig_weddell.py train (to 2019) | test (2020 - April 2026) | all"""
import sys; SET=sys.argv[1]; sys.argv=sys.argv[:1]
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
q=pd.read_parquet(R+"out/forces/blind_test/fixes.parquet",columns=["seg","day","x","y"]); q["b"]=q.seg.astype(str).str.split("/").str[0].str.upper(); E_=pd.read_parquet(R+"paper/v3/out/nic_extra.parquet"); E_["b"]=E_.b.str.upper(); NEW_=set(E_.b)-set(q.b); q=pd.concat([q,E_[["b","day","x","y"]]]); q=q.sort_values(["b","day"]).drop_duplicates(["b","day"])
lon=np.degrees(np.arctan2(q.x,q.y)).values; lat=Transformer.from_crs(3031,4326,always_xy=True).transform(q.x.values*1000,q.y.values*1000)[1]; q["h"]=bat("hs",q[["x","y"]].values); q["lon"],q["lat"]=lon,lat; D20=(pd.Timestamp("2020-01-01")-pd.Timestamp("1976-01-01")).days
T_={}; rows=[]; EA="#1f77b4"; WE="#b0476f"
for b,g0 in q.groupby("b"):
    g=g0[(g0.day>=D20) if SET=="test" else (g0.day<D20) if SET=="train" else (g0.day>0)].reset_index(drop=True)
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
X,Y=(-3050,1050),(150,3700); W=6.4; Hh=W*(Y[1]-Y[0])/(X[1]-X[0]); fig=plt.figure(figsize=(W,Hh+.42)); a=fig.add_axes([0,.36/(Hh+.42),1,Hh/(Hh+.42)]); a.set_facecolor("#e4edf4"); base(a,X,Y)
for b,(g,lv,east) in T_.items():
    CO=EA if east else WE; p=g[["x","y"]].values.astype(float); t=g.day.values; dt=np.diff(t); st=np.hypot(*np.diff(p,axis=0).T); cut=(dt>45)|(st/np.maximum(dt,1)>60); s=np.where(np.r_[False,cut][:,None],np.nan,1.)
    pp=[]; 
    for n in range(len(p)):
        if n and cut[n-1]: pp.append([np.nan,np.nan])
        pp.append(p[n])
    a.plot(*np.array(pp).T,color=CO,lw=.65,alpha=.8,zorder=5,solid_joinstyle="round")
    a.scatter(*p[0],s=13,fc="white",ec=CO,lw=.8,zorder=6)
    if lv is not None: a.scatter(*p[lv],s=34,fc=CO,ec="black",lw=.8,zorder=8)
import matplotlib.patheffects as pe
hl=[pe.withStroke(linewidth=2,foreground="white")]
for tx,la_,lo_ in (("Ronne\nIce Shelf",-78.5,-62),("Antarctic\nPeninsula",-70.5,-65),("South Georgia",-54.0,-36.5)): u=np.array(Transformer.from_crs(4326,3031,always_xy=True).transform(lo_,la_))/1000; a.text(*u,tx,ha="center",va="center",fontsize=7.5,color=INK,path_effects=hl,zorder=9)
a.plot([-2900,-2400],[260,260],color=INK,lw=1.5,zorder=9); a.text(-2650,295,"500 km",ha="center",fontsize=7,zorder=9)
fig.legend(handles=[Line2D([],[],color=EA,lw=1.3,label="came from the east"),Line2D([],[],color=WE,lw=1.3,label="started in the Weddell Sea"),Line2D([],[],marker="o",lw=0,ms=4,mfc="white",mec=INK,label="first position in these years"),Line2D([],[],marker="o",lw=0,ms=5.8,mfc="#9aa3ab",mec="black",label="left the slope")],loc="lower center",ncol=4,columnspacing=1.2,fontsize=7.5,frameon=False,handletextpad=.4)
k_=len(T_); a.text(.985,.975,{"train":"Training set, 1978–2019","test":"Test set, 2020–2026","all":"1978–2026"}[SET]+f"\n{k_} icebergs",transform=a.transAxes,ha="right",va="top",fontsize=9,color=INK,path_effects=hl,zorder=10)
save(fig,D+f"weddell_{SET}"+"_all"); print("icebergs added",sorted(NEW_&set(T_)) if "T_" in globals() else "")
