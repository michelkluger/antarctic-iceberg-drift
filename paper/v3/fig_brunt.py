"""Giants arriving off the Brunt Ice Shelf: route by how strongly the ice drifted towards the shelf in the 30 days from arrival. Data: brunt_ice.py."""
import sys; sys.argv=sys.argv[:1]
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import matplotlib.patheffects as pe
K=pd.read_parquet(R+"paper/v3/out/brunt_vec.parquet"); K=K[K.push.notna()].reset_index(drop=True); K["g"]=0; q=(1.3,3.0);   # km/day, thirds rounded
K["g"]=0; K["g"]=(K.push>q[0]).astype(int)+(K.push>q[1]).astype(int)
t=pd.read_parquet(R+"paper/v2/out/tracks.parquet")[["berg","day","x","y"]]; E=pd.read_parquet(R+"paper/v3/out/nic_extra.parquet").rename(columns={"b":"berg"})[["berg","day","x","y"]]; t=pd.concat([t,E]).sort_values(["berg","day"]).drop_duplicates(["berg","day"]); t["lo"]=np.degrees(np.arctan2(t.x,t.y))
SH,SL="#1f77b4","#8b959e"; hl=[pe.withStroke(linewidth=2,foreground="white")]; TP=Transformer.from_crs(4326,3031,always_xy=True)
X,Y=(-1900,-250),(480,2050); W=7.0; w=.327; Hh=w*W*(Y[1]-Y[0])/(X[1]-X[0]); HT=Hh+.62; fig=plt.figure(figsize=(W,HT))
for k,nm in enumerate(("Under 1.3 km/day","1.3–3.0 km/day","Over 3.0 km/day")):
    a=fig.add_axes([.002+k*.3345,.34/HT,w,Hh/HT]); a.set_facecolor("#e4edf4"); base(a,X,Y); G_=K[K.g==k]
    for r in G_.sort_values("s").itertuples():
        g=t[(t.berg==r.berg)&(t.day>=r.day-60)&(t.day<=r.day+730)]; g=g[(g.lo<-10)|(g.day<r.day)]; aft=g[(g.day>=r.day)&(g.lo<=-55)]
        if len(aft): g=g[g.day<=aft.day.iloc[0]]                                # the route is decided by 55 W
        p=g[["x","y"]].values.astype(float); d=np.diff(g.day.values); cut=np.flatnonzero((d>45)|(np.hypot(*np.diff(p,axis=0).T)/np.maximum(d,1)>60))+1; p=np.insert(p,cut,np.nan,axis=0)
        a.plot(*p.T,color=SH if r.s else SL,lw=1.05 if r.s else .75,alpha=.9,zorder=6 if r.s else 5,solid_joinstyle="round")
    m=G_[["ix","iy"]].mean().values; p0=np.array(TP.transform(-27,-73.0))/1e3; z=60; a.annotate("",xy=p0+m*z,xytext=p0,arrowprops=dict(arrowstyle="-|>,head_width=.32,head_length=.5",lw=2.6,color=INK,shrinkA=0,shrinkB=0),zorder=9)
    a.text(.03,.965,f"{'abc'[k]}",transform=a.transAxes,va="top",fontsize=9.5,fontweight="bold",color=INK,path_effects=hl,zorder=10); a.text(.10,.962,nm,transform=a.transAxes,va="top",fontsize=8.5,color=INK,path_effects=hl,zorder=10)
    a.text(.965,.062,f"{int(G_.s.sum())} of {len(G_)}",transform=a.transAxes,ha="right",va="bottom",fontsize=15,fontweight="bold",color=SH,path_effects=hl,zorder=10); a.text(.965,.02,"onto the shelf",transform=a.transAxes,ha="right",va="bottom",fontsize=7,color=INK,path_effects=hl,zorder=10)
    print(nm,int(G_.s.sum()),len(G_),"mean ice vector",m.round(1),"km/day, towards shelf",G_.push.mean().round(1))
    if k==0:
        for tx,la_,lo_ in (("Brunt\nIce Shelf",-76.0,-23.5),("Ronne\nIce Shelf",-78.6,-60)): u=np.array(TP.transform(lo_,la_))/1e3; a.text(*u,tx,ha="center",va="center",fontsize=6.5,color=INK,path_effects=hl,zorder=9)
        a.plot([-1700,-1400],[560,560],color=INK,lw=1.4,zorder=9); a.text(-1550,585,"300 km",ha="center",fontsize=6.5,color=INK,zorder=9)
fig.legend(handles=[Line2D([],[],color=SH,lw=1.6,label="went onto the southern shelf"),Line2D([],[],color=SL,lw=1.4,label="did not"),Line2D([],[],color=INK,lw=2.6,label="mean ice drift")],loc="lower center",ncol=3,fontsize=7.5,frameon=False,columnspacing=1.6,handletextpad=.5)
fig.text(.5,1-.05/HT,"Speed of the ice towards the southern shelf, mean of the 30 days from arrival",ha="center",va="top",fontsize=9.5,color=INK)
save(fig,D+"brunt_route")
