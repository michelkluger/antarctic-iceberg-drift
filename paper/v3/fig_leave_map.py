"""Ice drift around Antarctica in the 30 days when icebergs left the slope and when they stayed, by 30-degree sector. Data: slope_trigger*.py."""
import sys; sys.argv=sys.argv[:1]
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import matplotlib.patheffects as pe
from scipy.ndimage import map_coordinates as mc
d=pd.read_parquet(D+"leave_ice_strict.parquet"); d=d[np.isfinite(d.ice_offshore)&np.isfinite(d.ice_along)].reset_index(drop=True)   # strict definition, slope_strict.py
h=np.nan_to_num(np.abs(np.load(R+"raw/bathy/depth_3031_10km.npz")["hs"].astype(float))); gy_,gx_=np.gradient(h,10.); p=d[["x","y"]].values.astype(float); at=lambda A:mc(A,[(p[:,1]+5000)/10,(p[:,0]+5000)/10],order=1,mode="nearest")
o=np.c_[at(gx_),at(gy_)]; o/=np.maximum(np.hypot(*o.T),1e-9)[:,None]; l=np.c_[-o[:,1],o[:,0]]; I=d.ice_offshore.values[:,None]*o+d.ice_along.values[:,None]*l
t=pd.read_parquet(R+"paper/v2/out/tracks.parquet").sort_values(["berg","day"]).drop_duplicates(["berg","day"]); TG={b:g for b,g in t.groupby("berg")}; y=d.dep.values.astype(bool); sec=np.floor(d.lon.values/15).astype(int)
S="#1f77b4"; G_="#8b959e"; W=7.0; X=(-3000,3150); Y=(-2800,2750); w=.497; Hh=W*w*(Y[1]-Y[0])/(X[1]-X[0]); HT=Hh+.56; fig=plt.figure(figsize=(W,HT)); Z=75
for j,(k_,col,tt) in enumerate(((~y,G_,"Icebergs that stayed on the slope"),(y,S,"Icebergs that left it"))):
    a=fig.add_axes([.002+j*.5,.30/HT,w,Hh/HT]); a.set_facecolor("#e4edf4"); base(a,X,Y)
    a.scatter(*p[k_].T,s=1.2 if j==0 else 4,color=col,alpha=.45 if j==0 else .8,lw=0,zorder=4)
    for s in np.unique(sec):
        k=(sec==s)&k_
        if k.sum()<3: continue
        q=p[k].mean(0); u=o[k].mean(0); u/=max(np.hypot(*u),1e-9); m=I[k].mean(0); q=q+u*170; a.annotate("",xy=q+m*Z,xytext=q,arrowprops=dict(arrowstyle="-|>,head_width=.2,head_length=.36",lw=1.8,color=INK,shrinkA=0,shrinkB=0),zorder=9)
        print(tt,"lon",s*15,"n",int(k.sum()),"families",d.fam[k].nunique(),"offshore",round(d.ice_offshore[k].mean(),1),"along",round(d.ice_along[k].mean(),1))
    fig.text(.004+j*.5,1-.04/HT,"ab"[j],fontsize=9.5,fontweight="bold",va="top",color=INK); fig.text(.03+j*.5,1-.04/HT,tt,fontsize=9.5,va="top",color=INK)
    print(tt,"n",int(k_.sum()),"mean offshore",round(d.ice_offshore[k_].mean(),2))
a.annotate("",xy=(-2850+5*Z,-2600),xytext=(-2850,-2600),arrowprops=dict(arrowstyle="-|>,head_width=.2,head_length=.36",lw=1.8,color=INK,shrinkA=0,shrinkB=0)); a.text(-2850,-2510,"5 km/day",fontsize=7.5,color=INK)
fig.legend(handles=[Line2D([],[],color=INK,lw=2,label="mean ice drift in the same 30 days"),Line2D([],[],color=G_,marker="o",ls="",ms=4,label="stayed"),Line2D([],[],color=S,marker="o",ls="",ms=4,label="left")],loc="lower center",ncol=3,fontsize=8,frameon=False)
save(fig,D+"leave_map")
