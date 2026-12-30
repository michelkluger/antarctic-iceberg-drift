"""Real tracks beside a straightened 1,000 m line, and speed along/across the contours by distance from it."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.spatial import cKDTree
from matplotlib.path import Path
from matplotlib.collections import LineCollection
from pyproj import Transformer
B_=np.load(R+"raw/bathy/depth_3031_10km.npz"); hs=B_["hs"].astype(float); g1=np.arange(hs.shape[0])*10.-5000
f0=plt.figure(); cs=f0.gca().contour(g1,g1,hs,[1000]); segs=cs.allsegs[0]; plt.close(f0)
around=[q for q in segs if np.allclose(q[0],q[-1]) and Path(q).contains_point((0,0))]; print("closed contours around the pole",len(around),"lengths",[round(np.hypot(*np.diff(q,axis=0).T).sum()) for q in around])
C=max(around,key=len); d=np.r_[0,np.cumsum(np.hypot(*np.diff(C,axis=0).T))]; s=np.arange(0,d[-1],2.); C=np.c_[np.interp(s,d,C[:,0]),np.interp(s,d,C[:,1])]
if (C[:-1,0]*C[1:,1]-C[1:,0]*C[:-1,1]).sum()>0: C=C[::-1]          # clockwise on the map = eastward
T_=Transformer.from_crs(3031,4326,always_xy=True); tip=Transformer.from_crs(4326,3031,always_xy=True).transform(-54,-61.5); k0=np.argmin(np.hypot(C[:,0]-tip[0]/1000,C[:,1]-tip[1]/1000)); C=np.roll(C,-k0,0)
s=np.arange(len(C))*2.; L=s[-1]; lonC=T_.transform(*(C.T*1000))[0]; tree=cKDTree(C); pc=Path(np.r_[C,C[:1]]); print("line length km",round(L))
from scipy.ndimage import gaussian_filter1d
CS=gaussian_filter1d(C,100,axis=0,mode="wrap"); W_=np.arange(-300,301,2)          # sideways position: nearest point of the line smoothed over 200 km, searched within 600 km of the true nearest point; distance: the true line
def flat(P):
    r,i=tree.query(P); j=i.copy()
    for u in range(0,len(P),4000): v=(i[u:u+4000,None]+W_)%len(C); j[u:u+4000]=v[np.arange(len(v)),((CS[v]-P[u:u+4000,None])**2).sum(2).argmin(1)]
    return s[j],np.where(pc.contains_points(P),-r,r)
# speed by distance, same moves and definitions as s17_midpoint.py
import sys; sys.path.insert(0,R+"paper/v2")
import importlib.util; sp_=importlib.util.spec_from_file_location("cm",R+"paper/v2/common.py"); cm=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(cm)
m=pd.read_parquet(OUT+"moves.parquet"); m=m[m.past30>=15].reset_index(drop=True); P0=m[["x","y"]].values; V=(m[["x2","y2"]].values-P0)/10; P=P0+5*V; gx,gy=cm.bat("gx",P),cm.bat("gy",P); n=np.hypot(gx,gy); al=(V[:,0]*-gy+V[:,1]*gx)/n; ac=(V[:,0]*gx+V[:,1]*gy)/n
k=(n>np.quantile(n,.25))&(np.hypot(*V.T)>.5); _,D_=flat(P); fam=m.family.values; E=np.arange(-275,276,50); rows=[]
for a_,b_ in zip(E[:-1],E[1:]):
    j=np.flatnonzero(k&(D_>=a_)&(D_<b_))
    if len(set(fam[j]))<10: continue
    M=lambda q,v: v[j][q].mean(); c=[cm.boot(fam[j],lambda q,v=v: M(q,v)) for v in (al,ac,np.abs(ac))]; rows.append(((a_+b_)/2,len(j),len(set(fam[j])),al[j].mean(),*c[0],ac[j].mean(),*c[1],np.abs(ac[j]).mean(),*c[2]))
Q=pd.DataFrame(rows,columns="dist n fam along alo ahi across clo chi size slo shi".split()); print(Q.round(2).to_string(index=False)); pk=Q.dist[Q.along.idxmax()]; print("peak at",pk,"HOLDS" if abs(pk)<=50 else "FAILS")
Q.to_csv(D+"straight_speed.csv",index=False)
# tracks
f=pd.read_parquet(R+"out/forces/fixes.parquet",columns=["seg","family","sensor","day","x","y"]); f=f[f.sensor.isin(cm.SENS)].sort_values(["seg","day"]); S,Y=flat(f[["x","y"]].values); same=(f.seg.values[1:]==f.seg.values[:-1])&(np.diff(f.day.values)<=10)&(np.abs(np.diff(S))<150)
LN=np.stack([np.c_[S[:-1],Y[:-1]],np.c_[S[1:],Y[1:]]],1)[same]; LN=LN[(np.abs(LN[:,:,1])<300).all(1)]; near=np.abs(Y)<700; print("tracks drawn from",f.family[near].nunique(),"families; share of near positions within 100 km",round((np.abs(Y[near])<100).mean(),2))
z=np.load(R+"raw/bathy/map_depth_2500m.npz"); ax_=z["ax"]; J,I=np.nonzero(z["land"][::4,::4]); LS,LY=flat(np.c_[ax_[::4][I],ax_[::4][J]]); LY=np.where(LY<0,LY,-1e4); sb=np.arange(0,L+50,50); co=np.array([LY[(LS>=u)&(LS<u+50)].max(initial=-1e4) for u in sb]); co=np.where(co<-5000,-700,co); from scipy.ndimage import median_filter; co=median_filter(co,5,mode="wrap")
H_=4.1; fig=plt.figure(figsize=(TWO,H_)); a=fig.add_axes([.085,.17,.64,.70]); b=fig.add_axes([.755,.17,.235,.70],sharey=a); LO,HI=-250,250
a.set_facecolor("#e6eef4"); a.axhspan(LO,0,color="white",zorder=0); a.fill_between(sb+25,co,-900,color="#e5e2db",lw=0,zorder=3); a.text(s[np.argmin(np.abs(lonC-25))],-150,"land",ha="center",va="center",fontsize=8,style="italic",color=SEC,zorder=5)
a.add_collection(LineCollection(LN,colors=OBS,lw=.4,alpha=.3,zorder=2,rasterized=True)); a.axhline(0,color=INK,lw=1,zorder=4); a.set_xlim(0,L); a.set_ylim(LO,HI)
for lon,t in ((-35,"Weddell\nSea"),(70,"East Antarctica"),(-175,"Ross\nSea"),(-110,"Amundsen\nSea")):
    i=np.argmin(np.abs((lonC-lon+180)%360-180)); a.text(s[i],HI-15,t,ha="center",va="top",fontsize=7.5,style="italic",color=SEC,zorder=6,bbox=dict(fc="white",ec="none",alpha=.75,pad=1.2))
tk=[(-30,"30° W"),(0,"0°"),(60,"60° E"),(120,"120° E"),(180,"180°"),(-120,"120° W"),(-75,"75° W")]; a.set_xticks([s[np.argmin(np.abs((lonC-q+180)%360-180))] for q,_ in tk],[t for _,t in tk]); a.set_xlabel("Position along the shelf edge"); a.set_ylabel("Distance from the 1,000 m line (km)")
a.annotate("",(.36,1.035),(.5,1.035),xycoords="axes fraction",arrowprops=dict(arrowstyle="-|>",color=INK,lw=1.2)); a.text(.515,1.035,"westward",transform=a.transAxes,va="center",fontsize=8,color=INK)
a.text(0,1.035,"a",transform=a.transAxes,va="center",weight="bold",fontsize=10); a.text(.035,1.035,"Iceberg tracks",transform=a.transAxes,va="center",fontsize=9)

b.axhspan(LO,0,color="white",zorder=0); b.set_facecolor("#e6eef4"); b.axhline(0,color=INK,lw=1,zorder=2); b.axvline(0,color=RULE,lw=.8)
for v,lo,hi,c_,t in (("along","alo","ahi",OBS,"along, westward"),("across","clo","chi",CTL,"across, seaward")): b.fill_betweenx(Q.dist,Q[lo],Q[hi],color=c_,alpha=.22,lw=0); b.plot(Q[v],Q.dist,color=c_,lw=1.8,label=t)
b.tick_params(labelleft=False); b.set_xlabel("Mean speed (km per day)"); b.legend(loc="upper right",fontsize=7,frameon=False,borderaxespad=.2); b.text(0,1.035,"b",transform=b.transAxes,va="center",weight="bold",fontsize=10); b.text(.1,1.035,"Speed",transform=b.transAxes,va="center",fontsize=9); b.set_ylim(LO,HI); b.set_xlim(-.4,8.6)
save(fig,D+"straight_mockup")
