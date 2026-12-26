"""Tracks alone (no coast, no seabed drawn) beside the shelf edge from the bathymetry."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.ndimage import gaussian_filter as gf
from matplotlib.colors import LinearSegmentedColormap as LC
F_=pd.read_parquet("C:/Users/miche/iceberg-drift/out/forces/fixes.parquet").sort_values(["seg","day"]); s_=F_.seg.astype(str).values; X_=F_[["x","y"]].values; dd=np.diff(F_.day.values); m=(s_[1:]==s_[:-1])&(dd<=5)&(np.hypot(*np.diff(X_,axis=0).T)<60*np.maximum(dd,1)); P,Q=X_[:-1][m],X_[1:][m]
XL,YL=(-3050,3050),(-2750,3350); px=4; n=(int((XL[1]-XL[0])/px),int((YL[1]-YL[0])/px)); st=np.linspace(0,1,14)[:,None,None]; pts=(P*(1-st)+Q*st).reshape(-1,2); hh=np.histogram2d(pts[:,1],pts[:,0],bins=(n[1],n[0]),range=(YL,XL))[0]
z=np.log1p(gf(hh,.8)*2.2); z=z/np.percentile(z[z>.05],99.3); glow=gf(z,5)*.55; img=np.clip(z+glow,0,1); print("daily steps",m.sum(),"icebergs",len(set(q.split("/")[0].lower() for q in s_)),"years",dates(int(F_.day.min())).year,dates(int(F_.day.max())).year)
BG="#050b14"; cm_=LC.from_list("ice",[BG,"#0d2b4a","#1f77b4","#8fd0f5","#ffffff"]); fig=plt.figure(figsize=(12,6.95),facecolor=BG)
a=fig.add_axes([0,0,.5,.863]); b=fig.add_axes([.5,0,.5,.863])
for q in (a,b): q.set_facecolor(BG); q.set_xticks([]); q.set_yticks([]); [w.set_visible(False) for w in q.spines.values()]
a.imshow(img,origin="lower",extent=(*XL,*YL),cmap=cm_,vmin=0,vmax=1,interpolation="bilinear")
i=(ax_>=XL[0])&(ax_<=XL[1]); j=(ax_>=YL[0])&(ax_<=YL[1]); hs=G["hs"][np.ix_(j,i)]
b.set_xlim(*XL); b.set_ylim(*YL); b.set_aspect("equal")
for lw,al in ((7,.06),(4.2,.1),(2.2,.2)): b.contour(ax_[i],ax_[j],hs,[1000],colors="#8fd0f5",linewidths=lw,alpha=al)
b.contour(ax_[i],ax_[j],hs,[1000],colors="#dff2fd",linewidths=.9)
for x_,t,u in ((.018,"Where icebergs went","tracks only, nothing else is drawn"),(.518,"The edge of the shelf","where the seabed is 1,000 m deep")): fig.text(x_,.952,t,color="white",fontsize=15,fontweight="bold",va="center"); fig.text(x_,.908,u,color="#8fa9bd",fontsize=10,va="center")
fig.savefig("C:/Users/miche/iceberg-drift/paper/v3/out/hero_mockup.png",dpi=170,facecolor=BG); print("ok")
