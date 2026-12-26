"""Map of the monthly chance of getting stuck (depth counts to 2019) with the stops of 2020-2026 on top. Numbers: risk_map.py."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from matplotlib.colors import LinearSegmentedColormap as LC
from matplotlib.patches import Rectangle,ConnectionPatch
import matplotlib.patheffects as pe, inspect
if "src" in __import__("sys").argv: print(inspect.getsource(base) if hasattr(base,"__code__") and not base.__code__.co_filename.startswith("<") else base.__code__.co_filename, base.__code__.co_names)
O_="C:/Users/miche/iceberg-drift/paper/v3/out/"; R_=json.load(open(O_+"risk.json")); st=pd.read_parquet(O_+"risk_stops.parquet"); hs=G["hs"]; h=G["h"]; risk=100*np.interp(np.sqrt(np.maximum(hs,0)),np.sqrt(R_["MD"]),R_["P"])
CM=LC.from_list("k",[(0,"#0a2440"),(.18,"#1d4a6e"),(.42,"#6d7f86"),(.7,"#d9a955"),(1,"#ffe59a")]); LND="#f4f6f7"; DOT="#e8432e"
F_=pd.read_parquet("C:/Users/miche/iceberg-drift/out/forces/fixes.parquet").sort_values(["seg","day"]); F_["seg"]=F_.seg.astype(str); T=F_[dates(F_.day.values).year>=2020]
def layer(a,xl,yl,zoom):
    a.set_facecolor("#0a2440"); im=a.imshow(risk,extent=(ax_[0]-5,ax_[-1]+5,ax_[0]-5,ax_[-1]+5),origin="lower",cmap=CM,vmin=9,vmax=71,interpolation="bilinear",zorder=1); a.contourf(ax_,ax_,h,[-9e3,0],colors=[LND],zorder=2); a.contour(ax_,ax_,h,[0],colors="#8a979f",linewidths=.5 if not zoom else .9,zorder=2.1)
    for s,v in T.groupby("seg"):
        X_=v.x.rolling(5,center=True,min_periods=1).median().values; Y_=v.y.rolling(5,center=True,min_periods=1).median().values; q=np.flatnonzero((np.diff(v.day)>10)|(np.hypot(np.diff(X_),np.diff(Y_))>60))+1; a.plot(np.insert(X_,q,np.nan),np.insert(Y_,q,np.nan),color="white",lw=.9 if zoom else .45,alpha=.75 if zoom else .55,zorder=3)
    a.scatter(st.x,st.y,s=42 if zoom else 11,color=DOT,ec="white",lw=.9 if zoom else .45,zorder=5); a.set_xlim(*xl); a.set_ylim(*yl); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); return im
W,H=7.09,6.75; fig=plt.figure(figsize=(W,H)); a=fig.add_axes([0,0,1,1]); xl=(-3150,3150); yl=(-2950,-2950+6300*H/W); im=layer(a,xl,yl,False); [q.set_visible(False) for q in a.spines.values()]
zx,zy=(-2480,-1880),(1000,1600); b=fig.add_axes([.425,.488,.285,.285*W/H]); layer(b,zx,zy,True); [(q.set_visible(True),q.set_color("#1c2b36")) for q in b.spines.values()]; [q.set_linewidth(1.2) for q in b.spines.values()]; b.plot([zx[0]+230,zx[0]+330],[zy[0]+45]*2,color=INK,lw=2,zorder=8); b.text(zx[0]+280,zy[0]+62,"100 km",color=INK,ha="center",fontsize=7.5,zorder=8)
a.add_patch(Rectangle((zx[0],zy[0]),zx[1]-zx[0],zy[1]-zy[0],fc="none",ec="white",lw=1.3,zorder=7)); [fig.add_artist(ConnectionPatch((zx[1],y1),(0,k),"data","axes fraction",axesA=a,axesB=b,color="#8a979f",lw=.9)) for y1,k in ((zy[1],1),(zy[0],0))]
ca=fig.add_axes([.445,.405,.245,.016]); cb=fig.colorbar(im,cax=ca,orientation="horizontal",ticks=[10,25,40,55,70]); cb.outline.set_visible(False); ca.set_xticklabels(["10%","25%","40%","55%","70%"],fontsize=8); ca.tick_params(length=0); ca.set_title("Chance of getting stuck within a month",fontsize=8.5,color=INK,pad=4)
a.scatter([-215],[-815],s=30,color=DOT,ec="#8a979f",lw=.5,zorder=8); a.text(-145,-815,"where icebergs got stuck, 2020–2026",fontsize=8.5,color=INK,va="center",zorder=8)
for x_,y_,t in ((-1050,1950,"Weddell Sea"),(150,-2330,"Ross Sea"),(-2650,-300,"Amundsen Sea")): a.text(x_,y_,t,color="white",fontsize=9,style="italic",ha="center",va="center",zorder=8,path_effects=[pe.withStroke(linewidth=2.2,foreground="#0a2440")])
a.text(1950,350,"East\nAntarctica",color="#5c6b75",fontsize=11,ha="center",va="center",zorder=8); fig.savefig(O_+"risk_mockup.png",dpi=230); print("ok",len(st),T.seg.nunique())
