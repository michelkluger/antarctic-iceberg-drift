"""Western Weddell Sea: labelled depth bands, drifting tracks and stops 2020-2026, monthly chance of getting stuck (counts to 2019) written on each band."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
O_="C:/Users/miche/iceberg-drift/paper/v3/out/"; m=np.array(json.load(open(O_+"month_fate.json"))["gets_stuck"]); n_=m[:,3]; k_=m[:,0]*n_; PB=[k_[a:b].sum()/n_[a:b].sum() for a,b in ((0,2),(2,4),(4,5),(5,6))]; print("chance by band",np.round(PB,1))
st=pd.read_parquet(O_+"risk_stops.parquet"); F_=pd.read_parquet("C:/Users/miche/iceberg-drift/out/forces/fixes.parquet").sort_values(["seg","day"]); F_["seg"]=F_.seg.astype(str); T=F_[dates(F_.day.values).year>=2020]
W,H=7.09,5.75; xl=(-2470,-1640); sc=830/W; yl=(950,950+H*sc); BC=["#ffffff","#e3eff5","#bfd9e6","#93bbd0"]; DK="#0f2f4a"; fig=plt.figure(figsize=(W,H)); a=fig.add_axes([0,0,1,1])
i=(ax_>xl[0]-60)&(ax_<xl[1]+60); j=(ax_>yl[0]-60)&(ax_<yl[1]+60); X_,Y_=ax_[i],ax_[j]; hs=G["hs"][np.ix_(j,i)]; h=G["h"][np.ix_(j,i)]
a.contourf(X_,Y_,hs,[-9e3,400,1000,2000,9e3],colors=BC,zorder=1); cl=a.contour(X_,Y_,hs,[400,1000,2000],colors=["#5d8299"]*3,linewidths=1.2,zorder=2); lb=a.clabel(cl,fmt=lambda v:f"{v:,.0f} m",fontsize=8.5,colors="#33576d",inline=True,inline_spacing=6,manual=[(xl[0]+350,yl[0]+300),(xl[0]+450,yl[0]+385),(xl[0]+530,yl[0]+425)]); [(q.set_path_effects([pe.withStroke(linewidth=3,foreground="white")]),q.set_zorder(7)) for q in lb]; a.contourf(X_,Y_,h,[-9e3,0],colors=[LAND],zorder=3); a.contour(X_,Y_,h,[0],colors=COAST,linewidths=.9,zorder=3.1)
nt=0
for s,v in T.groupby("seg"):
    x_=v.x.rolling(5,center=True,min_periods=1).median().rolling(9,center=True,min_periods=1).mean().values; y_=v.y.rolling(5,center=True,min_periods=1).median().rolling(9,center=True,min_periods=1).mean().values; q=np.flatnonzero((np.diff(v.day)>10)|(np.hypot(np.diff(x_),np.diff(y_))>60))+1; a.plot(np.insert(x_,q,np.nan),np.insert(y_,q,np.nan),color=OBS,lw=.9,alpha=.7,zorder=4); nt+=bool(((x_>xl[0])&(x_<xl[1])&(y_>yl[0])&(y_<yl[1])).any())
w=st[(st.x>xl[0])&(st.x<xl[1])&(st.y>yl[0])&(st.y<yl[1])]; a.scatter(w.x,w.y,s=46,color=DK,ec="white",lw=1,zorder=6); print("stops",len(w),"by band",np.histogram(w.h,[0,400,1000,2000,9e3])[0],"tracks",nt)
a.set_xlim(*xl); a.set_ylim(*yl); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]
# chances written on the bands (km offsets from the lower left corner)
hw=lambda c:[pe.withStroke(linewidth=4,foreground=c)]
for x_,y_,p,c in ((628,140,PB[0],BC[0]),(272,540,PB[1],BC[1]),(369,551,PB[2],BC[2]),(655,540,PB[3],BC[3])): a.text(xl[0]+x_,yl[0]+y_,f"{p:.0f}%",fontsize=23 if p>30 else 19,fontweight="bold",color=DK,ha="center",va="center",zorder=8,path_effects=hw(c))
kx,ky=xl[0]+175,yl[0]+118; a.text(kx,ky,f"{PB[0]:.0f}%",fontsize=13,fontweight="bold",color=DK,va="center",zorder=8); a.text(kx+48,ky,"chance that a drifting iceberg\ngets stuck within a month",fontsize=9,color=INK,va="center",zorder=8,linespacing=1.25); a.scatter([kx+22],[ky-38],s=46,color=DK,ec="white",lw=1,zorder=8); a.text(kx+48,ky-38,"where one got stuck, 2020–2026",fontsize=9,va="center",color=INK,zorder=8); a.plot([kx+4,kx+40],[ky-66]*2,color=OBS,lw=1.6,zorder=8); a.text(kx+48,ky-66,"where they drifted, 2020–2026",fontsize=9,va="center",color=INK,zorder=8)
a.plot([xl[0]+520,xl[0]+620],[yl[0]+22]*2,color=INK,lw=2,zorder=8); a.text(xl[0]+570,yl[0]+30,"100 km",fontsize=8.5,ha="center",color=INK,zorder=8)
b=fig.add_axes([.012,.015,.2,.2*W/H],zorder=9); b.contourf(ax_[::4],ax_[::4],G["h"][::4,::4],[-9e3,0],colors=["#b9b2a6"]); b.set_xlim(-2900,2900); b.set_ylim(-2700,3100); b.set_aspect("equal"); b.axis("off"); b.add_patch(Rectangle((xl[0],yl[0]),xl[1]-xl[0],yl[1]-yl[0],fc="none",ec=INK,lw=1.6)); fig.savefig(O_+"stuck_region_mockup.png",dpi=230); print("ok")
