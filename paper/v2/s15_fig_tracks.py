"""Figure 1 (from the mockup scripts/stopgo/fig_open.py): three real tracks over the depth contours, and one typical 90-day forecast (v14, saved cloud)."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2")
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.patches import Ellipse, Rectangle
plt.rcParams.update({"font.family":"Segoe UI","font.size":10,"axes.edgecolor":"#c2c2c2"}); INK,SEC="#191919","#666666"; HALO=[pe.withStroke(linewidth=3,foreground="white")]
f=pd.read_parquet(OUT+"tracks.parquet"); ax_=np.arange(-5000,5001,10); H=G["h"]
def base(a,cl=True):
    a.contourf(ax_,ax_,H,[-9e3,0],colors=["#dcdcdc"],zorder=1); a.contour(ax_,ax_,H,[0],colors="#9a9a9a",linewidths=.6,zorder=2)
    a.contour(ax_,ax_,G["hs"],[1000,2000],colors=["#8a8a8a","#b5b5b5"],linewidths=[.8,.8],zorder=2); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
fig,(a,b)=plt.subplots(1,2,figsize=(13,6.6),gridspec_kw=dict(width_ratios=[1.12,1]),constrained_layout=True); base(a)
th=np.linspace(0,2*np.pi,400)
for la in (-60,-70):
    r=np.hypot(*LL.transform(0,la))/1000; a.plot(r*np.sin(th),r*np.cos(th),color="#d5d5d5",lw=.7,zorder=0); a.text(r*np.sin(np.pi*1.22),r*np.cos(np.pi*1.22),f"{-la}°S",color=SEC,fontsize=8,ha="center",path_effects=HALO)
for t,x,y in (("0°",0,3960),("90°E",3600,60),("180°",0,-3540),("90°W",-3620,60)): a.text(x,y,t,color=SEC,ha="center",fontsize=9)
for t,x,y in (("Weddell\nSea",-1650,1850),("Ross\nSea",-330,-2450),("Amundsen\nSea",-2500,-900),("EAST\nANTARCTICA",1050,250)): a.text(x,y,t,color=SEC,ha="center",va="center",style="italic",fontsize=9.5,path_effects=HALO,zorder=6)
for (s,lab,c,dx,dy) in (("c16/qscat","C16, 2000–2009","#f47230",1050,-750),("d28/ascat","D28, 2019–2023","#257de0",300,330),("b30/ascat","B30, 2012–2019","#00b894",-900,-300)):
    g=f[f.seg.str.startswith(s+"#")]
    for _,q in g.groupby("seg"): a.plot(q.x,q.y,color=c,lw=2,zorder=4)
    o,e=g.iloc[0],g.iloc[-1]; m=g.iloc[len(g)//2]; a.plot(o.x,o.y,"o",ms=8,mfc="white",mec=c,mew=2,zorder=5); a.plot(e.x,e.y,"o",ms=8,color=c,mec="white",mew=1,zorder=5); a.text(m.x+dx,m.y+dy,lab,color=INK,ha="center",fontsize=10,fontweight="semibold",path_effects=HALO,zorder=7); print(lab,dates(o.day),dates(e.day),"len",len(g))
a.set_xlim(-3800,3800); a.set_ylim(-3750,4200); a.set_title("a  Three icebergs and the depth contours",loc="left",fontsize=12,color=INK)
a.set_xlabel("○ first position    ● last position    thin grey lines: 1,000 and 2,000 m depth",fontsize=9,color=SEC)
# b: the D28 start whose miss and real move are together closest to the medians of all moving starts with a 30-day history
z=np.load(R+"out/forces/stopgo/detail_x_F_F_m_v14_d90.npz",allow_pickle=True); cl,x0,xe,day=z["cl"].astype(float),z["x0"].astype(float),z["xe"].astype(float),z["day0"].astype(int); mu=cl.mean(1); miss=np.hypot(*(mu-xe).T); T=Tracks(f)
mv=z["gpast"].astype(int)==0; med=np.median(miss[mv]); seg=z["seg"].astype(str); k=np.flatnonzero(mv&np.char.startswith(np.char.lower(seg),"d28")); go=np.hypot(*(xe-x0).T); mg=np.median(go[mv]); i=k[np.argmin(abs(np.log(miss[k]/med))+abs(np.log(np.maximum(go[k],1)/mg)))]; print("real move",go[i].round(),"median move",mg.round()); print("start",seg[i],dates(day[i]),"miss",miss[i].round(),"median of all moving",med.round(),"D28 starts",len(k))
base(b); g=f[f.seg.str.startswith("d28/ascat#")&(f.day>=day[i]-30)&(f.day<=day[i]+90)]; p,q=g[g.day<=day[i]],g[g.day>=day[i]]; c=cl[i]; b.plot(*c.T,"o",ms=4,color="#257de0",alpha=.35,mew=0,zorder=3)
S=np.cov(c.T); w,v=np.linalg.eigh(S); d2=np.einsum("ni,ij,nj->n",c-mu[i],np.linalg.inv(S),c-mu[i]); r=np.sqrt(np.percentile(d2,90)); b.add_patch(Ellipse(mu[i],2*r*np.sqrt(w[1]),2*r*np.sqrt(w[0]),angle=np.degrees(np.arctan2(v[1,1],v[0,1])),fill=False,ec="#257de0",lw=1.8,zorder=4))
b.plot(p.x,p.y,color="#8a8a8a",lw=2.2,zorder=5); b.plot(q.x,q.y,color=INK,lw=2.2,zorder=5); b.plot(*x0[i],"o",ms=10,mfc="white",mec=INK,mew=2,zorder=6); b.plot(*xe[i],"o",ms=10,color=INK,mec="white",zorder=6)
an=np.linspace(0,6.283,60); el=mu[i]+r*np.c_[np.cos(an),np.sin(an)]*np.sqrt(w)@v.T; pts=np.r_[c[np.sqrt(d2)<=1.6*r],el,q[["x","y"]].values,p[["x","y"]].values]; C=(pts.min(0)+pts.max(0))/2; W=(np.ptp(pts,0).max()/2)*1.12; b.set_xlim(C[0]-W,C[0]+W); b.set_ylim(C[1]-W,C[1]+W); a.add_patch(Rectangle(C-W,2*W,2*W,fill=False,ec=INK,lw=1.2,zorder=8))
from matplotlib.lines import Line2D
b.legend(handles=[Line2D([],[],color="#8a8a8a",lw=2.2,label="observed path, 30 days before"),Line2D([],[],color=INK,lw=2.2,label="observed path, next 90 days"),Line2D([],[],marker="o",mfc="white",mec=INK,mew=2,ms=8,ls="",label="forecast start"),Line2D([],[],marker="o",color=INK,ms=8,ls="",label="observed position after 90 days"),Line2D([],[],marker="o",color="#257de0",alpha=.5,ms=5,ls="",label="300 simulated positions, day 90"),Line2D([],[],color="#257de0",lw=1.8,label="ellipse holding 90% of them")],loc="best",fontsize=8.5,frameon=True,framealpha=.95,edgecolor="#e7e7e7")
s=100 if W<500 else 200; b.plot([C[0]-W*.93,C[0]-W*.93+s],[C[1]-W*.93]*2,color=INK,lw=3,zorder=8); b.text(C[0]-W*.93+s/2,C[1]-W*.9,f"{s} km",ha="center",va="bottom",fontsize=9,path_effects=HALO,zorder=8)
b.set_title(f"b  One forecast: D28 from {dates(day[i]):%d %b %Y}",loc="left",fontsize=12,color=INK)
fig.savefig(sys.argv[1],dpi=130,facecolor="white")
