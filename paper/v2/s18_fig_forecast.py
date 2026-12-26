"""Figure 4 of the paper: one typical 90-day forecast, chosen by rule (from s15_fig_tracks.py, panel b)."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2")
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.patches import Ellipse, Rectangle
plt.rcParams.update({"font.family":"Segoe UI","font.size":10,"axes.edgecolor":"#c2c2c2"}); INK,SEC="#191919","#666666"; HALO=[pe.withStroke(linewidth=3,foreground="white")]
f=pd.read_parquet(OUT+"tracks.parquet"); ax_=np.arange(-5000,5001,10); H=G["h"]
def base(a,cl=True):
    a.contourf(ax_,ax_,H,[-9e3,0],colors=["#dcdcdc"],zorder=1); a.contour(ax_,ax_,H,[0],colors="#9a9a9a",linewidths=.6,zorder=2)
    a.contour(ax_,ax_,G["hs"],[1000,2000],colors=["#8a8a8a","#b5b5b5"],linewidths=[.8,.8],zorder=2); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
fig,b=plt.subplots(figsize=(7.4,7.2),constrained_layout=True)
# b: the D28 start whose miss and real move are together closest to the medians of all moving starts with a 30-day history
z=np.load(R+"out/forces/stopgo/detail_x_F_F_m_v14_d90.npz",allow_pickle=True); cl,x0,xe,day=z["cl"].astype(float),z["x0"].astype(float),z["xe"].astype(float),z["day0"].astype(int); mu=cl.mean(1); miss=np.hypot(*(mu-xe).T); T=Tracks(f)
mv=z["gpast"].astype(int)==0; med=np.median(miss[mv]); seg=z["seg"].astype(str); k=np.flatnonzero(mv&np.char.startswith(np.char.lower(seg),"d28")); go=np.hypot(*(xe-x0).T); mg=np.median(go[mv]); i=k[np.argmin(abs(np.log(miss[k]/med))+abs(np.log(np.maximum(go[k],1)/mg)))]; print("real move",go[i].round(),"median move",mg.round()); print("start",seg[i],dates(day[i]),"miss",miss[i].round(),"median of all moving",med.round(),"D28 starts",len(k))
base(b); g=f[f.seg.str.startswith("d28/ascat#")&(f.day>=day[i]-30)&(f.day<=day[i]+90)]; p,q=g[g.day<=day[i]],g[g.day>=day[i]]; c=cl[i]; b.plot(*c.T,"o",ms=4,color="#257de0",alpha=.35,mew=0,zorder=3)
S=np.cov(c.T); w,v=np.linalg.eigh(S); d2=np.einsum("ni,ij,nj->n",c-mu[i],np.linalg.inv(S),c-mu[i]); r=np.sqrt(np.percentile(d2,90)); b.add_patch(Ellipse(mu[i],2*r*np.sqrt(w[1]),2*r*np.sqrt(w[0]),angle=np.degrees(np.arctan2(v[1,1],v[0,1])),fill=False,ec="#257de0",lw=1.8,zorder=4))
b.plot(p.x,p.y,color="#8a8a8a",lw=2.2,zorder=5); b.plot(q.x,q.y,color=INK,lw=2.2,zorder=5); b.plot(*x0[i],"o",ms=10,mfc="white",mec=INK,mew=2,zorder=6); b.plot(*xe[i],"o",ms=10,color=INK,mec="white",zorder=6)
an=np.linspace(0,6.283,60); el=mu[i]+r*np.c_[np.cos(an),np.sin(an)]*np.sqrt(w)@v.T; pts=np.r_[c[np.sqrt(d2)<=1.6*r],el,q[["x","y"]].values,p[["x","y"]].values]; C=(pts.min(0)+pts.max(0))/2; W=(np.ptp(pts,0).max()/2)*1.12; b.set_xlim(C[0]-W,C[0]+W); b.set_ylim(C[1]-W,C[1]+W)
from matplotlib.lines import Line2D
b.legend(handles=[Line2D([],[],color="#8a8a8a",lw=2.2,label="observed path, 30 days before"),Line2D([],[],color=INK,lw=2.2,label="observed path, next 90 days"),Line2D([],[],marker="o",mfc="white",mec=INK,mew=2,ms=8,ls="",label="forecast start"),Line2D([],[],marker="o",color=INK,ms=8,ls="",label="observed position after 90 days"),Line2D([],[],marker="o",color="#257de0",alpha=.5,ms=5,ls="",label="300 simulated positions, day 90"),Line2D([],[],color="#257de0",lw=1.8,label="ellipse holding 90% of them")],loc="best",fontsize=8.5,frameon=True,framealpha=.95,edgecolor="#e7e7e7")
s=100 if W<500 else 200; b.plot([C[0]-W*.93,C[0]-W*.93+s],[C[1]-W*.93]*2,color=INK,lw=3,zorder=8); b.text(C[0]-W*.93+s/2,C[1]-W*.9,f"{s} km",ha="center",va="bottom",fontsize=9,path_effects=HALO,zorder=8)
b.set_title(f"D28 from {dates(day[i]):%d %b %Y}",loc="left",fontsize=12,color=INK)
fig.savefig(sys.argv[1],dpi=130,facecolor="white")
