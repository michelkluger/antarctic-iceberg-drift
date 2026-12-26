"""Figure 1 of the paper: tracks, directions along the contours (moves placed at their midpoint), and ice anomalies with the wrong-year control. Data as in s3_drift.py, s17_midpoint.py and s4_ice.py."""
import sys,os; os.chdir("C:/Users/miche/iceberg-drift/paper/v2"); sys.path.insert(0,"."); out=sys.argv[1]; sys.argv=sys.argv[:1]
def rose():
    s=open("s3_drift.py").read(); s=s[:s.index('print("share-of-direction')]; old='P = a[["x", "y"]].values; V = (a[["x2", "y2"]].values - P) / 10;'; assert s.count(old)==1
    e={}; exec(s.replace(old,'P0 = a[["x", "y"]].values; V = (a[["x2", "y2"]].values - P0) / 10; P = P0 + 5 * V; a["depth"], a["gx"], a["gy"] = bat("hs", P), bat("gx", P), bat("gy", P);'),e); return e
def ice(): s=open("s4_ice.py").read(); e={}; exec(s[:s.index("def two(q)")],e); return e
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.patches import Ellipse, Rectangle
plt.rcParams.update({"font.family":"Segoe UI","font.size":10,"axes.edgecolor":"#c2c2c2"}); INK,SEC="#191919","#666666"; HALO=[pe.withStroke(linewidth=3,foreground="white")]
f=pd.read_parquet(OUT+"tracks.parquet"); ax_=np.arange(-5000,5001,10); H=G["h"]
def base(a,cl=True):
    a.contourf(ax_,ax_,H,[-9e3,0],colors=["#dcdcdc"],zorder=1); a.contour(ax_,ax_,H,[0],colors="#9a9a9a",linewidths=.6,zorder=2)
    a.contour(ax_,ax_,G["hs"],[1000,2000],colors=["#8a8a8a","#b5b5b5"],linewidths=[.8,.8],zorder=2); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
def share(v,B,N=24):
    ed=np.linspace(-np.pi,np.pi,N+1)-np.pi/N; x,y=-(v*B).sum(1),-(-v[:,0]*B[:,1]+v[:,1]*B[:,0]); t=(np.arctan2(y,x)+np.pi/N+np.pi)%(2*np.pi)-np.pi-np.pi/N; return np.histogram(t,ed)[0]/len(t)*100
CE=np.linspace(-np.pi,np.pi,25)[:-1]
def draw(a_,e,lab,k):
    k=k&e["ok"]&e["big"]; h=share(e["V"][k],e["A"][k]); c=np.mean([share(e["V"][k&(n>.5)],B[k&(n>.5)]) for B,n in e["ctl"]],0); w=np.cos(CE)<-.85
    print(lab,"n",k.sum(),"families",len(set(e["fam"][k])),"west within about 30 deg",round(h[w].sum()),"control",round(c[w].sum()),"max",h.max().round(1)); assert h.max()<35
    a_.bar(CE,h,width=2*np.pi/24*.88,color="#257de0",zorder=2); a_.plot(np.r_[CE,CE[0]],np.r_[c,c[0]],color=INK,lw=1.6,zorder=3); a_.set_ylim(0,35); a_.set_yticks([10,20,30]); a_.set_yticklabels(["10%","20%","30%"],color=SEC,fontsize=8); a_.set_rlabel_position(52); a_.set_xticks([0,np.pi/2,np.pi,3*np.pi/2]); a_.set_xticklabels(["east","deeper","west","shallower"],color=SEC); a_.grid(color="#e7e7e7"); a_.spines["polar"].set_color("#c2c2c2")
KEY=[Patch(color="#257de0",label="observed seabed"),Line2D([],[],color=INK,lw=1.6,label="control: seabed from another longitude")]
RO=rose(); dep=RO["dep"]
if "rose3" in out:                                # supplement: three depth ranges
    fig,axs=plt.subplots(1,3,figsize=(12.5,5.2),subplot_kw=dict(projection="polar"),constrained_layout=True)
    for a_,(lab,k) in zip(axs,(("Under 500 m",dep<500),("1,000–2,000 m",(dep>=1000)&(dep<2000)),("Over 3,500 m",dep>=3500))): draw(a_,RO,lab,k); a_.set_title(f"{lab}\n{int((k&RO['ok']&RO['big']).sum()):,} moves",color=INK,fontsize=12)
    fig.legend(handles=KEY,loc="outside lower center",ncol=2,frameon=False); fig.savefig(out,dpi=130,facecolor="white"); sys.exit()
i_=ice(); fig=plt.figure(figsize=(12.4,12),constrained_layout=True); gs=fig.add_gridspec(2,2,height_ratios=[1.12,1]); a=fig.add_subplot(gs[0,0]); base(a)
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

b=fig.add_subplot(gs[0,1],projection="polar"); draw(b,RO,"1,000-2,000 m",(dep>=1000)&(dep<2000)); b.set_title("b  Direction of moves at 1,000–2,000 m",loc="left",fontsize=12,color=INK,pad=18); b.legend(handles=KEY,loc="upper center",bbox_to_anchor=(.5,-.07),fontsize=9,frameon=False)
cm=LinearSegmentedColormap.from_list("b",["#cce3fd","#84b9f3","#257de0","#0e3d7e"]); L=100; ax=[fig.add_subplot(gs[1,q]) for q in (0,1)]
for a_,u,t in ((ax[0],i_["real"],"c  Pack ice of the same days"),(ax[1],i_["Ua"][365,0],"d  Control: pack ice of one year later")):
    Va=i_["Va"]; q=i_["k"]&np.isfinite(u).all(1)&np.isfinite(Va).all(1); m=i_["vcorr"](u,Va,i_["fam"],i_["k"]); print(t,m); X,Y=u[q].ravel(),Va[q].ravel()
    h=a_.hexbin(X,Y,gridsize=34,extent=(-L,L,-L,L),mincnt=1,cmap=cm,bins="log",linewidths=.2); h.set_clim(1,300); a_.plot([-L,L],[-L,L],"--",color=SEC,lw=1.3); a_.plot([-L,L],[-L*m["slope"],L*m["slope"]],color="#f47230",lw=3)
    a_.set_xlim(-L,L); a_.set_ylim(-L,L); a_.set_aspect("equal"); a_.set_title(t,loc="left",fontsize=12,color=INK); a_.set_xlabel("Ice motion anomaly, km per 10 days",color=INK); a_.set_ylabel("Iceberg motion anomaly, km per 10 days",color=INK)
    a_.text(-95,94,f"correlation {m['corr']:.2f} ({m['lo']:.2f} to {m['hi']:.2f})\nslope {m['slope']:.2f}",va="top",color=INK,bbox=dict(fc="white",ec="none",alpha=.85))
ax[0].text(70,78,"equal motion",color=SEC,rotation=45,ha="center",va="center",bbox=dict(fc="white",ec="none",alpha=.8,pad=1)); ax[0].text(97,30,"best fit",color=INK,ha="right",va="top",bbox=dict(fc="white",ec="none",alpha=.8,pad=1))
c=fig.colorbar(h,ax=ax[1],shrink=.8,pad=.02); c.set_label("Values per cell (log scale)",color=INK); c.outline.set_edgecolor("#c2c2c2"); fig.savefig(out,dpi=130,facecolor="white")
