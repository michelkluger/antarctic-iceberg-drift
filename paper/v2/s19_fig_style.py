"""The paper's figures redrawn with figstyle.py. Same data and selection rules as s18_fig_lead.py, s18_fig_forecast.py and s18_fig_known.py. Usage: s19_fig_style.py OUTDIR"""
import sys,os; os.chdir("C:/Users/miche/iceberg-drift/paper/v2"); sys.path.insert(0,"."); D=sys.argv[1]+"/"; sys.argv=sys.argv[:1]
def rose():
    s=open("s3_drift.py").read(); s=s[:s.index('print("share-of-direction')]; old='P = a[["x", "y"]].values; V = (a[["x2", "y2"]].values - P) / 10;'; assert s.count(old)==1
    e={}; exec(s.replace(old,'P0 = a[["x", "y"]].values; V = (a[["x2", "y2"]].values - P0) / 10; P = P0 + 5 * V; a["depth"], a["gx"], a["gy"] = bat("hs", P), bat("gx", P), bat("gy", P);'),e); return e
def ice(): s=open("s4_ice.py").read(); e={}; exec(s[:s.index("def two(q)")],e); return e
from common import *
from figstyle import *
from matplotlib.patches import Ellipse, Patch
from matplotlib.lines import Line2D
f=pd.read_parquet(OUT+"tracks.parquet"); ax_=np.arange(-5000,5001,10); H=G["h"]
def base(a,xl,yl):
    i=(ax_>=xl[0]-20)&(ax_<=xl[1]+20); j=(ax_>=yl[0]-20)&(ax_<=yl[1]+20); X,Y=ax_[i],ax_[j]; h,hs=H[np.ix_(j,i)],G["hs"][np.ix_(j,i)]
    a.contourf(X,Y,hs,[-1e4,1000,2000,3500,1e4],colors=SEA,zorder=0); a.contour(X,Y,hs,[1000,2000],colors=ISO,linewidths=[.7,.5],zorder=1)
    a.contourf(X,Y,h,[-9e3,0],colors=[LAND],zorder=1.5); a.contour(X,Y,h,[0],colors=COAST,linewidths=.4,zorder=2)
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_xlim(*xl); a.set_ylim(*yl); [s.set_visible(True) for s in a.spines.values()]
def share(v,B,N=24):
    ed=np.linspace(-np.pi,np.pi,N+1)-np.pi/N; x,y=-(v*B).sum(1),-(-v[:,0]*B[:,1]+v[:,1]*B[:,0]); t=(np.arctan2(y,x)+np.pi/N+np.pi)%(2*np.pi)-np.pi-np.pi/N; return np.histogram(t,ed)[0]/len(t)*100
CE=np.linspace(-np.pi,np.pi,25)[:-1]
RO_=None
def roses(b,lo,hi):                                 # one direction diagram for moves over lo-hi m of water; returns the number of moves
    global RO_; RO_=RO_ or rose(); q=RO_; k=(q["dep"]>=lo)&(q["dep"]<hi)&q["ok"]&q["big"]; h=share(q["V"][k],q["A"][k]); c=np.mean([share(q["V"][k&(n>.5)],B[k&(n>.5)]) for B,n in q["ctl"]],0); w=np.cos(CE)<-.85; print("rose",lo,hi,"n",k.sum(),"max",h.max().round(1),"west",round(h[w].sum()),"control",round(c[w].sum())); assert h.max()<33
    b.bar(CE,h,width=2*np.pi/24*.86,color=OBS,zorder=2); b.plot(np.r_[CE,CE[0]],np.r_[c,c[0]],color="white",lw=2.8,zorder=3); b.plot(np.r_[CE,CE[0]],np.r_[c,c[0]],color=CTL,lw=1.6,zorder=4)
    b.set_ylim(0,33); b.set_yticks([10,20,30]); b.set_yticklabels(["10%","20%","30%"],fontsize=6); b.set_rlabel_position(52); b.set_xticks([0,np.pi/2,np.pi,1.5*np.pi]); b.set_xticklabels(["east","deeper","west","shallower"]); b.tick_params(pad=-1); b.spines["polar"].set_visible(False); return k.sum()
ROSE_KEY=[Patch(color=OBS,label="observed"),Line2D([],[],color=CTL,lw=1.6,label="control: seabed from another longitude")]

def dotint(a,y,v,lo,hi,c): a.plot([lo,hi],[y,y],color=c,lw=1.6,solid_capstyle="round"); a.plot(v,y,"o",ms=5,color=c,mec="white",mew=.7,zorder=5)

def lead():
    i_=ice(); fig=plt.figure(figsize=(TWO,7.15)); a=fig.add_axes([.01,.523,.475,.445]); base(a,(-3800,3800),(-3650,4150)); th=np.linspace(0,2*np.pi,400)
    AN={-60:.3,-70:1.72}
    for la in (-60,-70): r=np.hypot(*LL.transform(0,la))/1000; a.plot(r*np.sin(th),r*np.cos(th),color="#b9c6ce",lw=.4,ls=(0,(4,3)),zorder=1.2); a.text(r*np.sin(np.pi*AN[la]),r*np.cos(np.pi*AN[la]),f"{-la}°S",color=SEC,fontsize=6,ha="center",va="center",path_effects=HALO,zorder=6)
    for t,x,y in (("0°",0,3930),("90°E",3520,60),("180°",0,-3530),("90°W",-3500,60)): a.text(x,y,t,color=SEC,ha="center",va="center",fontsize=6)
    for t,x,y in (("Weddell\nSea",-1500,1750),("Ross\nSea",-350,-2550),("Amundsen\nSea",-2560,-900),("EAST\nANTARCTICA",1050,250)): a.text(x,y,t,color=SEC,ha="center",va="center",style="italic",fontsize=6.5,path_effects=HALO if "EAST" not in t else None,zorder=6)
    for s,lab,x,y in (("c16/qscat","C16\n2000–2009",2250,-2500),("d28/ascat","D28\n2019–2023",1250,2500),("b30/ascat","B30\n2012–2019",-2550,-2450)):
        g=f[f.seg.str.startswith(s+"#")]
        for _,q in g.groupby("seg"): a.plot(q.x,q.y,color=OBS,lw=1.5,zorder=4)
        for q,fc in ((g.iloc[0],"white"),(g.iloc[-1],OBS)): a.plot(q.x,q.y,"o",ms=5,mfc=fc,mec=OBS if fc=="white" else "white",mew=1.2 if fc=="white" else .7,zorder=5)
        n,yr=lab.split("\n"); a.text(x,y,n,ha="center",va="bottom",fontweight="bold",fontsize=7.5,path_effects=HALO,zorder=7); a.text(x,y-40,yr,ha="center",va="top",color=SEC,fontsize=6.5,path_effects=HALO,zorder=7)
    a.legend(handles=[Line2D([],[],marker="o",ls="",ms=4.5,mfc="white",mec=OBS,mew=1.1,label="first position"),Line2D([],[],marker="o",ls="",ms=4.5,color=OBS,label="last position"),Line2D([],[],color=ISO,lw=.9,label="1,000 and 2,000 m")],loc="upper center",bbox_to_anchor=(.5,-.005),ncol=3,handletextpad=.4,columnspacing=1.4); panel(a,"a","Three icebergs and the depth contours")
    b=fig.add_axes([.578,.562,.365,.362],projection="polar"); roses(b,1000,2000)
    a2=fig.add_axes([.535,.523,.455,.445],frameon=False); a2.set_xticks([]); a2.set_yticks([]); panel(a2,"b","Direction of moves at 1,000–2,000 m depth"); a2.legend(handles=ROSE_KEY,loc="upper center",bbox_to_anchor=(.5,-.005),ncol=2,columnspacing=1.4)
    L=100
    for p,x0,u,t,cm,co in (("c",.075,i_["real"],"Pack ice of the same days",OBS_RAMP,OBS),("d",.575,i_["Ua"][365,0],"Control: pack ice of one year later",CTL_RAMP,CTL)):
        q_=fig.add_axes([x0,.055,.385,.385*TWO/7.15]); Va=i_["Va"]; q=i_["k"]&np.isfinite(u).all(1)&np.isfinite(Va).all(1); m=i_["vcorr"](u,Va,i_["fam"],i_["k"]); print(t,m)
        hb=q_.hexbin(u[q].ravel(),Va[q].ravel(),gridsize=34,extent=(-L,L,-L,L),mincnt=1,cmap=cm,bins="log",linewidths=.15,edgecolors="face"); hb.set_clim(1,300); q_.plot([-L,L],[-L,L],color=SEC,lw=.7,ls=(0,(4,3))); s=m["slope"]; q_.plot([-L,L],[-L*s,L*s],color="white",lw=3); q_.plot([-L,L],[-L*s,L*s],color=INK,lw=1.5)
        q_.set_xlim(-L,L); q_.set_ylim(-L,L); q_.set_xticks([-100,-50,0,50,100]); q_.set_yticks([-100,-50,0,50,100]); q_.set_xlabel("Ice motion anomaly (km per 10 days)"); panel(q_,p,t); bx=dict(fc="white",ec="none",alpha=.88,pad=1.5)
        q_.text(-95,95,f"r = {m['corr']:.2f}",va="top",fontsize=9,fontweight="bold",bbox=bx); q_.text(-95,80,f"95% interval {m['lo']:.2f} to {m['hi']:.2f}".replace("-","−"),va="top",fontsize=6.5,color=SEC,bbox=bx)
        if p=="c": q_.set_ylabel("Iceberg motion anomaly (km per 10 days)",labelpad=1); q_.text(74,84,"equal motion",rotation=45,ha="center",va="center",fontsize=6.5,color=SEC,bbox=dict(bx,pad=.5)); q_.text(97,27,"best fit",ha="right",va="top",fontsize=6.5,bbox=dict(bx,pad=.5))
        cx=q_.inset_axes([.66,.075,.3,.025]); cx.patch.set_alpha(1); cb=fig.colorbar(hb,cax=cx,orientation="horizontal",ticks=[1,10,100]); cb.ax.set_xticklabels(["1","10","100"],fontsize=6); cb.ax.minorticks_off(); cb.outline.set_visible(False); cb.ax.tick_params(length=0,pad=1.5); cb.ax.set_title("values per cell",fontsize=6,color=SEC,pad=2)
    from matplotlib.transforms import Bbox
    fig.savefig(D+"map.svg",bbox_inches=Bbox([[.04,.523*7.15-.03],[.487*TWO,.97*7.15]]))   # panel a alone, for the style page
    save(fig,D+"fig1")

def packice():
    r=pd.read_csv(OUT+"ice.csv"); print(r[["case","driver"]].drop_duplicates().to_string()); C=[("dense Apr-Oct","Dense ice, Apr–Oct"),("dense Nov-Mar","Dense ice, Nov–Mar"),("loose","Loose ice"),("open","Open water")]; fig,a=plt.subplots(figsize=(ONE,1.95)); fig.subplots_adjust(.29,.2,.98,.84)
    for y,(c,l) in enumerate(C):
        z=r[r.case.str.startswith(c)]; o=z[z.driver=="ice"].iloc[0]; w=z[z.driver=="ice next year"].iloc[0]; a.plot([w.lo,w.hi],[y+.18]*2,color=CTL,lw=1); a.plot(w["corr"],y+.18,"o",ms=4.5,mfc="white",mec=CTL,mew=1.1,zorder=5); dotint(a,y-.12,o["corr"],o.lo,o.hi,OBS)
    a.set_yticks(range(4),[l for _,l in C]); a.tick_params(axis="y",length=0,labelcolor=INK); a.set_ylim(3.6,-.5); a.set_xlim(-.05,.52); a.axvline(0,color=RULE,lw=.8,zorder=0); a.grid(axis="x"); a.spines["left"].set_visible(False); a.set_xlabel("Correlation of iceberg and ice motion anomalies")
    fig.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=4.5,mec="white",lw=1.3,label="ice of the same days"),Line2D([],[],marker="o",color=CTL,mfc="white",ms=4.5,lw=1,label="control: one year later")],loc="upper left",bbox_to_anchor=(0,1.0),ncol=2,columnspacing=1.2,handletextpad=.5); save(fig,D+"figS3")

RIV=[[30,"no motion with spread",-38.3,-44.8,-30.3],[30,"damped persistence",-19.5,-23.8,-14.8],[30,"analogues",-7.9,-10.8,-4.5],[30,"boosted trees",-0.6,-3.4,2.3],[90,"no motion with spread",-43.6,-52.2,-33.1],[90,"damped persistence",-26.8,-32.6,-19.9],[90,"analogues",-9.9,-13.4,-5.3],[90,"boosted trees",-5.8,-10.6,0.1]]   # model against each rival, % change in score, as in the paper's comparison chart
def rivals():
    fig,ax=plt.subplots(1,2,figsize=(TWO,1.75),sharey=True); fig.subplots_adjust(.2,.24,.985,.83,wspace=.1)
    for a,d,p in zip(ax,(30,90),"ab"):
        z=[r for r in RIV if r[0]==d]
        for y,r in enumerate(z): dotint(a,y,*r[2:],MOD)
        a.axvline(0,color=INK,lw=.8,zorder=0); a.grid(axis="x"); a.set_xlim(-55,8); a.set_xticks([-50,-40,-30,-20,-10,0],["−50%","−40%","−30%","−20%","−10%","0"]); a.set_ylim(3.6,-.6); a.spines["left"].set_visible(False); a.tick_params(axis="y",length=0,labelcolor=INK); a.set_yticks(range(4),[r[1][0].upper()+r[1][1:] for r in z]); a.set_xlabel("Score of the model against each forecast"); panel(a,p,f"{d} days ahead")
    ax[0].text(-54,3.45,"← model better",fontsize=6.5,color=SEC,va="bottom"); save(fig,D+"figS5")

def forecast():
    z=np.load(R+"out/forces/stopgo/detail_x_F_F_m_v14_d90.npz",allow_pickle=True); cl,x0,xe,day=z["cl"].astype(float),z["x0"].astype(float),z["xe"].astype(float),z["day0"].astype(int); mu=cl.mean(1); miss=np.hypot(*(mu-xe).T)
    mv=z["gpast"].astype(int)==0; med=np.median(miss[mv]); seg=z["seg"].astype(str); k=np.flatnonzero(mv&np.char.startswith(np.char.lower(seg),"d28")); go=np.hypot(*(xe-x0).T); mg=np.median(go[mv]); i=k[np.argmin(abs(np.log(miss[k]/med))+abs(np.log(np.maximum(go[k],1)/mg)))]; print("real move",go[i].round(),"median move",mg.round()); print("start",seg[i],dates(day[i]),"miss",miss[i].round(),"median of all moving",med.round(),"D28 starts",len(k))
    S=np.cov(cl[i].T); w,v=np.linalg.eigh(S); d2=np.einsum("ni,ij,nj->n",cl[i]-mu[i],np.linalg.inv(S),cl[i]-mu[i]); r=np.sqrt(np.percentile(d2,90))
    c=cl[i]; g=f[f.seg.str.startswith("d28/ascat#")&(f.day>=day[i]-30)&(f.day<=day[i]+90)]; p,q=g[g.day<=day[i]],g[g.day>=day[i]]; an=np.linspace(0,6.283,60); el=mu[i]+r*np.c_[np.cos(an),np.sin(an)]*np.sqrt(w)@v.T; pts=np.r_[c[np.sqrt(d2)<=1.6*r],el,q[["x","y"]].values,p[["x","y"]].values]; C=(pts.min(0)+pts.max(0))/2; W=np.ptp(pts,0).max()/2*1.1
    fig=plt.figure(figsize=(ONE,4.4)); a=fig.add_axes([.01,.155,.98,.98*ONE/4.4]); base(a,(C[0]-W,C[0]+W),(C[1]-W,C[1]+W)); a.plot(*c.T,"o",ms=2.8,color=MOD,alpha=.75,mew=0,zorder=3); a.add_patch(Ellipse(mu[i],2*r*np.sqrt(w[1]),2*r*np.sqrt(w[0]),angle=np.degrees(np.arctan2(v[1,1],v[0,1])),fill=False,ec=MOD,lw=1.7,zorder=4))
    a.plot(p.x,p.y,color="white",lw=2.6,zorder=4.5); a.plot(p.x,p.y,color=OBS,lw=1.1,ls=(0,(2,1.2)),zorder=5); a.plot(q.x,q.y,color="white",lw=3,zorder=4.5); a.plot(q.x,q.y,color=OBS,lw=1.6,zorder=5); a.plot(*x0[i],"o",ms=5.5,mfc="white",mec=OBS,mew=1.3,zorder=6); a.plot(*xe[i],"o",ms=6,color=OBS,mec="white",mew=.8,zorder=6)
    a.plot([C[0]-W*.92,C[0]-W*.92+100],[C[1]-W*.92]*2,color=INK,lw=1.6); a.text(C[0]-W*.92+50,C[1]-W*.89,"100 km",ha="center",va="bottom",fontsize=6.5); fig.text(.01,.985,"D28 from "+f"{dates(day[i]):%d %B %Y}".lstrip("0"),fontsize=8,va="top")
    fig.legend(handles=[Line2D([],[],color=OBS,lw=1.1,ls=(0,(2,1.2)),label="observed, 30 days before"),Line2D([],[],color=OBS,lw=1.6,label="observed, next 90 days"),Line2D([],[],marker="o",ls="",mfc="white",mec=OBS,mew=1.2,ms=4.5,label="forecast start"),Line2D([],[],marker="o",ls="",color=OBS,ms=4.5,label="observed on day 90"),Line2D([],[],marker="o",ls="",color=MOD,alpha=.75,ms=3,label="300 simulated, day 90"),Line2D([],[],color=MOD,lw=1.7,label="ellipse with 90% of them")],loc="lower center",ncol=2,columnspacing=1.5,handletextpad=.6,labelspacing=.35); save(fig,D+"fig4")

def departures():
    m=pd.read_csv(OUT+"leave_month.csv"); fig,a=plt.subplots(figsize=(ONE,1.75)); fig.subplots_adjust(.1,.13,.99,.86); a.bar(m.month,m.leave*100,width=.68,color=OBS); a.set_xticks(range(1,13),"J F M A M J J A S O N D".split()); a.set_yticks([0,2,4,6],["0","2","4","6%"]); a.grid(axis="y"); a.spines["left"].set_visible(False); a.tick_params(length=0); fig.text(.01,.985,"Resting icebergs recorded as leaving within 30 days",fontsize=8,va="top"); save(fig,D+"fig3")

def known():
    V=lambda p:(lambda z:np.r_[z["c"].astype(float),np.diag(z["D"]).astype(float)])(np.load(R+f"out/forces/{p}/exp_A_A_m_cf.npz",allow_pickle=True)); T=V("stopgo"); n=pd.read_csv(OUT+"model_terms.csv").term.tolist(); assert len(n)==len(T)==37
    grp=lambda s:3 if s.startswith("push D") else 2 if s.startswith("fast") else 1 if s.startswith("slow") or "shallow" in s else 0
    g=np.array([grp(s) for s in n]); Lb=["terms for all icebergs","shallow-water and slow-iceberg terms","fast-iceberg terms","random pushes D"]; Mk="osDP"; fig,ax=plt.subplots(1,2,figsize=(TWO,3.95),sharey=True); fig.subplots_adjust(.07,.17,.995,.93,wspace=.06); tk=[-10,-3,-1,-.3,0,.3,1,3,10]; tl=[f"{x:g}".replace("-","−") for x in tk]
    for a,(p,t,k) in zip(ax,(("a","Exact simulated tracks","exact"),("b","With the frozen positions of the recorded tracks","froz"))):
        F=[V(f"fake_{k}{s}") for s in (0,1)]; a.plot([-30,30],[-30,30],color=SEC,lw=.7,ls=(0,(4,3)),zorder=1)
        for q in range(4):
            for z in F: a.plot(T[g==q],z[g==q],Mk[q],mfc=MOD if q in (0,3) else "white" if q==1 else MOD_L,mec="white" if q in (0,3) else MOD,mew=.5 if q in (0,3) else .9,ms=4.6,zorder=3)
        a.set_xscale("symlog",linthresh=.3); a.set_yscale("symlog",linthresh=.3); a.set_xlim(-30,30); a.set_ylim(-30,30); a.set_aspect("equal"); a.set_xticks(tk,tl); a.set_yticks(tk,tl); a.minorticks_off(); a.grid(True); a.set_xlabel("Value used in the simulation"); panel(a,p,t); i=n.index("fast: down slope"); a.annotate("push down the slope,\nfast icebergs",(T[i],F[0][i]),(.75,-6.5),fontsize=6.5,color=SEC,va="center",arrowprops=dict(arrowstyle="-",color=SEC,lw=.6,shrinkB=3))
    ax[0].set_ylabel("Value returned by the fit",labelpad=1); fig.legend(handles=[Line2D([],[],ls="",marker=Mk[q],ms=4.6,mfc=MOD if q in (0,3) else "white" if q==1 else MOD_L,mec="white" if q in (0,3) else MOD,mew=.5 if q in (0,3) else .9,label=Lb[q]) for q in range(4)],loc="lower center",ncol=4,columnspacing=1.8,handletextpad=.3); save(fig,D+"figS4")
def driftmap():
    m=pd.read_csv(OUT+"mid50_map.csv"); m=m[(m.n>=10)&(m.fam>=3)]; print("cells",len(m)); sp=np.hypot(m.u,m.v); k=np.minimum(sp,10)/sp*20; fig=plt.figure(figsize=(TWO*.76,TWO*.76*7600/7300+.3)); hh=fig.get_figheight(); a=fig.add_axes([.01,.3/hh,.98,.98*TWO*.76*7600/7300/hh]); base(a,(-3050,4250),(-3350,4250)); th=np.linspace(0,2*np.pi,400)
    for la,an_ in ((-60,.3),(-70,1.72)): r=np.hypot(*LL.transform(0,la))/1000; a.plot(r*np.sin(th),r*np.cos(th),color="#b9c6ce",lw=.4,ls=(0,(4,3)),zorder=1.2); a.text(r*np.sin(np.pi*an_),r*np.cos(np.pi*an_),f"{-la}°S",color=SEC,fontsize=6,ha="center",va="center",path_effects=HALO,zorder=6)
    for t,x,y in (("0°",0,4080),("90°E",4060,0),("180°",0,-3200),("90°W",-2850,0)): a.text(x,y,t,color=SEC,ha="center",va="center",fontsize=6,path_effects=HALO,zorder=6)
    q=a.quiver(m.cx,m.cy,m.u*k,m.v*k,color=OBS,angles="xy",scale_units="xy",scale=1,width=.0026,headwidth=3.6,headlength=4,headaxislength=3.7,zorder=4); a.quiver([-2850],[-3150],[200],[0],color=OBS,angles="xy",scale_units="xy",scale=1,width=.0026,headwidth=3.6,headlength=4,headaxislength=3.7,zorder=7); a.text(-2580,-3150,"10 km per day or more",va="center",fontsize=6.5,path_effects=HALO,zorder=7)
    a.legend(handles=[Line2D([],[],color=ISO,lw=.9,label="1,000 and 2,000 m")]+[Patch(fc=LAND,ec=COAST,lw=.4,label="land and ice shelves")],loc="upper center",bbox_to_anchor=(.5,-.003),ncol=2); save(fig,D+"fig2")

def align():
    r=pd.read_csv(OUT+"mid50_contours.csv").iloc[:5]; assert r.n.tolist()==[1562,2473,5176,3653,935]; fig,a=plt.subplots(figsize=(ONE,2.15)); fig.subplots_adjust(.25,.18,.98,.86)
    for y,z in enumerate(r.itertuples()): a.plot(z.control,y+.18,"o",ms=4.5,mfc="white",mec=CTL,mew=1.1,zorder=5); dotint(a,y-.12,z.score,z.lo,z.hi,OBS)
    a.set_yticks(range(5),["Under 500 m","500–1,000 m","1,000–2,000 m","2,000–3,500 m","Over 3,500 m"]); a.tick_params(axis="y",length=0,labelcolor=INK); a.set_ylim(4.6,-.5); a.set_xlim(-.06,.7); a.axvline(0,color=RULE,lw=.8,zorder=0); a.grid(axis="x"); a.spines["left"].set_visible(False); a.set_xlabel("Alignment score")
    fig.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=4.5,mec="white",lw=1.6,label="observed seabed"),Line2D([],[],marker="o",ls="",color=CTL,mfc="white",mew=1.1,ms=4.5,label="control: other longitudes")],loc="upper left",bbox_to_anchor=(0,1.0),ncol=2,columnspacing=1.2,handletextpad=.5); save(fig,D+"figS1")

def rose3():
    fig=plt.figure(figsize=(TWO,2.95))
    for i,(p,t,lo,hi) in enumerate((("a","Under 500 m",-1e9,500),("b","1,000–2,000 m",1000,2000),("c","Over 3,500 m",3500,1e9))):
        a2=fig.add_axes([.01+i*.333,.1,.315,.81],frameon=False); a2.set_xticks([]); a2.set_yticks([]); panel(a2,p,t); roses(fig.add_axes([.045+i*.333,.15,.245,.245*TWO/2.95],projection="polar"),lo,hi)
    fig.legend(handles=ROSE_KEY,loc="lower center",ncol=2,columnspacing=1.8); save(fig,D+"figS2")

for fn in (driftmap,align,packice,rivals,departures,known,forecast,rose3,lead):
    try: fn(); print("ok",fn.__name__)
    except Exception:
        import traceback; traceback.print_exc()
