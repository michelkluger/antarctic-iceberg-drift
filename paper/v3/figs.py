"""Main figures of paper v3. Data and helpers of v2 (s19_fig_style.py), forecast results of scripts/blind. Usage: figs.py [name ...]"""
import sys,json; pick=sys.argv[1:]; sys.argv=["figs","C:/Users/miche/iceberg-drift/paper/v3/out"]
exec(open("C:/Users/miche/iceberg-drift/paper/v2/s19_fig_style.py",encoding="utf-8").read().split("\nfor fn in (")[0])
B=R+"out/forces/"; DEP=["under 0.5","0.5–1","1–2","2–3.5","over 3.5"]
def pc(a,axis="y"): f_=matplotlib.ticker.FuncFormatter(lambda v,_:f"{v:.0f}%".replace("-","−")); (a.yaxis if axis=="y" else a.xaxis).set_major_formatter(f_)
def graticule(a,x0,x1,y0,y1):
    th=np.linspace(0,2*np.pi,400)
    for la,k in ((-60,.3),(-70,1.72)): r=np.hypot(*LL.transform(0,la))/1000; a.plot(r*np.sin(th),r*np.cos(th),color="#b9c6ce",lw=.4,ls=(0,(4,3)),zorder=1.2); a.text(r*np.sin(np.pi*k),r*np.cos(np.pi*k),f"{-la}°S",color=SEC,fontsize=6,ha="center",va="center",path_effects=HALO,zorder=6)
    for t,x,y in (("0°",0,y1-140),("90°E",x1-190,60),("180°",0,y0+130),("90°W",x0+230,60)): a.text(x,y,t,color=SEC,ha="center",va="center",fontsize=6,path_effects=HALO,zorder=6)
def ebar(a,x,v,lo,hi,c,m="o",mfc=None,lab=None,ls="-"): a.plot([x,x] if a.vert else [lo,hi],[lo,hi] if a.vert else [x,x],color=c,lw=1.3,solid_capstyle="round",zorder=3); a.plot(*((x,v) if a.vert else (v,x)),m,ms=5,color=c,mfc=mfc or c,mec=c if mfc else "white",mew=1.1 if mfc else .7,zorder=5,label=lab)

ZD_=None
def base(a,xl,yl):                                  # replaces the v2 version: lines and islands from the 2.5 km seabed (map_depth.py), not the 50 km smoothed one, which shifts them off small islands
    global ZD_
    if ZD_ is None: ZD_=dict(np.load("C:/Users/miche/iceberg-drift/raw/bathy/map_depth_2500m.npz"))
    z=ZD_["ax"]; i=np.flatnonzero((z>=xl[0]-20)&(z<=xl[1]+20)); j=np.flatnonzero((z>=yl[0]-20)&(z<=yl[1]+20)); n=np.ix_(j,i); x_,y_=z[i],z[j]; l_=ZD_["land"][n].astype(float)
    a.contourf(x_,y_,ZD_["d"][n],[-1e4,1000,2000,3500,1e4],colors=SEA,zorder=0); a.contour(x_,y_,ZD_["d1000"][n],[1000],colors=ISO,linewidths=.7,zorder=1); a.contour(x_,y_,ZD_["d2000"][n],[2000],colors=ISO,linewidths=.5,zorder=1)
    a.contourf(x_,y_,l_,[.5,2],colors=[LAND],zorder=1.5); a.contour(x_,y_,l_,[.5],colors=COAST,linewidths=.4,zorder=2)
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_xlim(*xl); a.set_ylim(*yl); [s.set_visible(True) for s in a.spines.values()]
def tracks():                                       # fig 1: all tracks, and three of them
    fig=plt.figure(figsize=(TWO,4.12)); X,Y=(-3800,3800),(-3650,4150); w=.488; h=w*7800/7600*TWO/4.12
    b=fig.add_axes([.004,.075,w,h]); base(b,X,Y); graticule(b,*X,*Y); panel(b,"a","All tracks, 1978–2026")
    for _,q in f.sort_values("day").groupby("seg"): g_=np.flatnonzero(np.diff(q.day)>5)+1; b.plot(np.insert(q.x.values.astype(float),g_,np.nan),np.insert(q.y.values.astype(float),g_,np.nan),color=OBS,lw=.45,alpha=.45,zorder=3)   # no line across a data gap
    a=fig.add_axes([.508,.075,w,h]); base(a,X,Y); graticule(a,*X,*Y)
    for t,x,y in (("Weddell\nSea",-1500,1750),("Ross\nSea",-350,-2550),("Amundsen\nSea",-2560,-900),("EAST\nANTARCTICA",1050,250)): a.text(x,y,t,color=SEC,ha="center",va="center",style="italic",fontsize=6.5,path_effects=HALO if "EAST" not in t else None,zorder=6)
    for s,lab,x,y in (("c16/qscat","C16\n2000–2009",2250,-2500),("d28/ascat","D28\n2019–2023",1250,2500),("b30/ascat","B30\n2012–2019",-2550,-2450)):
        g=f[f.seg.str.startswith(s+"#")]
        for _,q in g.groupby("seg"): a.plot(q.x,q.y,color=OBS,lw=1.4,zorder=4)
        for q,fc in ((g.iloc[0],"white"),(g.iloc[-1],OBS)): a.plot(q.x,q.y,"o",ms=5,mfc=fc,mec=OBS if fc=="white" else "white",mew=1.2 if fc=="white" else .7,zorder=5)
        n,yr=lab.split("\n"); a.text(x,y,n,ha="center",va="bottom",fontweight="bold",fontsize=7.5,path_effects=HALO,zorder=7); a.text(x,y-40,yr,ha="center",va="top",color=SEC,fontsize=6.5,path_effects=HALO,zorder=7)
    a.legend(handles=[Line2D([],[],marker="o",ls="",ms=4.5,mfc="white",mec=OBS,mew=1.1,label="first position"),Line2D([],[],marker="o",ls="",ms=4.5,color=OBS,label="last position"),Line2D([],[],color=ISO,lw=.9,label="1,000 and 2,000 m")],loc="upper center",bbox_to_anchor=(.5,-.005),ncol=3,handletextpad=.4,columnspacing=1.2); panel(a,"b","Three of them"); save(fig,D+"fig1")

def seabed():                                       # fig 2: direction, alignment, speed and season
    r=pd.read_csv(OUT+"mid50_contours.csv").iloc[:5]; assert r.n.tolist()==[1562,2473,5176,3653,935]; s=pd.read_csv(OUT+"mid50_season.csv"); H_=7.2; fig=plt.figure(figsize=(TWO,H_)); X,Y=(-3800,3800),(-3650,4150); h=.488*7800/7600*TWO/H_
    b=fig.add_axes([.004,.968-h,.488,h]); base(b,X,Y); graticule(b,*X,*Y); m=pd.read_csv(OUT+"mid50_map.csv"); m=m[(m.n>=10)&(m.fam>=3)]; sp=np.hypot(m.u,m.v); k=np.minimum(sp,10)/sp*24
    kw=dict(color=OBS,angles="xy",scale_units="xy",scale=1,width=.0034,headwidth=3.6,headlength=4,headaxislength=3.7); b.quiver(m.cx,m.cy,m.u*k,m.v*k,zorder=4,**kw); b.quiver([-3600],[-3400],[240],[0],zorder=7,**kw); b.text(-3290,-3400,"10 km per day or more",va="center",fontsize=6.5,path_effects=HALO,zorder=7); panel(b,"a","Mean drift of moving icebergs")
    p=fig.add_axes([.67,.75,.195,.195*TWO/H_],projection="polar"); roses(p,1000,2000); a2=fig.add_axes([.535,.73,.455,.238],frameon=False); a2.set_xticks([]); a2.set_yticks([]); panel(a2,"b","Direction of moves, 1–2 km depth")
    a=fig.add_axes([.585,.515,.405,.145]); a.vert=True
    for i,z in enumerate(r.itertuples()): a.plot(i+.14,z.control,"o",ms=5,mfc="white",mec=CTL,mew=1.1,zorder=5); ebar(a,i-.1,z.score,z.lo,z.hi,OBS)
    a.axhline(0,color=RULE,lw=.8,zorder=0); a.grid(axis="y"); a.set_xticks(range(5),DEP); a.set_xlabel("Water depth (km)"); a.set_ylabel("Alignment score"); a.set_ylim(-.06,.72); panel(a,"c","Alignment with the contours")
    a=fig.add_axes([.065,.062,.415,.315]); a.vert=True
    for i,z in enumerate(r.itertuples()): ebar(a,i-.1,z.along,z.alo,z.ahi,OBS); ebar(a,i+.14,-z.up,-z.uhi,-z.ulo,OBS,"s","white")
    a.axhline(0,color=RULE,lw=.8,zorder=0); a.grid(axis="y"); a.set_xticks(range(5),DEP); a.set_xlabel("Water depth (km)"); a.set_ylabel("Mean speed (km per day)"); a.set_ylim(-.5,8.4); panel(a,"d","Speed along and across the contours")
    a.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=5,mec="white",lw=1.3,label="along, westward"),Line2D([],[],marker="s",color=OBS,ms=4.5,mfc="white",lw=1.3,label="across, towards deeper water")],loc="upper right",borderaxespad=0)
    a=fig.add_axes([.585,.062,.405,.315]); a.vert=True; Q=["DJF","MAM","JJA","SON"]
    for q,(reg,mk,fc,dx,l) in enumerate((("all under 2000 m","o",None,-.17,"all"),("East 0-160E","s","white",0,"East Antarctica, 0–160° E"),("Weddell 60W-0","^","white",.17,"Weddell Sea, 60° W–0°"))):
        z=s[s.region==reg].set_index("season").loc[Q]; a.plot(np.arange(4)+dx,z.v,color=OBS,lw=.6,alpha=.45,zorder=2)
        for i,w in enumerate(z.itertuples()): ebar(a,i+dx,w.v,w.lo,w.hi,OBS,mk,fc)
    a.set_xticks(range(4),["Dec–Feb","Mar–May","Jun–Aug","Sep–Nov"]); a.grid(axis="y"); a.set_ylim(0,8.6); a.set_ylabel("Speed along contours (km per day)"); panel(a,"e","Season, water under 2 km deep")
    a.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=5,mec="white",lw=1.3,label="all"),Line2D([],[],marker="s",color=OBS,ms=4.5,mfc="white",lw=1.3,label="East Antarctica"),Line2D([],[],marker="^",color=OBS,ms=5,mfc="white",lw=1.3,label="Weddell Sea")],loc="upper center",ncol=3,columnspacing=1.2,borderaxespad=0)
    fig.legend(handles=ROSE_KEY[:1]+[Line2D([],[],color=CTL,marker="o",mfc="white",mew=1.1,ms=4.5,lw=1.6,label="control: seabed elsewhere")],loc="center",bbox_to_anchor=(.77,.71),ncol=2,columnspacing=1.2,fontsize=6.5); save(fig,D+"fig2")

def packice3():                                     # fig 3: ice cover (main), one iceberg, all icebergs; the time shift goes to figS_shift
    s=open("s4_ice.py",encoding="utf-8").read().split("real = Ua[0, 0]")[0]; o="off = [0, 365, -365, 730, -730, 1095, -1095]"; assert s.count(o)==1; SH=[-30,-20,-10,0,10,20,30]; E={}; exec(s.replace(o,f"off = {SH+[365]}"),E)
    Va,Ua,fam,boot=E["Va"],E["Ua"],E["fam"],E["boot"]; base=E["dense"]&E["win"]; ok=lambda *x:np.logical_and.reduce([np.isfinite(q).all(1) for q in x]); H_=5.6; fig=plt.figure(figsize=(TWO,H_))
    a=fig.add_axes([.61,.085,.38,.29]); ed=np.array([-90,-50,-30,-18,-9,0,9,18,30,50,90.]); B_=range(len(ed)-1)
    for u,c,fc in ((Ua[365,0],CTL,"white"),(Ua[0,0],OBS,OBS)):
        k=base&ok(u,Va); X,Y,F=u[k].ravel(),Va[k].ravel(),np.repeat(fam[k],2); b=np.digitize(X,ed)-1; g=lambda q:np.array([Y[q][b[q]==i].mean() if (b[q]==i).any() else np.nan for i in B_]); lo,hi=boot(F,g); x=[X[b==i].mean() for i in B_]; v=g(np.arange(len(X))); print("a",k.sum(),np.round(v,1))
        a.fill_between(x,lo,hi,color=c,alpha=.18,lw=0); a.plot(x,v,"-o",color=c,mfc=fc,mec="white" if fc==OBS else c,ms=5)
    a.axhline(0,color=RULE,lw=.6,zorder=0); a.axvline(0,color=RULE,lw=.6,zorder=0); a.set_xlabel("Ice motion, departure from usual (km per 10 days)"); a.set_ylabel("Iceberg motion,\nsame units",labelpad=2); a.set_ylim(-35,42); a.set_yticks([-20,0,20]); panel(a,"c","Icebergs move with the ice of the same days")
    a.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=5,mec="white",label="ice of the same days"),Line2D([],[],marker="o",color=CTL,mfc="white",ms=5,label="control: ice one year later")],loc="upper left",borderaxespad=.1,fontsize=6.5)
    g_=plt.figure(figsize=(ONE,2.3)); a=g_.add_axes([.14,.19,.83,.68]); S=[Ua[q,0] for q in SH]; J=np.flatnonzero(base&ok(Va,*S)); f_=lambda q:np.array([(u[J[q]]*Va[J[q]]).sum()/np.sqrt((u[J[q]]**2).sum()*(Va[J[q]]**2).sum()) for u in S]); v=f_(np.arange(len(J))); lo,hi=boot(fam[J],f_); print("b",len(J),v.round(2),lo.round(2),hi.round(2)); assert v.argmax()==3
    a.fill_between(SH,lo,hi,color=OBS,alpha=.18,lw=0); a.plot(SH,v,"-o",color=OBS,mec="white",ms=5); a.axhline(0,color=RULE,lw=.6,zorder=0); a.set_xticks(SH,["−30","−20","−10","0","+10","+20","+30"]); a.set_ylim(-.05,.55); a.set_yticks([0,.2,.4]); a.grid(axis="y"); a.set_ylabel("Correlation"); a.set_xlabel("Ice taken earlier (−) or later (+), days"); panel(a,"","The link fades when the ice is shifted in time",x=-.03); save(g_,D+"figS_shift")
    # one iceberg: the longest unbroken run of 10-day moves in dense winter ice, picked by length only
    U,P,Q,seg,t=E["U"],E["P"],E["Q"],E["a"].seg.values,E["t"]; k=base&ok(U[0,0],U[365,0]); ix={(s_,d):i for i,(s_,d) in enumerate(zip(seg,t)) if k[i]}; c=[]
    for (s_,d),i in ix.items():
        if (s_,d-10) in ix: continue
        q=[i]
        while (s_,d+10*len(q)) in ix: q.append(ix[s_,d+10*len(q)])
        if len(q)>len(c): c=q
    path=lambda u:np.vstack([P[c[0]],P[c[0]]+np.cumsum(u[c],0)]); W=[(path(U[365,0]),CTL,(0,(3,1.5)),"ice one year later"),(path(U[0,0]),OBS,(0,(3,1.5)),"ice of the same days"),(np.vstack([P[c],Q[c[-1]]]),INK,"-","iceberg")]; assert E["a"].berg[c[0]]=="a56" and len(c)==22
    a=fig.add_axes([.03,.03,.46,.345]); al=np.vstack([w[0] for w in W]); m=(al.min(0)+al.max(0))/2+[0,10]; w_=np.ptp(al[:,0])/2*1.13; h=w_*(.345*H_)/(.46*TWO); X,Y=np.meshgrid(np.linspace(m[0]-w_,m[0]+w_,300),np.linspace(m[1]-h,m[1]+h,200)); a.contourf(X,Y,E["bat"]("h",np.c_[X.ravel(),Y.ravel()]).reshape(X.shape),[-1e5,0],colors=[LAND])
    for w,col,ls,l in W: a.plot(*w.T,color=col,ls=ls,lw=1.5); a.plot(*w[-1],"o",color=col,ms=6,mec="white"); a.annotate(l,w[-1],xytext={"iceberg":(-1,-7),"ice of the same days":(-5,17),"ice one year later":(-4,-22)}[l],textcoords="offset points",ha="left",va="bottom" if l=="ice of the same days" else "top",fontsize=7,path_effects=HALO)
    a.plot(*W[2][0][0],"s",color=INK,ms=5,mec="white"); a.annotate("start",W[2][0][0],xytext=(0,-6),textcoords="offset points",ha="center",va="top",fontsize=7,path_effects=HALO); a.set_xlim(m[0]-w_,m[0]+w_); a.set_ylim(m[1]-h,m[1]+h); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
    x0,y0=m[0]+w_*.62,m[1]+h*.8; a.plot([x0,x0+100],[y0]*2,color=INK,lw=1.6); a.text(x0+50,y0+h*.03,"100 km",ha="center",va="bottom",fontsize=6.5); panel(a,"b","Iceberg A56 and the pack ice, April–November 2014")
    # 427 radar pairs, ice 20-45 km away; share and ranges as printed by s1_lock.py (ice drift from the maps as instrument, so the line is steeper than a plain best fit)
    A=pd.read_parquet("C:/Users/miche/iceberg-drift/raw/s1/giants_new/lock.parquet"); A=A[A.ice.notna()]; L=16; st=lambda q,p:np.r_[q[p[0]]-q[p[0]].mean(),q[p[1]]-q[p[1]].mean()]; assert len(A)==427
    for i,(l,q,s_,r_) in enumerate((("86–95%",A[A.ice<.95],.58,"0.44–0.80"),("95–98%",A[(A.ice>=.95)&(A.ice<.98)],.76,"0.64–0.91"),("98% or more",A[A.ice>=.98],.94,"0.82–1.09"))):
        x,y,z=[st(q,p) for p in (("cxb","cyb"),("bx","by"),("cxr","cyr"))]; assert abs((z*y).sum()/(z*x).sum()-s_)<.006; o=(np.abs(np.c_[x,y])>L).any(1).reshape(2,-1).any(0); print("cover",l,len(q),"pairs; outside the frame",o.sum())
        a=fig.add_axes([.07+.318*i,.535,.284,.284*TWO/H_]); hb=a.hexbin(x,y,gridsize=24,extent=(-L,L,-L,L),mincnt=1,cmap=OBS_RAMP,bins="log",linewidths=.15,edgecolors="face"); hb.set_clim(1,30); a.plot([-L,L],[-L,L],color=SEC,lw=.7,ls=(0,(4,3))); a.plot([-L,L],[-L*s_,L*s_],color="white",lw=3); a.plot([-L,L],[-L*s_,L*s_],color=INK,lw=1.5)
        a.set_xlim(-L,L); a.set_ylim(-L,L); a.set_xticks([-10,0,10]); a.set_yticks([-10,0,10],None if i==0 else [""]*3); a.set_xlabel("Nearby ice motion (km/day)"); a.annotate(f"Ice cover {l}",(0,1),xytext=(0,4),xycoords="axes fraction",textcoords="offset points",va="bottom",fontsize=7.5)
        a.text(-L*.94,L*.94,f"share {s_:.2f}",va="top",fontsize=9,fontweight="bold"); a.text(-L*.94,L*.76,r_,va="top",fontsize=6.5,color=SEC)
        if i==0: a.set_ylabel("Iceberg motion (km/day)",labelpad=1); panel(a,"a","The denser the ice, the closer icebergs follow",dy=18); a.text(9.2,12.1,"moves fully\nwith the ice",rotation=45,fontsize=6.5,color=SEC,ha="center",va="center",linespacing=1)
    cx=a.inset_axes([.66,.1,.3,.025]); cb=fig.colorbar(hb,cax=cx,orientation="horizontal",ticks=[1,10]); cb.ax.set_xticklabels(["1","10"],fontsize=6); cb.ax.minorticks_off(); cb.outline.set_visible(False); cb.ax.tick_params(length=0,pad=1.5); cb.ax.set_title("values per cell",fontsize=6,color=SEC,pad=2)
    save(fig,D+"fig3")

def packice_all():                                  # supplement: the former fig 3, anomalies, control, and every subset
    i_=ice(); H_=6.75; fig=plt.figure(figsize=(TWO,H_)); L=100
    for p,x0,u,t,cm in (("a",.085,i_["real"],"Pack ice of the same days",OBS_RAMP),("b",.585,i_["Ua"][365,0],"Control: pack ice of one year later",CTL_RAMP)):
        w=.375; q_=fig.add_axes([x0,.97-w*TWO/H_,w,w*TWO/H_]); Va=i_["Va"]; q=i_["k"]&np.isfinite(u).all(1)&np.isfinite(Va).all(1); m=i_["vcorr"](u,Va,i_["fam"],i_["k"]); print(t,m)
        hb=q_.hexbin(u[q].ravel(),Va[q].ravel(),gridsize=34,extent=(-L,L,-L,L),mincnt=1,cmap=cm,bins="log",linewidths=.15,edgecolors="face"); hb.set_clim(1,300); q_.plot([-L,L],[-L,L],color=SEC,lw=.7,ls=(0,(4,3))); s=m["slope"]; q_.plot([-L,L],[-L*s,L*s],color="white",lw=3); q_.plot([-L,L],[-L*s,L*s],color=INK,lw=1.5)
        q_.set_xlim(-L,L); q_.set_ylim(-L,L); q_.set_xticks([-100,-50,0,50,100]); q_.set_yticks([-100,-50,0,50,100]); q_.set_xlabel("Ice motion anomaly (km per 10 days)"); panel(q_,p,t); bx=dict(fc="white",ec="none",alpha=.88,pad=1.5); q_.text(-95,95,f"r = {m['corr']:.2f}",va="top",fontsize=9,fontweight="bold",bbox=bx)
        if p=="a": q_.set_ylabel("Iceberg motion anomaly (km per 10 days)",labelpad=1); q_.text(74,84,"equal motion",rotation=45,ha="center",va="center",fontsize=6.5,color=SEC,bbox=dict(bx,pad=.5)); q_.text(97,27,"best fit",ha="right",va="top",fontsize=6.5,bbox=dict(bx,pad=.5))
        cx=q_.inset_axes([.66,.075,.3,.025]); cb=fig.colorbar(hb,cax=cx,orientation="horizontal",ticks=[1,10,100]); cb.ax.set_xticklabels(["1","10","100"],fontsize=6); cb.ax.minorticks_off(); cb.outline.set_visible(False); cb.ax.tick_params(length=0,pad=1.5); cb.ax.set_title("values per cell",fontsize=6,color=SEC,pad=2)
    r=pd.read_csv(OUT+"ice.csv"); g=lambda c,d="ice":r[(r.case==c)&(r.driver==d)].iloc[0]; J="dense Apr-Oct"
    rows=[("Dense ice, Apr–Oct",J,1),("Dense ice, Nov–Mar","dense Nov-Mar",1),("Loose ice","loose all year",1),("Open water","open all year",1),("Repeated positions removed",J+", both positions fresh",0),("Water over 3 km deep",J+", depth over 3000 m",0),("Water under 1 km deep",J+", depth under 1000 m",0),("Icebergs under 20 km",J+", under 20 km",0),("Icebergs 20–40 km",J+", 20-40 km",0),("Icebergs over 40 km",J+", over 40 km",0),("1991–2005",J+", 1991-2005",0),("2006–2020",J+", 2006-2020",0)]
    a=fig.add_axes([.24,.07,.6,.385]); a.vert=False; Y=[0,1,2,3]+[i+.7 for i in range(4,12)]
    for y,(l,c,k) in zip(Y,rows):
        z=g(c); ebar(a,y-(.13 if k else 0),z["corr"],z.lo,z.hi,OBS)
        if k: w=g(c,"ice next year"); ebar(a,y+.22,w["corr"],w.lo,w.hi,CTL,"o","white")
    a.set_yticks(Y,[l for l,_,_ in rows]); a.set_ylim(12.3,-.6); a.set_xlim(-.06,.85); a.axvline(0,color=RULE,lw=.8,zorder=0); a.axhline(3.85,color=RULE,lw=.6); a.grid(axis="x"); a.spines["left"].set_visible(False); a.tick_params(axis="y",length=0,labelcolor=INK,labelsize=6.5); a.set_xlabel("Correlation with ice motion"); a2=fig.add_axes([.035,.07,.8,.385],frameon=False); a2.set_xticks([]); a2.set_yticks([]); panel(a2,"c","By ice cover, and within dense ice, Apr–Oct")
    a.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=4.5,mec="white",lw=1.3,label="same days"),Line2D([],[],marker="o",color=CTL,mfc="white",ms=4.5,lw=1.3,label="one year later")],loc="upper right",borderaxespad=0,bbox_to_anchor=(1.02,1.0),fontsize=6.5)
    save(fig,D+"figS_ice")

def stops():                                        # fig 4: where they stop, who stops, when they leave, what radar confirms
    s=pd.read_csv(OUT+"stops.csv"); m=pd.read_csv(OUT+"leave_month.csv"); fig,ax=plt.subplots(2,2,figsize=(TWO,4.1)); fig.subplots_adjust(.065,.105,.99,.94,wspace=.17,hspace=.58)
    a=ax[0,0]; a.vert=True; z=s[s.what=="stuck share"]
    for i,w in enumerate(z.itertuples()): ebar(a,i,w.v*100,w.lo*100,w.hi*100,OBS)
    a.set_xticks(range(6),["under 0.2","0.2–0.35","0.35–0.5","0.5–1","1–2","over 2"]); a.set_ylim(0,100); a.grid(axis="y"); pc(a); a.set_xlabel("Water depth (km)"); panel(a,"a","Positions that are stuck")
    a=ax[0,1]; a.vert=True
    for k,mk,fc,dx,l in (("stuck in 30 d, under 500 m","o",None,-.07,"water under 0.5 km"),("stuck in 30 d, over 500 m","s","white",.07,"water over 0.5 km")):
        z=s[s.what==k]; a.plot(np.arange(5)+dx,z.v*100,color=OBS,lw=.7,alpha=.5)
        for i,w in enumerate(z.itertuples()): ebar(a,i+dx,w.v*100,w.lo*100,w.hi*100,OBS,mk,fc)
    a.set_xticks(range(5),["15–30","30–60","60–120","120–240","over 240"]); a.set_ylim(0,62); a.grid(axis="y"); pc(a); a.set_xlabel("Distance moved in the past 30 days (km)"); panel(a,"b","Moving icebergs that are stuck 30 days later"); a.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=5,mec="white",lw=1.3,label="water under 0.5 km deep"),Line2D([],[],marker="s",color=OBS,ms=4.5,mfc="white",lw=1.3,label="water over 0.5 km deep")],loc="upper right",borderaxespad=0)
    a=ax[1,0]; a.bar(m.month,m.leave*100,width=.68,color=OBS); a.set_xticks(range(1,13),"J F M A M J J A S O N D".split()); a.grid(axis="y"); pc(a); a.tick_params(axis="x",length=0); a.set_xlabel("Month"); panel(a,"c","Resting icebergs recorded as departing within 30 days")
    a=ax[1,1]; a.vert=False; W=[("Departed, rest over 90 days",(21,41,37,65),(20,47,30,57)),("Departed, shorter rest",(34,47,56,89),(35,51,52,84)),("Stayed",(69,69,None,None),(73,75,None,None))]
    for y,(l,q1,q2) in enumerate(W):
        for (k,n,lo,hi),dy,fc in ((q1,-.14,None),(q2,.16,"white")):
            v=100*k/n
            if lo is None: a.plot(v,y+dy,"o",ms=5,color=OBS,mfc=fc or OBS,mec=OBS if fc else "white",mew=1.1 if fc else .7,zorder=5,clip_on=False)
            else: ebar(a,y+dy,v,lo,hi,OBS,"o",fc)
            a.text(103,y+dy,f"{k}/{n}",fontsize=6.5,color=SEC,va="center",clip_on=False)
    a.set_yticks(range(3),["Departure after\n≥90 days at rest","Departure after\nshorter rest","Stay"]); a.set_ylim(2.5,-.5); a.set_xlim(0,100); a.grid(axis="x"); pc(a,"x"); a.spines["left"].set_visible(False); a.tick_params(axis="y",length=0,labelcolor=INK); a.set_xlabel("Confirmed on radar images"); a.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=5,mec="white",lw=1.3,label="AI model"),Line2D([],[],marker="o",color=OBS,ms=5,mfc="white",lw=1.3,label="author")],loc="lower left",borderaxespad=0); p=a.get_position(); a.set_position([p.x0+.075,p.y0,p.width-.115,p.height]); a2=fig.add_axes([p.x0,p.y0,p.width,p.height],frameon=False); a2.set_xticks([]); a2.set_yticks([]); a2.set_zorder(-1); panel(a2,"d","Recorded events confirmed by radar"); save(fig,D+"fig4")

NAME={"isobath":"Depth contours","isobath seasons":"Seasons of the contour push","shallow friction":"Friction in shallow water","speed classes":"Slow and fast icebergs","sea-ice drift":"Sea-ice drift","quadratic drag":"Quadratic drag","clean days":"Fit without stopped days","drifter current in map":"Drifter current in the map","map strength by depth":"Seasonal map near the coast","East seasons":"Seasons of East Antarctica","stop rules":"Calibrated stopping rates","slow month":"Slow month after departing","offshore pushes":"Stronger noise offshore","weak pushes across slope":"Weaker noise across slope"}
def blindtest():                                    # fig 5: what the script kept, one forecast, and the one-time test
    L_=json.load(open(B+"blind/chosen.json"))["log"]; kept={x["step"]:x["kept"] for x in L_ if "kept" in x}; S=[]
    for x in L_:
        if "mv" in x and (x["step"]!="map strength by depth" or x["v"]==["deepseas=shal"]): S.append((NAME[x["step"]],*x["mv"],x["step"] in kept))
    assert len(S)==14 and sum(s[3] for s in S)==9; H_=7.55; fig=plt.figure(figsize=(TWO,H_)); a=fig.add_axes([.215,.5624,.285,.4025]); a.vert=False; S.sort(key=lambda s:not s[3]); Y=[1+i+(0 if s[3] else 1.35) for i,s in enumerate(S)]
    for y,(l,d3,d9,k) in zip(Y,S):
        for v,mk,dy in ((d3,"o",-.19),(d9,"s",.19)): a.plot([0,v],[y+dy]*2,color=MOD if k else CTL,lw=1.1,alpha=.55,zorder=2); a.plot(v,y+dy,mk,ms=4.3 if mk=="o" else 4,color=MOD if k else "white",mec="white" if k else CTL,mew=.5 if k else 1,zorder=4)
    a.set_yticks(Y,[s[0] for s in S]); a.set_ylim(15.95,-.35); [a.text(-.03,y,t,transform=a.get_yaxis_transform(),ha="right",va="center",fontsize=7.4,fontweight="bold",color=c) for y,t,c in ((.1,"Kept",MOD),(10.45,"Rejected",CTL))]; a.axhline(9.95,color=RULE,lw=.6,zorder=0); a.set_xlim(-13.6,3.6); a.axvline(0,color=INK,lw=.8,zorder=0); a.grid(axis="x"); pc(a,"x"); a.spines["left"].set_visible(False); a.tick_params(axis="y",length=0,labelcolor=INK,labelsize=6.8); a.set_xlabel("Change in energy score, 2010–2019")
    a.legend(handles=[Line2D([],[],marker="o",ls="",color=INK,ms=4.6,label="30 days"),Line2D([],[],marker="s",ls="",color=INK,ms=4.2,label="90 days")],loc="lower left",borderaxespad=.2,fontsize=6.5); a2=fig.add_axes([.01,.5624,.48,.4025],frameon=False); a2.set_xticks([]); a2.set_yticks([]); panel(a2,"a","Additions tried on data up to 2019")
    z=np.load(B+"blind_test/detail_x_G_G_m_final_d90.npz",allow_pickle=True); cl,x0,xe,day=z["cl"].astype(float),z["x0"].astype(float),z["xe"].astype(float),z["day0"].astype(int); mu=cl.mean(1); miss=np.hypot(*(mu-xe).T); mv=z["gpast"].astype(int)==0; go=np.hypot(*(xe-x0).T); med,mg=np.median(miss[mv]),np.median(go[mv]); seg=z["seg"].astype(str); k=np.flatnonzero(mv&np.char.startswith(np.char.lower(seg),"d28")); i=k[np.argmin(abs(np.log(miss[k]/med))+abs(np.log(np.maximum(go[k],1)/mg)))]
    V_=np.cov(cl[i].T); w,v=np.linalg.eigh(V_); d2=np.einsum("ni,ij,nj->n",cl[i]-mu[i],np.linalg.inv(V_),cl[i]-mu[i]); r=np.sqrt(np.percentile(d2,90)); print("EXAMPLE",seg[i],dates(day[i]),"miss",miss[i].round(),"median",med.round(),"moved",go[i].round(),"median",mg.round(),"starts",len(k),"paths",cl.shape[1])
    c=cl[i]; g=f[f.seg.str.startswith("d28/ascat#")&(f.day>=day[i]-30)&(f.day<=day[i]+90)]; p,q=g[g.day<=day[i]],g[g.day>=day[i]]; an=np.linspace(0,6.283,60); el=mu[i]+r*np.c_[np.cos(an),np.sin(an)]*np.sqrt(w)@v.T; pts=np.r_[c[np.sqrt(d2)<=1.6*r],el,q[["x","y"]].values,p[["x","y"]].values]; C=(pts.min(0)+pts.max(0))/2; W=np.ptp(pts,0).max()/2*1.08
    b=fig.add_axes([.55,.9648-.445*TWO/H_*.94,.445,.445*TWO/H_*.94]); base(b,(C[0]-W/.94,C[0]+W/.94),(C[1]-W,C[1]+W)); b.plot(*c.T,"o",ms=2.6,color=MOD,alpha=.75,mew=0,zorder=3); b.add_patch(Ellipse(mu[i],2*r*np.sqrt(w[1]),2*r*np.sqrt(w[0]),angle=np.degrees(np.arctan2(v[1,1],v[0,1])),fill=False,ec=MOD,lw=1.7,zorder=4)); b.plot(p.x,p.y,color="white",lw=2.6,zorder=4.5); b.plot(p.x,p.y,color=OBS,lw=1.1,ls=(0,(2,1.2)),zorder=5); b.plot(q.x,q.y,color="white",lw=3,zorder=4.5); b.plot(q.x,q.y,color=OBS,lw=1.6,zorder=5); b.plot(*x0[i],"o",ms=5.5,mfc="white",mec=OBS,mew=1.3,zorder=6); b.plot(*xe[i],"o",ms=6,color=OBS,mec="white",mew=.8,zorder=6)
    b.plot([C[0]-W*.98,C[0]-W*.98+100],[C[1]-W*.92]*2,color=INK,lw=1.6,zorder=7); b.text(C[0]-W*.98+50,C[1]-W*.89,"100 km",ha="center",va="bottom",fontsize=6.5,path_effects=HALO,zorder=7); panel(b,"b",f"D28, 90 days from {dates(day[i]):%d %B %Y}".replace(" 0"," "))
    b.legend(handles=[Line2D([],[],color=OBS,lw=1.6,label="observed"),Line2D([],[],marker="o",ls="",color=MOD,ms=3,label=f"{cl.shape[1]} simulated ends"),Line2D([],[],color=MOD,lw=1.7,label="90% of them")],loc="upper center",bbox_to_anchor=(.5,-.005),ncol=3,columnspacing=1.2,handletextpad=.5)
    o=pd.read_csv(B+"blind/final.csv")
    for x_,h,pl in ((.215,30,"c"),(.62,90,"d")):
        a=fig.add_axes([x_,.305,.365,.139]); s=o[(o.H==h)&(o.group=="moving")].set_index("model")["energy"]; top=s["stays put"]*1.17
        for y,(n,c,al) in enumerate((("stays put",CTL,1),("analogues",CTL,1),("trees",CTL,1),("blind model",MOD,1),("half blind, half trees",MOD,.5))): a.barh(y,s[n],height=.66,color=c,alpha=al); a.text(s[n]+top*.015,y,f"{s[n]:.0f} km",va="center",fontsize=6.8,color=INK)
        a.set_yticks(range(5),["No motion","Analogues","Boosted trees","Model","Model and trees, half each"] if h==30 else [""]*5); a.set_ylim(4.5,-.5); a.set_xlim(0,top); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.tick_params(axis="y",length=0,labelcolor=INK,labelsize=6.8); a2=fig.add_axes([.01 if h==30 else x_,.305,.4,.139],frameon=False); a2.set_xticks([]); a2.set_yticks([]); panel(a2,pl,f"Error score, {h} days ahead")
    for x_,h,pl in ((.215,30,"e"),(.62,90,"f")):
        a=fig.add_axes([x_,.0586,.365,.168]); a.vert=False
        for y,(n,l) in enumerate((("analogues","Analogues"),("trees","Boosted trees"),("half blind, half trees","Model and trees, half each"))):
            for gr,dy,fc in (("moving",-.15,None),("moving, new families",.17,"white")): t=o[(o.H==h)&(o.group==gr)&(o.model==n)].iloc[0]; ebar(a,y+dy,t.blind_minus,t.lo,t.hi,MOD,"o",fc)
        a.set_yticks(range(3),["Analogues","Boosted trees","Model and trees,\nhalf each"] if h==30 else [""]*3); a.set_ylim(2.6,-.6); a.axvline(0,color=INK,lw=.8,zorder=0); a.grid(axis="x"); a.spines["left"].set_visible(False); a.tick_params(axis="y",length=0,labelcolor=INK); a.set_xlabel("Score of the model minus that of the other forecast (km)"); a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_:f"{v:.0f}".replace("-","−"))); a2=fig.add_axes([.01 if h==30 else x_,.0586,.4,.168],frameon=False); a2.set_xticks([]); a2.set_yticks([]); panel(a2,pl,f"Difference, {h} days ahead")
        if h==30: a.legend(handles=[Line2D([],[],marker="o",color=MOD,ms=5,mec="white",lw=1.3,label="all icebergs"),Line2D([],[],marker="o",color=MOD,ms=5,mfc="white",lw=1.3,label="families new since 2020")],loc="lower left",borderaxespad=.1,bbox_to_anchor=(-.02,-.02),fontsize=6.5)
    save(fig,D+"fig5")
import matplotlib.ticker
for fn in (tracks,seabed,packice3,packice_all,stops,blindtest):
    if pick and fn.__name__ not in pick: continue
    try: fn(); print("ok",fn.__name__)
    except Exception:
        import traceback; traceback.print_exc()
