"""Mockup, Figure 1: the same model near and far. a: D32, a new 90-day forecast every 90 days or more. b: B39, released once and never corrected. Saved simulations, nothing is run here."""
PV="C:/Users/miche/iceberg-drift/paper/v3/"
exec(open(PV+"fig_to_the_end.py",encoding="utf-8").read().split("pdf=PdfPages(")[0])
r=[n for n in range(len(sg)) if sg[n].lower().startswith("b39/")]; assert len(r)==1; r=r[0]
g=TR[sg[r]]; g=g[(g.day>=d0[r])&(g.day<=d0[r]+LEN[r])]
HB=[min(Lh,key=lambda h:abs(h-365.25*q)) for q in range(1,int(LEN[r]/365.25+.02)+1)]; HB=[h for h in HB if h<LAST[r]-60]+[LAST[r]]
B39=dict(x=g.x.values.astype(float),y=g.y.values.astype(float),t=g.day.values,x0=P[r,0,0].copy(),mid=mid[r].copy(),HB=HB,cl=[P[r,1+Lh.index(h)].copy() for h in HB],md=[mid[r][1+Lh.index(h)].copy() for h in HB],d0=d0[r],len=LEN[r],miss=mm[r],go=mv_[r])
SRC_=open(PV+"fig_open_d32.py",encoding="utf-8").read(); exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0]); exec("z=np.load"+SRC_.split("z=np.load",1)[1].split("exec(open(")[0]); exec(open(PV+"figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
G_=f[f.seg.str.startswith("d32/ascat")].sort_values("day"); miss=np.hypot(*(np.median(CLD,1)-XE).T); DKO="#b34a00"
X=(-2850,2950); top=max(B39["y"].max(),max(np.percentile(c[:,1],97) for c in B39["cl"]))+150; Y=(-2300,max(top,2950)); w=3.5; h=w*(Y[1]-Y[0])/(X[1]-X[0]); H_=h+.72; fig=plt.figure(figsize=(TWO,H_)); xb=(TWO-w-.03)/TWO; print("window",X,Y,"b39 x",B39["x"].min().round(),B39["x"].max().round())
def panel(x): a=fig.add_axes([x,.40/H_,w/TWO,h/H_]); base(a,X,Y); a.add_patch(plt.Rectangle((X[0],Y[0]),X[1]-X[0],Y[1]-Y[0],fc="white",ec="none",alpha=.45,zorder=.9)); a.text(700,-100,"ANTARCTICA",ha="center",color=SEC,style="italic",fontsize=8.5); return a
def band(a,c):
    p0,p1=c.min(0)-300,c.max(0)+300; gx=np.linspace(p0[0],p1[0],180); gy=np.linspace(p0[1],p1[1],180); GX,GY=np.meshgrid(gx,gy); kd=gaussian_kde(c.T,.32); lv=np.percentile(kd(c.T),10); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape); a.contourf(gx,gy,Z,[lv,Z.max()*1.01],colors=[MOD],alpha=.3,zorder=.95); a.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=.9,zorder=.96); return lambda p:kd(p[:,None])[0]>=lv
def track(a,x,y,t): b=np.flatnonzero(np.diff(t)>5)+1; a.plot(x,y,color=OBS,lw=.45,ls=(0,(1,1.2)),zorder=4); a.plot(np.insert(x,b,np.nan),np.insert(y,b,np.nan),color=OBS,lw=.9,zorder=5)
def num(a,p,n,col,mk,ms): a.plot(*p,mk,ms=ms,color=col,mec="white",mew=.7,zorder=9 if mk=="o" else 8); a.text(*p,str(n),ha="center",va="center_baseline",fontsize=5.1,fontweight="bold",color="white",zorder=9.1 if mk=="o" else 8.1)
a=panel(.005); q=G_[(G_.day>=DS[0])&(G_.day<=DS[-1]+90)]; track(a,q.x.values.astype(float),q.y.values.astype(float),q.day.values)
PB=R+"out/forces/blind_test/detail_x_G_G_m_paths_d90"; WM=[np.load(PB+("" if v==90 else f"_h{v}")+".npz",allow_pickle=True) for v in range(10,91,10)]; WM=[(u["x0"].astype(float),u["day0"].astype(float),np.median(u["cl"].astype(float),1)) for u in WM]; ina=0
for n in range(len(XS)):
    ina+=band(a,CLD[n])(XE[n]); m_=[wm[v[0]] for wx,wd,wm in WM for v in [np.flatnonzero((np.hypot(*(wx-XS[n]).T)<.5)&(np.abs(wd-z["day0"][i[n]])<.5))] if len(v)==1]; a.plot(*np.array([XS[n]]+m_).T,color=DKO,lw=.8,zorder=6)
    a.plot(*XS[n],"o",ms=3.2,mfc="white",mec=OBS,mew=.8,zorder=7); num(a,XE[n],n+1,OBS,"o",7.2)
a.plot(*XS[0],"o",ms=5.5,mfc="white",mec=OBS,mew=1.3,zorder=8)
b=panel(xb); track(b,B39["x"],B39["y"],B39["t"]); b.plot(*B39["mid"].T,color=DKO,lw=.8,zorder=6); inb=[]
for n,(v,c,m_) in enumerate(zip(B39["HB"],B39["cl"],B39["md"])):
    isin_=band(b,c); num(b,m_,n+1,DKO,"D",7); s=np.argmin(abs(B39["t"]-B39["d0"]-v)); gap=abs(B39["t"][s]-B39["d0"]-v); p=np.array([B39["x"][s],B39["y"][s]])
    if gap<=10: num(b,p,n+1,OBS,"o",7.2); inb.append(bool(isin_(p)))
    print("B39 mark",n+1,"day",v,"real gap",gap,"miss",np.hypot(*(p-m_)).round())
b.plot(*B39["x0"],"o",ms=5.5,mfc="white",mec=OBS,mew=1.3,zorder=8.5)
b.plot([X[0]+150,X[0]+1150],[Y[0]+130]*2,color=INK,lw=1.4,zorder=12); b.text(X[0]+650,Y[0]+170,"1,000 km",ha="center",va="bottom",fontsize=6.3,path_effects=HALO,zorder=12)
print("D32 inside",ina,"of",len(XS),"miss",miss.round(),"| B39 inside",inb,"end miss",round(B39["miss"]),"moved",round(B39["go"]),"years",round(B39["len"]/365.25,1),dates(B39["d0"]),dates(B39["d0"]+B39["len"]))
for x,l,t in ((.005,"a","D32: a new forecast for each 90 days"),(xb,"b",f"B39: one forecast for {B39['len']/365.25:.1f} years")): fig.text(x,(h+.47)/H_,l,fontweight="bold",fontsize=9); fig.text(x+.025,(h+.47)/H_,t,fontsize=8.5)
fig.legend(handles=[Line2D([],[],color=OBS,lw=1.1,marker="o",ms=5,label="real track (dotted: no data)"),Line2D([],[],color=DKO,lw=1,marker="D",ms=4.5,label="simulated"),plt.Rectangle((0,0),1,1,fc="#ffc58f",ec=MOD,label="90% of simulations are here")],loc="lower center",bbox_to_anchor=(.5,-.005),ncol=3,columnspacing=2)
save(fig,D+"fig1_pair_mockup")
