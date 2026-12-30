"""Figure 1, two colours: areas that hold the real position and areas that miss it, with the covariate model wc: all eight usable forecasts of D32 (moving start, end known), overlapping ones included. Saved simulations, nothing is run here."""
PV="C:/Users/miche/iceberg-drift/paper/v3/"
SRC_=open(PV+"fig_open_d32.py",encoding="utf-8").read(); exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0]); C_=SRC_.split("z=np.load",1)[1].split("exec(open(")[0]; assert ">=last+90" in C_; exec("z=np.load"+C_.replace(">=last+90",">last").replace("blind_test/detail_x_G_G_m_final_d90","cov_test/detail_x_G_G_m_final_wc_d90")); exec(open(PV+"figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.stats import gaussian_kde
G_=f[f.seg.str.startswith("d32/ascat")].sort_values("day"); miss=np.hypot(*(np.median(CLD,1)-XE).T); DKO="#b34a00"
X=(-2750,2950); Y=(-60,2720); w=TWO-.07; h=w*(Y[1]-Y[0])/(X[1]-X[0]); H_=h+.56; fig=plt.figure(figsize=(TWO,H_))
def panel(x): a=fig.add_axes([x,.52/H_,w/TWO,h/H_]); base(a,X,Y); a.add_patch(plt.Rectangle((X[0],Y[0]),X[1]-X[0],Y[1]-Y[0],fc="white",ec="none",alpha=.45,zorder=.9)); a.text(650,620,"ANTARCTICA",ha="center",color=SEC,style="italic",fontsize=11); return a
HIT,BAD="#f5a04c","#c2378c"      # area that holds the real position / that misses it
def area(a,c,p):
    p0,p1=c.min(0)-300,c.max(0)+300; gx=np.linspace(p0[0],p1[0],180); gy=np.linspace(p0[1],p1[1],180); GX,GY=np.meshgrid(gx,gy); kd=gaussian_kde(c.T,.32); lv=np.percentile(kd(c.T),10); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape); ok=kd(p[:,None])[0]>=lv; col=HIT if ok else BAD
    a.contourf(gx,gy,Z,[lv,Z.max()*1.01],colors=[col],alpha=.33,zorder=.95); a.contour(gx,gy,Z,[lv],colors=[col],linewidths=1,zorder=.96); return ok
def track(a,x,y,t): b=np.flatnonzero(np.diff(t)>5)+1; a.plot(x,y,color=OBS,lw=.8,ls=(0,(1,1.2)),zorder=4); a.plot(np.insert(x,b,np.nan),np.insert(y,b,np.nan),color=OBS,lw=1.5,zorder=5)
OFF=[(225,10),(185,-15),(40,-125),(-60,190),(165,-115),(190,-85),(-20,155),(-225,0)]      # where each miss is written beside its dot, km
a=panel(.005); q=G_[(G_.day>=DS[0])&(G_.day<=DS[-1]+90)]; track(a,q.x.values.astype(float),q.y.values.astype(float),q.day.values); ok=[]
for n in range(len(XS)):
    ok.append(bool(area(a,CLD[n],XE[n]))); m=np.median(CLD[n],0); a.plot([XE[n][0],m[0]],[XE[n][1],m[1]],color=INK,lw=.8,zorder=6); a.plot(*m,"D",ms=4,color=DKO,mec="white",mew=.5,zorder=8); a.plot(*XE[n],"o",ms=5,color=OBS,mec="white",mew=.6,zorder=9)
    a.text(XE[n][0]+OFF[n][0],XE[n][1]+OFF[n][1],f"{miss[n]:.0f} km",ha="center",va="center",fontsize=8,fontweight="bold",color=INK if ok[-1] else "#a3246f",path_effects=HALO,zorder=11)
a.plot(*XS[0],"o",ms=6,mfc="white",mec=OBS,mew=1.5,zorder=9); mo=lambda t:f"{dates(t):%B %Y}"
def lab(t,p,dx,dy): a.annotate(t,p,xytext=(p[0]+dx,p[1]+dy),ha="center",va="center",fontsize=8,color=INK,linespacing=1.25,path_effects=HALO,zorder=12,arrowprops=dict(arrowstyle="-",color=INK,lw=.7,shrinkA=2,shrinkB=6))
lab("Start\n"+mo(DS[0]),XS[0],-560,-150); lab("End\n"+mo(DS[-1]+90),XE[-1],-120,430)
a.text(-1330,1090,"Weddell Sea",ha="center",va="center",fontsize=8,color="#5b87a5",style="italic",path_effects=HALO,zorder=10)
a.plot([X[0]+130,X[0]+630],[Y[0]+110]*2,color=INK,lw=1.6,zorder=12); a.text(X[0]+380,Y[0]+140,"500 km",ha="center",va="bottom",fontsize=7.5,path_effects=HALO,zorder=12)
sq=lambda c,l:plt.Rectangle((0,0),1,1,fc=matplotlib.colors.to_rgba(c,.33),ec=c,label=l)
fig.legend(handles=[Line2D([],[],color=OBS,lw=1.5,marker="o",ms=5,mec="white",label="real iceberg, dot after each 90 days"),Line2D([],[],lw=0,marker="D",ms=4.5,color=DKO,mec="white",label="90-day forecast (median) and its miss"),
    sq(HIT,"90% of simulations: holds the iceberg"),sq(BAD,"90% of simulations: misses it")],loc="lower center",bbox_to_anchor=(.5,-.012),ncol=2,columnspacing=2.2,handletextpad=.6,labelspacing=.55,fontsize=7.8)
print("inside",ok,"miss",miss.round(),"starts",[str(dates(t))[:10] for t in DS],"moved",np.hypot(*(XE-XS).T).round()); save(fig,D+"fig1_two_colours")
