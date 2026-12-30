"""Figure 1 with the covariate model wc: all eight usable forecasts of D32 (moving start, end known), overlapping ones included. Saved simulations, nothing is run here."""
PV="C:/Users/miche/iceberg-drift/paper/v3/"
SRC_=open(PV+"fig_open_d32.py",encoding="utf-8").read(); exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0]); C_=SRC_.split("z=np.load",1)[1].split("exec(open(")[0]; assert ">=last+90" in C_; exec("z=np.load"+C_.replace(">=last+90",">last").replace("blind_test/detail_x_G_G_m_final_d90","cov_test/detail_x_G_G_m_final_wc_d90")); exec(open(PV+"figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.stats import gaussian_kde
G_=f[f.seg.str.startswith("d32/ascat")].sort_values("day"); miss=np.hypot(*(np.median(CLD,1)-XE).T); DKO="#b34a00"
X=(-2750,2950); Y=(-60,2720); w=TWO-.07; h=w*(Y[1]-Y[0])/(X[1]-X[0]); H_=h+.56; fig=plt.figure(figsize=(TWO,H_))
def panel(x): a=fig.add_axes([x,.52/H_,w/TWO,h/H_]); base(a,X,Y); a.add_patch(plt.Rectangle((X[0],Y[0]),X[1]-X[0],Y[1]-Y[0],fc="white",ec="none",alpha=.45,zorder=.9)); a.text(650,620,"ANTARCTICA",ha="center",color=SEC,style="italic",fontsize=11); return a
import os; PALN=os.environ.get("BLOBS","colours")      # plain, shades or colours; colours from the Okabe-Ito, Tol, Petroff and Kelly sets, chosen to be far apart
PAL={"plain":[(MOD,OBS)],"shades":[("#ff7f0e","#c65a00"),("#f2b705","#946c00"),("#e0452b","#b02a14")],"colours":[("#EE7733","#bc5e28"),("#EE3377","#cf2c68"),("#CC79A7","#a56287"),("#93AA00","#748600"),("#832DB6","#832db6"),("#33BBEE","#268ab0"),("#FFA90E","#af740a"),("#117733","#117733")]}[PALN]
def band(a,c,ls="-",MOD=MOD):
    p0,p1=c.min(0)-300,c.max(0)+300; gx=np.linspace(p0[0],p1[0],180); gy=np.linspace(p0[1],p1[1],180); GX,GY=np.meshgrid(gx,gy); kd=gaussian_kde(c.T,.32); lv=np.percentile(kd(c.T),10); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape); a.contourf(gx,gy,Z,[lv,Z.max()*1.01],colors=[MOD],alpha=.42 if PALN=="colours" else .3,zorder=.95); a.contour(gx,gy,Z,[lv],colors=[INK if ls!="-" else MOD],linewidths=1.1 if ls!="-" else .9,linestyles=[ls],zorder=.97 if ls!="-" else .96); return lambda p:kd(p[:,None])[0]>=lv
def track(a,x,y,t): b=np.flatnonzero(np.diff(t)>5)+1; a.plot(x,y,color=OBS,lw=.6,ls=(0,(1,1.2)),zorder=4); a.plot(np.insert(x,b,np.nan),np.insert(y,b,np.nan),color=OBS,lw=.9,zorder=5)
OFF={1:(115,10),2:(120,0),3:(20,-105),4:(-10,125),5:(105,-75),6:(110,-45),7:(-85,70),8:(-90,55)}      # where each number sits beside its dot, km
def num(a,p,n,col,mk,ms,k=1.,tc=None): a.plot(*p,mk,ms=4.2,color=col,mec="white",mew=.5,zorder=9); a.text(p[0]+k*OFF[n][0],p[1]+k*OFF[n][1],str(n),ha="center",va="center_baseline",fontsize=9,fontweight="bold",color=tc or col,path_effects=HALO,zorder=9.2)
a=panel(.005); q=G_[(G_.day>=DS[0])&(G_.day<=DS[-1]+90)]; track(a,q.x.values.astype(float),q.y.values.astype(float),q.day.values)
PB=R+"out/forces/cov_test/detail_x_G_G_m_paths_wc_d90"; WM=[np.load(PB+("" if v==90 else f"_h{v}")+".npz",allow_pickle=True) for v in range(10,91,10)]; WM=[(u["x0"].astype(float),u["day0"].astype(float),np.median(u["cl"].astype(float),1)) for u in WM]; ina=0
for n in range(len(XS)):
    ina+=band(a,CLD[n],MOD=PAL[n%len(PAL)][0])(XE[n]); m_=[wm[v[0]] for wx,wd,wm in WM for v in [np.flatnonzero((np.hypot(*(wx-XS[n]).T)<.5)&(np.abs(wd-z["day0"][i[n]])<.5))] if len(v)==1]; a.plot(*np.array([XS[n]]+m_).T,color=DKO,lw=.8,zorder=6); a.plot(*np.median(CLD[n],0),"D",ms=3,color=DKO,mec="white",mew=.4,zorder=8)
    a.plot(*XS[n],"o",ms=2.6,mfc="white",mec=OBS,mew=.7,zorder=7); num(a,XE[n],n+1,OBS,"o",10,tc=PAL[n%len(PAL)][1])
a.plot(*XS[0],"o",ms=5,mfc="white",mec=OBS,mew=1.3,zorder=8)

def lab(t,p,dx,dy,ha="center"): a.annotate(t,p,xytext=(p[0]+dx,p[1]+dy),ha=ha,va="center",fontsize=8,color=INK,linespacing=1.25,path_effects=HALO,zorder=12,arrowprops=dict(arrowstyle="-",color=INK,lw=.7,shrinkA=2,shrinkB=6))
OUT=int(np.argmax(miss)); mo=lambda t:f"{dates(t):%B %Y}"
lab("Start\n"+mo(DS[0]),XS[0],-560,-150); lab(f"After 90 days: real iceberg\n{miss[0]:.0f} km from the forecast",XE[0],-820,60); lab("End\n"+mo(DS[-1]+90),XE[-1],-120,430)
a.text(-1330,1090,"Weddell Sea",ha="center",va="center",fontsize=8,color="#5b87a5",style="italic",path_effects=HALO,zorder=10)
a.plot([X[0]+130,X[0]+630],[Y[0]+110]*2,color=INK,lw=1.6,zorder=12); a.text(X[0]+380,Y[0]+140,"500 km",ha="center",va="bottom",fontsize=7.5,path_effects=HALO,zorder=12)
print("inside",ina,"of",len(XS),"miss",miss.round(),"moved",np.hypot(*(XE-XS).T).round())
fig.legend(handles=[Line2D([],[],lw=0,marker="o",ms=4,mfc="white",mec=OBS,label="forecast starts at the real position"),Line2D([],[],color=OBS,lw=1.2,marker="o",ms=4.5,mec="white",label="real iceberg, numbered 90 days later"),
    Line2D([],[],color=DKO,lw=1.2,marker="D",ms=4,mec="white",label="forecast: median of 300 simulations"),plt.Rectangle((0,0),1,1,fc="#ffc58f" if PALN!="colours" else "#dddddd",ec=MOD if PALN!="colours" else SEC,label="90% of the simulations end here"+("" if PALN=="plain" else ",\ncoloured like its number")),Line2D([],[],color=OBS,lw=1,ls=(0,(1,1.2)),label="no satellite data")],loc="lower center",bbox_to_anchor=(.5,-.012),ncol=3,columnspacing=1.6,handletextpad=.6,labelspacing=.55,fontsize=7.5)
print([(n+1,str(dates(DS[n]))[:10],round(miss[n])) for n in range(len(XS))]); save(fig,D+("fig1_all8_mockup" if PALN=="plain" else "fig1_wc_"+PALN))
