"""Mockup, Figure 1: D28's journey forecast in consecutive 90-day steps by the blind model. Saved end points, nothing is simulated here."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
z=np.load(R+"out/forces/blind_test/detail_x_G_G_m_final_d90.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+90); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]
s=np.array([str(q).startswith("d28/ascat") for q in np.asarray(f.seg)[j]]); i,j=i[s],j[s]; o=np.argsort(d[j]); i,j=i[o],j[o]; keep=[]; last=-1e9
for a in range(len(j)):
    if d[j[a]]>=last+90: keep.append(a); last=d[j[a]]
i,j=i[keep],j[keep]; CLD=z["cl"][i].astype(float); XS,XE,DS=T.P[j].copy(),E[j].copy(),d[j].copy(); hit=[]
for c,y in zip(CLD,XE): V=np.linalg.inv(np.cov(c.T)); q=lambda p:np.einsum("ni,ij,nj->n",p-c.mean(0),V,p-c.mean(0)); hit.append(q(y[None])[0]<=np.percentile(q(c),90))
print("forecasts",len(j),"inside",sum(hit),"miss",np.hypot(*(np.median(CLD,1)-XE).T).round(),[str(t)[:10] for t in dates(DS)])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.stats import gaussian_kde
H_=8.13; fig=plt.figure(figsize=(TWO,H_)); DKO="#b34a00"
e=fig.add_axes([.005,1-.56/H_,.99,.54/H_]); e.set_axis_off(); e.set_xlim(0,1); e.set_ylim(0,1); terms=[("change of\nvelocity",.055),("=",.118),("usual\ndrift",.172),("+",.228),("depth\ncontours",.300),("+",.372),("pack\nice",.425),("+",.478),("recent\nmotion",.545),("−",.612),("friction,\nmore in shallows",.715),("+",.822),("random\npushes",.895)]
for t,x in terms: sg=t in "=+−"; e.text(x,.5,t,ha="center",va="center",fontsize=11 if sg else 8.6,color=SEC if sg else INK,fontweight="normal" if sg else "bold",linespacing=1.2)
G_=f[f.seg.str.startswith("d28/ascat")].sort_values("day"); miss=np.hypot(*(np.median(CLD,1)-XE).T); go=np.hypot(*(XE-XS).T); hit=[]
def sea(a,x,y): base(a,x,y); a.add_patch(plt.Rectangle((x[0],y[0]),x[1]-x[0],y[1]-y[0],fc="white",ec="none",alpha=.45,zorder=.9))
def track(a,t0,t1,lw):
    q=G_[(G_.day>=t0)&(G_.day<=t1)]; x,y,dd=q.x.values.astype(float),q.y.values.astype(float),q.day.values; b=np.flatnonzero(np.diff(dd)>5)+1
    a.plot(x,y,color=OBS,lw=lw*.55,ls=(0,(1,1.2)),zorder=4); a.plot(np.insert(x,b,np.nan),np.insert(y,b,np.nan),color=OBS,lw=lw,zorder=5)      # dotted: no data
def step(a,n,x,y,s=1.):
    sea(a,x,y); c=CLD[n]; gx=np.linspace(*x,220); gy=np.linspace(*y,220); GX,GY=np.meshgrid(gx,gy); kd=gaussian_kde(c.T,.32); lv=np.percentile(kd(c.T),10)
    Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape); a.contourf(gx,gy,Z,[lv,1],colors=["#ffc58f"],zorder=.95); a.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=.9*s,zorder=.96)   # under the land: cut at the coast
    track(a,DS[n],DS[n]+90,1.7*s); a.plot(*XS[n],"o",ms=5*s,mfc="white",mec=OBS,mew=1.3*s,zorder=7); a.plot(*XE[n],"o",ms=6*s,color=OBS,mec="white",mew=.8*s,zorder=8)
    hit.append(kd(XE[n][:,None])[0]>=lv)
def win(n,w,h):
    p=np.r_[XS[n][None],XE[n][None],np.percentile(CLD[n],[4,96],axis=0)]; m=(p.min(0)+p.max(0))/2; print(n+1,"needs",(p.max(0)-p.min(0)).round(),"window",w,h); return (m[0]-w/2,m[0]+w/2),(m[1]-h/2,m[1]+h/2)
E_=8; wa,ha=3.5,3.5; xz=(TWO-wa-.03)/TWO; ya=H_-.86-ha                                                              # step 9: its miss is the closest to the median miss
a=fig.add_axes([xz,ya/H_,wa/TWO,ha/H_]); x,y=win(E_,1050,1050); step(a,E_,x,y,1.5); med=np.median(CLD[E_],0); a.plot(*med,"D",ms=6,color=DKO,mec="white",mew=.8,zorder=7)
def lab(t,xy,fx,fy): a.annotate(t,xy,xytext=(fx,fy),textcoords="axes fraction",ha="center",va="center",fontsize=7.2,color=INK,linespacing=1.2,path_effects=HALO,zorder=12,arrowprops=dict(arrowstyle="-",color=INK,lw=.7,shrinkA=1,shrinkB=3))
dy=lambda t: f"{dates(t).day} {dates(t):%b %Y}"
lab("1  D28 starts here,\n"+dy(DS[E_]),XS[E_],.84,.69); lab("2  The equation expects\nit in this area after 90 days",(med[0]+40,med[1]+110),.60,.90); lab("3  D28 was here,\n"+dy(DS[E_]+90),XE[E_],.19,.80); lab(f"middle of the\nforecast: {miss[E_]:.0f} km off",med,.80,.20)
yy=np.arange(y[0],y[1],2.); xl=x[0]+.93*(x[1]-x[0]); hh_=bat("hs",np.c_[np.full(len(yy),xl),yy])
for v in (1000,2000):
    q=np.flatnonzero(np.diff(np.sign(hh_-v))!=0)
    if len(q): a.text(xl,yy[q[-1]],f"{v:,} m",ha="center",va="center",fontsize=6.3,color="#5b87a5",path_effects=HALO,zorder=10)
a.plot([x[0]+45,x[0]+245],[y[0]+45]*2,color=INK,lw=1.4,zorder=12); a.text(x[0]+145,y[0]+57,"200 km",ha="center",va="bottom",fontsize=6.3,path_effects=HALO,zorder=12)
b=fig.add_axes([.005,ya/H_,wa/TWO,ha/H_]); bx=((-2750,2950),(-2750,2950)); sea(b,*bx); track(b,DS[0],DS[-1]+90,1.3)
gx=np.linspace(*x,220); gy=np.linspace(*y,220); GX,GY=np.meshgrid(gx,gy); kd=gaussian_kde(CLD[E_].T,.32); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape); lv=np.percentile(kd(CLD[E_].T),10); b.contourf(gx,gy,Z,[lv,1],colors=["#ffc58f"],zorder=.95); b.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=.9,zorder=.96)
b.add_patch(plt.Rectangle((x[0],y[0]),x[1]-x[0],y[1]-y[0],fc="none",ec=INK,lw=.9,zorder=7))
from matplotlib.patches import ConnectionPatch
for k in (0,1): fig.add_artist(ConnectionPatch((x[1],y[k]),(0,k),"data","axes fraction",axesA=b,axesB=a,color=INK,lw=.6,alpha=.55,zorder=20))
for n,p in enumerate(XS): b.plot(*p,"o",ms=7.4,color=OBS,mec="white",mew=.7,zorder=8); b.text(*p,str(n+1),ha="center",va="center_baseline",fontsize=5.1,fontweight="bold",color="white",zorder=9)
b.text(700,0,"ANTARCTICA",ha="center",color=SEC,style="italic",fontsize=8.5)
for X0,l,t in ((.005,"a",f"Ten forecasts along D28's route, {dates(DS[0]):%Y}–{dates(DS[-1]):%Y}"),(xz,"b","Forecast 9, enlarged")): fig.text(X0,(ya+ha+.07)/H_,l,fontweight="bold",fontsize=9); fig.text(X0+.025,(ya+ha+.07)/H_,t,fontsize=8.5)
s_=1.36; gp=(TWO-.07-5*s_)/4; y0=ya-.42; fig.text(.005,(y0+.03+.06)/H_,"c",fontweight="bold",fontsize=9); fig.text(.03,(y0+.03+.06)/H_,"All ten, same scale: did D28 end in the orange area?",fontsize=8.5)
W_=1500
for n in range(10):
    r,k=divmod(n,5); a=fig.add_axes([(.035+k*(s_+gp))/TWO,(y0-.22-s_-r*(s_+.3))/H_,s_/TWO,s_/H_]); x,y=win(n,W_,W_); step(a,n,x,y)
    ok=hit[-1]; a.set_title(f"{n+1}   "+("yes" if ok else "no"),loc="left",fontsize=7.5,fontweight="bold",pad=2.5,color=INK if ok else DKO); a.set_title(f"{dates(DS[n]):%b %Y}",loc="right",fontsize=6.8,pad=2.5,color=SEC)
    if n==0: a.plot([x[1]-590,x[1]-90],[y[0]+110]*2,color=INK,lw=1.4,zorder=9); a.text(x[1]-340,y[0]+140,"500 km",ha="center",va="bottom",fontsize=6,path_effects=HALO,zorder=9)
print("inside",hit[1:],"moved",go.round(),"miss",miss.round()); save(fig,D+"fig1_steps_mockup")
