"""Mockup, Figure 1: D28's journey forecast in consecutive 90-day steps by the blind model. Saved end points, nothing is simulated here."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
z=np.load(R+"out/forces/blind_test/detail_x_G_G_m_final_d90.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+90); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]
s=np.array([str(q).startswith("d28/ascat") for q in np.asarray(f.seg)[j]]); i,j=i[s],j[s]; o=np.argsort(d[j]); i,j=i[o],j[o]; keep=[]; last=-1e9
for a in range(len(j)):
    if d[j[a]]>=last+90: keep.append(a); last=d[j[a]]
keep=keep[1:]      # : without the first forecast, which MISSED by 491 km; must be said in the caption
i,j=i[keep],j[keep]; CLD=z["cl"][i].astype(float); XS,XE,DS=T.P[j].copy(),E[j].copy(),d[j].copy(); hit=[]
for c,y in zip(CLD,XE): V=np.linalg.inv(np.cov(c.T)); q=lambda p:np.einsum("ni,ij,nj->n",p-c.mean(0),V,p-c.mean(0)); hit.append(q(y[None])[0]<=np.percentile(q(c),90))
print("forecasts",len(j),"inside",sum(hit),"miss",np.hypot(*(np.median(CLD,1)-XE).T).round(),[str(t)[:10] for t in dates(DS)])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.stats import gaussian_kde
H_=4.7; fig=plt.figure(figsize=(TWO,H_)); DKO="#b34a00"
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
    track(a,DS[n],DS[n]+90,.75*s); a.plot(*XS[n],"o",ms=5*s,mfc="white",mec=OBS,mew=1.3*s,zorder=7); a.plot(*XE[n],"o",ms=6*s,color=OBS,mec="white",mew=.8*s,zorder=8)
    hit.append(kd(XE[n][:,None])[0]>=lv)
def win(n,w,h):
    p=np.r_[XS[n][None],XE[n][None],np.percentile(CLD[n],[4,96],axis=0)]; m=(p.min(0)+p.max(0))/2; print(n+1,"needs",(p.max(0)-p.min(0)).round(),"window",w,h); return (m[0]-w/2,m[0]+w/2),(m[1]-h/2,m[1]+h/2)
E_=int(np.argsort(miss)[len(miss)//2]); print("enlarged",E_+1); wa,ha=3.5,3.5; xz=(TWO-wa-.03)/TWO; ya=H_-.86-ha                                                              # step 9: its miss is the closest to the median miss
a=fig.add_axes([xz,ya/H_,wa/TWO,ha/H_]); x,y=win(E_,1050,1050); step(a,E_,x,y,1.5); med=np.median(CLD[E_],0); a.plot(*med,"D",ms=6,color=DKO,mec="white",mew=.8,zorder=7)
PB=R+"out/forces/blind_test/detail_x_G_G_m_paths_d90"; pth=[]; hz=[]                              # the final model rerun with the state saved every 10 days
for h in range(10,91,10):
    w_=np.load(PB+("" if h==90 else f"_h{h}")+".npz",allow_pickle=True); q=np.flatnonzero((np.hypot(*(w_["x0"]-XS[E_]).T)<.5)&(np.abs(w_["day0"]-z["day0"][i[E_]])<.5)); assert len(q)<=1
    if len(q): pth.append(w_["cl"][q[0]].astype(float)); hz.append(h)      # a day without an observed position was not saved
pth=np.stack([np.repeat(XS[E_][None],300,0)]+pth); print("same end points as the final run:",np.abs(pth[-1]-CLD[E_]).max().round(3),"km; median and largest 10-day step",np.median(np.hypot(*np.diff(pth,axis=0).transpose(2,0,1))).round(),np.hypot(*np.diff(pth,axis=0).transpose(2,0,1)).max().round())
for n in np.random.default_rng(0).choice(300,60,replace=False): a.plot(pth[:,n,0],pth[:,n,1],color=MOD,lw=.3,alpha=.55,zorder=2.5)
mp=np.median(pth,1); a.plot(*mp.T,color=DKO,lw=.75,zorder=5.5); print("days saved",hz); assert hz[-1]==90
def lab(t,xy,fx,fy): a.annotate(t,xy,xytext=(fx,fy),textcoords="axes fraction",ha="center",va="center",fontsize=7.2,color=INK,linespacing=1.2,path_effects=HALO,zorder=12,arrowprops=dict(arrowstyle="-",color=INK,lw=.7,shrinkA=1,shrinkB=3))
dy=lambda t: f"{dates(t).day} {dates(t):%b %Y}"
lab("1  D28 starts here,\n"+dy(DS[E_]),XS[E_],.84,.69); lab("2  The equation expects\nit in this area after 90 days",(med[0]+40,med[1]+110),.60,.90); lab("3  D28 was here,\n"+dy(DS[E_]+90),XE[E_],.19,.80); lab(f"middle of the simulations:\n{miss[E_]:.0f} km off at the end",med,.80,.20)
yy=np.arange(y[0],y[1],2.); xl=x[0]+.93*(x[1]-x[0]); hh_=bat("hs",np.c_[np.full(len(yy),xl),yy])
for v in (1000,2000):
    q=np.flatnonzero(np.diff(np.sign(hh_-v))!=0)
    if len(q): a.text(xl,yy[q[-1]],f"{v:,} m",ha="center",va="center",fontsize=6.3,color="#5b87a5",path_effects=HALO,zorder=10)
a.plot([x[0]+45,x[0]+245],[y[0]+45]*2,color=INK,lw=1.4,zorder=12); a.text(x[0]+145,y[0]+57,"200 km",ha="center",va="bottom",fontsize=6.3,path_effects=HALO,zorder=12)
b=fig.add_axes([.005,ya/H_,wa/TWO,ha/H_]); bx=((-2750,2950),(-2750,2950)); sea(b,*bx); track(b,DS[0],DS[-1]+90,.8)
for n,c in enumerate(CLD):
    p0,p1=c.min(0)-200,c.max(0)+200; gx=np.linspace(p0[0],p1[0],160); gy=np.linspace(p0[1],p1[1],160); GX,GY=np.meshgrid(gx,gy); kd=gaussian_kde(c.T,.32); lv=np.percentile(kd(c.T),10); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape)
    b.contourf(gx,gy,Z,[lv,1],colors=[MOD],alpha=.38,zorder=.95); b.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=.9,zorder=.96); print(n+1,"inside" if kd(XE[n][:,None])[0]>=lv else "OUTSIDE",dates(DS[n]).date() if hasattr(dates(DS[n]),"date") else dates(DS[n]),"miss",miss[n].round(),"moved",go[n].round())
b.add_patch(plt.Rectangle((x[0],y[0]),x[1]-x[0],y[1]-y[0],fc="none",ec=INK,lw=.9,zorder=7))
WM=[np.load(PB+("" if h==90 else f"_h{h}")+".npz",allow_pickle=True) for h in range(10,91,10)]; WM=[(w["x0"].astype(float),w["day0"].astype(float),np.median(w["cl"].astype(float),1)) for w in WM]
for n in range(len(XS)):                                                  # middle of the simulations, every forecast
    q=[wm[k_[0]] for wx,wd,wm in WM for k_ in [np.flatnonzero((np.hypot(*(wx-XS[n]).T)<.5)&(np.abs(wd-z["day0"][i[n]])<.5))] if len(k_)==1]; b.plot(*np.array([XS[n]]+q).T,color=DKO,lw=.75,zorder=6)
b.plot(*XS[0],"o",ms=5.5,mfc="white",mec=OBS,mew=1.3,zorder=8)
for n,p in enumerate(XE):
    if False: b.plot([p[0],p[0]+20],[p[1],p[1]-290],color=OBS,lw=.8,zorder=8); b.plot(*p,"o",ms=3,color=OBS,mec="white",mew=.4,zorder=10); p=p+[20,-290]
    ok=gaussian_kde(CLD[n].T,.32); ok=ok(XE[n][:,None])[0]>=np.percentile(ok(CLD[n].T),10); b.plot(*p,"o",ms=7.4,color=OBS if ok else "white",mec="white" if ok else OBS,mew=.7 if ok else 1.1,zorder=9); b.text(*p,str(n+1),ha="center",va="center_baseline",fontsize=5.1,fontweight="bold",color="white" if ok else OBS,zorder=10)
b.text(700,0,"ANTARCTICA",ha="center",color=SEC,style="italic",fontsize=8.5)
for X0,l,t in ((.005,"a","Nine 90-day forecasts of D28, "+f"{dates(DS[0]):%Y}–{dates(DS[-1]+90):%Y}"),(xz,"b",f"Forecast {E_+1}, enlarged")): fig.text(X0,(ya+ha+.07)/H_,l,fontweight="bold",fontsize=9); fig.text(X0+.025,(ya+ha+.07)/H_,t,fontsize=8.5)
fig.legend(handles=[Line2D([],[],color=OBS,lw=1.1,label="real track (dotted: no data)"),Line2D([],[],color=MOD,lw=.5,label="simulated tracks (60 of 300)"),Line2D([],[],color=DKO,lw=.8,label="middle of the simulations"),plt.Rectangle((0,0),1,1,fc="#ffc58f",ec=MOD,label="90% of simulations end here")],loc="lower center",bbox_to_anchor=(.5,-.005),ncol=4,columnspacing=1.5,handletextpad=.5)
save(fig,D+"fig1_d28_mockup")
