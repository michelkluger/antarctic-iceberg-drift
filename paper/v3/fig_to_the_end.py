"""Each iceberg from its release (first moving position from 2020 on) to the end of its data: final blind model, released once, never corrected. Real journeys of 1,000 km or more, longest first; those the model kept near the release come last. Paths: end_starts.py, experiments_long.py."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.stats import gaussian_kde
from matplotlib.backends.backend_pdf import PdfPages
B_=R+"out/forces/blind_test/"; DKO="#b34a00"; q_=pd.read_parquet(B_+"fixes.parquet",columns=["seg","day","x","y","family"]); q_["seg"]=q_.seg.astype(str); TR={s:g.sort_values("day") for s,g in q_.groupby("seg")}
e_=np.load(B_+"end_starts.npz",allow_pickle=True); L=np.load(B_+"long_G_m_end.npz"); sg=np.array([str(s) for s in e_["seg"]]); d0=e_["day0"].astype(float); assert np.allclose(L["day0"],d0); keep=list(range(len(sg))); Lh=list(L["hz"])
P=np.concatenate([np.repeat(L["x0"][:,None,None],300,2),L["cl"]],1).astype(float); LEN=e_["last"]-d0; LAST=np.array([min(Lh,key=lambda h:abs(h-v)) for v in LEN]); mid=[]                # nearest saved day, within 5 days
for r in keep: t=P[r,:1+Lh.index(LAST[r])+1]; mid.append(P[r][:,np.argmin([np.hypot(*(t-t[:,[s]]).transpose(2,0,1)).mean() for s in range(300)])]); P[r,1+Lh.index(LAST[r])+1:]=np.nan; mid[-1][1+Lh.index(LAST[r])+1:]=np.nan
mid=np.array(mid); Y_=np.array([TR[s][["x","y"]].values[-1].astype(float) for s in sg]); X0=P[:,0,0]; IL=[1+Lh.index(h) for h in LAST]; mm=np.array([np.hypot(*(mid[r,IL[r]]-Y_[r])) for r in keep]); mv_=np.hypot(*(Y_-X0).T); ins=[]
pm=np.array([np.hypot(*(np.median(P[r,IL[r]],0)-Y_[r])) for r in keep]); rng=np.random.default_rng(0); F=np.array([str(TR[s].family.iloc[0]) for s in sg]); U=np.unique(F); ii={u:np.flatnonzero(F==u) for u in U}; bs=[np.concatenate([ii[u] for u in rng.choice(U,len(U))]) for _ in range(2000)]; ci_=lambda v:np.percentile(v,[2.5,97.5])
isin=np.array([gaussian_kde(P[r,IL[r]].T,.32)(Y_[r][:,None])[0]>=np.percentile(gaussian_kde(P[r,IL[r]].T,.32)(P[r,IL[r]].T),10) for r in keep])
print(f"ALL releases {len(keep)}, families {len(U)}, median length {np.median(LEN)/365.25:.1f} yr (max {LEN.max()/365.25:.1f}) | at the last position: median miss {np.median(pm):.0f} {ci_([np.median(pm[b]) for b in bs]).round().tolist()}, no motion {np.median(mv_):.0f} | ratio {np.median(pm)/np.median(mv_):.2f} {ci_([np.median(pm[b])/np.median(mv_[b]) for b in bs]).round(2).tolist()} | mean {pm.mean():.0f} vs {mv_.mean():.0f} | inside {isin.mean():.0%}")
def reach(r): g=TR[sg[r]]; g=g[g.day>=d0[r]]; return np.hypot(g.x-X0[r,0],g.y-X0[r,1]).max()
far=np.array([reach(r) for r in keep]); mfar=np.array([np.nanmax(np.hypot(*(mid[r]-X0[r]).T)) for r in keep]); good=[r for r in keep if far[r]>=1000 and mfar[r]>=1000]; bad=[r for r in keep if far[r]>=1000 and mfar[r]<1000]
order=np.array(sorted(good,key=lambda r:-far[r])+sorted(bad,key=lambda r:-far[r])); print("real journeys of 1,000 km or more:",len(order),"| model also left:",len(good),"| model kept it near the release:",len(bad))
for r in order: print("MODEL STAYED" if r in bad else "ok",sg[r],f"{dates(d0[r]):%b %Y}-{dates(d0[r]+LEN[r]):%b %Y}",f"{LEN[r]/365.25:.1f} yr reach {far[r]:.0f} end {mv_[r]:.0f} miss middle {mm[r]:.0f} {'inside' if isin[r] else 'OUTSIDE'} depth at the end {bat('hs',Y_[r][None])[0]:.0f}")
pdf=PdfPages(D+"to_the_end.pdf"); NP_=6; pages=-(-len(order)//NP_)
for p in range(pages):
    fig=plt.figure(figsize=(11,8))
    for m,r in enumerate(order[p*NP_:(p+1)*NP_]):
        n=p*NP_+m; k=keep[r]; HB=[min(Lh,key=lambda h:abs(h-365.25*q)) for q in range(1,int(LEN[r]/365.25+.02)+1)]; HB=[h for h in HB if h<LAST[r]-60]+[LAST[r]]; IB=[1+Lh.index(h) for h in HB]; c=P[r,IB[-1]]; y=Y_[r]; x0=P[r,0,0]; g=TR[sg[k]]; g=g[(g.day>=d0[k])&(g.day<=d0[k]+LEN[r])]; tx,ty,td=g.x.values.astype(float),g.y.values.astype(float),g.day.values
        a=fig.add_axes([.01+.33*(m%3),.525-.475*(m//3),.32,.32*11/8]); pt=np.r_[np.percentile(P[r,IB].reshape(-1,2),[2,98],axis=0),np.c_[tx,ty],mid[r][np.isfinite(mid[r]).all(1)]]; lo,hi=pt.min(0),pt.max(0); s=max((hi-lo).max()*1.18,900); q=(lo+hi)/2; X=(q[0]-s/2,q[0]+s/2); Y=(q[1]-s/2,q[1]+s/2)
        a.set_facecolor("#e4edf4"); base(a,X,Y); a.add_patch(plt.Rectangle((X[0],Y[0]),s,s,fc="white",ec="none",alpha=.45,zorder=.9))
        gx=np.linspace(*X,200); gy=np.linspace(*Y,200); GX,GY=np.meshgrid(gx,gy)
        for t_ in IB:                                                     # one band a year and one at the last position; the forecast is never restarted
            cb=P[r,t_]; kd=gaussian_kde(cb.T,.32); lv=np.percentile(kd(cb.T),10); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape)
            if Z.max()>lv: a.contourf(gx,gy,Z,[lv,Z.max()*1.01],colors=[MOD],alpha=.3,zorder=.95); a.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=.9,zorder=.96)
        b=np.flatnonzero(np.diff(td)>5)+1; a.plot(tx,ty,color=OBS,lw=.7,ls=(0,(1,1.2)),zorder=5); a.plot(np.insert(tx,b,np.nan),np.insert(ty,b,np.nan),color=OBS,lw=1.2,zorder=5.2); a.plot(*mid[r].T,color=DKO,lw=1.2,zorder=5.5)
        i=kd(y[:,None])[0]>=lv; ins.append(i); a.plot(*x0,"o",ms=6,mfc="white",mec=OBS,mew=1.4,zorder=7); 
        for v,(h,t_) in enumerate(zip(HB,IB)):
            a.plot(*mid[r,t_],"D",ms=8.4,color=DKO,mec="white",mew=.7,zorder=8); a.text(*mid[r,t_],("E" if h==LAST[r] else str(v+1)),ha="center",va="center_baseline",fontsize=5.4,fontweight="bold",color="white",zorder=8.1)
            j=np.argmin(np.abs(td-d0[k]-h))
            if abs(td[j]-d0[k]-h)<=(6 if h==LAST[r] else 10): a.plot(tx[j],ty[j],"o",ms=8.8,color=OBS,mec="white",mew=.7,zorder=9); a.text(tx[j],ty[j],("E" if h==LAST[r] else str(v+1)),ha="center",va="center_baseline",fontsize=5.6,fontweight="bold",color="white",zorder=9.1)
        sb=200 if s<2200 else 500 if s<5500 else 1000; a.plot([X[0]+.05*s,X[0]+.05*s+sb],[Y[0]+.045*s]*2,color=INK,lw=1.4,zorder=12); a.text(X[0]+.05*s+sb/2,Y[0]+.06*s,f"{sb} km",ha="center",va="bottom",fontsize=6.3,path_effects=HALO,zorder=12)
        z0=a.get_position(); e=fig.add_axes([z0.x1-.068,z0.y1-.068*11/8,.068,.068*11/8]); base(e,(-3000,3000),(-3000,3000)); e.add_patch(plt.Rectangle((X[0],Y[0]),s,s,fc="none",ec=INK,lw=.9,zorder=9))
        a.set_title(f"{n+1}  {sg[k].split('/')[0].upper()}",loc="left",fontsize=10,fontweight="bold",pad=4); a.set_title(f"{dates(d0[k]):%b %Y} to {dates(d0[k]+LEN[r]):%b %Y}: {mm[r]:.0f} km off, moved {mv_[r]:.0f} km"+("" if i else " (outside)")+("\nmodel stayed near the start" if r in bad else ""),loc="right",fontsize=7,color=SEC,pad=4)
    fig.legend(handles=[Line2D([],[],color=OBS,lw=1.3,marker="o",ms=6,label="real track"),Line2D([],[],color=DKO,lw=1.3,marker="D",ms=5.5,label="middle simulated track"),plt.Rectangle((0,0),1,1,fc="#ffc58f",ec=MOD,label="90% of simulations are here"),Line2D([],[],lw=0,label="Numbers: years since release, E: end of the data")],loc="lower center",ncol=4,fontsize=8,bbox_to_anchor=(.5,-.002)); pdf.savefig(fig)
    if p in (0,pages//2,pages-1): fig.savefig(D+f"end_{('first','middle','last')[(0,pages//2,pages-1).index(p)]}.png",dpi=140)
    plt.close(fig)
pdf.close(); print("pages",pages,"inside",sum(ins),"of",len(ins))
