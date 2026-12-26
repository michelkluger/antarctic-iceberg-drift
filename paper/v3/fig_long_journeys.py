"""Same as fig_all_year.py, up to 3 years, long journeys only: the iceberg AND the middle simulated track end 1,000 km or more from the start (1, 2 or 3 years, the longest with a real position); one map per iceberg, its farthest journey; icebergs the model wrongly kept near the start are left out here and printed. Every iceberg's forecasts, 2020-2026 (final blind model, saved end points): moving starts, first possible start and then starts at least 365 days apart. Sorted by miss. 12 maps per page."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.stats import gaussian_kde
from matplotlib.backends.backend_pdf import PdfPages
B_=R+"out/forces/blind_test/"; DKO="#b34a00"; w=np.load(B_+"detail_x_G_G_m_long_d365.npz",allow_pickle=True); q_=pd.read_parquet(B_+"fixes.parquet",columns=["seg","day","x","y"]); q_["seg"]=q_.seg.astype(str); TR={s:g.sort_values("day") for s,g in q_.groupby("seg")}
def known30(seg,d0):      # a position 30-33 days before the start exists; without it "gpast" is False even for a stuck iceberg
    q=pd.read_parquet(B_+"fixes.parquet",columns=["seg","day"]); S={s:np.sort(g.day.values.astype(float)) for s,g in q.groupby(q.seg.astype(str))}
    return np.array([np.searchsorted(S[str(s)],t-30,"right")>np.searchsorted(S[str(s)],t-33,"left") for s,t in zip(seg,d0)])
ok=np.flatnonzero(~w["gpast"].astype(bool)&known30(w["seg"],w["day0"].astype(float))); sg=np.array([str(s) for s in w["seg"]]); d0=w["day0"].astype(float); keep=[]; last={}
for k in ok[np.argsort(d0[ok],kind="stable")]:
    n=sg[k].split("/")[0].upper()
    if d0[k]>=last.get(n,-1e9)+365: keep.append(k); last[n]=d0[k]
C=w["cl"].astype(float); med=np.median(C,1); miss=np.hypot(*(med-w["xe"]).T); go=np.hypot(*(w["xe"]-w["x0"]).T); keep=sorted(keep,key=lambda k:miss[k]); ins=[]
print("forecasts",len(keep),"icebergs",len(last),"median miss",np.median(miss[keep]).round(),"median moved",np.median(go[keep]).round())
L=np.load(B_+"long_G_m_3year.npz"); P=np.concatenate([np.repeat(L["x0"][:,None,None],300,2),L["cl"]],1).astype(float); assert np.allclose(L["day0"],d0[keep]) and np.allclose(L["x0"],w["x0"][keep])      # forecast, time, simulation, xy
# middle track: the simulated track with the smallest mean distance to all others over the year
Lh=list(L["hz"]); fam=pd.read_parquet(B_+"fixes.parquet",columns=["seg","family"]).astype(str).groupby("seg").family.first(); rng=np.random.default_rng(0)
def at(k,h):
    g=TR[sg[k]]; j=np.argmin(np.abs(g.day.values-d0[k]-h)); return g[["x","y"]].values[j].astype(float) if abs(g.day.values[j]-d0[k]-h)<=5 else np.array([np.nan,np.nan])
for h in (365,730,1095):
    R_=np.array([at(k,h) for k in keep]); u=np.isfinite(R_).all(1); C3=P[u,1+Lh.index(h)]; ms=np.hypot(*(np.median(C3,1)-R_[u]).T); mv3=np.hypot(*(R_[u]-P[u,0,0]).T); F=fam.reindex(sg[keep][u]).values; U=np.unique(F); ii={v:np.flatnonzero(F==v) for v in U}; bs=[np.concatenate([ii[v] for v in rng.choice(U,len(U))]) for _ in range(2000)]
    print(f"{h} d: n {u.sum()} families {len(U)} | median miss {np.median(ms):.0f} {np.percentile([np.median(ms[b]) for b in bs],[2.5,97.5]).round().tolist()} no motion {np.median(mv3):.0f} | ratio {np.median(ms)/np.median(mv3):.2f} {np.percentile([np.median(ms[b])/np.median(mv3[b]) for b in bs],[2.5,97.5]).round(2).tolist()} | mean {ms.mean():.0f} vs {mv3.mean():.0f} | inside {np.mean([gaussian_kde(c.T,.32)(y[:,None])[0]>=np.percentile(gaussian_kde(c.T,.32)(c.T),10) for c,y in zip(C3,R_[u])]):.0%}")
LAST=np.array([max([h for h in (365,730,1095) if np.isfinite(at(k,h)).all()] or [0]) for k in keep]); sel=np.flatnonzero(LAST>0); keep=[keep[r] for r in sel]; LAST=LAST[sel]; P=P[sel]
for r in range(len(keep)): P[r,1+Lh.index(LAST[r])+1:]=np.nan
mid=[]
for r,q in enumerate(P): t=q[:1+Lh.index(LAST[r])+1]; mid.append(q[:,np.argmin([np.hypot(*(t-t[:,[s]]).transpose(2,0,1)).mean() for s in range(300)])])
mid=np.array(mid); Y_=np.array([at(k,h) for k,h in zip(keep,LAST)]); mm=np.array([np.hypot(*(mid[r,1+Lh.index(LAST[r])]-Y_[r])) for r in range(len(keep))]); mv_=np.hypot(*(Y_-P[:,0,0]).T); md_=np.array([np.hypot(*(mid[r,1+Lh.index(LAST[r])]-P[r,0,0])) for r in range(len(keep))]); nm=np.array([sg[k].split("/")[0].upper() for k in keep]); ins=[]
far=np.flatnonzero(mv_>=1000); bad=[r for r in far if md_[r]<1000]; print("journeys of 1,000 km or more:",len(far),"| middle track stayed within 1,000 km:",len(bad),[f"{nm[r]} {dates(d0[keep[r]]):%b %Y}" for r in bad]); order=[]
for r in sorted([r for r in far if md_[r]>=1000],key=lambda r:-mv_[r]):
    if nm[r] not in nm[order]: order.append(r)
order=np.array(order); print("maps",len(order),"| all journeys: median miss",np.median(mm[far]).round(),"moved",np.median(mv_[far]).round(),"| drawn: miss",np.median(mm[order]).round(),"moved",np.median(mv_[order]).round())
for r in order: print(nm[r],f"{dates(d0[keep[r]]):%b %Y}",LAST[r],"d moved",mv_[r].round(),"miss",mm[r].round(),"depth at the end",bat("hs",Y_[r][None])[0].round())
pdf=PdfPages(D+"long_journeys.pdf"); NP_=6; pages=-(-len(order)//NP_)
for p in range(pages):
    fig=plt.figure(figsize=(11,8))
    for m,r in enumerate(order[p*NP_:(p+1)*NP_]):
        n=p*NP_+m; k=keep[r]; HB=[h for h in (180,365,550,730,910,1095) if h<=LAST[r]]; IB=[1+Lh.index(h) for h in HB]; c=P[r,IB[-1]]; y=Y_[r]; x0=P[r,0,0]; g=TR[sg[k]]; g=g[(g.day>=d0[k])&(g.day<=d0[k]+LAST[r]+5)]; tx,ty,td=g.x.values.astype(float),g.y.values.astype(float),g.day.values
        a=fig.add_axes([.01+.33*(m%3),.525-.475*(m//3),.32,.32*11/8]); pt=np.r_[np.percentile(P[r,IB].reshape(-1,2),[2,98],axis=0),np.c_[tx,ty],mid[r][np.isfinite(mid[r]).all(1)]]; lo,hi=pt.min(0),pt.max(0); s=max((hi-lo).max()*1.18,900); q=(lo+hi)/2; X=(q[0]-s/2,q[0]+s/2); Y=(q[1]-s/2,q[1]+s/2)
        base(a,X,Y); a.add_patch(plt.Rectangle((X[0],Y[0]),s,s,fc="white",ec="none",alpha=.45,zorder=.9))
        gx=np.linspace(*X,200); gy=np.linspace(*Y,200); GX,GY=np.meshgrid(gx,gy)
        for t_ in IB:                                                     # one band every half year; the forecast is never restarted
            cb=P[r,t_]; kd=gaussian_kde(cb.T,.32); lv=np.percentile(kd(cb.T),10); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape)
            if Z.max()>lv: a.contourf(gx,gy,Z,[lv,Z.max()*1.01],colors=[MOD],alpha=.3,zorder=.95); a.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=.9,zorder=.96)
        b=np.flatnonzero(np.diff(td)>5)+1; a.plot(tx,ty,color=OBS,lw=.7,ls=(0,(1,1.2)),zorder=5); a.plot(np.insert(tx,b,np.nan),np.insert(ty,b,np.nan),color=OBS,lw=1.2,zorder=5.2); a.plot(*mid[r].T,color=DKO,lw=1.2,zorder=5.5)
        i=kd(y[:,None])[0]>=lv; ins.append(i); a.plot(*x0,"o",ms=6,mfc="white",mec=OBS,mew=1.4,zorder=7); 
        for v,(h,t_) in enumerate(zip(HB,IB)):
            a.plot(*mid[r,t_],"D",ms=8.4,color=DKO,mec="white",mew=.7,zorder=8); a.text(*mid[r,t_],str(v+1),ha="center",va="center_baseline",fontsize=5.4,fontweight="bold",color="white",zorder=8.1)
            j=np.argmin(np.abs(td-d0[k]-h))
            if abs(td[j]-d0[k]-h)<=5: a.plot(tx[j],ty[j],"o",ms=8.8,color=OBS,mec="white",mew=.7,zorder=9); a.text(tx[j],ty[j],str(v+1),ha="center",va="center_baseline",fontsize=5.6,fontweight="bold",color="white",zorder=9.1)
        sb=200 if s<2200 else 500 if s<5500 else 1000; a.plot([X[0]+.05*s,X[0]+.05*s+sb],[Y[0]+.045*s]*2,color=INK,lw=1.4,zorder=12); a.text(X[0]+.05*s+sb/2,Y[0]+.06*s,f"{sb} km",ha="center",va="bottom",fontsize=6.3,path_effects=HALO,zorder=12)
        z0=a.get_position(); e=fig.add_axes([z0.x1-.068,z0.y1-.068*11/8,.068,.068*11/8]); base(e,(-3000,3000),(-3000,3000)); e.add_patch(plt.Rectangle((X[0],Y[0]),s,s,fc="none",ec=INK,lw=.9,zorder=9))
        a.set_title(f"{n+1}  {sg[k].split('/')[0].upper()}",loc="left",fontsize=10,fontweight="bold",pad=4); a.set_title(f"from {dates(d0[k]):%b %Y}: {mm[r]:.0f} km off, moved {mv_[r]:.0f} km in {LAST[r]//365} yr"+("" if i else " (outside)"),loc="right",fontsize=7,color=SEC,pad=4)
    fig.legend(handles=[Line2D([],[],color=OBS,lw=1.3,marker="o",ms=6,label="real track"),Line2D([],[],color=DKO,lw=1.3,marker="D",ms=5.5,label="middle simulated track"),plt.Rectangle((0,0),1,1,fc="#ffc58f",ec=MOD,label="90% of simulations are here"),Line2D([],[],lw=0,label="Numbers: half-years since the start")],loc="lower center",ncol=4,fontsize=8,bbox_to_anchor=(.5,-.002)); pdf.savefig(fig)
    if p in (0,pages//2,pages-1): fig.savefig(D+f"long_{('first','middle','last')[(0,pages//2,pages-1).index(p)]}.png",dpi=140)
    plt.close(fig)
pdf.close(); print("pages",pages,"inside",sum(ins),"of",len(ins))
