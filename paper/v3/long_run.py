"""The final blind model beyond 90 days: D32 released once and never corrected, and all icebergs at 180, 270 and 365 days. usage: long_run.py [fig]"""
import sys,os
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
B_=R+"out/forces/blind_test/"; z=np.load(B_+"long_G_m_d32long.npz"); g=f[f.seg.astype(str).str.lower().str.startswith("d32/")].sort_values("day"); gd,gx=g.day.values.astype(float),g[["x","y"]].values.astype(float)
def known30(seg,d0):      # a position 30-33 days before the start exists; without it "gpast" is False even for a stuck iceberg
    q=pd.read_parquet(B_+"fixes.parquet",columns=["seg","day"]); S={s:np.sort(g.day.values.astype(float)) for s,g in q.groupby(q.seg.astype(str))}
    return np.array([np.searchsorted(S[str(s)],t-30,"right")>np.searchsorted(S[str(s)],t-33,"left") for s,t in zip(seg,d0)])
def real(t): k=np.argmin(np.abs(gd-t)); return (gx[k],gd[k]) if abs(gd[k]-t)<=8 else (None,None)
def inside(c,y): V=np.linalg.inv(np.cov(c.T)); q=lambda p:np.einsum("ni,ij,nj->n",p-c.mean(0),V,p-c.mean(0)); return q(y[None])[0]<=np.percentile(q(c),90)
hz=list(z["hz"]); r90=lambda c:np.percentile(np.hypot(*(c-np.median(c,0)).T),90)
for h in (90,180,270,360,450,540,630,730,810,910,1000,1100,1200,1250):
    c=z["cl"][0][hz.index(h)].astype(float); y,t=real(z["day0"][0]+h); m=np.median(c,0)
    print(h,"d, 90% of simulations within",r90(c).round(),"km of their median |","no position" if y is None else f"miss {np.hypot(*(m-y)):.0f} km, from start {np.hypot(*(y-z['x0'][0])):.0f} km, {'inside' if inside(c,y) else 'OUTSIDE'}")
if os.path.exists(B_+"detail_x_G_G_m_long_d365.npz"):
    from collections import Counter
    q_=pd.read_parquet(B_+"fixes.parquet",columns=["seg","family"]).astype(str); fam=pd.Series(q_.family.values,index=q_.seg.str.lower()).groupby(level=0).first(); rng=np.random.default_rng(0)
    for h in (90,180,270,365):
        w=np.load(B_+"detail_x_G_G_m_long_d365"+("" if h==365 else f"_h{h}")+".npz",allow_pickle=True); k=~w["gpast"].astype(bool)&known30(w["seg"],w["day0"].astype(float)); c=w["cl"][k].astype(float); y=w["xe"][k]; x0=w["x0"][k]; ms=np.hypot(*(np.median(c,1)-y).T); go=np.hypot(*(y-x0).T); F=fam.reindex([str(s).lower() for s in w["seg"][k]]).values; assert not pd.isna(F).any(); U=np.unique(F); ix={u:np.flatnonzero(F==u) for u in U}
        bs=[np.concatenate([ix[u] for u in rng.choice(U,len(U))]) for _ in range(1000)]; q=lambda v:np.percentile(v,[2.5,97.5]).round().astype(int).tolist(); ins=np.array([inside(a,b) for a,b in zip(c,y)]); med=np.median(c,1); far=(go>50); an=np.abs(np.degrees(np.angle(((med-x0)@[1,1j])/((y-x0)@[1,1j]+1e-9))))
        print(f"ALL {h} d: n {k.sum()} families {len(U)} | median miss {np.median(ms):.0f} {q([np.median(ms[b]) for b in bs])}, no motion {np.median(go):.0f} km | mean {ms.mean():.0f} vs {go.mean():.0f} | ratio of medians {np.median(ms)/np.median(go):.2f} {np.percentile([np.median(ms[b])/np.median(go[b]) for b in bs],[2.5,97.5]).round(2).tolist()} | inside 90% area {ins.mean():.0%} | direction within 45 deg {(an[far]<45).mean():.0%} of {far.sum()}")
if "fig" in sys.argv:
    exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
    from scipy.stats import gaussian_kde
    H_=4.35; fig=plt.figure(figsize=(TWO,H_)); DKO="#b34a00"; w0=3.5; TI=["1","2","3"]
    def sea(a,x,y): base(a,x,y); a.add_patch(plt.Rectangle((x[0],y[0]),x[1]-x[0],y[1]-y[0],fc="white",ec="none",alpha=.45,zorder=.9))
    def area(a,c,al):
        p0,p1=c.min(0)-350,c.max(0)+350; X=np.linspace(p0[0],p1[0],220); Y=np.linspace(p0[1],p1[1],220); GX,GY=np.meshgrid(X,Y); kd=gaussian_kde(c.T,.32); lv=np.percentile(kd(c.T),10); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape)
        a.contourf(X,Y,Z,[lv,1],colors=[MOD],alpha=al,zorder=.95); a.contour(X,Y,Z,[lv],colors=[MOD],linewidths=.9,zorder=.96)
    for X0,s,hh,l,t in ((.005,0,(90,360,720),"a","Released once, "+f"{dates(z['day0'][0]):%b %Y}"),((TWO-w0-.03)/TWO,6,(90,180,360),"b","Continued from the last position, "+f"{dates(z['day0'][6]):%b %Y}")):
        a=fig.add_axes([X0,.42/H_,w0/TWO,w0/H_]); sea(a,(-3400,2950),(-2750,3600)); C=z["cl"][s].astype(float); t0=z["day0"][s]
        for h in hh: area(a,C[hz.index(h)],.28)
        tr=(gd>=z["day0"][0])&(gd<=(t0+hh[-1]+8 if s==0 else 1e9)); x,y,dd=gx[tr,0],gx[tr,1],gd[tr]; b=np.flatnonzero(np.diff(dd)>5)+1; a.plot(x,y,color=OBS,lw=.45,ls=(0,(1,1.2)),zorder=4); a.plot(np.insert(x,b,np.nan),np.insert(y,b,np.nan),color=OBS,lw=.8,zorder=5)
        mp=np.r_[z["x0"][s][None],np.median(C[:hz.index(hh[-1])+1],1)]; a.plot(*mp.T,color=DKO,lw=.75,zorder=6); a.plot(*z["x0"][s],"o",ms=5.5,mfc="white",mec=OBS,mew=1.3,zorder=8)
        for n,h in enumerate(hh):
            m=np.median(C[hz.index(h)],0); a.plot(*m,"D",ms=7,color=DKO,mec="white",mew=.7,zorder=9); a.text(*m,TI[n],ha="center",va="center_baseline",fontsize=5,fontweight="bold",color="white",zorder=10)
            yy,_=real(t0+h) if s==0 else (None,None)
            if yy is not None: a.plot(*yy,"o",ms=7.4,color=OBS,mec="white",mew=.7,zorder=9); a.text(*yy,TI[n],ha="center",va="center_baseline",fontsize=5.1,fontweight="bold",color="white",zorder=10)
        a.text(700,0,"ANTARCTICA",ha="center",color=SEC,style="italic",fontsize=8.5); a.text(.02,.03,"\n".join(f"{TI[n]}  after {v}" for n,v in enumerate(("3 months","1 year","2 years") if s==0 else ("3 months","6 months","1 year"))),transform=a.transAxes,fontsize=7,color=INK,path_effects=HALO,zorder=12,linespacing=1.35)
        fig.text(X0,(w0+.5)/H_,l,fontweight="bold",fontsize=9); fig.text(X0+.025,(w0+.5)/H_,t,fontsize=8.5)
    fig.legend(handles=[Line2D([],[],color=OBS,lw=1.1,marker="o",ms=5,label="real track"),Line2D([],[],color=DKO,lw=.8,marker="D",ms=4.5,label="median of the simulations"),plt.Rectangle((0,0),1,1,fc="#ffc58f",ec=MOD,label="90% of simulations are here")],loc="lower center",bbox_to_anchor=(.5,-.005),ncol=3,columnspacing=1.8,handletextpad=.5)
    save(fig,D+"d32_long_mockup")
