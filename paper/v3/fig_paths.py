"""Simulated tracks (blind model, 300 per start) against the observed track, 90 days, starts 2020-April 2026.
Rule: moving starts with a position 30 days before, moved at least 150 km, a position on at least 7 of the 8 ten-day marks and at least 60 daily positions;
one start per family (median miss of the family); then the 10th, 50th and 90th percentile of the miss."""
import re
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
P_=B+"blind_test/detail_x_G_G_m_paths_d90"; zf=np.load(P_+".npz",allow_pickle=True); seg=zf["seg"].astype(str); day=zf["day0"].astype(int); x0,xe,cl=zf["x0"].astype(float),zf["xe"].astype(float),zf["cl"].astype(float); mv=zf["gpast"].astype(int)==0
IDX={90:{(s,d):i for i,(s,d) in enumerate(zip(seg,day))}}; CLD={90:cl}
for h in range(10,90,10): y=np.load(f"{P_}_h{h}.npz",allow_pickle=True); CLD[h]=y["cl"].astype(float); IDX[h]={(s,int(d)):i for i,(s,d) in enumerate(zip(y["seg"].astype(str),y["day0"]))}
bs=f.seg.astype(str).str.split("#").str[0].str.lower(); TRK={k:g.sort_values("day") for k,g in f.groupby(bs)}
fam=lambda s: re.sub(r"[a-z]+$","",s.split("/")[0].lower())
R_=[]
for i in np.flatnonzero(mv):
    g=TRK.get(seg[i].lower());
    if g is None: continue
    w=g[(g.day>=day[i])&(g.day<=day[i]+90)]; n=sum((seg[i],day[i]) in IDX[h] for h in range(10,90,10)); go=np.hypot(*(xe[i]-x0[i])); R_.append((i,fam(seg[i]),(g.day==day[i]-30).any(),n,len(w),go,np.hypot(*(cl[i].mean(0)-xe[i]))))
t=pd.DataFrame(R_,columns="i fam past n fixes go miss".split()); print("moving",len(t),"with past",t.past.sum()); e=t[t.past&(t.go>=150)&(t.n>=7)&(t.fixes>=60)]; print("eligible starts",len(e),"families",e.fam.nunique(),"miss percentiles",e.miss.quantile([.1,.5,.9]).round().tolist())
one=e.loc[[g.index[np.argmin(abs(g.miss-g.miss.median()))] for _,g in e.groupby("fam")]].sort_values("miss").reset_index(drop=True); print(one.assign(berg=[seg[i] for i in one.i],date=[f"{dates(day[i]):%Y-%m-%d}" for i in one.i]).round().to_string())
def draw(a,i,nm,shade=False):
    hs=[h for h in range(10,100,10) if (seg[i],day[i]) in IDX[h]]; T=np.stack([np.repeat(x0[i][None],300,0)]+[CLD[h][IDX[h][(seg[i],day[i])]] for h in hs],1); w=TRK[seg[i].lower()]; w=w[(w.day>=day[i])&(w.day<=day[i]+90)]; p=TRK[seg[i].lower()]; p=p[(p.day>=day[i]-30)&(p.day<=day[i])]
    q=np.r_[np.percentile(T.reshape(-1,2),[1,99],0),w[["x","y"]].values]; c=(q.min(0)+q.max(0))/2; W=max(np.ptp(q,0).max()/2*1.08,160); base(a,(c[0]-W,c[0]+W),(c[1]-W,c[1]+W))
    if shade:   # areas crossed by the densest 50% and 90% of the simulated positions, all days
        from scipy.ndimage import gaussian_filter
        u=np.linspace(0,1,12)[:,None,None,None]; pt=(T[None,:,:-1]*(1-u)+T[None,:,1:]*u).reshape(-1,2); n_=160; ext=[[c[1]-1.3*W,c[1]+1.3*W],[c[0]-1.3*W,c[0]+1.3*W]]
        d_=gaussian_filter(np.histogram2d(pt[:,1],pt[:,0],bins=n_,range=ext)[0],3); o_=np.sort(d_.ravel())[::-1]; cs=np.cumsum(o_)/o_.sum(); lv=[o_[np.searchsorted(cs,q)] for q in (.9,.5)]
        gx=np.linspace(*ext[1],n_); gy=np.linspace(*ext[0],n_); a.contourf(gx,gy,d_,levels=[lv[0],lv[1],d_.max()*1.01],colors=["#ffd3a6","#ff9d45"],alpha=.8,zorder=3)
    else:
        for k in T: a.plot(k[:,0],k[:,1],color=MOD,lw=.45,alpha=.28,zorder=3)
    a.plot(p.x,p.y,color=OBS,lw=1,ls=(0,(2,1.3)),zorder=5); a.plot(w.x,w.y,color="white",lw=3.8,zorder=5.5); a.plot(w.x,w.y,color=OBS,lw=2,zorder=6); a.plot(*x0[i],"o",ms=6,mfc="white",mec=OBS,mew=1.4,zorder=7); a.plot(*xe[i],"o",ms=6.5,color=OBS,mec="white",mew=.9,zorder=7)
    L=100 if W<420 else 200; a.plot([c[0]-W*.92,c[0]-W*.92+L],[c[1]-W*.9]*2,color=INK,lw=1.6,zorder=8); a.text(c[0]-W*.92,c[1]-W*.86,f"{L} km",fontsize=6.5,va="bottom",path_effects=HALO,zorder=8)
    l=a.inset_axes([.735,.735,.255,.255],zorder=9); base(l,(-3300,3300),(-3300,3300)); l.plot(*c,"s",ms=4.5,mfc="none",mec=INK,mew=1.1,zorder=9)
if __name__=="__main__":
    from matplotlib.patches import Patch
    H_=5.55; fig=plt.figure(figsize=(TWO,H_)); w_=.323; hh=w_*TWO/H_
    for j,(lab,q_) in enumerate((("Close",.1),("Typical",.5),("Far off",.9))):
        k=one.iloc[int(np.argmin(abs(one.miss-e.miss.quantile(q_))))]; i=int(k.i); print(lab,seg[i],dates(day[i]),"miss",round(k.miss),"moved",round(k.go))
        for r,s_ in enumerate((False,True)): a=fig.add_axes([.004+j*(w_+.0115),.53-r*.475,w_,hh]); draw(a,i,lab,s_); panel(a,"12"[r]+"abc"[j],f"{lab}: {seg[i].split('/')[0]}, {dates(day[i]):%b %Y}")
    fig.legend(handles=[Line2D([],[],color=MOD,lw=.9,label="simulated tracks"),Patch(color="#ff9d45",label="50% of simulated positions"),Patch(color="#ffd3a6",label="90%"),Line2D([],[],color=OBS,lw=2,label="real track"),Line2D([],[],color=OBS,lw=1,ls=(0,(2,1.3)),label="30 days before"),Line2D([],[],marker="o",ls="",ms=5.5,mfc="white",mec=OBS,mew=1.3,label="start"),Line2D([],[],marker="o",ls="",ms=5.5,color=OBS,label="after 90 days")],loc="lower center",ncol=7,columnspacing=1,handletextpad=.4,borderaxespad=.1,fontsize=6.3)
    save(fig,D+"paths_mockup")
