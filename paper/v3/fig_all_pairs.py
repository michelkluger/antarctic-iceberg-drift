"""Every iceberg forecast in 2020-2026: all consecutive 90-day forecasts (left) and the one with the median miss enlarged (right). Final blind model."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
z=np.load(R+"out/forces/blind_test/detail_x_G_G_m_final_d90.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+90); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]
PB=R+"out/forces/blind_test/detail_x_G_G_m_paths_d90"; W={h:np.load(PB+("" if h==90 else f"_h{h}")+".npz",allow_pickle=True) for h in range(10,91,10)}; W={h:(w["x0"].astype(float),w["day0"].astype(float),w["cl"].astype(np.float32)) for h,w in W.items()}
segs=np.array([str(q) for q in np.asarray(f.seg)]); BG=list(dict.fromkeys(q.split("/")[0] for q in segs[j])); RUN={}
for g in BG:
    q=np.array([a for a in range(len(j)) if segs[j[a]].split("/")[0]==g]); q=q[np.argsort(d[j[q]])]; keep=[]; last=-1e9
    for a in q:
        if d[j[a]]>=last+90: keep.append(a); last=d[j[a]]
    rows=[]
    for a in keep:
        x0=T.P[j[a]].copy(); path=[np.repeat(x0[None],300,0)]
        for h,(wx,wd,wm) in W.items():
            k_=np.flatnonzero((np.hypot(*(wx-x0).T)<.5)&(np.abs(wd-z["day0"][i[a]])<.5))
            if len(k_)==1: path.append(wm[k_[0]].astype(float))
        rows.append((x0,E[j[a]].copy(),float(d[j[a]]),z["cl"][i[a]].astype(float),np.array(path)))
    RUN[g]=rows
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.stats import gaussian_kde
from matplotlib.backends.backend_pdf import PdfPages
DKO="#b34a00"; B_=f.seg.astype(str).str.split("/").str[0].values; INF={}
def shape(cl):
    c=cl+np.random.default_rng(0).normal(0,1.5,cl.shape); kd=gaussian_kde(c.T,.32); return kd,np.percentile(kd(c.T),10)
for g,rows in RUN.items():
    ins=[]; ms=[]; go=[]
    for x0,xe,t,cl,path in rows: kd,lv=shape(cl); ins.append(bool(kd(xe[:,None])[0]>=lv)); ms.append(np.hypot(*(np.median(cl,0)-xe))); go.append(np.hypot(*(xe-x0)))
    INF[g]=(ins,np.array(ms),np.array(go))
ORD=sorted(BG,key=lambda g:np.median(INF[g][1])/max(np.median(INF[g][2]),1)); tot=sum(len(RUN[g]) for g in BG); print("icebergs",len(BG),"forecasts",tot,"inside",sum(sum(INF[g][0]) for g in BG),"median miss",np.median(np.concatenate([INF[g][1] for g in BG])).round())
def area(a,cl,s=1.):
    kd,lv=shape(cl); gx=np.linspace(cl[:,0].min()-150,cl[:,0].max()+150,110); gy=np.linspace(cl[:,1].min()-150,cl[:,1].max()+150,110); GX,GY=np.meshgrid(gx,gy); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape); a.contourf(gx,gy,Z,[lv,1],colors=[MOD],alpha=.32,zorder=.95); a.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=.6*s,zorder=.96)
def real(a,g,t0,t1,lw):
    q=f[B_==g].sort_values("day"); q=q[(q.day>=t0)&(q.day<=t1)]
    for _,q in q.groupby("seg"):
        x,y,dd=q.x.values.astype(float),q.y.values.astype(float),q.day.values; b=np.flatnonzero(np.diff(dd)>5)+1; a.plot(x,y,color=OBS,lw=lw*.6,ls=(0,(1,1.2)),zorder=4); a.plot(np.insert(x,b,np.nan),np.insert(y,b,np.nan),color=OBS,lw=lw,zorder=5)
def frame(a,X,Y): base(a,X,Y); a.add_patch(plt.Rectangle((X[0],Y[0]),X[1]-X[0],Y[1]-Y[0],fc="white",ec="none",alpha=.45,zorder=.9))
s=2.42; W_=4*s+.32; H_=2*(s+.42)+.34; pdf=PdfPages(D+"all_icebergs_pairs.pdf"); npage=0
for p0 in range(0,len(ORD),4):
    fig=plt.figure(figsize=(W_,H_)); npage+=1
    for n,g in enumerate(ORD[p0:p0+4]):
        rows=RUN[g]; ins,ms,go=INF[g]; r,c=divmod(n,2); xl=.02+c*(2*s+.24); yb=H_-(.36+s+r*(s+.42)); a=fig.add_axes([xl/W_,yb/H_,s/W_,s/H_]); P=np.r_[[q[0] for q in rows],[q[1] for q in rows],*[np.percentile(q[3],[3,97],axis=0) for q in rows]]; lo=min(-2850,P.min()-200); hi=max(2950,P.max()+200); w=hi-lo; X=(lo,hi); frame(a,X,X); real(a,g,rows[0][2],rows[-1][2]+90,.7)
        for (x0,xe,t,cl,path),ok in zip(rows,ins): area(a,cl); a.plot(*np.median(path,1).T,color=DKO,lw=.6,zorder=6); a.plot(*xe,"o",ms=3.6,color=OBS if ok else "white",mec="white" if ok else OBS,mew=.5 if ok else 1,zorder=8)
        e=int(np.argsort(ms)[len(ms)//2]); x0,xe,t,cl,path=rows[e]; Q=np.r_[[x0,xe],np.percentile(cl,[2,98],axis=0)]; m=(Q.min(0)+Q.max(0))/2; v=max((Q.max(0)-Q.min(0)).max()*1.3,350); XX,YY=(m[0]-v/2,m[0]+v/2),(m[1]-v/2,m[1]+v/2)
        a.add_patch(plt.Rectangle((XX[0],YY[0]),v,v,fc="none",ec=INK,lw=.7,zorder=7)); a.text(xl/W_,(yb+s+.05)/H_,f"{p0+n+1}  {g.upper() if len(g)<4 else g[0].upper()+g[1:]}",transform=fig.transFigure,fontsize=8.5,fontweight="bold",va="bottom")
        fig.text((xl+2*s+.03)/W_,(yb+s+.05)/H_,f"{sum(ins)} of {len(ins)} inside, median miss {np.median(ms):.0f} km, travelled {np.median(go):.0f} km",fontsize=7,color=SEC,ha="right",va="bottom")
        b=fig.add_axes([(xl+s+.03)/W_,yb/H_,s/W_,s/H_]); frame(b,XX,YY); area(b,cl,1.4)
        for k in np.random.default_rng(0).choice(300,60,replace=False): b.plot(path[:,k,0],path[:,k,1],color=MOD,lw=.25,alpha=.55,zorder=2.5)
        real(b,g,t,t+90,1.0); b.plot(*np.median(path,1).T,color=DKO,lw=.8,zorder=6); b.plot(*np.median(cl,0),"D",ms=4,color=DKO,mec="white",mew=.6,zorder=7); b.plot(*x0,"o",ms=4.6,mfc="white",mec=OBS,mew=1.2,zorder=8); b.plot(*xe,"o",ms=5,color=OBS,mec="white",mew=.7,zorder=9); L=next(l for l in (1000,500,200,100,50) if l<v*.4); b.plot([XX[0]+.05*v,XX[0]+.05*v+L],[YY[0]+.05*v]*2,color=INK,lw=1.2,zorder=9); b.text(XX[0]+.05*v+L/2,YY[0]+.065*v,f"{L} km",ha="center",va="bottom",fontsize=5.5,path_effects=HALO,zorder=9); b.text(.97,.97,f"from {dates(t):%b %Y}: {ms[e]:.0f} km off",transform=b.transAxes,ha="right",va="top",fontsize=6.2,path_effects=HALO,zorder=9)
    fig.legend(handles=[Line2D([],[],color=OBS,lw=1,label="real track"),Line2D([],[],color=DKO,lw=.9,label="median of the simulations"),Line2D([],[],color=MOD,lw=.5,label="simulated tracks"),plt.Rectangle((0,0),1,1,fc=(1,.5,.05,.3),ec=MOD,label="90% end here"),Line2D([],[],marker="o",ls="",ms=4,color=OBS,label="really there, inside"),Line2D([],[],marker="o",ls="",ms=3.6,mfc="white",mec=OBS,mew=1,label="left map: outside; right map: start")],loc="lower center",ncol=6,bbox_to_anchor=(.5,-.005),columnspacing=1.2,handletextpad=.5)
    pdf.savefig(fig); fig.savefig(D+f"pairs_{npage:02d}.png",dpi=170); plt.close(fig)
pdf.close(); print("pages",npage)
for n,g in enumerate(ORD): print(n+1,g,f"{sum(INF[g][0])}/{len(INF[g][0])} miss {np.median(INF[g][1]):.0f} moved {np.median(INF[g][2]):.0f}")
