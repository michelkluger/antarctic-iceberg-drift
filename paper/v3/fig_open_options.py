"""Options for Figure 1: six icebergs, all their consecutive 90-day forecasts by the final blind model, real and median simulated tracks."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
z=np.load(R+"out/forces/blind_test/detail_x_G_G_m_final_d90.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+90); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]
PB=R+"out/forces/blind_test/detail_x_G_G_m_paths_d90"; W={h:np.load(PB+("" if h==90 else f"_h{h}")+".npz",allow_pickle=True) for h in range(10,91,10)}; W={h:(w["x0"].astype(float),w["day0"].astype(float),np.median(w["cl"].astype(float),1)) for h,w in W.items()}
segs=np.array([str(q) for q in np.asarray(f.seg)]); BG=["d33a","d27","a23a","b50","a69a","d28"]; RUN={}
for g in BG:
    q=np.array([a for a in range(len(j)) if segs[j[a]].startswith(g+"/ascat")]); q=q[np.argsort(d[j[q]])]; keep=[]; last=-1e9
    for a in q:
        if d[j[a]]>=last+90: keep.append(a); last=d[j[a]]
    rows=[]
    for a in keep:
        x0=T.P[j[a]].copy(); path=[x0]
        for h,(wx,wd,wm) in W.items():
            k_=np.flatnonzero((np.hypot(*(wx-x0).T)<.5)&(np.abs(wd-z["day0"][i[a]])<.5))
            if len(k_)==1: path.append(wm[k_[0]])
        rows.append((x0,E[j[a]].copy(),float(d[j[a]]),z["cl"][i[a]].astype(float),np.array(path)))
    RUN[g]=rows
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.stats import gaussian_kde
H_=5.6; fig=plt.figure(figsize=(TWO,H_)); s=2.3; gap=(TWO-.04-3*s)/2
for n,g in enumerate(BG):
    rows=RUN[g]; r,c=divmod(n,3); a=fig.add_axes([(.02+c*(s+gap))/TWO,1-(.36+s+r*(s+.4))/H_,s/TWO,s/H_]); P=np.r_[[q[0] for q in rows],[q[1] for q in rows],*[np.percentile(q[3],[3,97],axis=0) for q in rows]]; m=(P.min(0)+P.max(0))/2; w=max((P.max(0)-P.min(0)).max()*1.12,1200); X,Y=(m[0]-w/2,m[0]+w/2),(m[1]-w/2,m[1]+w/2)
    base(a,X,Y); a.add_patch(plt.Rectangle((X[0],Y[0]),w,w,fc="white",ec="none",alpha=.45,zorder=.9)); ins=[]; ms=[]
    for x0,xe,t,cl,path in rows:
        kd=gaussian_kde(cl.T,.32); lv=np.percentile(kd(cl.T),10); gx=np.linspace(cl[:,0].min()-150,cl[:,0].max()+150,130); gy=np.linspace(cl[:,1].min()-150,cl[:,1].max()+150,130); GX,GY=np.meshgrid(gx,gy); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape)
        a.contourf(gx,gy,Z,[lv,1],colors=[MOD],alpha=.26,zorder=.95); a.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=.5,zorder=.96); ins.append(kd(xe[:,None])[0]>=lv); ms.append(np.hypot(*(np.median(cl,0)-xe)))
    q=f[f.seg.astype(str).str.startswith(g+"/ascat")].sort_values("day"); q=q[(q.day>=rows[0][2])&(q.day<=rows[-1][2]+90)]; x,y,dd=q.x.values.astype(float),q.y.values.astype(float),q.day.values; b=np.flatnonzero(np.diff(dd)>5)+1
    a.plot(x,y,color=OBS,lw=.5,ls=(0,(1,1.2)),zorder=4); a.plot(np.insert(x,b,np.nan),np.insert(y,b,np.nan),color=OBS,lw=.8,zorder=5)
    for (x0,xe,t,cl,path),ok in zip(rows,ins): a.plot(*path.T,color="white",lw=1.3,zorder=5.5); a.plot(*path.T,color="#b34a00",lw=.75,zorder=6); a.plot(*xe,"o",ms=4.2,color=OBS if ok else "white",mec="white" if ok else OBS,mew=.7 if ok else 1.3,zorder=8)
    a.plot([X[0]+.05*w,X[0]+.05*w+500],[Y[0]+.05*w]*2,color=INK,lw=1.4,zorder=9); a.text(X[0]+.05*w+250,Y[0]+.065*w,"500 km",ha="center",va="bottom",fontsize=5.8,path_effects=HALO,zorder=9)
    nm=g[0].upper()+g[1:]; a.set_title(f"{n+1}  {nm}",loc="left",fontsize=8,fontweight="bold",pad=3); a.set_title(f"{sum(ins)} of {len(ins)} inside, miss {np.median(ms):.0f} km",loc="right",fontsize=6.8,color=SEC,pad=3); print(nm,f"{sum(ins)}/{len(ins)} miss {np.median(ms):.0f} moved {np.median([np.hypot(*(q_[1]-q_[0])) for q_ in rows]):.0f} from {dates(rows[0][2])} to {dates(rows[-1][2]+90)}")
fig.legend(handles=[Line2D([],[],color=OBS,lw=.9,label="real track"),Line2D([],[],color="#b34a00",lw=.9,label="middle of the 300 simulations"),plt.Rectangle((0,0),1,1,fc=(1,.5,.05,.3),ec=MOD,label="where 90% end after 90 days"),Line2D([],[],marker="o",ls="",ms=5.5,color=OBS,label="really there"),Line2D([],[],marker="o",ls="",ms=5,mfc="white",mec=OBS,mew=1.3,label="outside")],loc="lower center",bbox_to_anchor=(.5,-.005),ncol=5,columnspacing=1.2,handletextpad=.5)
save(fig,D+"fig1_options")
