"""Figure 2 main map in the style of the force map: observed mean 10-day drift of moving icebergs, colour = speed. Usage: fig2_map.py [model [new]]; "model new" is the covariate model"""
import sys; NEW="new" in sys.argv; YE=2019; MODE=(sys.argv[1:] or ["measured"])[0]   # measured: mean of real moves (fig 2); model: drift implied by the blind equation (section 3.5)
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.spatial import cKDTree; from matplotlib.colors import LinearSegmentedColormap,Normalize; from matplotlib.cm import ScalarMappable; import matplotlib.patheffects as pe
BG,LND,CST,TXT,DIM="#0f1a24","#303e4c","#5f7184","#e4ebf1","#a5b3c0"
CM=LinearSegmentedColormap.from_list("amp",["#3c0912","#5c0e21","#7f0e29","#9d1926","#b33826","#c0583b","#ca775b","#d3957f","#dcb1a3","#e5cfc9","#f1edec"]); NM=Normalize(0,16)
m=pd.read_parquet(OUT+"moves.parquet"); ms_=m[m.past30.isna()]; m=m[m.past30>=15]; m=m[m.year<=YE] if MODE=="model" else m; A0=m[["x","y"]].values.astype(float); V=(m[["x2","y2"]].values-A0)/10; P=A0+5*V; fam=pd.factorize(m.family)[0]; print("moves",len(m),"families",m.family.nunique())
X,Y=(-3700,4900),(-4000,5350); st=25; gx,gy=np.meshgrid(np.arange(X[0],X[1]+1,st),np.arange(Y[0],Y[1]+1,st)); g=np.c_[gx.ravel(),gy.ravel()]; R_=120; W=np.full(g.shape,np.nan); t=cKDTree(P); NF_=np.zeros(len(g),int)
for i,n in enumerate(t.query_ball_point(g,R_)):
    NF_[i]=len(set(fam[n]))
    if len(n) and (MODE!="model" or (len(n)>=8 and NF_[i]>=3)): w=np.exp(-.5*((P[n]-g[i])**2).sum(1)/50**2); W[i]=(w[:,None]*V[n]).sum(0)/w.sum()
dist_=t.query(g)[0]
if MODE!="model":   # short tracks without a 30-day history: used only where no other move lies within 80 km
    As_=ms_[["x","y"]].values.astype(float); Vs_=(ms_[["x2","y2"]].values-As_)/10; ts_=cKDTree(As_+5*Vs_); fs_=ms_.family.values; e_=0
    for i in np.flatnonzero(dist_>80):
        n=ts_.query_ball_point(g[i],80)
        if n: w=np.exp(-.5*((As_[n]+5*Vs_[n]-g[i])**2).sum(1)/50**2); W[i]=(w[:,None]*Vs_[n]).sum(0)/w.sum(); NF_[i]=len(set(fs_[n])); dist_[i]=0; e_+=1
    print("cells from short tracks",e_,"short moves",len(ms_))
W=W.reshape(gx.shape+(2,)); sp=np.hypot(W[...,0],W[...,1]); print("cells",np.isfinite(sp).sum(),"speed percentiles",np.nanpercentile(sp,[10,50,90,97]).round(1))
if MODE=="model":
    exec(open("C:/Users/miche/iceberg-drift/paper/v3/model_drift.py",encoding="utf-8").read()); O=W.copy(); L_=np.isfinite(O[...,0])&(H[np.clip(((gy+5000)/10).round().astype(int),0,1000),np.clip(((gx+5000)/10).round().astype(int),0,1000)]>0)
    
    if NEW:
        sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3"); from model_drift_new import drift_new; Wo=drift(g).reshape(O.shape); W=drift_new(g).reshape(O.shape); np.savez("C:/Users/miche/iceberg-drift/out/forces/cov/map_drift.npz",new=W,old=Wo,obs=O,sea=L_)
        L_&=np.isfinite(W[...,0])
        for n_,w_ in (("previous model",Wo),("new model",W)): z_=(w_[L_][:,0]+1j*w_[L_][:,1])/(O[L_][:,0]+1j*O[L_][:,1]); print(n_,"same cells",int(L_.sum()),"vector corr",round(float((O[L_]*w_[L_]).sum()/np.sqrt((O[L_]**2).sum()*(w_[L_]**2).sum())),3),"mean speed",np.hypot(*w_[L_].T).mean().round(2),"within 30 deg",round(100*np.mean(np.abs(np.degrees(np.angle(z_)))<30)))
    else: W=drift(g).reshape(O.shape)
    ft=f[f.day<=(pd.Timestamp(f"{YE}-12-31")-pd.Timestamp("1976-01-01")).days]; near_=(cKDTree(ft[["x","y"]].values.astype(float)).query(g)[0]<=80).reshape(gx.shape)
    sp=np.hypot(W[...,0],W[...,1]); so=np.hypot(O[...,0],O[...,1]); q=L_; vo,vm=O[q],W[q]; an=np.degrees(np.angle((vm[:,0]+1j*vm[:,1])/(vo[:,0]+1j*vo[:,1]))); print("cells",q.sum(),"vector corr",round(float((vo*vm).sum()/np.sqrt((vo**2).sum()*(vm**2).sum())),3),"mean speed observed",so[q].mean().round(2),"equation",sp[q].mean().round(2),"median angle",np.median(an).round(1),"within 30 deg",round(100*np.mean(np.abs(an)<30)),"% (speed over 2:",round(100*np.mean(np.abs(an[so[q]>2])<30)),"%)")
from scipy import ndimage as nd
land=H[np.clip(((gy+5000)/10).round().astype(int),0,1000),np.clip(((gx+5000)/10).round().astype(int),0,1000)]<=0; has=np.isfinite(W[...,0]); B=near_ if MODE=="model" else has&(dist_<=80).reshape(gx.shape); few=(NF_<3).reshape(gx.shape)
lb,nl=nd.label(B,np.ones((3,3))); sz=nd.sum(B,lb,range(1,nl+1)); B=np.isin(lb,1+np.flatnonzero(sz>=40))                     # no loose specks
pad=12; yy,xx=np.ogrid[-6:7,-6:7]; C_=np.pad(B|land,pad,mode="edge"); C_=nd.binary_closing(C_,xx**2+yy**2<=36)[pad:-pad,pad:-pad]      # close gaps up to about 300 km between tracks
hl,nh=nd.label(~C_); hz=nd.sum(~C_,hl,range(1,nh+1)); C_=(C_|np.isin(hl,1+np.flatnonzero(hz<700)))&(nd.distance_transform_edt(~B)<=4); print("coloured cells",int((C_&~land).sum()),"of which filled in",int((C_&~land&~B).sum()),"with under 3 families",int((C_&~land&few).sum()))
ix=nd.distance_transform_edt(~has,return_distances=False,return_indices=True); W=W[ix[0],ix[1]]; sp=np.hypot(W[...,0],W[...,1]); soft=nd.gaussian_filter((C_|(land&(nd.distance_transform_edt(~C_)<=8))).astype(float),1.6)
fig=plt.figure(figsize=(TWO,TWO*(Y[1]-Y[0])/(X[1]-X[0]))); a=fig.add_axes([0,0,1,1]); a.set_facecolor(BG); fig.patch.set_facecolor(BG)
im=a.imshow(sp,origin="lower",extent=(X[0]-12.5,gx.max()+12.5,Y[0]-12.5,gy.max()+12.5),cmap=CM,norm=NM,interpolation="bicubic",zorder=1)
from matplotlib.path import Path; from matplotlib.patches import PathPatch
cs_=plt.figure().gca().contourf(gx,gy,soft,[.5,2]); pt=cs_.get_paths()[0]; plt.close(plt.gcf()); im.set_clip_path(PathPatch(pt,transform=a.transData))
for _,q_ in (f if MODE!="model" else f[f.day<=(pd.Timestamp(f"{YE}-12-31")-pd.Timestamp("1976-01-01")).days]).sort_values("day").groupby("seg"): g_=np.flatnonzero(np.diff(q_.day)>5)+1; a.plot(np.insert(q_.x.values.astype(float),g_,np.nan),np.insert(q_.y.values.astype(float),g_,np.nan),color="#dbe6ee",lw=.3,alpha=.33,zorder=1.5)   # every real track, under the colours
i=(ax_>=X[0]-20)&(ax_<=X[1]+20); j=(ax_>=Y[0]-20)&(ax_<=Y[1]+20); h=H[np.ix_(j,i)]; hs=G["hs"][np.ix_(j,i)]
Z_=np.load("C:/Users/miche/iceberg-drift/raw/bathy/map_depth_2500m.npz"); zx=Z_["ax"]; i=(zx>=X[0]-20)&(zx<=X[1]+20); j=(zx>=Y[0]-20)&(zx<=Y[1]+20); n_=np.ix_(j,i); zx_,zy_=zx[i],zx[j]
a.contour(zx_,zy_,Z_["d2000"][n_],[2000],colors="#8fd3ff",linewidths=.55,alpha=.85,zorder=2); a.contour(zx_,zy_,Z_["d1000"][n_],[1000],colors=BG,linewidths=2,alpha=.7,zorder=2.1); a.contour(zx_,zy_,Z_["d1000"][n_],[1000],colors="#8fd3ff",linewidths=1.05,zorder=2.2)
e_=ax_>=4490; [a.contour(ax_[e_],ax_,nd.gaussian_filter(H.astype(float),1)[:,e_],[l_],colors="#8fd3ff",linewidths=w_,alpha=al_,zorder=2.2) for l_,w_,al_ in ((2000,.55,.85),(1000,1.05,1))]   # the 2.5 km grid ends at 4,500 km: the 10 km grid from there
a.contourf(zx_,zy_,Z_["land"][n_].astype(float),[.5,2],colors=[LND],zorder=3); a.contour(zx_,zy_,Z_["land"][n_].astype(float),[.5],colors="#8fa1b0",linewidths=.5,zorder=3.1)
th=np.linspace(0,2*np.pi,400)
for la,k in ((-60,.3),(-70,1.204)): r=np.hypot(*LL.transform(0,la))/1000; a.plot(r*np.sin(th),r*np.cos(th),color="#8fa1b0",lw=.6,ls=(0,(4,4)),zorder=.9,alpha=.9); a.text(r*np.sin(np.pi*k),r*np.cos(np.pi*k),f"{-la}°S",color=DIM,fontsize=7,ha="center",va="center",zorder=8,path_effects=[pe.withStroke(linewidth=2,foreground=BG)])
q=np.s_[2::7,2::7]; w=W[q]; LZ_=Z_["land"][np.clip(((gy-zx[0])/2.5).round().astype(int),0,len(zx)-1),np.clip(((gx-zx[0])/2.5).round().astype(int),0,len(zx)-1)]; k=(soft>.6)[q]&~LZ_[q]; l=np.hypot(w[...,0],w[...,1])[k]; f_=np.clip(l,3,10)/l*18
for s_,fc_,ec_ in ((few[q][k],BG,"white"),(~few[q][k],"white",BG)): a.quiver(gx[q][k][s_],gy[q][k][s_],(w[...,0][k]*f_)[s_],(w[...,1][k]*f_)[s_],color=fc_,angles="xy",scale_units="xy",scale=1,pivot="mid",width=.002,headwidth=4.6,headlength=4.4,headaxislength=3.6,minlength=0,minshaft=1.2,zorder=5,path_effects=[pe.withStroke(linewidth=1.1,foreground=ec_)])
for t_,x,y in (("Weddell\nSea",-350,2650),("Ross\nSea",-900,-2650),("Amundsen\nSea",-2650,-900),("EAST\nANTARCTICA",1000,250),("WEST\nANTARCTICA",-900,-350),("Antarctic\nPeninsula",-3230,760)): a.text(x,y,t_,color=DIM,ha="center",va="center",style="italic",fontsize=8,zorder=8,path_effects=[pe.withStroke(linewidth=2,foreground=LND if "ANTARCTICA" in t_ else BG)])
a.set_aspect("equal"); a.set_xlim(*X); a.set_ylim(*Y); a.axis("off")
a.add_patch(plt.Rectangle((.67,.785),.33,.215,transform=a.transAxes,fc=BG,ec="none",zorder=3.5)); c=fig.add_axes([.7,.945,.26,.014]); cb=fig.colorbar(ScalarMappable(NM,CM),cax=c,orientation="horizontal",ticks=[0,4,8,12,16]); cb.ax.set_xticklabels(["0","4","8","12","16+"],color=TXT,fontsize=7.5); cb.outline.set_visible(False); cb.ax.tick_params(length=0); c.set_title("Mean drift speed (km per day)" if MODE!="model" else "Drift learned by the equation (km per day)",fontsize=8,color=TXT,pad=4)
b=fig.add_axes([.7,.86,.26,.04]); b.axis("off"); b.set_clip_on(False); b.plot([0,.1],[.5,.5],color="#8fd3ff",lw=1.3); b.text(.14,0,"2,000 m water depth",color=TXT,fontsize=7.5,va="center"); b.plot([0,.1],[0,0],color="#8fd3ff",lw=.7,alpha=.85,clip_on=False); b.text(.14,.5,"1,000 m water depth",color=TXT,fontsize=7.5,va="center"); b.plot([0,.1],[-.5,-.5],color="#8a9aa8",lw=.7,clip_on=False); b.text(.14,-.5,"iceberg tracks",color=TXT,fontsize=7.5,va="center"); [(b.quiver([.05],[y_],[.085],[0],color=fc_,angles="xy",scale_units="xy",scale=1,pivot="mid",units="inches",width=.002*TWO,headwidth=4.6,headlength=4.4,headaxislength=3.6,clip_on=False,path_effects=[pe.withStroke(linewidth=1.1,foreground=ec_)]),b.text(.14,y_,t_,color=TXT,fontsize=7.5,va="center")) for y_,fc_,ec_,t_ in ((-1,"white",BG,"3 or more iceberg families"),(-1.5,BG,"white","1 or 2 iceberg families"))]; b.set_xlim(0,1); b.set_ylim(0,1)
fig.savefig(D+("fig2_map.png" if MODE!="model" else ("model_map_new.png" if NEW else "model_map.png")),dpi=300,facecolor=BG)
