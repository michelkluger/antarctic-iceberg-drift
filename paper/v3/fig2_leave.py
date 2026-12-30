"""Eight options for Figure 2: why do some icebergs leave the shelf edge? Descriptive, real data. Writes out/fig2_leave_1..8.png and out/mockups_fig2_leave.html."""
import os,sys,html,base64; import numpy as np,pandas as pd
sys.argv=["figs"]; V3="C:/Users/miche/iceberg-drift/paper/v3/"; R0="C:/Users/miche/iceberg-drift/"
r={}; exec(open(V3+"fig_mock23.py",encoding="utf-8").read().split("# 2A: cleaned map")[0],r)
plt,INK,SEC,TWO,pe,flat,C,L,D,gf,ground,base,LL,cm=[r[x] for x in "plt INK SEC TWO pe flat C L D gaussian_filter1d ground base LL cm".split()]
from pyproj import Transformer; from scipy.ndimage import map_coordinates as mc; from matplotlib.collections import LineCollection; from matplotlib.colors import LightSource,ListedColormap
sys.path.insert(0,R0+"paper/v2"); from common import RAW,G
BLUE,ORG,ICE="#1f77b4","#e07b1a","#7d8b95"; halo=[pe.withStroke(linewidth=2.5,foreground="white")]; C2=gf(C,15,axis=0,mode="wrap"); wrap=lambda x:(x+L/2)%L-L/2
def done(fig,n): fig.savefig(D+f"fig2_leave_{n}.png",dpi=170,facecolor="white"); plt.close(fig); print("wrote",n,flush=True)
A=pd.read_parquet(D+"leave_ice_strict.parquet"); A=A[np.isfinite(A.real)].reset_index(drop=True); T=pd.read_parquet(R0+"paper/v2/out/tracks.parquet").drop_duplicates(["berg","day"]).sort_values(["berg","day"]); TB={b:q for b,q in T.groupby("berg")}
P=A[["x","y"]].values.astype(float); s0,d0=flat(P); ci=(s0/2).astype(int)%len(C); W=C2[(ci-15)%len(C)]-C2[(ci+15)%len(C)]; W/=np.hypot(*W.T)[:,None]; N=np.c_[W[:,1],-W[:,0]]      # west along the edge, and offshore
chk=np.array([flat((P+N*40))[1],flat((P-N*40))[1]]); print("offshore sign right in",round((chk[0]>chk[1]).mean(),3))
def path(i,h,step=1):
    q=TB[A.berg[i]]; q=q[(q.day>=A.day[i])&(q.day<=A.day[i]+h)]; return q.day.values-A.day[i],q[["x","y"]].values.astype(float)
def endd(i,h):
    t,p=path(i,h); k=np.flatnonzero(np.abs(t-h)<=2); return p[k[-1]] if len(k) else np.full(2,np.nan)
# ice around every start: 30-day mean field in edge coordinates, and daily offshore motion within 250 km
tl=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True); g=np.arange(-300,301,50.); GX,GY=np.meshgrid(g,g); cache=D+"fig2_leave_ice.npz"; DAYS=np.arange(-30,46)
Zn=np.load(RAW+"icemotion_nrt_all.npz"); nx,ny,nd,nv=Zn["x"],Zn["y"],Zn["day"].astype(int),Zn["v"]
if not os.path.exists(cache):
    F=np.full((len(A),2)+GX.shape,np.nan,"f4"); E=np.full((len(A),len(DAYS)),np.nan,"f4")
    def run(gx,gy,dd,v,pr,rows):
        for i in rows:
            q=P[i]+GX[...,None]*-W[i]+GY[...,None]*N[i]; X,Y=pr(q[...,0],q[...,1]); I,J=(Y-gy[0])/(gy[1]-gy[0]),(X-gx[0])/(gx[1]-gx[0]); a,b=max(int(I.min())-1,0),int(I.max())+3; c,e=max(int(J.min())-1,0),int(J.max())+3
            k=np.flatnonzero((dd>=A.day[i]-30)&(dd<=A.day[i]+45))
            if not len(k): continue
            w=v[k[0]:k[-1]+1,a:b,c:e].astype("f4"); rel=dd[k]-A.day[i]; m=(rel>0)&(rel<=30)
            if m.sum()>=20:
                cnt=np.isfinite(w[m][...,0]).sum(0); mean=np.where(cnt[...,None]>=15,np.nansum(w[m],0)/np.maximum(cnt,1)[...,None],np.nan); u=np.stack([mc(mean[...,j],[I-a,J-c],order=1,cval=np.nan) for j in (0,1)],-1); F[i,0],F[i,1]=-(u@W[i]),u@N[i]
            yy,xx=np.meshgrid(gy[a:b],gx[c:e],indexing="ij"); p0=pr(*P[i]); near=np.hypot(xx-p0[0],yy-p0[1])<=250; o=w@N[i].astype("f4"); z=o[:,near[:o.shape[1],:o.shape[2]]]; ok=np.isfinite(z).sum(1)>=5; E[i,rel[ok]+30]=np.nanmean(z[ok],1)
    old=(A.day.values+45<=16436); run(nx,ny,nd,nv,lambda x,y:(x,y),np.flatnonzero(~old)); z=np.load(RAW+"icemotion.npz"); run(z["x"],z["y"],z["day"].astype(int),z["v"],lambda x,y:tl.transform(np.asarray(x)*1000,np.asarray(y)*1000),np.flatnonzero(old)); del z; np.savez(cache,F=F,E=E)
z=np.load(cache); F,E=z["F"],z["E"]; dep=A.dep.values; fam=A.fam.values; print("starts",len(A),"leave",dep.sum(),"families leaving",len(set(fam[dep])))
# D32 --------------------------------------------------------------- shared
t0=pd.Timestamp("1976-01-01"); dn=lambda s:(pd.Timestamp(s)-t0).days; q32=TB["d32"]; dv=dn("2025-05-04")
def draw32(a,l,h,color=INK,lw=3,ax3=None):
    q=q32[(q32.day>=l)&(q32.day<=h)]; p=q[["x","y"]].values.astype(float); t=q.day.values
    a.plot(*p.T,color="white",lw=lw+2.5,zorder=7,solid_capstyle="round")
    for i in range(len(p)-1): a.plot(*p[i:i+2].T,color=color,lw=lw,ls="-" if t[i+1]-t[i]<=10 else (0,(1,1.2)),zorder=8,solid_capstyle="round")
    return p
def field(l,h): k=(nd>=l)&(nd<=h); w=nv[k].astype("f4"); c=np.isfinite(w[...,0]).sum(0); return np.where(c[...,None]>=max(k.sum()//2,3),np.nansum(w,0)/np.maximum(c,1)[...,None],np.nan)
# 1 ----------------------------------------------------------------- D32 in the ice, before and as it leaves
XL,YL=(-1500,150),(1150,2350); w=TWO*.49; h=w*(YL[1]-YL[0])/(XL[1]-XL[0]); fig=plt.figure(figsize=(TWO,h+.45))
for i,(l,hh,t) in enumerate(((dn("2025-02-22"),dv,"Following the edge\n22 Feb – 4 May 2025"),(dv,dn("2025-06-14"),"Leaving with the ice\n4 May – 14 June 2025"))):
    a=fig.add_axes([.505*i,0,.495,h/(h+.45)]); base(a,XL,YL); m=field(l,hh); u,v=m[::-1,:,0],m[::-1,:,1]; sp=np.hypot(u,v); a.streamplot(nx,ny[::-1],np.ma.masked_invalid(u),np.ma.masked_invalid(v),color="#5b7f99",linewidth=.4+1.6*np.nan_to_num(sp)/12,density=5,arrowsize=.8,zorder=3); a.set_xlim(*XL); a.set_ylim(*YL)
    p=draw32(a,l,hh,ORG if i else BLUE); a.plot(*p[-1],"o",ms=9,color=ORG if i else BLUE,mec="white",mew=1.5,zorder=9); a.set_title(t,fontsize=10.5,weight="bold",color=INK,loc="left"); k=int(np.argmin(np.abs(nx-p[:,0].mean()))); print("OPT1",t.replace("\n"," "),"D32 net km",np.hypot(*(p[-1]-p[0])).round(),"ice coverage",np.isfinite(sp).mean().round(2))
done(fig,1)
# 2 ----------------------------------------------------------------- others that passed D32's exit
i32=int(np.flatnonzero((A.berg=="d32")&(A.day==18010))[0]); near=np.flatnonzero(np.hypot(*(P-P[i32]).T)<=60); first=[]; 
for b in sorted(set(A.berg[near])): j=near[A.berg.values[near]==b]; first.append(j[np.argmax(dep[j])] if dep[j].any() else j[-1])
first=[i for i in first if len(path(i,90)[0])>5]; print("OPT2 icebergs at the exit",len(first),"left",int(dep[first].sum()),"ice offshore left/stayed",A.real.values[first][dep[first]].mean().round(2),A.real.values[first][~dep[first]].mean().round(2)); print("  ",[(A.berg[i],bool(dep[i]),round(float(A.real[i]),1),str((t0+pd.Timedelta(days=int(A.day[i]))).date())) for i in first])
fig=plt.figure(figsize=(TWO,TWO*.72)); a=fig.add_axes([0,0,1,1]); X2=(P[i32,0]-900,P[i32,0]+350); Y2=(P[i32,1]-520,P[i32,1]-520+1250*.72); base(a,X2,Y2)
for i in sorted(first,key=lambda i:dep[i]):
    p=path(i,90)[1]; p=np.c_[gf(p[:,0],2),gf(p[:,1],2)]; c=ORG if dep[i] else BLUE; a.plot(*p.T,color="white",lw=4,zorder=5); a.plot(*p.T,color=c,lw=2.4,zorder=6); a.plot(*p[-1],"o",ms=6,color=c,mec="white",mew=1,zorder=7)
a.add_patch(plt.Circle(P[i32],60,fc="none",ec=INK,lw=1.6,zorder=9)); a.text(P[i32,0]+75,P[i32,1]+20,"all pass here",fontsize=10,weight="bold",path_effects=halo,zorder=9)
for y,c,t in ((.95,BLUE,"stayed on the edge"),(.90,ORG,"left within 30 days")): a.plot([.03,.07],[y,y],color=c,lw=3,transform=a.transAxes,zorder=9); a.text(.085,y,t,va="center",transform=a.transAxes,fontsize=10,path_effects=halo,zorder=9)
done(fig,2)
# 3 ----------------------------------------------------------------- average ice around icebergs that stay and leave
fig=plt.figure(figsize=(TWO,TWO*.42))
wy=A[[c for c in A if c.startswith("w") and c[1:].lstrip("-").isdigit()]].mean(axis=1).values; ff_=[np.flatnonzero(fam==u) for u in np.unique(fam)]; rr=np.random.default_rng(1)
def dif(q): q=q[dep[q]&np.isfinite(wy[q])]; return A.real.values[q].mean(),wy[q].mean(),(A.real.values[q]-wy[q]).mean()
bb=[dif(np.concatenate([ff_[j] for j in rr.integers(0,len(ff_),len(ff_))]))[2] for _ in range(2000)]; print("CONTROL leavers: ice offshore this year, other years, difference",np.round(dif(np.arange(len(A))),2),np.percentile(bb,[2.5,97.5]).round(2),"| stayers",A.real.values[~dep].mean().round(2),np.nanmean(wy[~dep]).round(2))
for i,(k,t,c) in enumerate(((~dep,"Icebergs that stay",BLUE),(dep,"Icebergs that leave",ORG))):
    a=fig.add_axes([.02+.5*i,.03,.46,.84]); n=np.isfinite(F[k,0]).sum(0); m=np.where(n>=.3*k.sum(),np.nanmean(F[k],0),np.nan); a.axhspan(-300,0,color="#eef2f5",zorder=0); a.axhspan(0,300,color="#d3e2ed",zorder=0); a.axhline(0,color="#8fb0c4",lw=2,zorder=1); a.streamplot(g,g,m[0],m[1],color="#4d6b7f",linewidth=np.clip(np.nan_to_num(np.hypot(m[0],m[1]))/3,.4,4),density=1.3,arrowsize=1.3,zorder=3)
    e=np.array([endd(j,30) for j in np.flatnonzero(k)])-P[k]; mv=np.array([-(e*W[k]).sum(1),(e*N[k]).sum(1)]); mm=np.nanmean(mv,1); print("OPT3/6",t,"iceberg 30 d (along east+, offshore)",mm.round(1),"ice 30 d at iceberg",(m[:,6,6]*30).round(1)); a.annotate("",mm,(0,0),arrowprops=dict(arrowstyle="-|>,head_width=.6,head_length=.9",color=c,lw=5,shrinkA=0,shrinkB=0),zorder=6); a.plot(0,0,"s",ms=13,color="white",mec=INK,mew=2,zorder=7); a.set_xlim(-300,300); a.set_ylim(-150,300); a.set_xticks([]); a.set_yticks([]); a.set_title(t,fontsize=12,weight="bold",color=INK); a.text(-285,280,"open sea",va="top",style="italic",color=SEC,path_effects=halo); a.text(-285,-140,"land side",style="italic",color=SEC,path_effects=halo); a.text(290,8,"shelf edge",ha="right",va="bottom",fontsize=9,color=SEC,path_effects=halo)
done(fig,3)
# 4 ----------------------------------------------------------------- every path from one point, coloured by the ice
fig=plt.figure(figsize=(TWO,TWO*.62)); a=fig.add_axes([.01,.01,.98,.98]); a.axhspan(-300,0,color="#eef2f5",zorder=0); a.axhspan(0,700,color="#dbe8f1",zorder=0); cnt=[0,0,0]; COL=["#9cc3e0","#5b7f99",ORG]
seen={}; order=[]
for i in range(len(A)):
    if A.day[i]-seen.get(A.berg[i],-999)>=30: seen[A.berg[i]]=A.day[i]; order.append(i)
for i in np.random.default_rng(0).permutation(order):
    t,p=path(i,90)
    if len(p)<10 or t[-1]<60: continue
    s,d=flat(p); x=wrap(s-s[0]); y=d-d[0]; x,y=gf(x,4),gf(y,4); x,y=x-x[0],y-y[0]; k=0 if A.real[i]<1.2 else 1 if A.real[i]<2.4 else 2; cnt[k]+=1; a.plot(x,y,color=COL[k],lw=.9 if k<2 else 1.2,alpha=.7,zorder=3)
print("OPT4 paths by ice group",cnt); a.axhline(0,color="white",lw=1.5,zorder=1); a.plot(0,0,"o",ms=12,mfc="white",mec=INK,mew=2,zorder=9); a.set_xlim(-1100,250); a.set_ylim(-230,600); a.axis("off")
for y,c,t in ((.95,ORG,"ice moving offshore fast (over 2.4 km/day)"),(.90,COL[1],"in between"),(.85,COL[0],"ice hardly moving offshore (under 1.2 km/day)")): a.plot([.03,.07],[y,y],color=c,lw=3,transform=a.transAxes,zorder=9); a.text(.085,y,t,va="center",transform=a.transAxes,fontsize=10,zorder=9)
a.plot([-1060,-860],[-200,-200],color=INK,lw=2.5,zorder=9); a.text(-960,-190,"200 km",ha="center",va="bottom",fontsize=9,zorder=9); a.text(240,-12,"land side",ha="right",va="top",style="italic",color=SEC,zorder=9); a.text(240,12,"open sea",ha="right",va="bottom",style="italic",color=SEC,zorder=9); done(fig,4)
# 5 ----------------------------------------------------------------- where the exits are
fig=plt.figure(figsize=(TWO,TWO)); a=fig.add_axes([0,0,1,1]); ground(a,lines=False); a.set_xlim(-3050,3000); a.set_ylim(-2600,3800)
for i in range(0,len(A)):
    if not dep[i]: a.plot(*path(i,10)[1].T,color=BLUE,lw=1.6,alpha=.35,zorder=4)
for i in np.flatnonzero(dep): p=path(i,90)[1]; a.plot(gf(p[:,0],2),gf(p[:,1],2),color=ORG,lw=1.3,alpha=.75,zorder=5)
lon=A.lon.values; w_=(lon>=-60)&(lon<0); print("OPT5 leave share Weddell 60W-0",dep[w_].mean().round(3),"elsewhere",dep[~w_].mean().round(3),"share of departures in Weddell",w_[dep].mean().round(2),"families",len(set(fam[dep&w_])),len(set(fam[dep&~w_])))
for y,c,t in ((.97,BLUE,"on the edge"),(.94,ORG,"the 90 days after leaving")): a.plot([.03,.07],[y,y],color=c,lw=3,transform=a.transAxes,zorder=9); a.text(.085,y,t,va="center",transform=a.transAxes,fontsize=10,path_effects=halo,zorder=9)
done(fig,5)
# 6 ----------------------------------------------------------------- icebergs and ice, side by side, by ice speed
fig=plt.figure(figsize=(TWO,2.45)); GR=((-99,1.2,"Ice hardly moves offshore"),(1.2,2.4,"In between"),(2.4,99,"Ice moves offshore fast")); cc=F[:,:,5:8,5:8].reshape(len(A),2,-1)
for i,(l,hh,t) in enumerate(GR):
    k=np.flatnonzero((A.real.values>=l)&(A.real.values<hh)); e=np.array([endd(j,30) for j in k])-P[k]; mb=np.array([np.nanmean(-(e*W[k]).sum(1)),np.nanmean((e*N[k]).sum(1))]); mi=np.nanmean(np.nanmean(cc[k],2),0)*30; print("OPT6",t,"iceberg",mb.round(),"ice",mi.round()); a=fig.add_axes([.01+.333*i,.02,.315,.84]); a.axhspan(-60,0,color="#eef2f5"); a.axhspan(0,200,color="#d3e2ed")
    a.arrow(0,0,*mi,width=7,head_width=22,head_length=20,length_includes_head=True,color="white",ec="#8fa6b5",lw=1,zorder=3); a.arrow(0,0,*mb,width=5,head_width=16,head_length=15,length_includes_head=True,color=ORG if i==2 else BLUE,lw=0,zorder=4); a.plot(0,0,"o",ms=9,mfc="white",mec=INK,mew=2,zorder=5); a.set_xlim(-230,50); a.set_ylim(-60,190); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_title(t,fontsize=10,weight="bold",color=INK)
done(fig,6)
# 7 ----------------------------------------------------------------- the ice, day by day, around a departure
fig=plt.figure(figsize=(TWO,3.8)); a=fig.add_axes([.1,.15,.87,.8]); rg=np.random.default_rng(0)
for k,c,t in ((~dep,BLUE,"icebergs that stay"),(dep,ORG,"icebergs that leave")):
    e=E[k]; ff=fam[k]; U=np.unique(ff); ix=[np.flatnonzero(ff==u) for u in U]; sm=lambda v:gf(v,2); B=np.array([sm(np.nanmean(e[np.concatenate([ix[j] for j in rg.integers(0,len(U),len(U))])],0)) for _ in range(400)]); y=sm(np.nanmean(e,0)); a.fill_between(DAYS,*np.percentile(B,[2.5,97.5],axis=0),color=c,alpha=.18,lw=0); a.plot(DAYS,y,color=c,lw=2.6); a.text(-29,y[2]+.35,t,color=INK,weight="bold",fontsize=10,path_effects=halo); print("OPT7",t,"before",np.nanmean(e[:,:30]).round(2),"0-30 d",np.nanmean(e[:,31:61]).round(2))
a.axvspan(0,30,color="#f3ead9",zorder=0); a.text(15,.97,"iceberg leaves in here",ha="center",va="top",transform=a.get_xaxis_transform(),fontsize=9,color=SEC); a.axhline(0,color=INK,lw=.7); a.set_xlim(-30,45); a.set_ylim(-.3,4.6); a.set_xlabel("Days"); a.set_ylabel("Ice motion offshore (km/day)"); done(fig,7)
# 8 ----------------------------------------------------------------- the drop, seen from the side
H=np.abs(G["hs"]); X8,Y8=(-1350,350),(1350,2400); jx=np.arange(int((X8[0]+5000)/10),int((X8[1]+5000)/10)+1); iy=np.arange(int((Y8[0]+5000)/10),int((Y8[1]+5000)/10)+1); hh=H[np.ix_(iy,jx)]; ld=~np.isfinite(hh)|(np.nan_to_num(hh)<20); zz=-np.where(ld,0,hh)/1000; from scipy.ndimage import gaussian_filter; zz=gaussian_filter(zz,1.2); xx,yy=np.meshgrid(-5000+10*jx,-5000+10*iy)
cmap=plt.get_cmap("Blues_r"); rgb=cmap(np.clip(.12+.85*(zz+5)/5,0,.97)); rgb[ld]=(.93,.92,.89,1); rgb=LightSource(320,45).shade_rgb(rgb[...,:3],zz*40,blend_mode="soft",vert_exag=1.2); rgb[ld]=(.80,.77,.71); print("OPT8 land share",ld.mean().round(2)); fig=plt.figure(figsize=(TWO,TWO*.62)); a=fig.add_axes([-.18,-.28,1.36,1.55],projection="3d",computed_zorder=False); a.plot_surface(xx,yy,zz,facecolors=rgb,rstride=1,cstride=1,lw=0,antialiased=False,shade=False,zorder=1)
q=q32[(q32.day>=dn("2024-11-26"))&(q32.day<=dn("2025-08-15"))]; p=q[["x","y"]].values.astype(float); sh=mc(zz,[(p[:,1]-yy[0,0])/10,(p[:,0]-xx[0,0])/10],order=1,mode="nearest"); a.plot(p[:,0],p[:,1],sh+.05,color="#0c2a40",lw=1.2,alpha=.6,zorder=4)
for m,c in ((q.day.values<=dv,BLUE),(q.day.values>=dv,ORG)): a.plot(p[m,0],p[m,1],np.full(m.sum(),.35),color="white",lw=5.5,zorder=5); a.plot(p[m,0],p[m,1],np.full(m.sum(),.35),color=c,lw=3.4,zorder=6)
a.set_box_aspect((1700,1050,300)); a.view_init(38,105); a.set_axis_off(); done(fig,8)
# gallery
MSG=[("D32 leaves when the ice moves offshore","Thin lines: how the sea ice moves (thicker is faster). Bold: D32. Dotted: gaps in its record."),("Same place, different fates","Every iceberg that passed D32's exit, and its next 90 days."),("Around icebergs that leave, the ice flows out to sea","Average ice motion around all icebergs, turned so the shelf edge is horizontal. Bold arrow: the iceberg."),("The ice opens the way out","Every iceberg moved to the same start; 90 days of travel, coloured by how the ice moved."),("The way out is mostly in the Weddell Sea","All icebergs on the edge, and the ones that left."),("Icebergs go out when the ice goes out","White arrow: average ice motion in 30 days. Coloured: average iceberg."),("The ice moves offshore as icebergs leave","Average ice motion near the iceberg, day by day."),("Off the cliff","The sea floor seen from the side: D32 follows the drop (blue), then heads over deep water (orange).")]
b64=lambda n: base64.b64encode(open(D+f"fig2_leave_{n}.png","rb").read()).decode()
open(D+"mockups_fig2_leave.html","w",encoding="utf-8").write('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Figure 2: why icebergs leave</title><style>body{font:16px/1.45 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#1c2329;background:#fff}h2{margin:3rem 0 .2rem}p{margin:.2rem 0 .8rem;color:#55616b}img{width:100%;border:1px solid #dde3e8}</style><h1>Figure 2: why do some icebergs leave the edge?</h1>'+"".join(f'<h2>{i}. {html.escape(t)}</h2><p>{html.escape(c)}</p><img alt="{html.escape(t)}" src="data:image/png;base64,{b64(i)}">' for i,(t,c) in enumerate(MSG,1))+"</html>"); print("gallery written")
