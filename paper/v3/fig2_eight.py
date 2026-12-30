"""Eight options for Figure 2, real data, one message each. Writes out/fig2_opt_1..8.png and out/mockups_fig2_eight.html. Rule for option 1 in stopgo/PREREG.md."""
import os,sys,subprocess,html; import numpy as np,pandas as pd
sys.argv=["figs"]; V3="C:/Users/miche/iceberg-drift/paper/v3/"; R0="C:/Users/miche/iceberg-drift/"; SFI="C:/Users/miche/SFI-private"
r={}; exec(open(V3+"fig_mock23.py",encoding="utf-8").read().split("# 2A: cleaned map")[0],r)
plt,INK,SEC,LAND,COAST,TWO,pe,flat,C,s,L,lonC,V,P,near,fam,al,m,f,D,gf,ground=[r[x] for x in "plt INK SEC LAND COAST TWO pe flat C s L lonC V P near fam al m f D gaussian_filter1d ground".split()]
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse
BLUE,ORG,GREY="#1f77b4","#e07b1a","#9aa3aa"; SEAC="#e6eef4"; C2=gf(C,15,axis=0,mode="wrap"); SP=flat(P)[0]; halo=[pe.withStroke(linewidth=2.5,foreground="white")]
def new(h,box=(.1,.14,.87,.82)): fig=plt.figure(figsize=(TWO,h)); return fig,fig.add_axes(box)
def done(fig,n): fig.savefig(D+f"fig2_opt_{n}.png",dpi=170,facecolor="white"); plt.close(fig); print("wrote",n,flush=True)
wrap=lambda x: (x+L/2)%L-L/2
def west_off(p): u=p/np.hypot(*p.T)[...,None] if p.ndim>1 else p/np.hypot(*p); return np.stack([-u[...,1],u[...,0]],-1),u      # due west and offshore at p
# 1 ---------------------------------------------------------------- the bend test
nb=int(L//100); cen=(np.arange(nb)+.5)*100; ci=(cen/2).astype(int); T=C2[(ci-25)%len(C)]-C2[(ci+25)%len(C)]; w_,o_=west_off(C2[ci]); edge=np.degrees(np.arctan2((T*o_).sum(1),(T*w_).sum(1)))
J=[np.flatnonzero(near&(np.abs(wrap(SP-c))<=100)) for c in cen]; ok=np.array([len(set(fam[j]))>=3 for j in J])&(np.abs(edge)<=90)
F,fi=np.unique(fam,return_inverse=True); wm,om=west_off(P); vw,vo=(V*wm).sum(1),(V*om).sum(1)
def berg(W=None):
    out=np.full(nb,np.nan)
    for b in np.flatnonzero(ok):
        j=J[b]; w=np.ones(len(j)) if W is None else W[fi[j]]
        if w.sum()>0: out[b]=np.degrees(np.arctan2((w*vo[j]).sum(),(w*vw[j]).sum()))
    return out
def slope(x,y): k=np.isfinite(x)&np.isfinite(y); return np.polyfit(x[k],y[k],1)[0]
g=np.random.default_rng(0); ang=berg(); e_=np.where(ok,edge,np.nan); sl=slope(e_,ang); B=[slope(e_,berg(np.bincount(g.integers(0,len(F),len(F)),minlength=len(F)).astype(float))) for _ in range(1000)]; lo,hi=np.percentile(B,[2.5,97.5])
ctl=[slope(np.where(np.abs(np.roll(edge,k))<=90,np.roll(edge,k),np.nan),ang) for k in range(10,nb-9)]
print(f"OPT1 pieces {ok.sum()} families {len(set(fam[near]))} slope {sl:.2f} [{lo:.2f}, {hi:.2f}]",("FOLLOW" if lo>.5 else "NOT SHOWN"),"control mean",round(np.mean(ctl),2),"range",np.round([min(ctl),max(ctl)],2),"corr",round(np.corrcoef(edge[ok],ang[ok])[0,1],2),"within 20 deg of edge",round((np.abs(ang-edge)[ok]<=20).mean(),2),"of due west",round((np.abs(ang)[ok]<=20).mean(),2))
fig=plt.figure(figsize=(TWO,5.6)); a=fig.add_axes([.17,.12,.66,.85]); a.axhline(0,color=ORG,lw=2,zorder=1); a.plot([-90,90],[-90,90],color=INK,lw=2,zorder=1); a.plot(edge[ok],ang[ok],"o",ms=6,color=BLUE,mec="white",mew=.7,zorder=3)
a.text(-86,5,"if they only went west",color=ORG,fontsize=9,weight="bold",va="bottom",path_effects=halo,zorder=4); a.text(-66,-62,"if they follow the edge",color=INK,fontsize=9,weight="bold",rotation=45,rotation_mode="anchor",ha="center",va="bottom",path_effects=halo,zorder=4)
a.set_xlim(-90,90); a.set_ylim(-90,90); a.set_aspect("equal"); tk=[-90,-45,0,45,90]; tl=["90°\ntowards\nland","45°","due\nwest","45°","90°\ntowards\nopen sea"]; a.set_xticks(tk,tl); a.set_yticks(tk,tl); a.get_yticklabels()[0].set_va("bottom"); a.set_xlabel("Direction of the shelf edge"); a.set_ylabel("Direction of the icebergs"); print("OPT1 outside axes",int((np.abs(ang[ok])>90).sum())); done(fig,1)
# 2 ---------------------------------------------------------------- swimming lanes
q=pd.read_csv(R0+"paper/v2/out/mid50_contours.csv").iloc[:5]; km=q.along*30; fig,a=new(3.6,(.17,.17,.80,.79)); a.set_xlim(215,0); a.set_ylim(4.5,-.5)
for i,(v,l,h) in enumerate(zip(km,q.alo*30,q.ahi*30)):
    a.axhspan(i-.5,i+.5,color=["#f3f7fa","#e3edf4","#cfe0ec","#bdd3e3","#a9c4d8"][i],zorder=0); a.axhline(i+.5,color="white",lw=2,zorder=1); c=BLUE if i==2 else "#5f7382"
    a.arrow(0,i,v,0,width=.16,head_width=.44,head_length=9,length_includes_head=True,color=c,lw=0,zorder=3); a.text(v+7,i,f"{v:.0f} km",ha="right",va="center",fontsize=13 if i==2 else 10,weight="bold",color=c,zorder=4)
a.set_yticks(range(5),["under 0.5 km","0.5–1 km","1–2 km\n(shelf edge)","2–3.5 km","over 3.5 km"]); a.set_ylabel("Water depth"); a.tick_params(axis="y",length=0); a.set_xticks([0,50,100,150,200]); a.set_xlabel("Westward travel along the slope in 30 days (km)"); print("OPT2 km",km.round().tolist()); done(fig,2)
# tracks in edge coordinates, used by 3, 4 and 6
S,Y=flat(f[["x","y"]].values); f=f.assign(s=S,d=Y); u=f.drop_duplicates(["seg","day"]).set_index(["seg","day"])
def pairs(h,step):
    a_=f[(f.day%step==0)&(f.d.abs()<=50)].drop_duplicates(["seg","day"]); e=u.reindex(pd.MultiIndex.from_arrays([a_.seg,a_.day+h])); b=u.reindex(pd.MultiIndex.from_arrays([a_.seg,a_.day-30]))
    k=np.isfinite(e.x.values)&(np.hypot(a_.x.values-b.x.values,a_.y.values-b.y.values)>=15); return a_.family.values[k],wrap(e.s.values-a_.s.values)[k],(e.d.values-a_.d.values)[k]
# 3 ---------------------------------------------------------------- the rail
fa,ds,dd=pairs(90,30); print("OPT3 starts",len(ds),"families",len(set(fa)),"west",round((ds<0).mean(),2),"along pct 5/50/95",np.percentile(ds,[5,50,95]).round(),"across",np.percentile(dd,[5,50,95]).round(),"within 50 km across",round((np.abs(dd)<=50).mean(),2),"over 100 km along",round((np.abs(ds)>100).mean(),2)); XL=(-1500,400); YL=(-250,450); h=TWO*.86*(YL[1]-YL[0])/(XL[1]-XL[0]); print("OPT3 outside axes",int(((ds<XL[0])|(ds>XL[1])|(dd<YL[0])|(dd>YL[1])).sum()))
H=h+.75; fig,a=new(H,(.11,.62/H,.86,h/H)); a.axhspan(-50,50,color="#cfe0ec",zorder=0); a.plot(ds,dd,"o",ms=2.6,color=BLUE,alpha=.45,mew=0,zorder=2); a.plot(0,0,"o",ms=11,mfc="white",mec=INK,mew=2,zorder=5); a.text(35,20,"all start\nhere",fontsize=9,weight="bold",va="bottom",path_effects=halo,zorder=6)
a.set_xlim(*XL); a.set_ylim(*YL); a.set_aspect("equal"); a.text(XL[0]+20,YL[1]-20,"open sea",va="top",style="italic",color=SEC); a.text(XL[0]+20,YL[0]+20,"land side",style="italic",color=SEC); a.set_xlabel("Along the shelf edge after 90 days (km, west is left)"); a.set_ylabel("Across the edge (km)"); done(fig,3)
# 4 ---------------------------------------------------------------- the timetable
a_=f[(f.day%30==0)&(f.d.abs()<=100)].drop_duplicates(["seg","day"]); e=u.reindex(pd.MultiIndex.from_arrays([a_.seg,a_.day+30])); x0,x1=a_.s.values,e.s.values; mv=wrap(x1-x0); k=np.isfinite(mv)&(np.abs(e.d.values)<=100); big=k&(np.abs(mv)>=15); print("OPT4 30-day moves",k.sum(),"of 15 km or more",big.sum(),"west",round((mv[big]<0).mean(),3),"families",a_.family[big].nunique())
yr=1976+a_.day.values/365.25      # day 0 = 1 Jan 1976
k&=np.abs(x1-x0)<L/2; sg=np.stack([np.c_[x0,yr],np.c_[x1,yr+30/365.25]],1); fig,a=new(5.6,(.09,.09,.88,.86)); a.add_collection(LineCollection(sg[k&(mv<=-15)],colors=BLUE,lw=1.3,zorder=2)); a.add_collection(LineCollection(sg[k&(np.abs(mv)<15)],colors="#c3cad0",lw=.8,zorder=1)); a.add_collection(LineCollection(sg[k&(mv>=15)],colors=ORG,lw=1.6,zorder=3)); a.set_xlim(0,L); a.set_ylim(2026.4,1992); a.set_yticks([1995,2000,2005,2010,2015,2020,2025]); a.set_ylabel("Year")
tk=[(-30,"30° W"),(0,"0°"),(60,"60° E"),(120,"120° E"),(180,"180°"),(-120,"120° W"),(-75,"75° W")]; a.set_xticks([s[np.argmin(np.abs((lonC-z+180)%360-180))] for z,_ in tk],[t for _,t in tk]); a.set_xlabel("Position along the shelf edge")
for x,t,c in ((0,"moving west",BLUE),(.2,"moving east",ORG),(.4,"hardly moving","#8a949c")): a.text(x,1.02,t,transform=a.transAxes,color=c,weight="bold",fontsize=9)
done(fig,4)
# 5 ---------------------------------------------------------------- iceberg against current (fig_slope.py, 1992-2009)
code=open(R0+"scripts/covbasis/fig_slope.py",encoding="utf-8").read().split("BL,AQ,INK,MU=")[0]+'\nr.to_csv("'+V3+'out/fig2_opt_5.csv",index=False)\n'; tmp=R0+"scripts/covbasis/_opt5_tmp.py"; open(tmp,"w",encoding="utf-8").write(code)
try: p_=subprocess.run(["uv","run","--no-project","--python","3.13","--with",SFI,*sum((["--with",x] for x in ("pandas","pyarrow","scipy","pyproj","shapely","matplotlib")),[]),"python",tmp,"x"],cwd=R0,capture_output=True,text=True,env={**os.environ,"PYTHONPATH":SFI,"PYTHONUTF8":"1"})
finally: os.remove(tmp)
print("OPT5",p_.stdout[-1400:],p_.stderr[-1500:] if p_.returncode else "")
if p_.returncode==0:
    z=pd.read_csv(V3+"out/fig2_opt_5.csv").sort_values("lon"); fig,a=new(3.7,(.09,.13,.88,.82)); a.fill_between(z.lon,z.lo,z.hi,color=BLUE,alpha=.16,lw=0); a.plot(z.lon,z.berg,"-o",color=BLUE,lw=2.4,ms=6); a.plot(z.lon,z.cur,"-s",color="#1a9e77",lw=2.4,ms=5.5); a.axhline(0,color=INK,lw=.7); a.set_xticks(range(-180,181,60),["180°","120° W","60° W","0°","60° E","120° E","180°"]); a.set_ylabel("Westward speed along the slope (km/day)"); i=z.berg.values.argmax(); a.annotate("icebergs",(z.lon.values[i],z.berg.values[i]),(12,2),textcoords="offset points",color=BLUE,weight="bold",fontsize=11); a.annotate("ocean current",(z.lon.values[i],z.cur.values[i]),(38,-62),textcoords="offset points",ha="left",color="#1a9e77",weight="bold",fontsize=11); done(fig,5)
# 6 ---------------------------------------------------------------- the corner: sharpest turn of the edge within 300 km that at least 10 families passed
CS=gf(C,25,axis=0,mode="wrap"); tn=lambda i,o: (lambda v: np.degrees(np.arctan2(v[1],v[0])))(CS[(i+o-20)%len(C)]-CS[(i+o+20)%len(C)]); best=None
for b in range(nb):
    j=np.flatnonzero(near&(np.abs(wrap(SP-cen[b]))<=150)); n=[len(set(fam[near&(np.abs(wrap(SP-cen[b]-o))<=75)])) for o in (-125,125)]
    if min(n)<10 or not -60<lonC[ci[b]]<180: continue
    t=abs((tn(ci[b],62)-tn(ci[b],-62)+180)%360-180)
    if best is None or t>best[0]: best=(t,b,n)
t,b,n=best; c0=C2[ci[b]]; W=260; print("OPT6 bend",round(t),"deg at lon",round(lonC[ci[b]],1),"families either side",n)
fig=plt.figure(figsize=(TWO*.8,TWO*.8)); a=fig.add_axes([.01,.01,.98,.98]); r["base"](a,(c0[0]-W,c0[0]+W),(c0[1]-W,c0[1]+W)); fw=f[(np.abs(f.x-c0[0])<W*1.3)&(np.abs(f.y-c0[1])<W*1.3)]; cnt=0
for sg_,q in fw.groupby("seg"):
    q=q.sort_values("day"); p=q[["x","y"]].values; cut=np.r_[0,np.flatnonzero(np.diff(q.day.values)>10)+1,len(q)]
    for i0,i1 in zip(cut[:-1],cut[1:]):
        w=p[i0:i1]
        if len(w)<5 or np.hypot(*(w[-1]-w[0]))<150: continue
        w=np.c_[gf(w[:,0],1.5),gf(w[:,1],1.5)]; cnt+=1; a.plot(*w.T,color=BLUE,lw=1.2,alpha=.65,zorder=4); c_=np.r_[0,np.cumsum(np.hypot(*np.diff(w,axis=0).T))]; i=np.searchsorted(c_,c_[-1]*.6); i=min(max(i,3),len(w)-1); v=w[i]-w[i-3]
        if np.hypot(*v)>3: a.annotate("",w[i],w[i]-v/np.hypot(*v)*12,arrowprops=dict(arrowstyle="-|>,head_width=.25,head_length=.45",color="#0c3a5a",lw=1),zorder=5)
print("OPT6 tracks",cnt,"families",fw.family.nunique()); a.plot([c0[0]-W*.93,c0[0]-W*.93+100],[c0[1]-W*.93]*2,color=INK,lw=2.5,zorder=8); a.text(c0[0]-W*.93+50,c0[1]-W*.9,"100 km",ha="center",va="bottom",fontsize=9,path_effects=halo,zorder=8); done(fig,6)
# 7 ---------------------------------------------------------------- summer against autumn, East Antarctica, arrows to map scale
mo=m.month.values; X,Yl=(-100,2950),(-2450,2650); st=400; fig=plt.figure(figsize=(TWO,TWO/2*(Yl[1]-Yl[0])/(X[1]-X[0])*.99+.3)); k7=near&np.asarray(r["k"]); tot={}
sp7={n_:[(lambda j:(al[j].mean() if len(set(fam[j]))>=3 else np.nan))(np.flatnonzero(k7&np.isin(mo,ms)&(np.abs(wrap(SP-c))<=st/2))) for c in np.arange(st/2,L,st)] for n_,ms in (("Summer (Dec–Feb)",(12,1,2)),("Autumn (Mar–May)",(3,4,5)))}; both=np.isfinite(np.array(list(sp7.values()))).all(0)
for q_,(n_,v_) in enumerate(sp7.items()):
    a=fig.add_axes([.5*q_,0,.495,.95]); ground(a,lines=False); a.set_xlim(*X); a.set_ylim(*Yl); a.plot(*np.r_[C2,C2[:1]].T,color="#cdd6dc",lw=1.2,zorder=4); a.set_title(n_,fontsize=11,weight="bold",color=INK,pad=3); vs=[]
    for i,c in enumerate(np.arange(st/2,L,st)):
        l=lonC[int(c/2)]
        if not both[i] or not 0<=l<=160 or v_[i]<=0: continue
        vs.append(v_[i]); i0=int((c+st/2)/2); ii=np.arange(i0,i0-max(int(v_[i]*30/2),4),-1)%len(C); w=C2[ii]; w=w+w/np.hypot(*w.T)[:,None]*70; a.plot(*w.T,color=BLUE if q_ else ORG,lw=3.2,zorder=6,solid_capstyle="butt"); a.annotate("",w[-1]+(w[-1]-w[-3])*6,w[-1],arrowprops=dict(arrowstyle="-|>,head_width=.35,head_length=.55",color=BLUE if q_ else ORG,lw=1.5,shrinkA=0,shrinkB=0),zorder=7)
    a.text(900,100,f"{np.mean(vs)*30:.0f} km\nin 30 days",ha="center",va="center",fontsize=15,weight="bold",color=BLUE if q_ else ORG,zorder=8); print("OPT7",n_,"pieces",len(vs),"mean km/day",round(np.mean(vs),2))
done(fig,7)
# 8 ---------------------------------------------------------------- 100 dots
d=pd.read_parquet(D+"leave_ice_strict.parquet"); d=d[np.isfinite(d.real)]; fig=plt.figure(figsize=(TWO,3.1))
for i,(l,h,t) in enumerate(((-99,1.2,"Ice hardly moves offshore\n(under 1.2 km/day)"),(1.2,2.4,"In between\n(1.2–2.4 km/day)"),(2.4,99,"Ice moves offshore fast\n(over 2.4 km/day)"))):
    y=d.dep[(d.real>=l)&(d.real<h)]; n=int(round(100*y.mean())); print("OPT8",l,h,"starts",len(y),"left",int(y.sum()),round(100*y.mean(),1)); a=fig.add_axes([.02+.33*i,.17,.3,.66]); gx,gy=np.meshgrid(range(10),range(10)); c=np.where(np.arange(100)<n,ORG,"#c9d6df"); a.scatter(gx.ravel(),gy.ravel(),s=70,c=c,lw=0); a.set_aspect("equal"); a.set_xlim(-.7,9.7); a.set_ylim(9.7,-.7); a.axis("off"); a.set_title(t,fontsize=9.5,color=INK); fig.text(.17+.33*i,.06,f"{n} of 100 leave",ha="center",fontsize=13,weight="bold",color=ORG)
done(fig,8)
# gallery -----------------------------------------------------------------
import base64
MSG=[("When the edge bends, icebergs bend with it","Each dot is one 100 km piece of the shelf edge."),("The shelf edge is a fast lane","Arrow = travel in 30 days, by water depth."),("The edge works like a rail","Every iceberg moved to the same start; each dot is where one is 90 days later. Band: 50 km either side."),("Almost all the traffic goes one way","One line per iceberg, like a train timetable. Lines falling to the left move west."),("Icebergs are fast where the current is fast","Speed around the coast, 1992–2009."),("Watch them take the corner","Real tracks at the sharpest busy bend (33° E). Lines: depth."),("The lane speeds up in autumn","Arrows are 30 days of travel, drawn to map scale."),("Few leave, and moving ice takes them","Out of 100 icebergs on the edge, how many leave within 30 days.")]
b64=lambda n: base64.b64encode(open(D+f"fig2_opt_{n}.png","rb").read()).decode()
open(D+"mockups_fig2_eight.html","w",encoding="utf-8").write('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Figure 2: eight options</title><style>body{font:16px/1.45 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#1c2329;background:#fff}h2{margin:3rem 0 .2rem}p{margin:.2rem 0 .8rem;color:#55616b}img{width:100%;border:1px solid #dde3e8}</style><h1>Figure 2: eight options</h1>'+"".join(f'<h2>{i}. {html.escape(t)}</h2><p>{html.escape(c)}</p><img alt="{html.escape(t)}" src="data:image/png;base64,{b64(i)}">' for i,(t,c) in enumerate(MSG,1))+"</html>"); print("gallery written")
