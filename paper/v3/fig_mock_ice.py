"""Mockups for Figure 3 (pack ice). Rule for the time shift in scripts/stopgo/PREREG.md, 2026-12-26. Run: python fig_mock_ice.py"""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import shutil; from matplotlib.lines import Line2D
s_=open("s4_ice.py",encoding="utf-8").read().split("real = Ua[0, 0]")[0]; a_="off = [0, 365, -365, 730, -730, 1095, -1095]"; assert s_.count(a_)==1
SH=[-30,-20,-10,0,10,20,30]; E={}; exec(s_.replace(a_,f"off = {SH+[365]}"),E)
a,Va,Ua,U,fam,P,Q,t=[E[k] for k in ("a","Va","Ua","U","fam","P","Q","t")]; vcorr,boot,G,bat=[E[k] for k in ("vcorr","boot","G","bat")]
ok=lambda *x:np.logical_and.reduce([np.isfinite(q).all(1) for q in x]); base=E["dense"]&E["win"]; real,nxt=Ua[0,0],Ua[365,0]
m0=vcorr(real,Va,fam,base); print("check against s4_ice (0.431)",m0); assert abs(m0["corr"]-.431)<.002
def leg(ax,**k): ax.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=5,mec="white",label="ice of the same days"),Line2D([],[],marker="o",color=CTL,ms=5,mfc="white",label="control: ice one year later")],**k)
def done(fig,n): fig.savefig(D+f"fig3_ice_mock_{n}.png",dpi=220); plt.close(fig)
def one(w=4.6,h=3.5): f=plt.figure(figsize=(w,h)); return f,f.add_axes([.13,.14,.83,.75])

# 1 two lines
f,x=one(); ed=np.array([-90,-50,-30,-18,-9,0,9,18,30,50,90.])
for u,c,mf in ((nxt,CTL,"white"),(real,OBS,OBS)):
    k=base&ok(u,Va); X,Y,F=u[k].ravel(),Va[k].ravel(),np.repeat(fam[k],2); b=np.digitize(X,ed)-1; B=range(len(ed)-1)
    g=lambda q:np.array([Y[q][b[q]==i].mean() if (b[q]==i).any() else np.nan for i in B]); v=g(np.arange(len(X))); lo,hi=boot(F,g); xm=[X[b==i].mean() for i in B]
    x.fill_between(xm,lo,hi,color=c,alpha=.18,lw=0); x.plot(xm,v,"-o",color=c,mfc=mf,mec="white" if mf==OBS else c,ms=5); print("1",np.round(xm,0),np.round(v,1))
x.axhline(0,color=RULE,lw=.6,zorder=0); x.axvline(0,color=RULE,lw=.6,zorder=0); x.set_xlabel("Ice motion, departure from usual (km per 10 days)"); x.set_ylabel("Iceberg motion, departure from usual (km per 10 days)"); leg(x,loc="upper left"); panel(x,"","Icebergs move with the pack ice of the same days",x=-.03); done(f,1)

# 2 cover ladder, distant ice, from ice.csv
r=pd.read_csv(OUT+"ice.csv"); f,x=one(); x.set_position([.24,.14,.72,.75]); L=[("Dense ice, Apr–Oct","dense Apr-Oct"),("Dense ice, Nov–Mar","dense Nov-Mar"),("Loose ice","loose all year"),("Open water","open all year")]
for i,(_,c) in enumerate(L):
    for d,dy,col,mf in (("ice",-.1,OBS,OBS),("ice next year",.14,CTL,"white")): z=r[(r.case==c)&(r.driver==d)].iloc[0]; x.plot([z.lo,z.hi],[i+dy]*2,color=col); x.plot(z["corr"],i+dy,"o",color=col,mfc=mf,ms=6)
x.set_yticks(range(4),[l for l,_ in L]); x.tick_params(axis="y",labelcolor=INK,length=0); x.set_ylim(3.6,-.6); x.set_xlim(-.06,.6); x.axvline(0,color=RULE,lw=.8,zorder=0); x.grid(axis="x"); x.set_xlabel("Correlation with ice motion"); leg(x,loc="lower right"); panel(x,"","The link with the ice weakens as the ice opens"); done(f,2)

# 3 longest unbroken chain of 10-day moves in dense winter ice, picked by length only
k=base&ok(U[0,0],U[365,0]); ix={(s,d):i for i,(s,d) in enumerate(zip(a.seg,t)) if k[i]}; best=[]
for (s,d),i in ix.items():
    if (s,d-10) in ix: continue
    c=[i]
    while (s,d+10*len(c)) in ix: c.append(ix[s,d+10*len(c)])
    if len(c)>len(best): best=c
c=np.array(best); path=lambda u:np.vstack([P[c[0]],P[c[0]]+np.cumsum(u[c],0)]); tr=np.vstack([P[c],Q[c[-1]]]); print("3",a.berg[c[0]],E["dates"](t[c[[0,-1]]]),len(c),"moves; net km",[np.hypot(*(z[-1]-z[0])).round() for z in (tr,path(U[0,0]),path(U[365,0]))])
f,x=one(); x.set_position([.04,.08,.92,.8]); al=np.vstack([tr,path(U[0,0]),path(U[365,0])]); mid=(al.min(0)+al.max(0))/2; h=max(np.ptp(al[:,1])/2,np.ptp(al[:,0])/2/1.51)*1.15
q=np.arange(-5000,5000,10.); dep=next(n for n in G if "depth" in n) if any("depth" in n for n in G) else list(G)[0]; print("grids",list(G),"using",dep)
gx,gy=np.meshgrid(np.linspace(mid[0]-h*1.6,mid[0]+h*1.6,300),np.linspace(mid[1]-h*1.1,mid[1]+h*1.1,220)); z=bat(dep,np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape); x.contourf(gx,gy,z,[-1e5,0],colors=[LAND])
for w,col,ls,l in ((path(U[365,0]),CTL,(0,(3,2)),"control: ice one year later"),(path(U[0,0]),OBS,(0,(3,2)),"pack ice, same days"),(tr,INK,"-","iceberg")): x.plot(*w.T,color=col,ls=ls,lw=1.8,marker="o",ms=3,label=l); x.plot(*w[-1],"o",color=col,ms=7)
x.plot(*tr[0],"s",color=INK,ms=7); x.annotate("start",tr[0],xytext=(7,7),textcoords="offset points",path_effects=HALO); x.set_xlim(mid[0]-h*1.51,mid[0]+h*1.51); x.set_ylim(mid[1]-h,mid[1]+h); x.set_aspect("equal"); x.set_xticks([]); x.set_yticks([]); x.spines[:].set_visible(False)
bx=mid[0]-h*1.4; by=mid[1]-h*.9; x.plot([bx,bx+100],[by,by],color=INK,lw=2); x.text(bx+50,by+h*.03,"100 km",ha="center",va="bottom"); x.legend(loc="best"); panel(x,"",f"Iceberg {a.berg[c[0]].upper()} beside the pack ice, {len(c)*10} days from {E['dates'](t[c[0]]):%d %b %Y}"); done(f,3)

# 4 time shift
S=[Ua[s,0] for s in SH]; k=base&ok(Va,*S); J=np.flatnonzero(k); cor=lambda q:np.array([(u[q]*Va[q]).sum()/np.sqrt((u[q]**2).sum()*(Va[q]**2).sum()) for u in S]); v=cor(J); st=lambda z:(lambda w:np.r_[w,w[3]-w[2],w[3]-w[4]])(cor(J[z])); lo,hi=boot(fam[J],st)
D2=[v[3]-v[2],v[3]-v[4]]; print("4 n",len(J),"families",len(set(fam[J])),"corr",v.round(2),"lo",lo[:7].round(2),"hi",hi[:7].round(2),"| 0 minus -10, +10:",np.round(D2,2),lo[7:].round(2),hi[7:].round(2),"| PASS" if v.argmax()==3 and (lo[7:]>0).all() else "| FAIL")
f,x=one(); x.fill_between(SH,lo[:7],hi[:7],color=OBS,alpha=.18,lw=0); x.plot(SH,v,"-o",color=OBS,mec="white",ms=6); x.axhline(0,color=RULE,lw=.8); x.set_xticks(SH,["30","20","10","same\ndays","10","20","30"]); x.set_ylim(-.08,.56); x.grid(axis="y"); x.set_ylabel("Correlation of iceberg and ice motion"); x.set_xlabel("ice earlier (days)                              ice later (days)"); panel(x,"","Icebergs follow the ice of the same days",x=-.03); done(f,4)

# 5 compass, ice departures of 10 km or more
f=plt.figure(figsize=(6,3.4))
for i,(u,col,l) in enumerate(((real,OBS,"Ice of the same days"),(nxt,CTL,"Control: ice one year later"))):
    k=base&ok(u,Va)&(np.hypot(*np.nan_to_num(u).T)>=10); an=np.angle(np.conj(u[k]@[1,1j])*(Va[k]@[1,1j])); n=np.bincount(np.round(an/(np.pi/6)).astype(int)%12,minlength=12)/k.sum()*100; print("5",l,k.sum(),n.round(1),"within 45 deg",round((abs(an)<np.pi/4).mean()*100))
    x=f.add_axes([.09+.5*i,.13,.32,.62],projection="polar"); x.set_theta_zero_location("N"); x.bar(np.arange(12)*np.pi/6,n,width=np.pi/6*.92,color=col); x.set_ylim(0,24); x.set_yticks([8.33],[""]); x.set_xticks([0,np.pi/2,np.pi,1.5*np.pi],["ice goes\nthis way","left","opposite","right"]); x.spines["polar"].set_visible(False); f.text(.25+.5*i,.94,l,ha="center",fontsize=9)
done(f,5)

# 6 deep and shallow, distant ice
f,x=one(); X=np.array([-60,60])
for lab,q,col,ls in (("water over 3 km deep",a.depth>3000,"#0c3a5a","-"),("water under 1 km deep",a.depth<1000,"#8fbbd9","-")):
    m=vcorr(real,Va,fam,base&q.values); x.fill_between(X,X*m["slo"],X*m["shi"],color=col,alpha=.2,lw=0); x.plot(X,X*m["slope"],color=col,lw=2,label=f"{lab}: {m['slope']:.2f}"); print("6",lab,m)
x.plot(X,X,color=SEC,lw=.8,ls=(0,(4,3)),label="equal motion"); x.set_xlabel("Ice motion, departure from usual (km per 10 days)"); x.set_ylabel("Iceberg motion, departure from usual"); x.legend(loc="upper left"); panel(x,"","Response to distant ice, by water depth",x=-.03); done(f,6)

# 7 by 30-degree sector
f=plt.figure(figsize=(4.6,4.3)); x=f.add_axes([.02,.03,.8,.86]); gx,gy=np.meshgrid(np.arange(-4500,4501,20.),np.arange(-4500,4501,20.)); z=bat(dep,np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape); x.contourf(gx,gy,z,[-1e5,0],colors=[LAND])
sec=np.floor((a.lon.values%360)/30).astype(int); cm=OBS_RAMP; from matplotlib.patches import Wedge; from matplotlib.colors import Normalize; nm=Normalize(0,.8)
for s in range(12):
    m=vcorr(real,Va,fam,base&(sec==s)); w=vcorr(nxt,Va,fam,base&(sec==s)); print("7",s*30,m,"control",w.get("corr")); th=90-(s*30+15); has="corr" in m
    x.add_patch(Wedge((0,0),4300,th-14,th+14,width=850,fc=cm(nm(m["corr"])) if has else "#f3f3f3",ec="white")); x.text(3875*np.cos(np.radians(th)),3875*np.sin(np.radians(th)),f"{m['corr']:.2f}" if has else "too few",ha="center",va="center",fontsize=7.5,path_effects=HALO)
x.set_xlim(-4400,4400); x.set_ylim(-4400,4400); x.set_aspect("equal"); x.axis("off"); cb=f.colorbar(plt.cm.ScalarMappable(nm,cm),cax=f.add_axes([.86,.25,.025,.4])); cb.outline.set_visible(False); cb.set_label("Correlation with ice motion"); panel(x,"","Link with the ice, by region"); done(f,7)

shutil.copy(D+"leave_ice.png",D+"fig3_ice_mock_8.png")      # 8: already drawn by fig_leave_ice.py

# 9 share of NEARBY ice motion by cover, radar pairs; numbers from s1_lock.py (experiments log, 2026-12-26)
f,x=one(); K=[("86–95%",(.58,.44,.80),(.46,.31,.65)),("95–98%",(.76,.64,.91),(.74,.63,.88)),("98% or more",(.94,.82,1.09),(.85,.69,.99))]
for i,(_,p,w) in enumerate(K):
    for (v,l,h),dx,mk,mf in ((p,-.08,"o",OBS),(w,.08,"s","white")): x.plot([i+dx]*2,[l,h],color=OBS); x.plot(i+dx,v,mk,color=OBS,mfc=mf,ms=7)
x.axhline(1,color=SEC,lw=.8,ls=(0,(4,3))); x.text(-.42,1.01,"moves fully with the ice",va="bottom",color=SEC); x.set_xticks(range(3),[l for l,_,_ in K]); x.set_xlim(-.45,2.45); x.set_ylim(0,1.18); x.grid(axis="y"); x.set_xlabel("Ice cover"); x.set_ylabel("Share of the nearby ice motion")
x.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=6,label="corrected with ice maps"),Line2D([],[],marker="s",color=OBS,mfc="white",ms=6,label="corrected with wind")],loc="lower right"); panel(x,"","The denser the ice, the more icebergs move with it",x=-.03); done(f,9)
