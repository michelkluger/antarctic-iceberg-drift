"""Mockup, Figure 1: D28's journey forecast in consecutive 90-day steps by the blind model. Saved end points, nothing is simulated here."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
z=np.load(R+"out/forces/blind_test/detail_x_G_G_m_final_d90.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+90); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]
s=np.array([str(q).startswith("d28/ascat") for q in np.asarray(f.seg)[j]]); i,j=i[s],j[s]; o=np.argsort(d[j]); i,j=i[o],j[o]; keep=[]; last=-1e9
for a in range(len(j)):
    if d[j[a]]>=last+90: keep.append(a); last=d[j[a]]
i,j=i[keep],j[keep]; CLD=z["cl"][i].astype(float); XS,XE,DS=T.P[j].copy(),E[j].copy(),d[j].copy(); hit=[]
for c,y in zip(CLD,XE): V=np.linalg.inv(np.cov(c.T)); q=lambda p:np.einsum("ni,ij,nj->n",p-c.mean(0),V,p-c.mean(0)); hit.append(q(y[None])[0]<=np.percentile(q(c),90))
print("forecasts",len(j),"inside",sum(hit),"miss",np.hypot(*(np.median(CLD,1)-XE).T).round(),[str(t)[:10] for t in dates(DS)])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
X,Y=(-2750,2650),(330,2900); hm=TWO*.99*(Y[1]-Y[0])/(X[1]-X[0]); H_=hm+.92; fig=plt.figure(figsize=(TWO,H_)); a=fig.add_axes([.005,.32/H_,.99,hm/H_]); base(a,X,Y)
a.add_patch(plt.Rectangle((X[0],Y[0]),X[1]-X[0],Y[1]-Y[0],fc="white",ec="none",alpha=.45,zorder=.9))
g=f[f.seg.str.startswith("d28/ascat")].sort_values("day"); t0,t1=DS[0],DS[-1]+90; g=g[(g.day>=t0)&(g.day<=t1)]
from scipy.stats import gaussian_kde
gx=np.arange(X[0],X[1],12.); gy=np.arange(Y[0],Y[1],12.); GX,GY=np.meshgrid(gx,gy); hit2=[]
for n,(c,y) in enumerate(zip(CLD,XE)):
    kd=gaussian_kde(c.T,.32); lv=np.percentile(kd(c.T),10); hit2.append(kd(y[:,None])[0]>=lv); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape)
    a.contourf(gx,gy,Z,[lv,1],colors=[MOD],alpha=.30,zorder=3); a.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=1.0,zorder=3.2)
    m=np.median(c,0); a.plot([m[0],y[0]],[m[1],y[1]],color="#b34a00",lw=1.1,ls=(0,(2,1.3)),zorder=6); a.plot(*m,"D",ms=4.6,color="#b34a00",mec="white",mew=.7,zorder=7)
print("inside drawn shapes",sum(hit2),"inside ellipses",sum(hit),hit2); hit=hit2
for _,q in g.groupby("seg"):
    b=np.flatnonzero(np.diff(q.day)>5)+1; xx,yy=np.insert(q.x.values.astype(float),b,np.nan),np.insert(q.y.values.astype(float),b,np.nan); a.plot(xx,yy,color="white",lw=3.2,zorder=4); a.plot(xx,yy,color=OBS,lw=1.6,zorder=5)
a.plot(*XS[0],"o",ms=7,mfc="white",mec=OBS,mew=1.6,zorder=7)
for n,(y,h) in enumerate(zip(XE,hit)): a.plot(*y,"o",ms=10.5,color=OBS if h else "white",mec="white" if h else OBS,mew=1 if h else 1.5,zorder=8); a.text(*y,str(n+1),ha="center",va="center_baseline",fontsize=6.6,fontweight="bold",color="white" if h else OBS,zorder=9)
a.text(XS[0][0]-110,XS[0][1]-10,f"start\n{dates(DS[0]):%b %Y}",ha="right",va="center",fontsize=7,color=INK,zorder=9); a.text(XE[-1][0]+130,XE[-1][1]+110,f"{dates(DS[-1]+90):%b %Y}",ha="left",va="bottom",fontsize=7,color=INK,path_effects=HALO,zorder=9)
a.text(620,1050,"ANTARCTICA",ha="center",color=SEC,style="italic",fontsize=8.5); a.text(-1250,1900,"Weddell Sea",ha="center",color=SEC,style="italic",fontsize=7,path_effects=HALO)
a.plot([1950,2450],[2690]*2,color=INK,lw=1.6); a.text(2200,2715,"500 km",ha="center",va="bottom",fontsize=6.5)
e=fig.add_axes([.005,1-.56/H_,.99,.54/H_]); e.set_axis_off(); e.set_xlim(0,1); e.set_ylim(0,1); terms=[("change of\nvelocity",.055),("=",.118),("usual\ndrift",.172),("+",.228),("depth\ncontours",.300),("+",.372),("pack\nice",.425),("+",.478),("recent\nmotion",.545),("−",.612),("friction,\nmore in shallows",.715),("+",.822),("random\npushes",.895)]
for t,x in terms: sg=t in "=+−"; e.text(x,.5,t,ha="center",va="center",fontsize=11 if sg else 8.6,color=SEC if sg else INK,fontweight="normal" if sg else "bold",linespacing=1.2)
fig.legend(handles=[plt.Rectangle((0,0),1,1,fc=(1,.5,.05,.3),ec=MOD,label="90-day forecast: 90% of 300 simulations"),Line2D([],[],marker="D",ls="",ms=4.6,color="#b34a00",label="its median"),Line2D([],[],color=OBS,lw=1.8,label="D28"),Line2D([],[],marker="o",ls="",ms=7,color=OBS,mec="white",label="D28 after 90 days"),Line2D([],[],marker="o",ls="",ms=6.4,mfc="white",mec=OBS,mew=1.4,label="outside the forecast")],loc="lower center",bbox_to_anchor=(.5,-.005),ncol=5,columnspacing=1.2,handletextpad=.4)
save(fig,D+"fig1_model_mockup")
