"""Chance that an iceberg on the slope is over deep water 30 days later, by season, size and speed: three separate plots. Rule in stopgo/PREREG.md."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
P=T.P.astype(float); H=30; E=T.at(T.id,d+H); hs=lambda p:bat("hs",np.asarray(p,float)); h0=hs(P); lon=np.degrees(np.arctan2(*P.T)); lat=Transformer.from_crs(3031,4326,always_xy=True).transform(P[:,0]*1000,P[:,1]*1000)[1]
ok=np.isfinite(E).all(1)&(h0>=1000)&(h0<2000)&(d%10==0); wd=ok&(lon>-68)&(lon<0)&(lat<-60); left=np.zeros(len(P),bool); left[ok]=hs(E[ok])>=2000; mo=dates(d).month.values; L=f["length"].values.astype(float); sp=np.hypot(*p30.T)/30
print("starts Weddell",wd.sum(),"families",len(np.unique(ft[wd])),"left",left[wd].mean().round(3),"| all Antarctica",ok.sum(),left[ok].mean().round(3)); rng=np.random.default_rng(0)
cell=np.array([f"{a}|{b}|{c}" for a,b,c in zip(np.floor(P[:,0]/200),np.floor(P[:,1]/200),h0>=1500)])
def boot(k,g,n=2000):      # share left per group with 95% interval over families, and last minus first group
    U,F=np.unique(ft[k],return_inverse=True); gs=np.unique(g[k]); c=np.array([np.bincount(F,(g[k]==x)*1.,len(U)) for x in gs]); s=np.array([np.bincount(F,((g[k]==x)&left[k])*1.,len(U)) for x in gs]); J=rng.integers(0,len(U),(n,len(U))); r=s[:,J].sum(2)/np.maximum(c[:,J].sum(2),1e-9); r[c[:,J].sum(2)==0]=np.nan
    return gs,s.sum(1)/c.sum(1),np.nanpercentile(r,[2.5,97.5],axis=1),c.sum(1).astype(int),(c>0).sum(1),np.nanpercentile(r[-1]-r[0],[2.5,97.5])
def fixed(k,hi):      # same place: high minus low inside each cell, weighted by the overlap; interval over families
    Uf=np.unique(ft[k]); 
    def D(ix):
        q=pd.DataFrame(dict(c=cell[ix],h=hi[ix],l=left[ix])).groupby(["c","h"]).l.agg(["mean","size"]).unstack()
        if ("mean",True) not in q or ("mean",False) not in q: return np.nan
        q=q.dropna(); w=q["size"].min(axis=1); return ((q[("mean",True)]-q[("mean",False)])*w).sum()/w.sum() if len(q) else np.nan
    ix=np.flatnonzero(k); by={u:ix[ft[ix]==u] for u in Uf}; b=[D(np.concatenate([by[u] for u in rng.choice(Uf,len(Uf))])) for _ in range(400)]; return D(ix),np.nanpercentile(b,[2.5,97.5])
RES={}
for nm,reg in (("WEDDELL",wd),("ALL ANTARCTICA",ok)):
    print("\n"+nm); k=reg; r=boot(k,mo); RES[nm,"season"]=r; print("month  "+"  ".join(f"{m}:{100*a:.0f}% [{100*l:.0f},{100*u:.0f}] n{n} fam{q}" for m,a,l,u,n,q in zip(r[0],r[1],*r[2],r[3],r[4]))); w=np.isin(mo,range(3,9)); s=boot(k,w.astype(int)); g=fixed(k,w); print(f"  March-August {100*s[1][1]:.0f}% against {100*s[1][0]:.0f}%, difference {100*(s[1][1]-s[1][0]):+.0f} [{100*s[5][0]:+.0f}, {100*s[5][1]:+.0f}] | same place {100*g[0]:+.0f} [{100*g[1][0]:+.0f}, {100*g[1][1]:+.0f}]")
    for v,lab in ((L,"size km"),(sp,"speed km/day")):
        k=reg&np.isfinite(v); q=np.quantile(v[k],[1/3,2/3]); t=np.digitize(v,q); r=boot(k,t); RES[nm,lab]=(r,q,[np.median(v[k&(t==i)]) for i in range(3)],v[k].min(),v[k].max()); g=fixed(k&(t!=1),t==2)
        print(f"{lab}: cuts {q.round(2)} range {v[k].min():.1f}-{v[k].max():.1f} | "+" / ".join(f"{100*a:.0f}% [{100*l:.0f},{100*u:.0f}] n{n} fam{c}" for a,l,u,n,c in zip(r[1],*r[2],r[3],r[4]))+f" | high minus low {100*(r[1][-1]-r[1][0]):+.0f} [{100*r[5][0]:+.0f}, {100*r[5][1]:+.0f}] | same place {100*g[0]:+.0f} [{100*g[1][0]:+.0f}, {100*g[1][1]:+.0f}]")
def one(name,x,lb,r,xl,title):
    fig,a=plt.subplots(figsize=(5.6,3.3)); fig.subplots_adjust(left=.12,right=.98,top=.84,bottom=.24); a.vlines(x,100*r[2][0],100*r[2][1],color=OBS,lw=2,alpha=.35); a.plot(x,100*r[1],"o",color=OBS,ms=8,mec="white",mew=1.2)
    for u,v,h in zip(x,100*r[1],100*r[2][1]): a.annotate(f"{v:.0f}%",(u,v),xytext=(6,0),textcoords="offset points",ha="left",va="center",fontsize=7.5 if len(x)>5 else 9,color=INK)
    a.set_xticks(x,lb,fontsize=8); a.set_xlim(x[0]-.5,x[-1]+.7); a.set_ylim(0,max(100*r[2][1].max()+8,30)); a.yaxis.set_major_formatter(lambda v,_:f"{v:.0f}%"); a.tick_params(length=0,labelsize=8); a.grid(axis="y",color="#e3e6e9",lw=.6); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ("top","right","left")]; a.set_xlabel(xl,fontsize=8.5); fig.text(.02,.965,title,fontsize=10,fontweight="bold",va="top",color=INK); fig.text(.02,.89,"Icebergs on the Weddell Sea slope: chance of being over deep water 30 days later (bars: 95% range)",fontsize=8,va="top",color="#555"); fig.savefig(D+name+".png",dpi=200,facecolor="white"); plt.close(fig)
TT=json.load(open(D+"leave_by_titles.json")) if os.path.exists(D+"leave_by_titles.json") else ["Season","Size","Speed"]
r=RES["WEDDELL","season"]; one("leave_by_season",r[0],["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][:len(r[0])],r,"Month in which the 30 days begin",TT[0])
for nm,lab,u,xl,t in (("size","size km","km","Length of the iceberg",TT[1]),("speed","speed km/day","km/day","Mean speed of the past 30 days",TT[2])):
    r,q,m,a0,a1=RES["WEDDELL",lab]; g=".0f" if u=="km" else ".1f"; one("leave_by_"+nm,np.arange(3),[f"under {q[0]:{g}} {u}\n{r[4][0]} families",f"{q[0]:{g}} to {q[1]:{g}} {u}\n{r[4][1]} families",f"over {q[1]:{g}} {u}\n{r[4][2]} families"],r,xl,t)
