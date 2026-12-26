"""Would a wall on the slope help? Reweights saved end points by the depth where they end. Rule in PREREG."""
import re,os
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
rng=np.random.default_rng(0); S_=R+"out/forces/stopgo/"; t_=np.radians(10); ROT=np.array([[np.cos(t_),-np.sin(t_)],[np.sin(t_),np.cos(t_)]])
hs=lambda p,turn=False:bat("hs",p@ROT.T if turn else p); cls=lambda h:np.where(h<1000,0,np.where(h<=2000,1,2))
def load(w,H):
    p=R+f"out/forces/blind_test/detail_x_G_G_m_final_d{H}.npz" if w=="G" else S_+f"detail_x_{w}_{w}_m_v14"+("_d90" if H==90 else "")+".npz"
    z=np.load(p,allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]; n=len(j)
    h0=hs(T.P[j]); s=(h0>=1000)&(h0<=2000); i,j=i[s],j[s]; c=z["cl"][i].astype(float); y=E[j]
    fam=np.array([re.match(r"[a-z]+\d+",str(q).lower())[0] for q in np.asarray(f.seg)[j]])
    return dict(x0=T.P[j],xp=T.P[j]-p30[j],day=d[j],c=c,y=y,fam=fam,n=n,o={t:cls(hs(y,t)) for t in (False,True)},m={t:cls(hs(c.reshape(-1,2),t)).reshape(c.shape[:2]) for t in (False,True)})
def score(c,y,w):                                        # weighted energy score and miss of the weighted median
    e=np.zeros(len(c)); ms=np.zeros(len(c))
    for a in range(len(c)):
        q=w[a]/w[a].sum(); D=np.hypot(*(c[a][:,None]-c[a][None]).transpose(2,0,1)); e[a]=q@np.hypot(*(c[a]-y[a]).T)-.5*q@D@q
        md=[]
        for x in (0,1): o=np.argsort(c[a][:,x]); md.append(c[a][o,x][np.searchsorted(np.cumsum(q[o]),.5).clip(0,len(o)-1)])
        ms[a]=np.hypot(*(np.array(md)-y[a]))
    return e,ms

def auc(p,o):
    a,b=p[o],p[~o]; return np.nan if not len(a) or not len(b) else ((a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean())
def boot(fn,fam,n=2000):
    U=np.unique(fam); ix={u:np.flatnonzero(fam==u) for u in U}; v=[fn(np.concatenate([ix[u] for u in rng.choice(U,len(U))])) for _ in range(n)]; return f"[{np.nanpercentile(v,2.5):+.2f}, {np.nanpercentile(v,97.5):+.2f}]"
R_={}
for w in "ABCG":
    x=load(w,90); s=((np.degrees(np.arctan2(x["x0"][:,0],x["x0"][:,1]))+180)//30*30-180).astype(int); x0,xp=x["x0"].astype(float),x["xp"].astype(float); e=25.; g=np.c_[hs(x0+[e,0])-hs(x0-[e,0]),hs(x0+[0,e])-hs(x0-[0,e])]; g=g/np.maximum(np.hypot(*g.T),1e-9)[:,None]; v=(x0-xp)/30
    mon=np.array([t.month for t in pd.to_datetime(dates(x["day"]))]); R_[w]=dict(p=(x["m"][False]==2).mean(1),o=x["o"][False]==2,s=s,fam=x["fam"],F=dict(depth_at_start=hs(x0),speed_30d=np.hypot(*v.T),towards_deep_30d=(v*g).sum(1),depth_gain_30d=hs(x0)-hs(xp),autumn_winter=np.isin(mon,[3,4,5,6,7,8]).astype(float)))
for w in "ABCG":
    o_=np.concatenate([R_[v]["o"] for v in "ABC" if v!=w]); s_=np.concatenate([R_[v]["s"] for v in "ABC" if v!=w]); r0=o_.mean(); R_[w]["t"]=np.array([(o_[s_==q].sum()+5*r0)/((s_==q).sum()+5) for q in R_[w]["s"]]); R_[w]["r0"]=np.full(len(R_[w]["o"]),r0)
def rep(nm,ws):
    J={k:np.concatenate([R_[w][k] for w in ws]) for k in ("p","o","s","fam","t","r0")}; F={k:np.concatenate([R_[w]["F"][k] for w in ws]) for k in R_["A"]["F"]}
    for lab,k in (("all slope starts",np.ones(len(J["o"]),bool)),("exit sectors",np.isin(J["s"],[-150,-120,-60])),("other sectors",~np.isin(J["s"],[-150,-120,-60]))):
        p,o,t,r0,fam=J["p"][k],J["o"][k],J["t"][k],J["r0"][k],J["fam"][k]
        if o.sum()<3: continue
        br=lambda q:(q-o)**2; D=br(p)-br(t)
        print(f"{nm} | {lab}: n {len(o)}, left {o.sum()} ({o.mean():.2f}), model says {p.mean():.2f} | AUC model {auc(p,o):.2f} {boot(lambda i:auc(p[i],o[i]),fam)} table {auc(t,o):.2f} {boot(lambda i:auc(t[i],o[i]),fam)} | Brier model {br(p).mean():.3f} table {br(t).mean():.3f} constant {br(r0).mean():.3f}; model-table {D.mean():+.3f} {boot(lambda i:D[i].mean()*10,fam)}/10")
        print("    chance given by the model:",", ".join(f"{a:.1f}-{b:.1f}: n {q.sum()} left {o[q].mean():.2f}" for a,b in ((0,.2),(.2,.4),(.4,.6),(.6,1.01)) for q in [(p>=a)&(p<b)] if q.sum()))
        print("    AUC of start features:",", ".join(f"{n} {auc(v[k],o):.2f} {boot(lambda i,v=v:auc(v[k][i],o[i]),fam,600)}" for n,v in F.items()))
rep("A+B+C","ABC"); rep("2020-26","G")
