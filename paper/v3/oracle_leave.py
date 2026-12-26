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
    return dict(c=c,y=y,fam=fam,n=n,o={t:cls(hs(y,t)) for t in (False,True)},m={t:cls(hs(c.reshape(-1,2),t)).reshape(c.shape[:2]) for t in (False,True)})
def score(c,y,w):                                        # weighted energy score and miss of the weighted median
    e=np.zeros(len(c)); ms=np.zeros(len(c))
    for a in range(len(c)):
        q=w[a]/w[a].sum(); D=np.hypot(*(c[a][:,None]-c[a][None]).transpose(2,0,1)); e[a]=q@np.hypot(*(c[a]-y[a]).T)-.5*q@D@q
        md=[]
        for x in (0,1): o=np.argsort(c[a][:,x]); md.append(c[a][o,x][np.searchsorted(np.cumsum(q[o]),.5).clip(0,len(o)-1)])
        ms[a]=np.hypot(*(np.array(md)-y[a]))
    return e,ms
sh=lambda k:np.bincount(k.ravel(),minlength=3)/k.size
def ci(e1,e0,fam):
    U=np.unique(fam); ix={u:np.flatnonzero(fam==u) for u in U}; b=[]
    for _ in range(3000): q=np.concatenate([ix[u] for u in rng.choice(U,len(U))]); b.append(100*(e1[q].sum()/e0[q].sum()-1))
    return f"{100*(e1.sum()/e0.sum()-1):+.1f}% [{np.percentile(b,2.5):+.1f}, {np.percentile(b,97.5):+.1f}]"

# ceiling: simulated end points reweighted to the class (under 1,000 / 1,000-2,000 / over 2,000 m) where the iceberg REALLY ended. Not a forecast.
for H in (30,90):
    Q={}
    for w in "ABCG":
        x=load(w,H); e0,m0=score(x["c"],x["y"],np.ones(x["c"].shape[:2])); e1,m1=score(x["c"],x["y"],np.where(x["m"][False]==x["o"][False][:,None],1.,.02)); Q[w]=(e1,e0,x["fam"],m0,m1)
    for nm,ws in (("A+B+C","ABC"),("2020-26","G")):
        J=[np.concatenate([Q[w][k] for w in ws]) for k in range(5)]; print(f"{H} d {nm}: n {len(J[0])}, energy if the depth class were known {ci(J[0],J[1],J[2])} | median miss {np.median(J[3]):.0f} -> {np.median(J[4]):.0f} km, mean {J[3].mean():.0f} -> {J[4].mean():.0f}")
