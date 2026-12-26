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
for H in (30,90):
    X={w:load(w,H) for w in "ABCG"}; res={}
    for w in "ABCG":
        x=X[w]; e0,m0=score(x["c"],x["y"],np.ones(x["c"].shape[:2])); r=[e0,m0]
        for t in (False,True):
            real=sh(np.concatenate([X[v]["o"][t] for v in "ABC" if v!=w])); sim=sh(x["m"][t]); r+=list(score(x["c"],x["y"],(real/np.maximum(sim,1e-3))[x["m"][t]]))
            if not t: print(f"{H} d {w}: {len(e0)} of {x['n']} moving starts, {len(np.unique(x['fam']))} families; shares under/on/over: real here {sh(x['o'][t]).round(2)} learned {real.round(2)} simulated {sim.round(2)}")
        res[w]=r; print(f"   energy: wall {ci(r[2],e0,x['fam'])} | control {ci(r[4],e0,x['fam'])} | median miss {np.median(m0):.0f} -> {np.median(r[3]):.0f} km, mean {m0.mean():.0f} -> {r[3].mean():.0f}")
    P=[np.concatenate([res[w][k] for w in "ABC"]) for k in range(6)]; F_=np.concatenate([X[w]["fam"] for w in "ABC"]); print(f"{H} d POOLED ABC: wall {ci(P[2],P[0],F_)} | control {ci(P[4],P[0],F_)} | wall minus control {ci(P[2],P[4],F_)} | mean miss {P[1].mean():.0f} -> {P[3].mean():.0f}")
