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
    return dict(x0=T.P[j],c=c,y=y,fam=fam,n=n,o={t:cls(hs(y,t)) for t in (False,True)},m={t:cls(hs(c.reshape(-1,2),t)).reshape(c.shape[:2]) for t in (False,True)})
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

def sector(x): return ((np.degrees(np.arctan2(x["x0"][:,0],x["x0"][:,1]))+180)//30*30-180).astype(int)
def sub(x,k): return dict(c=x["c"][k],y=x["y"][k],fam=x["fam"][k],n=x["n"],x0=x["x0"][k],o={t:x["o"][t][k] for t in x["o"]},m={t:x["m"][t][k] for t in x["m"]})
def split(x):
    y=x["y"]; e=25.; g=np.c_[hs(y+[e,0])-hs(y-[e,0]),hs(y+[0,e])-hs(y-[0,e])]; g=g/np.maximum(np.hypot(*g.T),1e-9)[:,None]; m=np.median(x["c"],1)-y; return np.abs(m[:,0]*g[:,1]-m[:,1]*g[:,0]),np.abs((m*g).sum(1))
X9={w:load(w,90) for w in "ABCG"}; s9=np.concatenate([sector(X9[w]) for w in "ABC"]); o9=np.concatenate([X9[w]["o"][False] for w in "ABC"]); m9=np.concatenate([X9[w]["m"][False].reshape(len(X9[w]["y"]),-1) for w in "ABC"]); f9=np.concatenate([X9[w]["fam"] for w in "ABC"]); sg=sector(X9["G"]); EX=[]
for q in np.unique(np.r_[s9,sg]):
    k=s9==q; kg=sg==q; nf=len(np.unique(f9[k])); r=(o9[k]==2).mean() if k.any() else np.nan; ex=k.sum()>=15 and nf>=3 and r>=.35; EX+= [q] if ex else []
    print(f"lon {q:5d}..{q+30:4d}: ABC n {k.sum():3d} fam {nf:2d} end over 2,000 m real {r:.2f} sim {(m9[k]==2).mean() if k.any() else np.nan:.2f} | 2020-26 n {kg.sum():3d} real {(X9['G']['o'][False][kg]==2).mean() if kg.any() else np.nan:.2f} {'EXIT' if ex else ''}")
for H in (30,90):
    X={w:load(w,H) for w in "ABCG"}; Y={w:sub(X[w],~np.isin(sector(X[w]),EX)) for w in X}; Z={w:sub(X[w],np.isin(sector(X[w]),EX)) for w in X}; res={}
    for nm,V in (("coast",Y),("exit",Z)):
        for g_ in ("ABC","G"):
            p=[split(V[w]) for w in g_ if len(V[w]["y"])]; a,c=np.concatenate([q[0] for q in p]),np.concatenate([q[1] for q in p]); print(f"{H} d {nm} {g_}: n {len(a)}, median miss along {np.nanmedian(a):.0f}, across {np.nanmedian(c):.0f} km; squared miss along {np.nansum(a**2)/np.nansum(a**2+c**2):.2f}")
    for w in "ABCG":
        x=Y[w]; real=sh(np.concatenate([Y[v]["o"][False] for v in "ABC" if v!=w])); sim=sh(x["m"][False]); e0,m0=score(x["c"],x["y"],np.ones(x["c"].shape[:2])); e1,m1=score(x["c"],x["y"],(real/np.maximum(sim,1e-3))[x["m"][False]]); res[w]=(e1,e0,x["fam"]); print(f"{H} d wall, no exits, {w}: {ci(e1,e0,x['fam'])} learned {real.round(2)} real {sh(x['o'][False]).round(2)} sim {sim.round(2)}")
    print(f"{H} d wall, no exits, POOLED ABC: {ci(*[np.concatenate([res[w][k] for w in 'ABC']) for k in range(3)])}")
