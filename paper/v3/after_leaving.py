"""How good is the forecast once the iceberg has left the slope? Rule in stopgo/PREREG.md."""
import re,os
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
rng=np.random.default_rng(0); S_=R+"out/forces/stopgo/"; t_=np.radians(10); ROT=np.array([[np.cos(t_),-np.sin(t_)],[np.sin(t_),np.cos(t_)]])
hs=lambda p,turn=False:bat("hs",p@ROT.T if turn else p); cls=lambda h:np.where(h<1000,0,np.where(h<=2000,1,2))
def load(w,H):
    p=R+f"out/forces/blind_test/detail_x_G_G_m_final_d{H}.npz" if w=="G" else S_+f"detail_x_{w}_{w}_m_v14"+("_d90" if H==90 else "")+".npz"
    z=np.load(p,allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]; n=len(j)
    h0=hs(T.P[j]); s=(h0>=1000)&(h0<=2000); i,j=i[s],j[s]; c=z["cl"][i].astype(float); y=E[j]
    fam=np.array([re.match(r"[a-z]+\d+",str(q).lower())[0] for q in np.asarray(f.seg)[j]])
    return dict(L=f["length"].values.astype(float)[j],x0=T.P[j],xp=T.P[j]-p30[j],day=d[j],c=c,y=y,fam=fam,n=n,o={t:cls(hs(y,t)) for t in (False,True)},m={t:cls(hs(c.reshape(-1,2),t)).reshape(c.shape[:2]) for t in (False,True)})
def score(c,y,w):                                        # weighted energy score and miss of the weighted median
    e=np.zeros(len(c)); ms=np.zeros(len(c))
    for a in range(len(c)):
        q=w[a]/w[a].sum(); D=np.hypot(*(c[a][:,None]-c[a][None]).transpose(2,0,1)); e[a]=q@np.hypot(*(c[a]-y[a]).T)-.5*q@D@q
        md=[]
        for x in (0,1): o=np.argsort(c[a][:,x]); md.append(c[a][o,x][np.searchsorted(np.cumsum(q[o]),.5).clip(0,len(o)-1)])
        ms[a]=np.hypot(*(np.array(md)-y[a]))
    return e,ms

def boot(D,fam,base,n=2000):
    U,F=np.unique(fam,return_inverse=True); s=np.bincount(F,D); b=np.bincount(F,base); J=rng.integers(0,len(U),(n,len(U))); return 100*np.percentile(s[J].sum(1)/b[J].sum(1),[2.5,97.5])
B_=R+"out/forces/blind_test/"
def exits():                       # real exits per track: day of the first position over 2,000 m (map definition) and every upward crossing
    X={}
    for s,g in f.sort_values("day").groupby("seg"):
        g=g[~g.grounded] if False else g; t=g.day.values.astype(float); h=hs(g[["x","y"]].values.astype(float)); dp=h>=2000; ex=[]
        for n in np.flatnonzero(dp[1:]&~dp[:-1])+1:
            if t[n]-t[n-1]>10: continue                        # crossing inside a data gap: day unknown
            k=(t>=t[n])&(t<t[n]+60)
            if k.sum()>=30 and dp[k].mean()>=.8: ex.append(t[n])
        X[str(s)]=(t,dp,np.array(ex))
    return X
EX=exits(); sg=np.asarray(f.seg).astype(str)
def get(w,H):
    p=B_+f"detail_x_G_G_m_final_d{H}.npz" if w=="G" else S_+f"detail_x_{w}_{w}_m_v14"+("_d90" if H==90 else "")+".npz"
    if H==365: p=B_+"detail_x_G_G_m_long_d365.npz"
    if not os.path.exists(p): return None
    z=np.load(p,allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&mv[j]; i,j=i[k],j[k]; x0=T.P[j].astype(float); y=E[j]; h0=hs(x0); g=np.full(len(j),"other",object)
    since=np.full(len(j),np.nan); crossed=np.zeros(len(j),bool)
    for n,a in enumerate(j):
        t,dp,ex=EX[sg[a]]; q=ex[ex<=d[a]]
        if len(q): since[n]=d[a]-q[-1]
        r=(t<d[a])&(t>=d[a]-30); crossed[n]=(r&~dp).any()
    g[(h0>=1000)&(h0<2000)]="slope"; g[(h0>=2000)&~crossed]="deep"
    def first(m):                  # first start per track and exit
        o=np.zeros(len(j),bool); seen={}
        for n in np.flatnonzero(m)[np.argsort(d[j[m]],kind="stable")]:
            K=(sg[j[n]],round(d[j[n]]-since[n]) if np.isfinite(since[n]) else -1)
            if K not in seen: seen[K]=1; o[n]=True
        return o
    left_=first((h0>=2000)&(since>=0)&(since<=30)); cr=first((h0>=2000)&crossed); lon=np.degrees(np.arctan2(*x0.T)); lat=Transformer.from_crs(3031,4326,always_xy=True).transform(x0[:,0]*1000,x0[:,1]*1000)[1]
    c=z["cl"][i].astype(float); e,ms=score(c,y,np.ones(c.shape[:2])); e0=np.hypot(*(y-x0).T)
    m_=c.mean(1); ins=np.zeros(len(j))
    for n in range(len(j)): C_=np.cov(c[n].T)+np.eye(2); q=np.linalg.solve(C_,(c[n]-m_[n]).T); D_=((c[n]-m_[n]).T*q).sum(0); u=y[n]-m_[n]; ins[n]=u@np.linalg.solve(C_,u)<=np.quantile(D_,.9)
    fam=np.array([re.match(r"[a-z]+\d+",s.lower())[0] for s in sg[j]]); return dict(g=g,left=left_,cr=cr,wd=(lon>-68)&(lon<0)&(lat<-60),e=e,e0=e0,ms=ms,ins=ins,fam=fam,rad=np.median(np.hypot(*(c-np.median(c,1)[:,None]).transpose(2,0,1)),1))
def gain(e,e0,F,U,J): a=np.bincount(np.searchsorted(U,F),e,len(U))[J].sum(1); b=np.bincount(np.searchsorted(U,F),e0,len(U))[J].sum(1); return 1-a/np.maximum(b,1e-9)
for nm,ws in (("2020-26 (blind)","G"),("1992-99, 2010-17","ABC")):
    for H in (30,90)+((365,) if ws=="G" else ()):
        q=[get(w,H) for w in ws]
        if q[0] is None: print(nm,H,"no saved run"); continue
        Q={k:np.concatenate([u[k] for u in q]) for k in q[0]}
        for rg,m in (("Weddell",Q["wd"]),("all",np.ones(len(Q["e"]),bool))):
            print(f"\n{nm} | {H} d | {rg}"); U=np.unique(Q["fam"][m]); J=rng.integers(0,len(U),(2000,len(U))); G0=None
            for lab,k in (("on the slope",Q["g"]=="slope"),("LEFT (known)",Q["left"]),("crossed, no look ahead",Q["cr"]),("deep for >30 d",Q["g"]=="deep")):
                k=k&m
                if k.sum()<8: print(f"   {lab:24s} n {k.sum()}"); continue
                b=gain(Q["e"][k],Q["e0"][k],Q["fam"][k],U,J); v=1-Q["e"][k].sum()/Q["e0"][k].sum(); G0=(b,v) if G0 is None else G0; df=b-G0[0]
                print(f"   {lab:24s} n {k.sum():4d} fam {len(np.unique(Q['fam'][k])):2d} travelled {np.median(Q['e0'][k]):4.0f} km, miss median {np.median(Q['ms'][k]):4.0f} mean {Q['ms'][k].mean():4.0f}, miss/travelled {np.median(Q['ms'][k])/np.median(Q['e0'][k]):.2f}, error removed {100*v:.0f}% [{100*np.percentile(b,2.5):.0f}, {100*np.percentile(b,97.5):.0f}], against slope {100*(v-G0[1]):+.0f} [{100*np.nanpercentile(df,2.5):+.0f}, {100*np.nanpercentile(df,97.5):+.0f}], inside 90% area {Q['ins'][k].mean():.0%}")
