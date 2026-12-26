"""Does knowing leaving by season, speed or size reduce the model's error? Rule in stopgo/PREREG.md."""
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
for H in (30,90):
    Z={}
    for w in "ABCG":
        x=load(w,H); lon=np.degrees(np.arctan2(*x["x0"].T)); sp=np.hypot(*(x["x0"]-x["xp"]).T)/30; mon=dates(x["day"]).month.values; Z[w]=dict(x,o_=x["o"][False]==2,s_=x["m"][False]==2,mon=np.isin(mon,range(3,9)).astype(int),sp=sp,reg=((lon>-68)&(lon<0)).astype(int))
    pool=np.concatenate([Z[w]["sp"] for w in "ABC"]); q1=np.quantile(pool,[1/3,2/3]); pl=np.concatenate([Z[w]["L"] for w in "ABC"]); q2=np.nanquantile(pl,[1/3,2/3])
    for w in Z: z=Z[w]; z["spd"]=np.digitize(z["sp"],q1); z["siz"]=np.where(np.isfinite(z["L"]),np.digitize(z["L"],q2),3); z["none"]=np.zeros(len(z["sp"]),int); z["all3"]=z["mon"]*100+z["spd"]*10+z["reg"]
    J=lambda k,ws:np.concatenate([Z[w][k] for w in ws])
    print(f"\n==== {H} DAYS, real / simulated share over deep water (speed cuts {q1.round(1)}, length cuts {q2.round(0)})")
    for nm,ws in (("A+B+C","ABC"),("2020-26","G")):
        o,s=J("o_",ws),J("s_",ws).mean(1); print(nm,f"n {len(o)} families {len(np.unique(J('fam',ws)))} all {o.mean():.2f}/{s.mean():.2f}")
        for g,lab in (("mon",["Sep-Feb","Mar-Aug"]),("spd",["slow","middle","fast"]),("siz",["short","middle","long","no size"]),("reg",["elsewhere","Weddell"])): print("   "," | ".join(f"{lab[v]} n{(J(g,ws)==v).sum()} {o[J(g,ws)==v].mean():.2f}/{s[J(g,ws)==v].mean():.2f}" for v in np.unique(J(g,ws))))
    for w in Z:
        z=Z[w]; z["e0"],z["m0"]=score(z["c"],z["y"],np.ones(z["s_"].shape)); oth=[v for v in "ABC" if v!=w]; z["e"]={}; z["ms"]={}
        for g in ("none","mon","spd","siz","reg","all3"):
            o,s,G=J("o_",oth),J("s_",oth).mean(1),J(g,oth); od=lambda a,b,n:np.log(((a+1)/(n-a+1))/((b+1)/(n-b+1))); f0=od(o.sum(),s.sum(),len(o)); fac={v:(lambda n:(n*od(o[G==v].sum(),s[G==v].sum(),n)+15*f0)/(n+15))((G==v).sum()) for v in np.unique(G)}
            lw=np.array([fac.get(v,f0) for v in z[g]]); W=np.where(z["s_"],np.exp(lw)[:,None],1.); z["e"][g],z["ms"][g]=score(z["c"],z["y"],W)
        W=np.where(z["s_"]==z["o_"][:,None],1.,1e-6); z["e"]["ORACLE"],z["ms"]["ORACLE"]=score(z["c"],z["y"],W)
    for nm,ws in (("A+B+C","ABC"),("2020-26","G")):
        e0=J("e0",ws); fa=J("fam",ws); print(nm,f"energy {e0.mean():.1f} median miss {np.median(J('m0',ws)):.0f} km mean {J('m0',ws).mean():.0f}")
        for g,lab in (("none","one factor (control)"),("mon","season"),("spd","speed"),("siz","size"),("reg","region"),("all3","season x speed x region"),("ORACLE","leaving known (ceiling)")):
            e=np.concatenate([Z[w]["e"][g] for w in ws]); m_=np.concatenate([Z[w]["ms"][g] for w in ws]); l,h=boot(e-e0,fa,e0); print(f"    {lab:26s} energy {100*(e-e0).mean()/e0.mean():+.1f}% [{l:+.1f}, {h:+.1f}] median miss {np.median(m_):.0f} mean {m_.mean():.0f}")
