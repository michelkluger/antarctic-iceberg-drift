"""Does the model fall short in autumn in earlier years too? Saved forecasts. Rule in stopgo/PREREG.md."""
import numpy as np,pandas as pd,re,os
R="C:/Users/miche/iceberg-drift/out/forces/"; rg=np.random.default_rng(6); N=lambda a:np.hypot(a[...,0],a[...,1]); T0=pd.Timestamp("1976-01-01")
P=[("2020-26 blind","blind_test/detail_x_G_G_m_final_d%d.npz"),("2014-17 v14","stopgo/detail_x_A_A_m_v14%s.npz"),("2011-13 v14","stopgo/detail_x_B_B_m_v14%s.npz"),("1992-99 v14","stopgo/detail_x_C_C_m_v14%s.npz")]
P+=[(f"{w} v14 extra",f"stopgo/detail_x_{w}_{w}_m_v14%s.npz") for w in "FG" if os.path.exists(R+f"stopgo/detail_x_{w}_{w}_m_v14_d90.npz")]
def load(p,H):
    z=np.load(R+(p%H if "%d" in p else p%("" if H==30 else "_d90")),allow_pickle=True); s=z["seg"].astype(str); x0=z["x0"].astype(float); xe=z["xe"].astype(float); C=z["cl"].astype(float); k=(z["gpast"].astype(int)==0)&np.isfinite(xe).all(1)&(N(x0)<=3340); x0,xe,C,s=x0[k],xe[k],C[k],s[k]; t=T0+pd.to_timedelta(z["day0"][k].astype(int),unit="D")
    m=C.mean(1); u=m-x0; u/=np.maximum(N(u),1e-6)[:,None]; sp=np.array([.5*N(c[:,None]-c[None]).mean() for c in C]); e=N(C-xe[:,None]).mean(1)-sp
    return pd.DataFrame(dict(f=[(re.match(r"[a-z]+\d+",q.lower()) or [q])[0] for q in s],y=t.year,au=np.isin(t.month,(3,4,5)),r=N(xe-x0),s=N(C-x0[:,None]).mean(1),al=((xe-m)*u).sum(1),e=e,sp=sp))
rat=lambda d:d.r.sum()/d.s.sum(); dif=lambda d:rat(d[d.au])-rat(d[~d.au])
def boot(d,fn,n=2000):
    g=[q for _,q in d.groupby("f")]; o=[]
    for _ in range(n):
        try: o.append(fn(pd.concat([g[j] for j in rg.integers(0,len(g),len(g))])))
        except Exception: pass
    return np.array(o,float)
LEAD=("b15","d27","a82","b09")
for H in (90,30):
    print(f"=== {H} days"); Q=[]
    for n,p in P:
        d=load(p,H); a,b=d[d.au],d[~d.au]; B=boot(d,dif,1000); q=d[~d.f.isin(LEAD)]
        print(f"{n:14s} autumn n {len(a)} fam {a.f.nunique()} real/sim {rat(a):.2f}, other seasons {rat(b):.2f} | difference {dif(d):+.2f} [{np.nanpercentile(B,2.5):+.2f}, {np.nanpercentile(B,97.5):+.2f}] | along {a.al.mean():+.0f} vs {b.al.mean():+.0f} km | score/expected {a.e.sum()/a.sp.sum():.2f} vs {b.e.sum()/b.sp.sum():.2f} | without 4 leaders {dif(q):+.2f}")
        if n[:4] in ("2014","2011","1992"): Q.append((dif(d),B))
        print("     by autumn:", {int(y):(round(rat(v),2),len(v),v.f.nunique()) for y,v in a.groupby("y") if len(v)>=8})
    m=min(len(b) for _,b in Q); pb=np.mean([b[:m] for _,b in Q],0); print(f"POOLED earlier windows {np.mean([x for x,_ in Q]):+.2f} [{np.nanpercentile(pb,2.5):+.2f}, {np.nanpercentile(pb,97.5):+.2f}] signs {[bool(x>0) for x,_ in Q]}")
