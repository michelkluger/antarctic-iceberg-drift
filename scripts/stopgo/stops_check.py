"""Exploratory follow-up of memory_coast.py: do simulated fast bergs really stop too often? Every start with both ends of an interval."""
import numpy as np
from memory_coast import R,FAM,past,G,grid_at,H,IV
def zs(w,h): return dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v8hz{'' if h==90 else f'_h{h}'}.npz",allow_pickle=True))
D={}
for w in "ABCF":
    Z={h:zs(w,h) for h in H}; ix={h:{(s,int(d)):i for i,(s,d) in enumerate(zip(z["seg"],z["day0"]))} for h,z in Z.items()}
    for a,b in IV:
        ks=[k for k in ix[b] if a==0 or k in ix[a]]; i=[ix[b][k] for k in ks]; z=Z[b]; x=z["x0"][i]; seg=z["seg"][i]; P=past(seg,z["day0"][i],x)
        if a: j=[ix[a][k] for k in ks]; ya,ca=Z[a]["xe"][j],Z[a]["cl"][j].astype(float)
        else: ya,ca=x,np.repeat(x[:,None],z["cl"].shape[1],1)
        D[w,a]=(np.hypot(*P.T),grid_at(np,G,"hs",x),np.hypot(*(z["xe"][i]-ya).T)/(b-a),np.hypot(*(z["cl"][i].astype(float)-ca).transpose(2,0,1))/(b-a),FAM.reindex(seg).to_numpy(object).astype(str),x)
def ex(r,m,f): u,i=np.unique(f,return_inverse=True); n=np.bincount(i); s=np.bincount(i,m-r); J=np.random.default_rng(0).integers(0,len(u),(4000,len(u))); v=100*s[J].sum(1)/n[J].sum(1); return f"real {r.mean():.0%} model {m.mean():.0%} excess {100*(m-r).mean():+.0f} [{np.percentile(v,2.5):+.0f}, {np.percentile(v,97.5):+.0f}]"
for lab,sel in (("fast, under 500 m",lambda s,h:(s>60)&(h<500)),("moved 15-60 km, under 500 m",lambda s,h:(s>=15)&(s<=60)&(h<500)),("fast, 500-2000 m",lambda s,h:(s>60)&(h>=500)&(h<2000)),("fast, over 2000 m",lambda s,h:(s>60)&(h>=2000))):
    print("\n== "+lab)
    for a,b in IV:
        q=[[v[sel(D[w,a][0],D[w,a][1])] for v in D[w,a]] for w in "ABCF"]; r=np.concatenate([v[2] for v in q]); c=np.concatenate([v[3] for v in q]); f=np.concatenate([v[4] for v in q])
        for L in ((.17,.33,.5) if a in (30,60) else (.5,)): print(f"  days {a}-{b} n={len(r)} families={len(np.unique(f))} under {L} km/day: {ex((r<L)*1.,(c<L).mean(1),f)}"+("  | "+" ".join(f"{w} n={len(v[2])} {(v[2]<L).mean():.0%}/{(v[3]<L).mean():.0%}" for w,v in zip("ABCF",q)) if L==.5 else ""))
