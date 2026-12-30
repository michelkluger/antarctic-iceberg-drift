"""Corrected 2015-2019 scores (stop multipliers from 2000-2009, tags *x) of the covariate model: trees, stays put, wrong-place current, and the leaky run it replaces. Moving bergs, same starts and scores as table_trees.py."""
import re
s=open("C:/Users/miche/iceberg-drift/scripts/covbasis/table_trees.py",encoding="utf-8").read(); exec(s[s.index("import sys"):s.index("for H,x in")])
for H,x in ((30,"_h30"),(90,"")):
    Z={n:np.load(f"{CD}detail_x_J_J_m_dev_{v}_typical{x}.npz",allow_pickle=True) for n,v in (("new","wcx"),("wrong place","wc180x"),("leaky","wc"))}
    z=Z["new"]; assert all((q["seg"]==z["seg"]).all() and (q["day0"]==z["day0"]).all() for q in Z.values())
    i,j=match(z); k=np.isfinite(p30[j]).all(1)&mv[j]; i,j=i[k],j[k]; y=z["xe"][i].astype(float); x0=z["x0"][i].astype(float)
    C={n:q["cl"][i].astype(float) for n,q in Z.items()}; C["trees"]=cloud(H,2014,Xa[j],T.P[j],*S)[0]-T.P[j][:,None]+x0[:,None]
    e={"stay":np.hypot(*(y-x0).T),**{n:np.hypot(*(y-gm(c)).T) for n,c in C.items()}}; en={"stay":e["stay"],**{n:es(c,y) for n,c in C.items()}}
    u,g=np.unique(ft[j],return_inverse=True); ix=[np.flatnonzero(g==q) for q in range(len(u))]; r=np.random.default_rng(0); B=[np.concatenate([ix[a] for a in r.integers(0,len(u),len(u))]) for _ in range(2000)]
    print(f"\n{H}d 2015-19 n={len(i)} fam={len(u)}")
    for t,f_,D_ in (("median",np.median,e),("average",np.mean,e),("energy",np.mean,en)):
        print(" ",t,{n:round(float(f_(v)),1) for n,v in D_.items()})
        for b in ("trees","stay","wrong place","leaky"): lo,hi=np.percentile([f_(D_["new"][q])-f_(D_[b][q]) for q in B],[2.5,97.5]); print(f"     new - {b}: {f_(D_['new'])-f_(D_[b]):+.1f} [{lo:+.1f},{hi:+.1f}]")
