"""Dashboard score table for the covariate models: stays put, boosted trees, new SFI, both. Moving bergs, same starts, miss from the geometric median as in stopgo/table_v8.py. Trees: blind/trees.py with its saved settings, trained up to the fold's last training year."""
import sys, json; sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/blind")
from trees import *
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it): q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
tc=json.load(open(BD+"trees_chosen.json")); S=(tc["it"],tc["leaf"],tc["mn"],tc["useice"]); CD=R+"out/forces/cov/"
for H,x in ((30,"_h30"),(90,"")):
    for w,end,yr in (("J",2014,"2015-19"),("I",2009,"2010-14")):
        Z={n:np.load(p+x+".npz",allow_pickle=True) for n,p in (("oldSFI",f"{BD}detail_x_{w}_{w}_m_9a7fa2b9"),("newSFI",f"{CD}detail_x_{w}_{w}_m_dev_wc_typical"),("newSFI+lon",f"{CD}detail_x_{w}_{w}_m_dev_wcl_typical"))}
        z=Z["newSFI"]; assert all((q["seg"]==z["seg"]).all() and (q["day0"]==z["day0"]).all() for q in Z.values())
        i,j=match(z); k=np.isfinite(p30[j]).all(1)&mv[j]; i,j=i[k],j[k]; y=z["xe"][i].astype(float); x0=z["x0"][i].astype(float); assert dates(d[j]+H).year.max()<=2019
        tr=cloud(H,end,Xa[j],T.P[j],*S)[0]; tr=tr-T.P[j][:,None]+x0[:,None]; C={n:q["cl"][i].astype(float) for n,q in Z.items()}; C["trees"]=tr
        n2=min(tr.shape[1],C["newSFI"].shape[1])//2; pick=lambda c:c[:,np.random.default_rng(0).permutation(c.shape[1])[:n2]]
        C["new+trees"]=np.concatenate([pick(C["newSFI"]),pick(tr)],1); C["newlon+trees"]=np.concatenate([pick(C["newSFI+lon"]),pick(tr)],1)
        e={"stay":np.hypot(*(y-x0).T),**{n:np.hypot(*(y-gm(c)).T) for n,c in C.items()}}; en={n:es(c,y) for n,c in C.items()}
        u,g=np.unique(ft[j],return_inverse=True); ix=[np.flatnonzero(g==q) for q in range(len(u))]; r=np.random.default_rng(0); B=[np.concatenate([ix[a] for a in r.integers(0,len(u),len(u))]) for _ in range(2000)]
        print(f"\n{H}d {yr} n={len(i)} of {len(z['seg'])} fam={len(u)} cloud sizes {tr.shape[1]},{C['newSFI'].shape[1]}")
        print("  median ",{n:round(float(np.median(v)),1) for n,v in e.items()}); print("  average",{n:round(float(v.mean()),1) for n,v in e.items()}); print("  energy ",{n:round(float(v.mean()),1) for n,v in en.items()})
        for a in ("newSFI","newSFI+lon","new+trees","newlon+trees","oldSFI"):
            c=[]
            for f_,D_ in ((np.median,e),(np.mean,e),(np.mean,en)): lo,hi=np.percentile([f_(D_[a][q])-f_(D_["trees"][q]) for q in B],[2.5,97.5]); c.append(f"{f_(D_[a])-f_(D_['trees']):+.1f} [{lo:+.1f},{hi:+.1f}]")
            print(f"  {a:13} - trees: median {c[0]} | average {c[1]} | energy {c[2]}")
        for a in ("newSFI","trees"): lo,hi=np.percentile([np.median(e[a][q])-np.median(e["stay"][q]) for q in B],[2.5,97.5]); print(f"  {a} - stay median [{lo:+.1f},{hi:+.1f}]")
