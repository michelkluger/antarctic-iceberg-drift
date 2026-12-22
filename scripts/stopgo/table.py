"""Old SFI (mtc10) vs new SFI (stop-and-go + current; stop-and-go only at 7 d) vs trees: median miss km, moving and stuck, family-block 95% CIs, 90% area coverage."""
import os, numpy as np, pandas as pd
O="C:/Users/miche/iceberg-drift/out/forces/"; FAM=pd.read_parquet(O+"fixes.parquet",columns=["seg","family"]).groupby("seg").family.first()
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it): q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
def cov(c,y): r=y-c.mean(1); q=c-c.mean(1,keepdims=True); C=np.einsum("nki,nkj->nij",q,q)/(c.shape[1]-1)+1e-6*np.eye(2); return np.einsum("ni,ni->n",r,np.linalg.solve(C,r[...,None])[...,0])<=4.605
key=lambda z: pd.MultiIndex.from_arrays([z["seg"].astype(str),z["day0"].astype(int)]); L=lambda p: dict(np.load(p,allow_pickle=True))
for w,yr in (("A","2014-17"),("B","2010-13"),("C","1992-99")):
    for h in (7,30,90):
        s="" if h==30 else f"_d{h}"; b=f"{O}stopgo/detail_x_{w}_{w}_m_b1{s}.npz"; b=b if os.path.exists(b) else f"{O}detail_x_{w}_{w}_mtc10_v4{s}_past.npz"
        t=f"{O}detail_x_B_mc_treesplushistcloud_past{s}.npz" if w=="B" else f"{O}detail_x_{w}_mc_treesplushist_past{s}.npz"
        Z=[L(b),L(f"{O}stopgo/detail_x_{w}_{w}_m_{'sg' if h==7 else 'hykg'}{s}.npz"),L(t)]; K=key(Z[0]); J=[key(z).get_indexer(K) for z in Z]; assert all((j>=0).all() for j in J); y=Z[0]["xe"]; assert all(np.allclose(z["xe"][j],y) for z,j in zip(Z,J)); g=Z[0]["gpast"].astype(bool); f=FAM.reindex(Z[0]["seg"].astype(str)).fillna("?").to_numpy(object).astype(str)
        C=[z["cl"][j].astype(float) for z,j in zip(Z,J)]; E=np.stack([np.hypot(*(y-gm(c)).T) for c in C]); V=np.stack([cov(c,y) for c in C]); st=np.hypot(*(y-Z[0]["x0"]).T)
        for lab,k in (("moving",~g),("stuck",g)):
            e=E[:,k]; u,i=np.unique(f[k],return_inverse=True); ix=[np.flatnonzero(i==q) for q in range(len(u))]; r=np.random.default_rng(0); D=[]
            for _ in range(2000): q=np.concatenate([ix[a] for a in r.integers(0,len(u),len(u))]); m=np.median(e[:,q],1); D.append((m[1]-m[2],m[1]-m[0]))
            lo,hi=np.percentile(D,[2.5,97.5],0); m=np.median(e,1); v=lambda a,b_: "better" if b_<0 else "worse" if a>0 else "tie"
            print(f"{yr} {h:>2}d {lab:6} n={k.sum()} old {m[0]:.1f} new {m[1]:.1f} trees {m[2]:.1f} stay {np.median(st[k]):.1f} | new-trees [{lo[0]:.1f},{hi[0]:.1f}] {v(lo[0],hi[0])} | new-old {100*(m[1]/max(m[0],1e-9)-1):+.0f}% [{lo[1]:.1f},{hi[1]:.1f}] {v(lo[1],hi[1])} | cov old/new/trees {'/'.join(f'{100*x:.0f}' for x in V[:,k].mean(1))} | mean {'/'.join(f'{x:.1f}' for x in e.mean(1))}")
