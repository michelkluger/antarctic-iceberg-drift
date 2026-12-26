"""Do simulated icebergs leave the 1,000-2,000 m slope more easily than real ones? Final blind model, saved end points."""
import re
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
rng=np.random.default_rng(0); hs=lambda p:bat("hs",p)
for H in (30,90):
    z=np.load(R+f"out/forces/blind_test/detail_x_G_G_m_final_d{H}.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]
    h0=hs(T.P[j]); s=(h0>=1000)&(h0<=2000); i,j=i[s],j[s]; c=z["cl"][i].astype(float); ho=hs(E[j]); hm=hs(c.reshape(-1,2)).reshape(c.shape[:2])
    fam=np.array([re.match(r"[a-z]+\d+",str(q).lower())[0] for q in np.asarray(f.seg)[j]]); U=np.unique(fam); print(f"== {H} d: {len(j)} starts, {len(U)} families; no depth: obs {np.isnan(ho).sum()}, sim {np.isnan(hm).mean():.3f}")
    for lab,fn in (("deeper than 2,000 m",lambda v:v>2000),("stays 1,000-2,000 m",lambda v:(v>=1000)&(v<=2000)),("shallower than 1,000 m",lambda v:v<1000)):
        o,m=fn(ho).astype(float),fn(hm).mean(1); df=m-o; b=[]
        for _ in range(4000):
            q=np.concatenate([np.flatnonzero(fam==u) for u in rng.choice(U,len(U))]); b.append(df[q].mean())
        print(f"{lab:24s} observed {o.mean():.2f} simulated {m.mean():.2f} diff {df.mean():+.2f} [{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}]")
    if H==90:
        q=[a for a in range(len(j)) if str(np.asarray(f.seg)[j[a]]).startswith("d28/ascat") and str(dates(d[j[a]]))[:10]=="2022-10-10"]; print("D28 step 9: simulated deeper/on slope/shallower",[(float(np.mean(hm[a]>2000)),float(np.mean((hm[a]>=1000)&(hm[a]<=2000))),float(np.mean(hm[a]<1000))) for a in q],"observed",ho[q])
