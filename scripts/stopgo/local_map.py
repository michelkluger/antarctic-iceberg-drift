"""Does v14's drift map have lasting local errors, and are they what the trees know? Rule in PREREG.md, 2026-12-23. Needs missmap_v14_{A,B,C}.npz."""
import numpy as np, pandas as pd
from coastal import R,FAM
from missmap import es,gm
from weak_sectors import sector
rng=np.random.default_rng(0); O={}
for w in "ABC":
    z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v14.npz",allow_pickle=True)); T=np.load(f"{R}detail_x_{w}_mc_treesplushist_past.npz",allow_pickle=True); K=np.load(f"{R}stopgo/missmap_v14_{w}.npz"); k=~z["gpast"].astype(bool)
    assert (K["k0"]==k).all() and np.allclose(T["x0"],z["x0"]) and np.allclose(T["xe"],z["xe"])
    c=z["cl"][k].astype(float); y=z["xe"][k]; x=z["x0"][k]; mc=c.mean(1); mu=T["mu"][k]; mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"][k].astype(float),"D")).month.values
    r=dict(f=FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),w=np.full(len(x),w),sc=sector(x),co=np.hypot(*x.T),mo=mo,e0=es(c,y),m0=np.hypot(*(gm(c)-y).T),t0=es(c+.5*(mu-mc)[:,None],y))
    for n,a in (("place","place_only"),("all parts","all_parts"),("turned","turned")):
        s=K[a]; C=c+s[:,None]; r["e "+n]=es(C,y); r["m "+n]=np.hypot(*(gm(C)-y).T); r["t "+n]=es(C+.5*(mu-mc-s)[:,None],y); r["s "+n]=np.hypot(*s.T)
    for a,b in r.items(): O.setdefault(a,[]).append(b)
O={a:np.concatenate(b) for a,b in O.items()}; f=O["f"]
def boot(num,base,j):                                                            # num summed over base, in %, families resampled
    u,i=np.unique(f[j],return_inverse=True); p,s=np.bincount(i,num[j]),np.bincount(i,base[j]); J=rng.integers(0,len(u),(4000,len(u))); b=100*p[J].sum(1)/s[J].sum(1); return "%+.1f [%+.1f, %+.1f]"%(100*p.sum()/s.sum(),*np.percentile(b,[2.5,97.5])),100*p.sum()/s.sum()
e0=O["e0"]; al=f!=""; no=O["sc"]==4
print("change of energy against v14 in % (minus = better); trees' edge = gain from moving the cloud half-way to the trees' point")
for lab,j in (("ALL (rule 1)",al),("NORTH OF 60S (rule 2)",no),("south of 60S",~no),("Amundsen-Bellingshausen",O["sc"]==3),("December-February",np.isin(O["mo"],[12,1,2])),("window A",O["w"]=="A"),("window B",O["w"]=="B"),("window C",O["w"]=="C"),("all, without B15 and B09",~np.isin(f,["B15","B09"])),("north, without B15 and B09",no&~np.isin(f,["B15","B09"]))):
    print(f"\n{lab}: n={j.sum()}, {len(set(f[j]))} families, median miss {np.median(O['m0'][j]):.0f} km")
    E0,g0=boot(O["t0"]-e0,e0,j); print(f"   trees' edge on v14 {E0}")
    for n in ("place","all parts","turned"):
        d=O["e "+n]-e0; ed=O["t "+n]-O["e "+n]; a,_=boot(d,e0,j); b,g=boot(ed,e0,j); s,_=boot(ed-(O["t0"]-e0),e0,j)
        print(f"   {n:9s} gain {a} | median miss {np.median(O['m '+n][j]):.0f} km, typical shift {np.median(O['s '+n][j]):.1f} km | trees' edge left {b}, shrinkage {s} ({100*(1-g/g0):.0f}% gone)")
    print(f"   place minus turned {boot(O['e place']-O['e turned'],e0,j)[0]}")
u=np.unique(f); fm=lambda n:np.array([100*(O[n][f==q].sum()/e0[f==q].sum()-1) for q in u]); v=fm("e place"); b=v[rng.integers(0,len(u),(4000,len(u)))].mean(1); print("\nplace, every family counted equally: %+.1f [%+.1f, %+.1f]"%(v.mean(),*np.percentile(b,[2.5,97.5])))
