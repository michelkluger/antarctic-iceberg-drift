"""Does the Brunt ice-push result depend on how the shelf route is defined? Rule in PREREG."""
import sys; sys.argv=sys.argv[:1]
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
from pyproj import Transformer
K=pd.read_parquet(R+"paper/v3/out/brunt_vec.parquet"); K=K[K.push.notna()].reset_index(drop=True); rg=np.random.default_rng(3)
t=pd.read_parquet(R+"paper/v2/out/tracks.parquet")[["berg","day","x","y"]]; E=pd.read_parquet(R+"paper/v3/out/nic_extra.parquet").rename(columns={"b":"berg"})[["berg","day","x","y"]]; t=pd.concat([t,E]).sort_values(["berg","day"]).drop_duplicates(["berg","day"])
lo,la=Transformer.from_crs(3031,4326,always_xy=True).transform(t.x.values*1e3,t.y.values*1e3); t["lo"],t["la"]=lo,la; t["h"]=np.abs(bat("hs",t[["x","y"]].values.astype(float)))
S={k:[] for k in ("74.5 S","75.0 S","75.5 S","76.0 S","30 days under 600 m")}; info=[]
for r in K.itertuples():
    g=t[(t.berg==r.berg)&(t.day>=r.day)&(t.day<=r.day+730)]; z=g[(g.lo<-30)&(g.lo>-60)&(g.h<1000)]
    for q in (74.5,75.,75.5,76.): S[f"{q} S"].append(bool((z.la<-q).any()))
    w=g[(g.lo<-30)&(g.lo>-55)&(g.h<600)]; dd=len(np.unique(np.floor(w.day))); S["30 days under 600 m"].append(dd>=30); info.append((r.berg,r.g if "g" in K else "",r.route,round(r.push,1),round(-z.la.min(),1) if len(z) else 0,dd))
def auc(s,v): a,b=v[s],v[~s]; return ((a[:,None]>b).mean()+.5*(a[:,None]==b).mean()) if len(a) and len(b) else np.nan
v=K.push.values; F=K.family.unique(); ix=[np.flatnonzero(K.family==f) for f in F]; q=np.quantile(v,[1/3,2/3]); g=(v>q[0]).astype(int)+(v>q[1])
print("agrees with the saved route at 75.5 S:",(np.array(S["75.5 S"])==K.s.values).sum(),"of",len(K))
for k,s in S.items():
    s=np.array(s); b=[auc(s[j],v[j]) for j in (np.concatenate([ix[a] for a in rg.integers(0,len(F),len(F))]) for _ in range(3000))]
    print(f"{k:20s} shelf {s.sum():2d} | AUC {auc(s,v):.2f} [{np.nanpercentile(b,2.5):.2f}, {np.nanpercentile(b,97.5):.2f}] | by third",[f"{s[g==i].sum()} of {(g==i).sum()}" for i in range(3)])
print("berg route push southmost_on_shelf days_under_600m"); print("\n".join(map(str,[(a,c,d,e,f_) for a,_,c,d,e,f_ in info if e>74 or f_>0])))
