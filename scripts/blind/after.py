"""Description after the one scoring: which families drive it, and May - December 2026 Ice Center positions. No rule, nothing chosen from it."""
import json
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
tc=json.load(open(BD+"trees_chosen.json")); q=pd.read_parquet(BD+"final_scores.parquet")
for H in (30,90):
    g=q[(q.H==H)&q.moving]; w=g.pivot(index="i",columns="model",values="es"); w["fam"]=g[g.model=="v14"].set_index("i").fam; w["new"]=g[g.model=="v14"].set_index("i").new
    for lab,k in (("known families",~w.new.astype(bool)),("new families",w.new.astype(bool))):
        v=w[k]; print(H,lab,len(v),v.fam.nunique(),{n:round(float(v[n].mean()),1) for n in ("blind model","analogues","trees","half blind, half trees","v14")})
        for a in ("analogues","trees","v14"): D=(v["blind model"]-v[a]).values; print("    blind minus",a,D.mean().round(1),boot(v.fam.values,lambda r:D[r].mean()).round(1))
    for a in ("analogues","trees"):
        s=(w["blind model"]-w[a]).groupby(w.fam).agg(["sum","size"]).sort_values("sum"); t=(s["sum"]/len(w)).round(2); print(H,"km of the mean difference from",a,"| best",[(n,float(x),int(s["size"][n])) for n,x in t.head(4).items()],"| worst",[(n,float(x),int(s["size"][n])) for n,x in t.tail(4).items()])
NW=R+"out/forces/new2026/"; nf=pd.read_parquet(NW+"fixes.parquet"); G={s:(a.day.values,a[["x","y"]].values) for s,a in nf[nf.seg.astype(str).str.contains("/nic")].groupby("seg")}; N=pd.read_parquet(NW+"nic_real.parquet"); RL=set(zip(N.seg[N.real],N.day[N.real])); FN=N.groupby("seg").family.first(); S0=(pd.Timestamp("2026-05-01")-pd.Timestamp("1976-01-01")).days
def look(sg,dy,dd):
    o=np.full((len(sg),2),np.nan)
    for k,(s,t) in enumerate(zip(sg,dy)):
        if s in G: t_,P=G[s]; j=np.searchsorted(t_,t+dd); o[k]=P[j] if j<len(t_) and t_[j]==t+dd else np.nan
    return o
for H in (28,91):
    z=np.load(f"{R}out/forces/blind_new/detail_x_M_M_m_final_d{H}.npz",allow_pickle=True); O={n:np.load(f"{NW}detail_x_N_N_m_{n}_d{H}.npz",allow_pickle=True) for n in ("v14","v18")}; same=all(np.array_equal(z["day0"],v["day0"]) and (z["seg"]==v["seg"]).all() for v in O.values()); sg,dy=z["seg"].astype(str),z["day0"].astype(int); x,y=z["x0"].astype(float),z["xe"].astype(float); a30,a28,a10=look(sg,dy,-30),look(sg,dy,-28),look(sg,dy,-10)
    k=np.array([s in G and t>=S0 and (s,t) in RL and (s,t+H) in RL for s,t in zip(sg,dy)])&(np.hypot(*(x-a28).T)>=15); u=np.where(np.isfinite(a30),a30,x-(x-a28)*30/28); an_=2*np.pi*dates(dy).dayofyear.values/365.25; Xq=np.c_[x,x-u,x-a10,np.cos(an_),np.sin(an_),bat("hs",x),bat("gx",x),bat("gy",x),IceCover().at(x,dy)][k]
    t,_=cloud(H,2019,Xq,x[k],tc["it"],tc["leaf"],tc["mn"],tc["useice"]); b=z["cl"][k].astype(float); fm=np.array([str(FN.get(s,s)) for s in sg])[k]; e=dict(blind=es(b,y[k]),trees=es(t,y[k]),mix=es(np.concatenate([t[:,::2],b[:,::2]],1),y[k]),stay=np.hypot(*(x[k]-y[k]).T)); 
    if same: e|={n:es(v["cl"][k].astype(float),y[k]) for n,v in O.items()}
    print("2026",H,"n",int(k.sum()),"families",len(set(fm)),"same starts",same,{n:round(float(v.mean()),1) for n,v in e.items()},"|",{n:(round(float((e["blind"]-v).mean()),1),boot(fm,lambda r:(e["blind"]-v)[r].mean()).round(1).tolist()) for n,v in e.items() if n!="blind"})
