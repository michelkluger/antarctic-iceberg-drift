"""Does an iceberg's origin (from the east, or first seen in the Weddell Sea) tell who leaves the slope, beyond where it is? Rule in stopgo/PREREG.md."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/why_leave.py",encoding="utf-8").read().split("# ice drift: mean of the 3x3")[0])
clf=lambda s:HC(max_iter=100,learning_rate=.05,max_leaf_nodes=8,min_samples_leaf=40,random_state=s); X_=lambda G:np.concatenate([Q[q] for q in G],1); N=~isG
def cv(G,use):
    X=X_(G); U=np.unique(fam[use]); p=np.zeros(len(A))
    for s in range(5):
        fo=dict(zip(np.random.default_rng(s).permutation(U),np.arange(len(U))%5)); fo=np.array([fo.get(q,-1) for q in fam])
        for c in range(5): p[use&(fo==c)]+=clf(s).fit(X[use&(fo!=c)],o[use&(fo!=c)]).predict_proba(X[use&(fo==c)])[:,1]/5
    return p[use]
def ci(v,F,n=2000): U=np.unique(F); s=np.array([v[F==u].sum() for u in U]); m=np.array([(F==u).sum() for u in U]); b=np.random.default_rng(1).integers(0,len(U),(n,len(U))); return np.percentile(s[b].sum(1)/m[b].sum(1),[2.5,97.5])
def auc(p,o): a,b=p[o],p[~o]; return ((a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean())
fx=pd.read_parquet(FT+"fixes.parquet",columns=["seg","day","x","y"]); fx["b"]=fx.seg.astype(str).str.split("/").str[0].str.upper(); f1=fx.sort_values("day").drop_duplicates("b").set_index("b"); l1=np.degrees(np.arctan2(f1.x,f1.y)); east=~((l1>-68)&(l1<-20))
nm=pd.Series(f.seg.values[A].astype(str)).str.split("/").str[0].str.upper(); ea=nm.map(east); print("starts without a match:",ea.isna().sum()); has=ea.notna().values; ea=ea.fillna(False).values.astype(bool); Q["origin"]=ea[:,None].astype(float)
lon=np.degrees(np.arctan2(X0[:,0],X0[:,1])); lat=Transformer.from_crs(3031,4326,always_xy=True).transform(X0[:,0]*1000,X0[:,1]*1000)[1]; W_=has&(lon>-68)&(lon<0)
use=N&W_; F=fam[use]; y=o[use]; b=cv(["place"],use); p=cv(["place","origin"],use); D_=(p-y)**2-(b-y)**2; l,h=ci(D_,F); print(f"to 2019, 68W-0: n {use.sum()} families {len(np.unique(F))} left {y.mean():.2f} | place Brier {((b-y)**2).mean():.4f} AUC {auc(b,y):.2f} | + origin {D_.mean():+.4f} [{l:+.4f}, {h:+.4f}] AUC {auc(p,y):.2f} |","HELPS" if h<0 else "NO CLEAR HELP")
eq=np.full(len(A),np.nan); eq[isG]=(hs(z["cl"][i].astype(float).reshape(-1,2)).reshape(len(i),-1)>=2000).mean(1)
for lab,s in (("to 2019",N),("2020-26",isG)):
    for ar,w in (("south of 66 S, 62-20 W",(lat<-66)&(lon>-62)&(lon<-20)),("east part, 20 W-0",(lon>=-20)&(lon<0)),("tip, north of 66 S",lat>=-66)):
        for n_,e_ in (("from the east",ea),("first seen in the Weddell",~ea)):
            k=s&W_&w&e_
            if k.sum(): print(f"{lab:8s} {ar:24s} {n_:26s} n {k.sum():3d} fam {len(np.unique(fam[k])):2d} left {o[k].mean():.2f} | mean depth {h0[A][k].mean():.0f} m"+(f" | equation says {eq[k].mean():.2f}" if lab!="to 2019" else ""))
