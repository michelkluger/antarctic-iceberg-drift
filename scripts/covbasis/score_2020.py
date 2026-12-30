"""The covariate model wc on 2020 - April 2026, once. Rule in stopgo/PREREG.md, 2026-12-27. Starts, analogues and trees exactly as in blind/score.py."""
import json, sys
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
tc=json.load(open(BD+"trees_chosen.json")); FT=R+"out/forces/blind_test/"; O=R+"out/forces/cov_test/"; rng=np.random.default_rng(0); ok={}; ref=pd.read_csv(BD+"final.csv")
pct=lambda a,b: 100*(b.mean()/a.mean()-1)
for H in (30,90):
    z=np.load(f"{FT}detail_x_G_G_m_final_d{H}.npz",allow_pickle=True); N={n:np.load(f"{O}detail_x_G_G_m_final_{n}_d{H}.npz",allow_pickle=True) for n in ("wc","wc180")}
    for q in N.values(): assert (z["seg"]==q["seg"]).all() and np.array_equal(z["day0"],q["day0"]) and np.allclose(z["xe"],q["xe"]) and q["cl"].shape==z["cl"].shape
    assert dates(z["day0"].astype(int)).year.min()>=2020
    i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; i,j=i[k],j[k]; y,x,m=E[j],T.P[j],mv[j]
    C={"map model":z["cl"][i].astype(float),"wc":N["wc"]["cl"][i].astype(float),"wc180":N["wc180"]["cl"][i].astype(float),"stays put":np.repeat(x[:,None],2,1)}; C["half map, half wc"]=np.concatenate([C["map model"][:,::2],C["wc"][:,1::2]],1)
    tr=np.flatnonzero(np.isfinite(p30).all(1)&np.isfinite(E).all(1)&(d%5==0)&(dates(d+H).year.values<=2019)); disp=E-T.P; _,nb=cKDTree(feat(T.P[tr],p30[tr],an[tr])).query(feat(x,p30[j],an[j]),k=2500,workers=2); nb=tr[nb]; c=np.zeros((len(j),K,2))
    for r in range(len(j)): u=nb[r]; u=u[ft[u]!=ft[j[r]]][:50]; assert len(u)==50; c[r]=x[r]+disp[u[rng.integers(0,50,K)]]
    C["analogues"]=c; b,_=cloud(H,2019,Xa[j[m]],x[m],tc["it"],tc["leaf"],tc["mn"],tc["useice"]); q=np.full((len(j),K,2),np.nan); q[m]=b; C["trees"]=q
    for lab,s in (("moving",m),("stuck",~m)):
        P={n:v for n,v in C.items() if not (n=="trees" and lab=="stuck")}; en={n:es(v[s],y[s]) for n,v in P.items()}; mi={n:np.hypot(*(gm(v[s])-y[s]).T) for n,v in P.items()}; fm=ft[j[s]]
        old=ref[(ref.H==H)&(ref.group==lab)&(ref.model=="blind model")].energy.iloc[0]; assert abs(old-en["map model"].mean())<.02,"map model does not reproduce its published score"
        print(f"\n== {H} d {lab}: {s.sum()} starts, {len(set(fm))} families")
        for n in P: print(f"  {n:18s} median {np.median(mi[n]):6.1f}  average {mi[n].mean():6.1f}  energy {en[n].mean():6.1f}  in 90% area {cover(P[n][s],y[s]).mean():.2f}  gone too far/short: simulated {np.median(np.hypot(*(P[n][s]-x[s][:,None]).transpose(2,0,1)),1).mean():.0f} km, real {np.hypot(*(y[s]-x[s]).T).mean():.0f}")
        def cmp(a,b):
            A,B=en[a],en[b]; r=[boot(fm,lambda t:pct(B[t],A[t])),boot(fm,lambda t:np.median(mi[a][t])-np.median(mi[b][t])),boot(fm,lambda t:mi[a][t].mean()-mi[b][t].mean())]; ok[H,lab,a,b]=(pct(B,A),A.mean()-B.mean(),*r[0])
            print(f"  {a} vs {b}: energy {pct(B,A):+.1f}% [{r[0][0]:+.1f}, {r[0][1]:+.1f}] | median {np.median(mi[a])-np.median(mi[b]):+.1f} km [{r[1][0]:+.1f}, {r[1][1]:+.1f}] | average {mi[a].mean()-mi[b].mean():+.1f} km [{r[2][0]:+.1f}, {r[2][1]:+.1f}]")
        for a,b in (("wc","analogues"),("wc","map model"),("wc","trees"),("wc","stays put"),("half map, half wc","map model"),("half map, half wc","analogues"),("wc180","wc")):
            if a in P and b in P: cmp(a,b)
        if lab=="moving":
            lon=np.degrees(np.arctan2(x[s][:,0],x[s][:,1])); print("  where, wc vs map model:"," | ".join(f"{l}..{r}: n{t.sum()} fam{len(set(fm[t]))} {pct(en['map model'][t],en['wc'][t]):+.0f}%" for l,r in [(-180,-120),(-120,-60),(-60,-30),(-30,0),(0,60),(60,120),(120,180)] if (t:=(lon>=l)&(lon<r)).sum()>4))
g=lambda a,b,q: [ok[h,"moving",a,b][q] for h in (30,90)]
print("\nRULE (wc below analogues at both):","PASS" if max(g("wc","analogues",3))<0 else "FAIL")
km=[np.mean([ok[h,l,"wc","map model"][1] for h in (30,90)]) for l in ("moving","stuck")]; print("against map model:","BETTER" if np.mean(g("wc","map model",0))<=-.3 and km[1]<=-km[0] else "NOT BETTER","CLEAR" if max(g("wc","map model",3))<0 else "not clear",[round(v,2) for v in km])
print("THE CURRENT MATTERS HERE TOO:",min(g("wc180","wc",2))>0)
