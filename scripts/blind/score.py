"""Blind rebuild, scored once on 2020 - April 2026, then described on May - December 2026. Rule in stopgo/PREREG.md."""
import json
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
tc=json.load(open(BD+"trees_chosen.json")); FT=R+"out/forces/blind_test/"; rng=np.random.default_rng(0); keep=[]; fam0=set(ft[dates(d).year.values<=2019]); V=R+"out/forces/stopgo/detail_x_F_F_m_v14t_d"
for H in (30,90):
    z=np.load(f"{FT}detail_x_G_G_m_final_d{H}.npz",allow_pickle=True); v=np.load(f"{V}{H}.npz",allow_pickle=True); assert (z["seg"]==v["seg"]).all() and np.array_equal(z["day0"],v["day0"]) and dates(z["day0"].astype(int)).year.min()>=2020
    i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; i,j=i[k],j[k]; y,x,m=E[j],T.P[j],mv[j]; C={"blind model":z["cl"][i].astype(float),"v14":v["cl"][i].astype(float),"stays put":np.repeat(x[:,None],2,1)}
    tr=np.flatnonzero(np.isfinite(p30).all(1)&np.isfinite(E).all(1)&(d%5==0)&(dates(d+H).year.values<=2019)); disp=E-T.P; _,nb=cKDTree(feat(T.P[tr],p30[tr],an[tr])).query(feat(x,p30[j],an[j]),k=2500,workers=2); nb=tr[nb]; c=np.zeros((len(j),K,2))
    for r in range(len(j)): u=nb[r]; u=u[ft[u]!=ft[j[r]]][:50]; assert len(u)==50; c[r]=x[r]+disp[u[rng.integers(0,50,K)]]
    C["analogues"]=c; b,seen=cloud(H,2019,Xa[j[m]],x[m],tc["it"],tc["leaf"],tc["mn"],tc["useice"]); q=np.full((len(j),K,2),np.nan); q[m]=b; C["trees"]=q; C["half blind, half trees"]=np.concatenate([q[:,::2],C["blind model"][:,::2]],1)
    for n,cl in C.items():
        k=m if n in ("trees","half blind, half trees") else np.ones(len(j),bool); keep.append(pd.DataFrame(dict(H=H,model=n,i=np.flatnonzero(k),fam=ft[j[k]],moving=m[k],new=~np.isin(ft[j[k]],list(fam0)),miss=np.hypot(*(gm(cl[k])-y[k]).T),es=es(cl[k],y[k]),cov=cover(cl[k],y[k]))))
q=pd.concat(keep); q.to_parquet(BD+"final_scores.parquet"); out=[]
for H in (30,90):
    for lab,f_ in (("moving",lambda a:a.moving),("moving, new families",lambda a:a.moving&a.new),("stuck",lambda a:~a.moving)):
        g=q[(q.H==H)&f_(q)]; b=g[g.model=="blind model"].reset_index(drop=True)
        for n in ("blind model","analogues","trees","half blind, half trees","v14","stays put"):
            a=g[g.model==n].reset_index(drop=True)
            if not len(a): continue
            assert (a.i.values==b.i.values).all(); D=b.es.values-a.es.values; lo,hi=boot(b.fam.values,lambda r:D[r].mean()); D2=b.miss.values-a.miss.values; l2,h2=boot(b.fam.values,lambda r:D2[r].mean())
            out.append(dict(H=H,group=lab,model=n,n=len(a),fam=a.fam.nunique(),energy=a.es.mean(),blind_minus=D.mean(),lo=lo,hi=hi,median=a.miss.median(),mean=a.miss.mean(),mean_diff=D2.mean(),mlo=l2,mhi=h2,in90=a["cov"].mean()))
o=pd.DataFrame(out); o.to_csv(BD+"final.csv",index=False); pd.set_option("display.width",260); print(o.round(2).to_string())
a=o[(o.group=="moving")&(o.model=="analogues")]; print("RULE:","PASS" if (a.hi<0).all() else "FAIL")
