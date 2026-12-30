"""final_wc.csv: the 2020 - April 2026 scores of wc in the layout of blind/final.csv, with the families new since 2020. Same single run as score_2020.py; only the intervals in km are new."""
src=open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0]; exec(src)
import json; q=pd.read_parquet(BD+"final_scores.parquet"); O=R+"out/forces/cov_test/"; FT=R+"out/forces/blind_test/"; fam0=set(ft[dates(d).year.values<=2019]); rng=np.random.default_rng(0); new=[]
for H in (30,90):
    z=np.load(f"{FT}detail_x_G_G_m_final_d{H}.npz",allow_pickle=True); w=np.load(f"{O}detail_x_G_G_m_final_wc_d{H}.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; i,j=i[k],j[k]; y,m=E[j],mv[j]; t=np.load(f"{O}detail_x_G_G_m_final_wc180_d{H}.npz",allow_pickle=True)
    for n_,c in (("wc",w["cl"][i].astype(float)),("wc180",t["cl"][i].astype(float))): new.append(pd.DataFrame(dict(H=H,model=n_,i=np.arange(len(j)),fam=ft[j],moving=m,new=~np.isin(ft[j],list(fam0)),miss=np.hypot(*(gm(c)-y).T),es=es(c,y),cov=cover(c,y))))
q=pd.concat([q[q.model.isin(["analogues","trees","stays put"])],*new]); out=[]
for H in (30,90):
    for lab,f_ in (("moving",lambda a:a.moving),("moving, new families",lambda a:a.moving&a.new),("stuck",lambda a:~a.moving)):
        g=q[(q.H==H)&f_(q)]; b=g[g.model=="wc"].reset_index(drop=True)
        for n in ("wc","analogues","trees","stays put","wc180"):
            a=g[g.model==n].reset_index(drop=True)
            if not len(a): continue
            assert (a.i.values==b.i.values).all(); D=b.es.values-a.es.values; lo,hi=boot(b.fam.values,lambda r:D[r].mean())
            out.append(dict(H=H,group=lab,model=n,n=len(a),fam=a.fam.nunique(),energy=a.es.mean(),wc_minus=D.mean(),lo=lo,hi=hi,median=a.miss.median(),mean=a.miss.mean(),in90=a["cov"].mean()))
o=pd.DataFrame(out); o.to_csv(O+"final_wc.csv",index=False); pd.set_option("display.width",260); print(o.round(2).to_string())
e=o[(o.group=="moving")&(o.model=="wc")].energy.round(1).tolist(); assert e==[53.5,122.6],e
