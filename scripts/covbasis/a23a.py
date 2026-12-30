"""How much A23a alone moves the 90-day score of 2020-2026 against the analogues. Same scores as final_wc.py."""
src=open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0]; exec(src)
import json; q=pd.read_parquet(BD+"final_scores.parquet"); O=R+"out/forces/cov_test/"; FT=R+"out/forces/blind_test/"; fam0=set(ft[dates(d).year.values<=2019]); rng=np.random.default_rng(0); new=[]
for H in (30,90):
    z=np.load(f"{FT}detail_x_G_G_m_final_d{H}.npz",allow_pickle=True); w=np.load(f"{O}detail_x_G_G_m_final_wc_d{H}.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; i,j=i[k],j[k]; y,m=E[j],mv[j]; t=np.load(f"{O}detail_x_G_G_m_final_wc180_d{H}.npz",allow_pickle=True)
    for n_,c in (("wc",w["cl"][i].astype(float)),("wc180",t["cl"][i].astype(float))): new.append(pd.DataFrame(dict(H=H,model=n_,i=np.arange(len(j)),fam=ft[j],seg=np.asarray(T.id)[j] if False else z["seg"].astype(str)[i],moving=m,new=~np.isin(ft[j],list(fam0)),miss=np.hypot(*(gm(c)-y).T),es=es(c,y),cov=cover(c,y))))
q=pd.concat([q[q.model.isin(["analogues","trees","stays put"])],*new]); out=[]
for H in (30,90):
    g=q[(q.H==H)&q.moving]; w,a=[g[g.model==n].reset_index(drop=True) for n in ("wc","analogues")]; assert (w.i.values==a.i.values).all(); D=w.es-a.es; k=w.seg.str.lower().str.startswith("a23a"); print(H,"starts",len(w),"A23a",int(k.sum()),"all",round(D.mean(),1),"without A23a",round(D[~k].mean(),1))
