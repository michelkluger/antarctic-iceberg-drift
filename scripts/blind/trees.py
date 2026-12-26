"""Boosted trees for the blind rebuild: settings chosen on folds I and J (data to 2019), as in paper/v2/s9_trees.py. usage: trees.py choose. Rule in stopgo/PREREG.md, 'Blind rebuild'."""
import os, sys, json, itertools
HERE="C:/Users/miche/iceberg-drift/paper/v2/"; os.chdir(HERE); sys.path.insert(0,HERE)
src=open("s6_forecast.py",encoding="utf-8").read(); exec(src[:src.index("rows, keep = [], []")])
from sklearn.ensemble import HistGradientBoostingRegressor as GB
from sklearn.model_selection import GroupKFold
BD=R+"out/forces/blind/"; p10=T.P-T.at(T.id,d-10,1); ice=IceCover().at(T.P,d); Xa=np.c_[T.P,p30,p10,np.cos(an),np.sin(an),bat("hs",T.P),bat("gx",T.P),bat("gy",T.P),ice]; ft=f.family.values; mv=f.past30.values>=15
def match(z):                                 # saved starts -> rows of the rebuilt tracks (day and place), first copy only
    x0,day=z["x0"].astype(float),z["day0"].astype(int); o=pd.DataFrame(dict(day=day,i=np.arange(len(day)),x0=x0[:,0],y0=x0[:,1])).merge(pd.DataFrame(dict(day=d,j=np.arange(len(d)),x=T.P[:,0],y=T.P[:,1])),on="day"); o["r"]=np.hypot(o.x-o.x0,o.y-o.y0); o=o[o.r<.5].sort_values("r").drop_duplicates("i").drop_duplicates("j"); return o.i.values,o.j.values
def cloud(H,end,Xq,xq,it,leaf,mn,useice):     # trees trained on moving starts whose forecast ends by the year 'end'; error cloud from families left out
    X=Xa if useice else Xa[:,:-1]; Xq=Xq if useice else Xq[:,:-1]; E=T.at(T.id,d+H); disp=E-T.P; tr=np.flatnonzero(np.isfinite(p30).all(1)&np.isfinite(E).all(1)&(d%5==0)&mv&(dates(d+H).year.values<=end)); assert dates(d[tr]+H).year.max()<=end
    fit=lambda A,y:[GB(max_iter=it,learning_rate=.05,max_leaf_nodes=leaf,min_samples_leaf=mn,random_state=0).fit(A,y[:,c]) for c in (0,1)]; pred=lambda m,A:np.stack([q.predict(A) for q in m],1); oof=np.zeros((len(tr),2))
    for u,v in GroupKFold(5).split(tr,groups=ft[tr]): oof[v]=pred(fit(X[tr[u]],disp[tr[u]]),X[tr[v]])
    p=pred(fit(X[tr],disp[tr]),Xq); res=disp[tr]-oof; L=np.hypot(*oof.T); q=np.argsort(L); s=np.clip(np.searchsorted(L[q],np.hypot(*p.T))-K//2,0,len(q)-K); r=q[s[:,None]+np.arange(K)]; rot=np.arctan2(p[:,1],p[:,0])[:,None]-np.arctan2(oof[r][...,1],oof[r][...,0]); e=res[r]
    return xq[:,None]+p[:,None]+np.stack([e[...,0]*np.cos(rot)-e[...,1]*np.sin(rot),e[...,0]*np.sin(rot)+e[...,1]*np.cos(rot)],2),set(ft[tr])
MENU=list(itertools.product((100,300),(15,31),(20,200),(True,False)))
if __name__=="__main__" and sys.argv[1:]==["choose"]:
    B=json.load(open(BD+"chosen.json"))["name"] if os.path.exists(BD+"chosen.json") else "c7f1e829"; S_={}
    for w,end in (("I",2009),("J",2014)):
        for H in (30,90):
            z=np.load(f"{BD}detail_x_{w}_{w}_m_c7f1e829{'_h30' if H==30 else ''}.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1)&mv[j]; j=j[k]; assert dates(d[j]+H).year.max()<=2019; S_[w,H]=(end,j,E[j])
    best=None; ref={}; DF=BD+"trees_done.json"; DN=json.load(open(DF)) if os.path.exists(DF) else {}      # finished settings, so it can be restarted
    for m in MENU:
        r=dict(zip((30,90),DN.get(str(m),())))
        for H in (30,90) if not r else (): r[H]=np.concatenate([es(cloud(H,S_[w,H][0],Xa[S_[w,H][1]],T.P[S_[w,H][1]],*m)[0],S_[w,H][2]) for w in "IJ"]).mean()
        DN[str(m)]=[float(r[30]),float(r[90])]; json.dump(DN,open(DF,"w")); ref=ref or r; s=np.mean([r[H]/ref[H] for H in r]); print(m,{H:round(float(v),2) for H,v in r.items()},round(100*(s-1),2),flush=True)
        if best is None or s<best[0]: best=(s,m)
    json.dump(dict(it=best[1][0],leaf=best[1][1],mn=best[1][2],useice=best[1][3]),open(BD+"trees_chosen.json","w")); print("CHOSEN TREES",best[1],"TREESDONE")
