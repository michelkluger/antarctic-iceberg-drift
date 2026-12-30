"""Force map chart data (docs/forces/misses.json) for the covariate model without position terms, periods 2010-2014 (fold I) and 2015-2019 (fold J). Reuses stopgo/weak_map.py and shape_card.py with other files. usage: dash_new.py misses.json"""
import sys, json; MISSES=sys.argv[1]; sys.path[:0]=["C:/Users/miche/iceberg-drift/scripts/blind","C:/Users/miche/iceberg-drift/scripts/stopgo"]; sys.argv=["trees.py"]
from trees import *
import coastal
CD=R+"out/forces/cov/"; fc=pd.read_parquet(CD+"fixes.parquet").sort_values(["seg","day"]); coastal.fx=fc; coastal.FAM=fc.groupby("seg").family.first(); NAME=fc.groupby("seg").name.first()
SG="C:/Users/miche/iceberg-drift/scripts/stopgo/"
def rerun(f,subs):                            # same code, new model's files and periods
    s=open(SG+f,encoding="utf-8").read()
    for a,b in subs: assert a in s,(f,a); s=s.replace(a,b)
    sys.argv=[f,"wc",MISSES]; exec(compile(s,f,"exec"),{"__name__":"rerun"})
rerun("weak_map.py",[('"ABCF"','"IJ"'),('(30,""),(90,"_d90")','(30,"_h30"),(90,"")'),("stopgo/detail_x_{w}_{w}_m_{V}{s}.npz","cov/detail_x_{w}_{w}_m_dev_{V}{'x' if w=='J' else ''}_typical{s}.npz")])
rerun("shape_card.py",[('"ABCF"','"IJ"'),("stopgo/detail_x_{w}_{w}_m_{V}{'' if h==30 else '_d90'}.npz","cov/detail_x_{w}_{w}_m_dev_{V}{'x' if w=='J' else ''}_typical{'_h30' if h==30 else ''}.npz")])
from miss_shape import gm
tc=json.load(open(BD+"trees_chosen.json")); S=(tc["it"],tc["leaf"],tc["mn"],tc["useice"]); E_=[]; ex=[]; F=[]
for w,end in (("J",2014),("I",2009)):
    z=np.load(f"{CD}detail_x_{w}_{w}_m_dev_wc{'x' if w=='J' else ''}_typical.npz",allow_pickle=True); i,j=match(z); k=np.isfinite(p30[j]).all(1)&mv[j]; i,j=i[k],j[k]; y,x0,c=z["xe"][i].astype(float),z["x0"][i].astype(float),z["cl"][i].astype(float); t=cloud(90,end,Xa[j],T.P[j],*S)[0]-T.P[j][:,None]+x0[:,None]; n=min(c.shape[1],t.shape[1])
    P=[x0,gm(t),gm(c),gm(np.concatenate([c[:,:n:2],t[:,:n:2]],1))]; e=np.stack([np.hypot(*(y-p).T) for p in P],1); E_.append(e); F.append(ft[j])
    if w=="J":
        r,sg,d0,far,used=e[:,2],z["seg"][i],z["day0"][i].astype(int),e[:,0],set()
        for lab,q in (("Good",.2),("Typical",.5),("Bad",.85)):      # by rank of our miss, first berg not used yet that moved > 100 km (as stopgo/card_charts.py)
            a=next(a for a in np.argsort(abs(r-np.quantile(r,q))) if NAME[sg[a]] not in used and far[a]>100); used.add(NAME[sg[a]]); tr=fc[(fc.seg==sg[a])&(fc.day>=d0[a])&(fc.day<=d0[a]+90)]
            ex.append(dict(lab=lab,name=str(NAME[sg[a]]),start=str((pd.Timestamp("1976-01-01")+pd.Timedelta(days=int(d0[a]))).date()),x0=x0[a].round().tolist(),end=y[a].round().tolist(),track=tr[["x","y"]].values.round().tolist()[::2],cloud=c[a].round().tolist(),pts=[p[a].round().tolist() for p in P],miss=e[a].round().tolist()))
E=np.concatenate(E_); g=np.arange(0,801,12); M=json.load(open(MISSES,encoding="utf-8")); M["ex"]=ex; M["close"]=dict(g=g.tolist(),cdf=[[round(float((E[:,q]<=a).mean()*100),1) for a in g] for q in range(3)],at200=[round(float((E[:,q]<=200).mean()*100)) for q in range(3)]); json.dump(M,open(MISSES,"w",encoding="utf-8"),separators=(",",":"),ensure_ascii=False)
print("EX",[(e["lab"],e["name"],e["start"],e["miss"],len(e["track"])) for e in ex]); print("AT200",M["close"]["at200"],"n",len(E),"median",np.median(E,0).round(1)); print("SHARE<=d stay,trees,new",{int(a):[round(float((E[:,q]<=a).mean()*100)) for q in range(3)] for a in (24,48,72,100)})
f=np.concatenate(F); u,q=np.unique(f,return_inverse=True); ix=[np.flatnonzero(q==a) for a in range(len(u))]; rr=np.random.default_rng(0); B=[(lambda s:np.r_[np.median(E[s,2])-np.median(E[s,1]),np.median(E[s,2])-np.median(E[s,0]),(E[s,2]<=200).mean()*100-(E[s,1]<=200).mean()*100])(np.concatenate([ix[a] for a in rr.integers(0,len(u),len(u))])) for _ in range(2000)]; print("new-trees median, new-stay median, within 200 new-trees pts",np.percentile(B,[2.5,97.5],0).round(1))
