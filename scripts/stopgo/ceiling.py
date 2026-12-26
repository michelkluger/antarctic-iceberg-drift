"""How good could v14 look if it were exactly right, by season and region? Rule in PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
from coastal import R,FAM,G,grid_at
from missmap import es
from weak_sectors import SEC,sector
O=R+"stopgo/"
def ci(num,den,f,fn):
    u,i=np.unique(f,return_inverse=True); A=[np.bincount(i,q) for q in num]; J=np.random.default_rng(1).integers(0,len(u),(3000,len(u))); return np.percentile(fn(*[a[J].sum(1) for a in A]),[2.5,97.5])
for h,s in ((30,""),(90,"_d90")):
    o=[]
    for w in "ABCF":
        z=np.load(f"{O}detail_x_{w}_{w}_m_v14{s}.npz",allow_pickle=True); k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); x,y=z["x0"][k].astype(float),z["xe"][k].astype(float); n=min(c.shape[1],100); c=c[:,:n]; e=es(c,y); st=np.hypot(*(y-x).T); ce=np.zeros(len(x)); cs=np.zeros(len(x)); M=20
        for m in range(M): ce+=es(np.delete(c,m,1),c[:,m])/M; cs+=np.hypot(*(c[:,m]-x).T)/M
        cen=np.median(c,1); r=np.hypot(*(c-cen[:,None]).transpose(2,0,1)); inn=np.hypot(*(y-cen).T)<=np.percentile(r,90,1); mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"][k].astype(float),"D")).month.values; la=90-np.hypot(*x.T)/111.2*1.02
        o.append(pd.DataFrame(dict(e=e,st=st,ce=ce,cs=cs,inn=inn,mo=mo,lat=-la,sec=sector(x),h=grid_at(np,G,"hs",x),f=FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),w=w,md=np.hypot(*(cen-x).T))))
    d=pd.concat(o,ignore_index=True); print(f"\n===== {h} days, {len(d)} moving starts, {d.f.nunique()} families")
    def line(l,q):
        a=1-q.e.sum()/q.st.sum(); b=1-q.ce.sum()/q.cs.sum(); i=ci((q.e.values,q.st.values),None,q.f.values,lambda a,b:100*(1-a/b)); g=ci((q.e.values,q.st.values,q.ce.values,q.cs.values),None,q.f.values,lambda a,b,c,d:100*((1-c/d)-(1-a/b)))
        print(f"{l:22s} n={len(q):5d} fam {q.f.nunique():3d} | skill real {100*a:4.0f} [{i[0]:.0f}, {i[1]:.0f}] | if v14 were right {100*b:4.0f} | missing {100*(b-a):+4.0f} [{g[0]:+.0f}, {g[1]:+.0f}] | mean move real {q.st.mean():4.0f}, v14 {q.cs.mean():4.0f} km | in 90% area {q.inn.mean():.0%}",flush=True); return a,b
    line("all",d); S={}
    for n,m in (("Dec-Feb",[12,1,2]),("Mar-May",[3,4,5]),("Jun-Aug",[6,7,8]),("Sep-Nov",[9,10,11])): S[n]=line(n,d[d.mo.isin(m)])
    dr=S["Jun-Aug"][0]-S["Dec-Feb"][0]; dc=S["Jun-Aug"][1]-S["Dec-Feb"][1]; print(f"winter minus summer: real {100*dr:+.0f} points, ceiling {100*dc:+.0f}, ratio {dc/dr:.2f}")
    a=line("north of 60S",d[d.lat>-60]); b=line("south of 60S",d[d.lat<=-60]); print(f"south minus north: real {100*(b[0]-a[0]):+.0f}, ceiling {100*(b[1]-a[1]):+.0f}")
    for q in range(4): line(SEC[q],d[(d.sec==q)&(d.lat<=-60)])
    for l,k in (("summer <2000 m, south",d.mo.isin([12,1,2])&(d.h<2000)&(d.lat<=-60)),("winter <2000 m, south",d.mo.isin([6,7,8])&(d.h<2000)&(d.lat<=-60)),("summer >2000 m, south",d.mo.isin([12,1,2])&(d.h>=2000)&(d.lat<=-60)),("winter >2000 m, south",d.mo.isin([6,7,8])&(d.h>=2000)&(d.lat<=-60))): line(l,d[k])
    for w in "ABCF": line("window "+w+" summer",d[(d.w==w)&d.mo.isin([12,1,2])]); line("window "+w+" winter",d[(d.w==w)&d.mo.isin([6,7,8])])
