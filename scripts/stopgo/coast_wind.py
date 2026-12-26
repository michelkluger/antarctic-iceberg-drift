"""Does the coastal wind drive v14's along-slope departures in East Antarctica? Rule in PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
src=open(__file__.replace("coast_wind","coast_errors"),encoding="utf-8").read(); exec(src[src.index("import numpy"):src.index("B,A,T=get(")])
from wind import Wind
W=Wind("C:/Users/miche/iceberg-drift/raw","era5"); al=lambda v,e:rot(v,e)[...,1]/86.4                                    # m/s, westward along the slope
def rows(l,w,n):
    p=f"{O}detail_x_{w}_{w}_m_{n}.npz"; e=S.load(p,FX); z=dict(np.load(p,allow_pickle=True)); ix={(s,int(q)):i for i,(s,q) in enumerate(zip(z["seg"],z["day0"]))}; j=np.array([ix[(s,q)] for s,q in zip(e.seg,e.day)]); x=z["x0"][j]; g=np.stack([grid_at(np,G,"gx",x),grid_at(np,G,"gy",x)],-1); L=np.hypot(*g.T); u=g/np.maximum(L,1e-9)[:,None]; m=z["cl"][j].astype(float).mean(1)-x; r=z["xe"][j]-x-m
    k=(sector(x)==1)&(grid_at(np,G,"hs",x)<2000)&(L>0)&(e.day.values+10<=W.day[-1]); return pd.DataFrame(dict(l=l,r=rot(r,u)[:,1],m=rot(m,u)[:,1],x=x[:,0],y=x[:,1],ex=u[:,0],ey=u[:,1],day=e.day.values,f=e.fam.values))[k]
d=pd.concat([rows(*q) for q in (("1992-99","C","sp"),("2000-09","A","spt"),("2010-13","B","sp"),("2014-17","A","sp"),("2018-26","F","sp"))],ignore_index=True); print(len(d),"starts,",d.f.nunique(),"families")
s=d.sample(120,random_state=0); X=s[["x","y"]].values; E=s[["ex","ey"]].values; D=W.day.astype(int); reg=np.array([al(W.at(X[:,0],X[:,1],np.full(len(X),t)),E).mean() for t in D]); c=np.r_[0,np.cumsum(reg)]; T=pd.Timestamp("1976-01-01")+pd.to_timedelta(D,"D"); mon=T.month.values; yr=T.year.values
ok=(yr>=1992); clim=np.array([reg[ok&(mon==q)].mean() for q in range(1,13)]); cc=np.r_[0,np.cumsum(clim[mon-1])]; print("regional easterly by month, m/s:",clim.round(1).tolist())
print("anomaly from the monthly normal by period, m/s:",{l:round(float((reg-clim[mon-1])[(yr>=a)&(yr<=b)].mean()),2) for l,a,b in (("1992-99",1992,1999),("2000-09",2000,2009),("2010-13",2010,2013),("2014-17",2014,2017),("2018-25",2018,2025))})
print("  by period, March-May only:",{l:round(float((reg-clim[mon-1])[(yr>=a)&(yr<=b)&(mon>=3)&(mon<=5)].mean()),2) for l,a,b in (("1992-99",1992,1999),("2000-09",2000,2009),("2010-13",2010,2013),("2014-17",2014,2017),("2018-25",2018,2025))})
mean=lambda t,a,b:((c[t+b]-c[t+a])-(cc[t+b]-cc[t+a]))/(b-a)                          # mean anomaly over days a..b-1 from t
x,e=d[["x","y"]].values,d[["ex","ey"]].values; loc=lambda day:np.mean([al(W.at(x[:,0],x[:,1],day+q),e) for q in range(10)],0); base=d.day.values
yrs=np.arange(1992,2026); LC=np.zeros((12,len(d)))
for q in range(12):                                                               # normal local wind for the month, every 5th day
    t=D[(mon==q+1)&ok][::5]; LC[q]=np.mean([al(W.at(x[:,0],x[:,1],np.full(len(x),a)),e) for a in t[::3]],0)
def inputs(sh):
    day=base+int(round(365.25*sh)); i=np.clip(day-D[0],30,len(reg)-11); return np.stack([mean(i,-30,0),mean(i,0,10),loc(D[i])-LC[mon[i]-1,np.arange(len(d))]],-1)
def fit(P,k,B=2000):
    A=np.c_[np.ones(k.sum()),P[k]]; y=d.r.values[k]; u,i=np.unique(d.f.values[k],return_inverse=True); XX=np.zeros((len(u),A.shape[1],A.shape[1])); XY=np.zeros((len(u),A.shape[1])); np.add.at(XX,i,A[:,:,None]*A[:,None]); np.add.at(XY,i,A*y[:,None]); b=np.linalg.solve(XX.sum(0),XY.sum(0)); J=np.random.default_rng(1).integers(0,len(u),(B,len(u))); q=np.linalg.solve(XX[J].sum(1)+1e-9*np.eye(A.shape[1]),XY[J].sum(1)[...,None])[...,0]; return b,np.percentile(q,[2.5,97.5],0),1-((y-A@b)**2).sum()/((y-y.mean())**2).sum()
N=("P past 30 d, region","N same 10 d, region","L same 10 d, at the berg"); show=lambda t,o:print(f"{t} (km per 10 days per m/s): "+"; ".join(f"{n} {o[0][i+1]:+.2f} [{o[1][0][i+1]:+.2f}, {o[1][1][i+1]:+.2f}]{'*' if o[1][0][i+1]*o[1][1][i+1]>0 else ''}" for i,n in enumerate(N))+f"; explains {o[2]:.1%}",flush=True)
al_=np.ones(len(d),bool); I0=inputs(0); print("spread of the inputs, m/s:",I0.std(0).round(2).tolist()); show("ALL, right year",fit(I0,al_))
for i,n in enumerate(N): o=fit(I0[:,[i]],al_); print(f"  alone, {n}: {o[0][1]:+.2f} [{o[1][0][1]:+.2f}, {o[1][1][1]:+.2f}], explains {o[2]:.1%}")
g=~d.f.isin(["B15","B09"]).values; show("without B15, B09",fit(I0,g))
for a,b,t in ((3,8,"Mar-Aug"),(9,14,"Sep-Feb")): k=np.isin((pd.Timestamp("1976-01-01")+pd.to_timedelta(base,"D")).month.values,[(q-1)%12+1 for q in range(a,b+1)]); show(t,fit(I0,k))
for l in d.l.unique(): show(l,fit(I0,(d.l==l).values))
wr=[fit(inputs(sh),al_,200)[0][1:] for sh in (-3,-2,-1,1,2,3)]; print("WRONG YEARS (-3..+3):",np.round(wr,2).tolist(),"mean",np.mean(wr,0).round(2).tolist(),"highest",np.max(wr,0).round(2).tolist())
