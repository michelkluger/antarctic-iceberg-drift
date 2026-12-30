"""Where is the forecast error of the final blind model? Moving starts 2020-2026. Descriptive; plan in stopgo/PREREG.md."""
import numpy as np,pandas as pd,re,sys
R="C:/Users/miche/iceberg-drift/"; sys.path.insert(0,R+"scripts/stopgo"); sys.path.insert(0,R+"scripts")
rg=np.random.default_rng(4); N=lambda a:np.hypot(a[...,0],a[...,1]); from scipy.ndimage import map_coordinates as mc
SEC=["Weddell","East Antarctica","Ross","Amundsen-Bellingshausen","North of 60S"]
def sector(x): lon=np.degrees(np.arctan2(x[:,0],x[:,1])); s=np.select([(lon>=-60)&(lon<0),(lon>=0)&(lon<160),(lon>=160)|(lon<-130)],[0,1,2],3); return np.where(np.hypot(*x.T)>3340,4,s)
h=np.nan_to_num(np.abs(np.load(R+"raw/bathy/depth_3031_10km.npz")["hs"].astype(float)))
T0=None
for H in (30,90):
    z=np.load(R+f"out/forces/blind_test/detail_x_G_G_m_final_d{H}.npz",allow_pickle=True); s=z["seg"].astype(str); x0=z["x0"].astype(float); xe=z["xe"].astype(float); C=z["cl"].astype(float); k=(z["gpast"].astype(int)==0)&np.isfinite(xe).all(1); s,x0,xe,C=s[k],x0[k],xe[k],C[k]; day=z["day0"][k].astype(float)
    if H==30: print("dates",pd.Timestamp("1976-01-01")+pd.Timedelta(days=day.min()),pd.Timestamp("1976-01-01")+pd.Timedelta(days=day.max()))
    f=np.array([(re.match(r"[a-z]+\d+",q.lower()) or [q])[0] for q in s]); U=np.unique(f); g=[np.flatnonzero(f==u) for u in U]; BO=[np.concatenate([g[j] for j in rg.integers(0,len(U),len(U))]) for _ in range(1000)]
    sp=np.array([.5*N(c[:,None]-c[None]).mean() for c in C]); e=N(C-xe[:,None]).mean(1)-sp; nm=N(xe-x0); m=C.mean(1); miss=N(np.median(C,1)-xe); ci=lambda F:"[%.2f, %.2f]"%tuple(np.nanpercentile([F(i) for i in BO],[2.5,97.5]))
    al=np.arange(len(e)); print(f"\n=== {H} days: starts {len(e)}, families {len(U)}, energy {e.mean():.1f} km, no motion {nm.mean():.1f}, expected of itself {sp.mean():.1f}; median miss {np.median(miss):.0f}, mean {miss.mean():.0f}; score/expected {e.mean()/sp.mean():.2f} {ci(lambda i:e[i].mean()/sp[i].mean())}")
    dp=mc(h,[(x0[:,1]+5000)/10,(x0[:,0]+5000)/10],order=1,mode="nearest"); mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(day,unit="D")).month; sec=sector(x0)
    G=[(n,sec==i) for i,n in enumerate(SEC)]+[("under 500 m",dp<500),("500-2000 m",(dp>=500)&(dp<2000)),("over 2000 m, S of 60S",(dp>=2000)&(sec<4)),("over 2000 m, N of 60S",(dp>=2000)&(sec==4))]+[(n,np.isin(mo,q)) for n,q in (("Dec-Feb",(12,1,2)),("Mar-May",(3,4,5)),("Jun-Aug",(6,7,8)),("Sep-Nov",(9,10,11)))]
    for n,q in G:
        if q.sum()<15: continue
        w=lambda i:e[i][q[i]].sum()/sp[i][q[i]].sum(); print(f"  {n:24s} starts {100*q.mean():3.0f}% fam {len(np.unique(f[q])):3d} | error share {100*e[q].sum()/e.sum():3.0f}% | per start {e[q].mean():5.1f} km | removed vs no motion {100*(1-e[q].mean()/nm[q].mean()):3.0f}% | score/expected {w(al):.2f} {ci(w)}")
    u=m-x0; L=np.maximum(N(u),1e-6); u=u/L[:,None]; d=xe-m; a=(d*u).sum(1); c=d[:,1]*u[:,0]-d[:,0]*u[:,1]; t=(a**2+c**2).sum(); print(f"  squared miss: along the forecast {100*(a**2).sum()/t:.0f}%, across {100*(c**2).sum()/t:.0f}%; mean along {a.mean():+.1f} km {ci(lambda i:a[i].mean())}, across {c.mean():+.1f}")
    r=N(xe-x0); print("  real distance over simulated typical distance", round(r.mean()/N(C-x0[:,None]).mean(),2), ci(lambda i:r[i].mean()/N(C[i]-x0[i][:,None]).mean()) if H==30 else "")
    q=pd.Series(a**2+c**2).groupby(f).sum().sort_values(ascending=False); print("  families holding half the squared miss",int((q.cumsum()<.5*q.sum()).sum()+1),"of",len(q),q.index[:6].tolist()); far=miss>np.quantile(miss,.9); print("  worst 10% of starts hold",round(100*e[far].sum()/e.sum()),"% of the score,",round(100*(d[far]**2).sum()/t),"% of squared miss")
    ex=e-sp; au=np.isin(mo,(3,4,5)); no=sec==4; print(f"  excess over expected {ex.mean():.1f} km per start = {100*ex.sum()/e.sum():.0f}% of the score {ci(lambda i:ex[i].sum()/e[i].sum())}")
    for n,q in (("north of 60S",no),("autumn, south",au&~no),("autumn, all",au),("other seasons, south",~au&~no),("Weddell",sec==0),("East",sec==1),("Ross",sec==2),("Amundsen",sec==3)): print(f"    {n:22s} starts {100*q.mean():3.0f}% n {q.sum()} fam {len(np.unique(f[q]))} holds {100*ex[q].sum()/ex.sum():4.0f}% of the excess, {ex[q].mean():+.1f} km per start {ci(lambda i:ex[i][q[i]].mean())} | score/expected {e[q].sum()/sp[q].sum():.2f}")
    for n,q in (("autumn, south",au&~no),("north",no)):
        print("   ",n,"mean along",a[q].mean().round(1),"across",c[q].mean().round(1),"real/simulated distance",round(r[q].mean()/N(C[q]-x0[q][:,None]).mean(),2),"top families by excess",pd.Series(ex[q]).groupby(f[q]).sum().sort_values(ascending=False).head(4).round(0).to_dict())
