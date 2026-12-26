"""Which variables tell which icebergs leave the continental slope, and do trees beat the equation at it or in open water? Rule in stopgo/PREREG.md."""
import gc
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
from sklearn.ensemble import HistGradientBoostingClassifier as HC
rng=np.random.default_rng(0); FT=R+"out/forces/blind_test/"; hs=lambda p:bat("hs",np.asarray(p,float)); H=90; E=T.at(T.id,d+H); yr_=dates(d).year.values; yend=dates(d+H).year.values
def off(p): p=np.asarray(p,float); e=25.; g=np.c_[hs(p+[e,0])-hs(p-[e,0]),hs(p+[0,e])-hs(p-[0,e])]/(2*e); n=np.hypot(*g.T); return g/np.maximum(n,1e-9)[:,None],n
west=lambda g:np.c_[-g[:,1],g[:,0]]
base_=np.isfinite(E).all(1)&np.isfinite(p30).all(1)&mv; h0=hs(T.P); sl=base_&(h0>=1000)&(h0<2000)
tr=np.flatnonzero(sl&(d%15==0)&(yend<=2019)); z=np.load(FT+"detail_x_G_G_m_final_d90.npz",allow_pickle=True); i,j=match(z); k=np.isfinite(E[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=sl[j]; i,j=i[k],j[k]; A=np.r_[tr,j]; isG=np.r_[np.zeros(len(tr),bool),np.ones(len(j),bool)]; X0=T.P[A].astype(float); day=d[A].astype(int); fam=ft[A]; o=hs(E[A])>=2000
print("columns",[c for c in f.columns][:40]); g,st=off(X0); a=west(g); an_=lambda v:np.c_[(v*g).sum(1),(v*a).sum(1)]
p=X0.copy(); d0_=a.copy(); turn=np.zeros(len(p)); prev=a.copy()
for s in range(8): p=p+25*prev; w_=west(off(p)[0]); turn+=np.degrees(np.arctan2(prev[:,0]*w_[:,1]-prev[:,1]*w_[:,0],(prev*w_).sum(1))); prev=w_
Q=dict(place=np.c_[X0/np.hypot(*X0.T)[:,None],h0[A]],shape=np.c_[st,turn],motion=np.c_[an_(p30[A]/30),an_(p10[A]/10)],season=np.c_[np.cos(an[A]),np.sin(an[A])],ice_cover=np.asarray(ice[A],float)[:,None])
ln=[c for c in f.columns if "length" in c.lower()]; Q["length"]=f[ln[0]].values[A].astype(float)[:,None] if ln else np.full((len(A),1),np.nan)
# ice drift: mean of the 3x3 cells (75 km) around the START position, km/day
zi=np.load(R+"raw/icemotion.npz"); gx,gy,D=zi["x"],zi["y"],zi["day"]; RING="ring" in sys.argv; VV=np.load(R+"raw/icemotion_ring.npy",mmap_mode="r") if RING else zi["v"]; assert VV.shape==(len(D),144,144,2); print("ice drift",VV.shape,dates(D[[0,-1]])); tl=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True); x_,y_=tl.transform(X0[:,0]*1000,X0[:,1]*1000); I=np.clip(np.round((gy[0]-y_)/75).astype(int),1,VV.shape[1]-2); J=np.clip(np.round((x_-gx[0])/75).astype(int),1,VV.shape[2]-2)
def icem(t0,t1):
    r=np.full((len(A),2),np.nan)
    for n in range(len(A)):
        u,v=day[n]+t0-D[0],day[n]+t1-D[0]
        if u>=0 and v<=len(D): b=(VV[u:v,I[n],J[n]] if RING else VV[u:v,I[n]-1:I[n]+2,J[n]-1:J[n]+2]).astype("f4").reshape(-1,2); q=np.isfinite(b).all(1); r[n]=b[q].mean(0) if q.sum()>=(10 if RING else 60) else np.nan
    return an_(r)
Q["ice_drift_past"]=icem(-30,0); Q["ice_drift_next"]=icem(0,90); Q["ice_drift_wrong"]=icem(-365,-275); del VV; gc.collect()
Y=[y for y in range(1979,2027) if os.path.exists(R+f"raw/wind/era5_{y}.npz")]; print("wind years",Y[0],Y[-1]); wz=[np.load(R+f"raw/wind/era5_{y}.npz") for y in Y]; wd=np.concatenate([q["day"] for q in wz]); wu,wv=[np.concatenate([q[c] for q in wz]) for c in "uv"]; la,lo=wz[0]["lat"],wz[0]["lon"]; assert (np.diff(wd)==1).all()
LO,LA=Transformer.from_crs(3031,4326,always_xy=True).transform(X0[:,0]*1000,X0[:,1]*1000); wi=abs(la[:,None]-LA).argmin(0); wj=np.round((LO%360)/(lo[1]-lo[0])).astype(int)%len(lo); rr=np.radians(LO)
def wnd(t0,t1):
    r=np.full((len(A),2),np.nan)
    for n in range(len(A)):
        u,v=int(day[n]+t0-wd[0]),int(day[n]+t1-wd[0])
        if u>=0 and v<=len(wd): r[n]=wu[u:v,wi[n],wj[n]].mean(),wv[u:v,wi[n],wj[n]].mean()
    return an_(np.c_[r[:,0]*np.cos(rr)+r[:,1]*np.sin(rr),-r[:,0]*np.sin(rr)+r[:,1]*np.cos(rr)])
Q["wind_past"]=wnd(-30,0); Q["wind_next"]=wnd(0,90); Q["wind_wrong"]=wnd(-365,-275)
clf=lambda s:HC(max_iter=100,learning_rate=.05,max_leaf_nodes=8,min_samples_leaf=40,random_state=s); X_=lambda G:np.concatenate([Q[q] for q in G],1); N=~isG
def cv(G,use):
    X=X_(G); U=np.unique(fam[use]); p=np.zeros(len(A))
    for s in range(5):
        fo=dict(zip(np.random.default_rng(s).permutation(U),np.arange(len(U))%5)); fo=np.array([fo.get(q,-1) for q in fam])
        for c in range(5): p[use&(fo==c)]+=clf(s).fit(X[use&(fo!=c)],o[use&(fo!=c)]).predict_proba(X[use&(fo==c)])[:,1]/5
    return p[use]
def ci(v,F,n=2000): U=np.unique(F); s=np.array([v[F==u].sum() for u in U]); m=np.array([(F==u).sum() for u in U]); b=np.random.default_rng(1).integers(0,len(U),(n,len(U))); return np.percentile(s[b].sum(1)/m[b].sum(1),[2.5,97.5])
def auc(p,o): a,b=p[o],p[~o]; return ((a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean())
START=["place","shape","motion","season","ice_cover","length","ice_drift_past","wind_past"]; full=N&np.isfinite(X_(["ice_drift_next","ice_drift_wrong","wind_next","wind_wrong","ice_drift_past","wind_past"])).all(1)
for lab,use,GG in (("ALL YEARS to 2019",N,["shape","motion","season","ice_cover","length"]),("YEARS WITH ICE AND WIND DATA",full,["shape","motion","season","ice_cover","length","ice_drift_past","wind_past","ice_drift_next","ice_drift_wrong","wind_next","wind_wrong"])):
    F=fam[use]; y=o[use]; b=cv(["place"],use); print(f"\n{lab}: n {use.sum()} families {len(np.unique(F))} left {y.mean():.2f} | constant {((y.mean()-y)**2).mean():.4f} | place alone Brier {((b-y)**2).mean():.4f} AUC {auc(b,y):.2f}")
    for q in GG: p=cv(["place",q],use); D_=(p-y)**2-(b-y)**2; l,h=ci(D_,F); print(f"  + {q:16s} Brier {D_.mean():+.4f} [{l:+.4f}, {h:+.4f}] {'MATTERS' if h<0 else 'worse' if l>0 else '-'} AUC {auc(p,y):.2f}")
    G=[q for q in START if q in ["place"]+GG]; p=cv(G,use); D_=(p-y)**2-(b-y)**2; l,h=ci(D_,F); print(f"  + all start variables Brier {D_.mean():+.4f} [{l:+.4f}, {h:+.4f}] AUC {auc(p,y):.2f}")
    for n,v in (("steepness",Q["shape"][:,0]),("bend: coast turns away ahead",Q["shape"][:,1]),("past 30 d speed towards deep",Q["motion"][:,0]),("past 30 d speed along, west",Q["motion"][:,1]),("next 90 d ice drift towards deep",Q["ice_drift_next"][:,0]),("same, wrong year",Q["ice_drift_wrong"][:,0]),("next 90 d wind towards deep",Q["wind_next"][:,0]),("same, wrong year",Q["wind_wrong"][:,0])):
        q=use&np.isfinite(v)
        if q.sum()>50: c=np.quantile(v[q],[1/3,2/3]); t=np.digitize(v[q],c); print(f"      {n:34s} left in lowest / middle / highest third: "+" / ".join(f"{o[q][t==r].mean():.2f}" for r in range(3))+f"  (cuts {c.round(2).tolist()})")
if RING: sys.exit()
print("\nQUESTION 2: who leaves, 2020 - April 2026"); X=X_(START); y=o[isG]; F=fam[isG]; pc=np.mean([clf(s).fit(X[N],o[N]).predict_proba(X[isG])[:,1] for s in range(5)],0); pp=np.mean([clf(s).fit(Q["place"][N],o[N]).predict_proba(Q["place"][isG])[:,1] for s in range(5)],0); pm=(hs(z["cl"][i].astype(float).reshape(-1,2)).reshape(len(i),-1)>=2000).mean(1)
tc=json.load(open(BD+"trees_chosen.json")); ct,_=cloud(H,2019,Xa[j],T.P[j],tc["it"],tc["leaf"],tc["mn"],tc["useice"]); pt=(hs(ct.reshape(-1,2)).reshape(len(j),-1)>=2000).mean(1)
print(f"n {len(y)} families {len(np.unique(F))} left {y.mean():.2f}")
for n,q in (("equation",pm),("classifier, all start variables",pc),("classifier, place only",pp),("boosted-tree forecasts",pt),("mean of equation and classifier",(pm+pc)/2)): D_=(q-y)**2-(pm-y)**2; l,h=ci(D_,F); print(f"  {n:34s} says {q.mean():.2f} Brier {((q-y)**2).mean():.3f} minus equation {D_.mean():+.3f} [{l:+.3f}, {h:+.3f}] AUC {auc(q,y):.2f}")
print("\nQUESTION 3: forecasts by where they start, 2020 - April 2026 (negative = trees better)")
for H in (30,90):
    z=np.load(f"{FT}detail_x_G_G_m_final_d{H}.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]; y=E[j]; cm_=z["cl"][i].astype(float); ct,_=cloud(H,2019,Xa[j],T.P[j],tc["it"],tc["leaf"],tc["mn"],tc["useice"]); em,et=es(cm_,y),es(ct,y); mm,mt=[np.hypot(*(gm(c)-y).T) for c in (cm_,ct)]; go=np.hypot(*(y-T.P[j]).T); h_=h0[j]; lat=Transformer.from_crs(3031,4326,always_xy=True).transform(T.P[j][:,0]*1000,T.P[j][:,1]*1000)[1]; F=ft[j]; he=hs(y)
    for lab,q in (("coast, under 1,000 m",h_<1000),("slope, 1,000-2,000 m",(h_>=1000)&(h_<2000)),("open water south of 60 S",(h_>=2000)&(lat<-60)),("open water north of 60 S",(h_>=2000)&(lat>=-60)),("open water, all",h_>=2000),("(by outcome) slope or coast -> open water",(h_<2000)&(he>=2000))):
        if q.sum()<8: print(H,lab,"n",q.sum()); continue
        D_=et[q]-em[q]; l,h=ci(D_,F[q]); M=em[q].mean(); print(f"{H} d {lab:42s} n {q.sum():3d} fam {len(np.unique(F[q])):2d} | energy trees vs equation {100*D_.mean()/M:+.1f}% [{100*l/M:+.1f}, {100*h/M:+.1f}] | median miss equation {np.median(mm[q]):.0f} trees {np.median(mt[q]):.0f} no motion {np.median(go[q]):.0f} km | mean {mm[q].mean():.0f} vs {mt[q].mean():.0f}")
