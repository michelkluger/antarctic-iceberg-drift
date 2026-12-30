"""Real tracks nearly free of held days (2010-2013): what do 30% artificial holds do to the linear fit, and does taking them out undo it? Rule in stopgo/PREREG.md, 2026-12-29 01:40."""
from sym import *
z=np.load(R+"out/forces/cov/fit_J_wc.npz"); keep=np.nonzero(z["c"])[0]; F={**load_fields(train_end=2014,want="wc"),"f":sinlat}; B=force_basis("wc")[keep.tolist()]; lab=[str(l) for l in B.labels]
src=pd.read_parquet(R+"out/forces/blind/fixes.parquet"); src=src[~src.grounded].drop_duplicates(["seg","day"]).sort_values(["seg","day"]).reset_index(drop=True); yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(src.day,"D")).dt.year; src=src[(yr>=2010)&(yr<=2013)].reset_index(drop=True)
def art(d,seed,p=.249,c=.42):                     # as infer_holds.py: 30% of days repeat the last reported position, mean length 1.7 days
    r=np.random.default_rng(seed); u=r.random(len(d)); new=(d.seg!=d.seg.shift()).values|(d.day.diff()!=1).values; h=np.zeros(len(d),bool); X=d[["x","y"]].values.copy()
    for i in range(1,len(d)):
        h[i]=not new[i] and u[i]<(c if h[i-1] else p)
        if h[i]: X[i]=X[i-1]
    return d.assign(x=X[:,0],y=X[:,1])
def fit(d,name):
    d.to_parquet(TMP); X,M,t,q=data(2010,2013,TMP.replace(R,"")); coll=TrajectoryCollection.from_arrays(X=X,t=t.astype(float),mask=M,extras_global={k:function_extra(f) for k,f in F.items()},time_origin=0)
    inf=UnderdampedLangevinInference(coll,max_memory_gb=2); inf.compute_diffusion_constant(); inf.infer_force_linear(B,preset="model-free"); inf.compute_force_error(); c=np.asarray(inf.force_coefficients,float).ravel(); se=np.asarray(inf.force_coefficients_stderr,float).ravel()
    D=np.trace(np.asarray(inf.report_dict()["diffusion_average"],float).reshape(2,2))/2; a,b=[c[i] if (i:=next((k for k,l in enumerate(lab) if l==n),-1))>=0 else 0. for n in ("I·(1·v)","|v|·v")]; g=-(a+b*np.sqrt(37)); s=se[lab.index("I·(1·v)")] if "I·(1·v)" in lab else np.nan
    say(f"{name:24s} positions {len(q)} held {held(q).mean():.1%} | D {D:.2f} | friction at 6 km/day {g:.3f} (1·v {a:.3f} +- {s:.3f}, |v|v {b:.4f})"); return D,g
TMP=R+"out/forces/cov/tmp_holds.parquet"; print(lab); r0=np.array(fit(src,"as recorded")); H,C=[],[]
for s in range(5): a=art(src,s); H.append(fit(a,f"held, seed {s}")); h=held(a); C.append(fit(a[~h],f"held days out, seed {s}"))
os.remove(TMP); H,C=np.array(H)/r0-1,np.array(C)/r0-1
print("change with holds, D and friction, each seed",(100*H).round().tolist()); print("after taking them out",(100*C).round().tolist())
print("RULE:","HOLDS BIAS REAL FITS" if any((np.abs(H[:,k])>.2).all() and abs(np.sign(H[:,k]).sum())==5 for k in (0,1)) else "holds do not clearly bias","|","TAKING THEM OUT WORKS" if (np.abs(C.mean(0))<=.1).all() else "taking them out does not bring both back","| mean change with holds",(100*H.mean(0)).round(1),"after",(100*C.mean(0)).round(1))
