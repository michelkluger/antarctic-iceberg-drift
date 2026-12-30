"""Fit the symmetric covariate force up to TRAIN_END, PASTIS on those years only. Rules in stopgo/PREREG.md. usage: fit_val.py OUT.npz [TRAIN_END=2014] [VERSION=base|gyro|w|c|wc|l|wcl|c60|c180] [fresh = held days taken out]"""
from sym import *
end=int(sys.argv[2]) if len(sys.argv)>2 else 2014; ver=sys.argv[3] if len(sys.argv)>3 else "base"
gyro="gyro" in ver; head,_,drop=ver.partition("-"); extra="" if head in ("base","gyro") else "".join(q for q in head.replace("gyro","") if q in "wcl"); turn=float("".join(q for q in ver if q.isdigit()) or 0)
F={**load_fields(train_end=end,want=extra,turn=turn),"f":sinlat,**harmonics()}; X,M,t,d=data(1992,end,"out/forces/blind/fixes.parquet",fresh="fresh" in sys.argv); say("positions",len(d),"version",ver,"terms added",extra,"turn",turn,"gyro",gyro)
B=force_basis(extra+("-"+drop if drop else "")); used={k for k in F if k in ("depth","coast","ice_drift","ice_cover","f") or (k=="wind" and "w" in extra) or (k=="current" and "c" in extra) or (k in harmonics() and "l" in extra)}
coll=TrajectoryCollection.from_arrays(X=X,t=t.astype(float),mask=M,extras_global={k:function_extra(F[k]) for k in used},time_origin=0)
inf=UnderdampedLangevinInference(coll,max_memory_gb=2); inf.compute_diffusion_constant()
inf.infer_force_linear(B,preset="model-free",gyroscopic=gyro); inf.compute_force_error(); full=np.asarray(inf.force_coefficients,float).ravel(); se=np.asarray(inf.force_coefficients_stderr,float).ravel()
r=inf.sparsify_force(criterion="PASTIS",p=0.05,method="beam"); s=np.asarray(inf.force_support,int); c=np.zeros(B.n_features); c[s]=np.asarray(inf.force_coefficients,float).ravel()
D=np.asarray(inf.report_dict()["diffusion_average"],float).reshape(2,2); np.savez(sys.argv[1],c=c,full=full,se=se,D=D,labels=np.array(B.labels),extra=extra+("-"+drop if drop else ""),turn=turn,end=end)
say("kept",len(s),"of",B.n_features,"info",round(float(r.total_info),1),"D",D.round(2).tolist())
for i in s: print(f"KEEP {B.labels[i]:50s} {c[i]:10.4g}   (all terms: {full[i]:.4g} +- {se[i]:.2g})")
