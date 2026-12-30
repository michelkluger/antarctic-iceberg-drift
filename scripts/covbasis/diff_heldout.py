"""Does the noise D(x,v) fitted on the training years hold on the next five? usage: diff_heldout.py DIFF.npz. Rule in stopgo/PREREG.md, 2026-12-29."""
from sym import *
z=np.load(sys.argv[1]); end=int(z["end"]); F={**load_fields(train_end=end+5,want="wc"),"f":sinlat}; X,M,t,d=data(end+1,end+5,"out/forces/blind/fixes.parquet")
coll=TrajectoryCollection.from_arrays(X=X,t=t.astype(float),mask=M,extras_global={k:function_extra(f) for k,f in F.items()},time_origin=0)
Q=diff_basis(); assert str(z["part"])=="all" and list(z["labels"])==list(Q.labels); P=None
for k,c in enumerate(z["kept"]):
    if c: P=float(c)*Q[[k]] if P is None else P+float(c)*Q[[k]]
one,x,v,e=lambda q: np.asarray(q(x[None],v=v[None],extras={**F,"time":jnp.asarray(float(z["day"][0]))})[0]).reshape(2,2,-1),jnp.asarray(z["x"][0]),jnp.asarray(z["v"][0]),None
assert np.allclose(one(P)[...,0],one(Q)@z["kept"]),"the combined term is not D(x,v)"
inf=UnderdampedLangevinInference(coll,max_memory_gb=2); inf.compute_diffusion_constant(); print("fitted to",end,"tested on",end+1,"-",end+5,"positions",len(d),"tracks",d.seg.nunique(),"constant D",np.asarray(inf.report_dict()["diffusion_average"]).ravel().round(2))
inf.infer_force_linear(force_basis("wc"),preset="model-free"); inf.infer_diffusion_linear(identity_matrix_basis(2)&P); inf.compute_diffusion_error()
for n,a,b in zip(("I","D(x,v)"),np.ravel(inf.diffusion_coefficients).astype(float),np.ravel(inf.diffusion_coefficients_stderr).astype(float)): print(f"COEF {n:8s} {a:.3f} +- {b:.3f}",flush=True)
