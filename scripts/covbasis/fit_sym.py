
from sym import *
mode=sys.argv[1]
F=load_fields(); F["f"]=sinlat; X,M,t,d=data()
if mode.startswith("wrong"):
    q=int(mode[5:])*365.25
    for k in ("ice_drift","ice_cover"): F[k]=(lambda f:lambda x,t:f(x,t+q))(F[k])
coll=TrajectoryCollection.from_arrays(X=X,t=t.astype(float),mask=M,extras_global={k:function_extra(f) for k,f in F.items()},time_origin=0)
B,Q=force_basis(),diff_basis()
if mode in ("xmodes","xonly"):
    from SFI.bases import X as Xsym
    P=Xsym(dim=2); K=np.array([[a,c] for a in range(3) for c in range(-2,3) if (a,c)>(0,0)])*2*np.pi/9000.
    ph=None
    for k in K: e=P.dot(jnp.array(k)); ph=e if ph is None else ph&e
    ms=(ones_basis(dim=2)&ph.elementwisemap(jnp.cos)&ph.elementwisemap(jnp.sin)).vectorize()
    B=(B&ms) if mode=="xmodes" else (V(dim=2)&Basis.einsum("ij,j->i",EPS,V(dim=2))&ms)
inf=UnderdampedLangevinInference(coll,max_memory_gb=2); inf.compute_diffusion_constant()
inf.infer_force_linear(B,preset="model-free"); inf.compute_force_error()
r=inf.sparsify_force(criterion="PASTIS",p=0.05,method="beam",**({} if mode=="base" else {"max_k":1}))
print("RESULT",mode,"features",B.n_features,"info",round(float(r.total_info),1),f"{time.time()-t0:.0f}s",flush=True)
if mode=="base":
    print("info by k",np.round(r.best_info_by_k,0)[:20])
    def show(r,lab,cov):
        ks=np.arange(len(r.best_info_by_k)); n=len(lab); k=len(np.atleast_1d(cov)) ; s=r.best_support_by_k[k]; c=np.asarray(r.best_coeffs_by_k[k]) if k<n+1 else None
        for i,ci in zip(s,c): print(f"KEEP {lab[i]:50s} {ci:10.4g}")
        for j in range(1,8 if n>8 else n): print("PATH",j,[lab[i] for i in r.best_support_by_k[j]])
    show(r,B.labels,np.asarray(inf.force_coefficients).ravel())
    try:
        inf.infer_diffusion_linear(Q); inf.compute_diffusion_error()
        r2=inf.sparsify_diffusion(criterion="PASTIS",p=0.05); print("DIFF info",np.round(r2.best_info_by_k,0)); show(r2,Q.labels,np.asarray(inf.diffusion_coefficients).ravel())
        x=jnp.asarray(d[["x","y"]].values[::20])
        print("DLAB",Q.labels)
    except Exception as e: import traceback; traceback.print_exc()
