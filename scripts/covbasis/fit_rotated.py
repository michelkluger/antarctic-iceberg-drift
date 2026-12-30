
from fields_basis import *
from SFI.bases import X as Xsym, unit_axes
mode=sys.argv[1]
F=load_fields(); X,M,t,d=data()
if mode.startswith("wrong"):
    q=int(mode[5:])*365.25
    for k in ("ice_drift","ice_cover"): F[k]=(lambda f:lambda x,t:f(x,t+q))(F[k])
coll=TrajectoryCollection.from_arrays(X=X,t=t.astype(float),mask=M,extras_global={k:function_extra(f) for k,f in F.items()},time_origin=0)
b=build(); w,rot,v,u=b["w"],b["rot"],b["v"],b["u"]; tt=time_fourier(1,period=365.25)
push=b["gh"]&rot(b["gh"])&b["gc"]&rot(b["gc"]); vv=v&rot(v)
cov=w*vv & w*(u&rot(u)) & ((w*tt) if mode=="season" else w)*push
if mode in ("xmodes","xonly"):
    P=Xsym(dim=2); L=9000.; ms=None
    for a in range(0,4):
        for c in range(-3,4):
            if a==0 and c<=0: continue
            ph=P.dot(jnp.array([a,c])*2*jnp.pi/L); two=ph.elementwisemap(jnp.cos,label_fn=lambda s,a=a,c=c:f"cos{a},{c}") & ph.elementwisemap(jnp.sin,label_fn=lambda s,a=a,c=c:f"sin{a},{c}")
            ms=two if ms is None else ms&two
    ms=(ones_basis(dim=2)&ms)*unit_axes(2)
B={"xmodes":lambda:cov&ms,"xonly":lambda:vv&ms}.get(mode,lambda:cov)()
inf=UnderdampedLangevinInference(coll,max_memory_gb=2); inf.compute_diffusion_constant()
inf.infer_force_linear(B,preset="model-free"); inf.compute_force_error()
r=inf.sparsify_force(criterion="PASTIS",p=0.05,method="beam",max_k=1)
print("RESULT",mode,"features",B.n_features,"info",round(float(r.total_info),1),f"{time.time()-t0:.0f}s")
