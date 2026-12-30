
from sym import *
F=load_fields(); F["f"]=sinlat
B,Q=force_basis(),diff_basis(); print("force",B.n_features,B.labels); print("diff",Q.n_features,Q.labels)
_,_,_,d=data(); r=d.iloc[::3001]; x=jnp.asarray(r[["x","y"]].values); v=jnp.asarray(np.random.default_rng(0).normal(size=x.shape)*8)
def moved(R):
    s=jnp.linalg.det(R); g=lambda k,p=1.:(lambda x,t=None:p*(F[k](R.T@x,t) if k in("ice_cover",) else F[k](R.T@x)))
    return {"depth":g("depth"),"coast":g("coast"),"ice_cover":g("ice_cover"),"f":g("f",s),"ice_drift":lambda x,t:R@F["ice_drift"](R.T@x,t)}
t=jnp.float64(10500.)
th=.7; Rot=jnp.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); Mir=jnp.diag(jnp.array([1.,-1.]))@Rot
f0,q0=B(x,v=v,extras={**F,"time":t}),Q(x,v=v,extras={**F,"time":t})
for name,R in (("rotation",Rot),("mirror + f flips",Mir)):
    E={**moved(R),"time":t}; f1,q1=B(x@R.T,v=v@R.T,extras=E),Q(x@R.T,v=v@R.T,extras=E)
    print(name,"force err",float(jnp.abs(f1-jnp.einsum("ij,njk->nik",R,f0)).max()/jnp.abs(f0).max()),"diff err",float(jnp.abs(q1-jnp.einsum("ia,jb,nabk->nijk",R,R,q0)).max()/jnp.abs(q0).max()))
