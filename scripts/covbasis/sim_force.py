"""The fitted covariate force as f(x, v, t) for many icebergs at once, for experiments_blind.py (cov=FILE.npz:ICE)."""
import os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sym import *
DPART={"all":slice(None),"place":[0,1,2,3,4],"speed":[0,5]}
def noise(F,path):                               # D(x,v,t) of diff_check.py: PASTIS terms, eigenvalues kept between 5% of the constant D and the training years' 99.9%
    z=np.load(path); Q=diff_basis(); p=str(z["part"]); Q=Q if p=="all" else Q[DPART[p]]; assert list(z["labels"])==list(Q.labels),"D belongs to another basis"; c=jnp.asarray(z["kept"])
    g=jax.jit(jax.vmap(lambda x,v,t: Q(x[None],v=v[None],extras={**F,"time":t})[0].reshape(2,2,-1)@c)); D0=float(np.trace(z["D0"]))/2
    raw=lambda x,v,t: np.linalg.eigh(np.asarray(g(jnp.asarray(x),jnp.asarray(v),jnp.asarray(t,float))))
    i=np.random.default_rng(0).permutation(len(z["x"]))[:20000]; hi=np.percentile(raw(z["x"][i],z["v"][i],z["day"][i])[0][:,1],99.9)
    def D(x,v,t): w,U=raw(x,v,t); return np.einsum("nij,nj,nkj->nik",U,np.clip(w,.05*D0,hi),U)
    print("D(x,v)",p,dict(zip(z["labels"],z["kept"].round(4))),"eigenvalues kept within",round(.05*D0,2),round(hi,1),flush=True); return D
def load(spec,diff=None):
    p,ice=spec.rsplit(":",1); mode=ice; ice="real" if ice.startswith("years") else ice; z=np.load(p); extra=str(z["extra"]) if "extra" in z else ""; B=force_basis(extra); assert list(z["labels"])==list(B.labels),"coefficients belong to another basis"
    F={**load_fields(ice,int(z["end"]) if "end" in z else 2014,extra.split("-")[0],float(z["turn"]) if "turn" in z else 0.),"f":sinlat,**harmonics()}; c=jnp.asarray(z["c"])
    mem=F.pop("memory",None); end=int(z["end"]) if "end" in z else 2014
    if diff: assert mem is None and not mode.startswith("years")
    if mode.startswith("years"):                                                # every path has the ice and wind of one training year; s carries that path's shift in days
        S={k:F[k] for k in ("ice_drift","ice_cover","wind") if k in F}
        def one(x,v,t,s): return B(x[None],v=v[None],extras={**F,**{k:(lambda y,q,G=G: G(y,q-s)) for k,G in S.items()},"time":t})[0]@c
        g=jax.jit(jax.vmap(one)); off=182.6 if mode=="yearsoff" else 0.
        def f(x,v,t,s):
            y=1976+np.floor(np.asarray(s)/365.25); yr=1992+np.arange(len(x))%(end-1992); assert (y>end).all()
            return np.asarray(g(jnp.asarray(x),jnp.asarray(v),jnp.asarray(t,float),jnp.asarray((y-yr)*365.25+off)))
        return f,z["D"].astype(float)
    def one(x,v,t,s):
        E=F if mem is None else {**F,"ice_drift":lambda y,q: F["ice_drift"](y,q)+mem(y,q,s)[:2],"ice_cover":lambda y,q: jnp.clip(F["ice_cover"](y,q)+mem(y,q,s)[2],0,1)}
        return B(x[None],v=v[None],extras={**E,"time":t})[0]@c
    g=jax.jit(jax.vmap(one)); r=(lambda x,v,t,s=None: np.asarray(g(jnp.asarray(x),jnp.asarray(v),jnp.asarray(t,float),jnp.asarray(t if s is None else s,float)))),z["D"].astype(float)
    return r if diff is None else (*r,noise(F,diff))
