"""Steady drift of the covariate model (fit_G_wc: 22 terms, no position terms, fitted to 2019): the velocity at which its mean forces balance, averaged over 12 months of typical current, ice and wind."""
import sys, numpy as np
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/covbasis")
import sym as S, jax, jax.numpy as jnp
def drift_new(x,fit="C:/Users/miche/iceberg-drift/out/forces/cov_test/fit_G_wc.npz"):
    z=np.load(fit); extra=str(z["extra"]); end=int(z["end"]); B=S.force_basis(extra); assert list(z["labels"])==list(B.labels)
    F={**S.load_fields("typical",end,extra,float(z["turn"])),"f":S.sinlat}; c=jnp.asarray(z["c"])
    f=lambda p,v,t: B(p[None],v=v[None],extras={**F,"time":t})[0]@c
    def step(p,v,t):                                    # damped Newton on F(v)=0
        d=jnp.linalg.solve(jax.jacfwd(f,1)(p,v,t),f(p,v,t)); return v-d*jnp.minimum(1,10/(jnp.linalg.norm(d)+1e-9))
    G=jax.jit(jax.vmap(step,(0,0,None))); H=jax.jit(jax.vmap(f,(0,0,None))); E=jax.jit(jax.vmap(lambda p,v,t: jnp.linalg.eigvals(jax.jacfwd(f,1)(p,v,t)).real.max(),(0,0,None)))
    t0=(2010-1976)*365.25; V=[]
    for m in range(12):
        t=t0+(m+.5)*365.25/12; out=[]
        for k in range(0,len(x),4000):
            p=jnp.asarray(x[k:k+4000],float); v=jnp.zeros_like(p)
            for _ in range(40): v=G(p,v,t)
            r=np.linalg.norm(np.asarray(H(p,v,t)),axis=1); s=np.asarray(E(p,v,t)); w=np.array(v); bad=(r>1e-3)|(s>=0); w[bad]=np.nan; out.append(w)
        V.append(np.concatenate(out)); print("month",m+1,"no stable balance:",int(np.isnan(V[-1][:,0]).sum()),"of",len(x),flush=True)
    return np.mean(V,0)
