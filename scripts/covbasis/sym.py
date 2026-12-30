
from fields_basis import *
from SFI.bases import identity_matrix_basis
EPS=jnp.array([[0.,-1.],[1.,0.]])
def sinlat(x):                                    # Coriolis sign and strength, f/2Omega (EPSG:3031, sphere)
    r2=(x@x)/(6371*(1+np.sin(np.radians(71))))**2
    return -(1-r2)/(1+r2)
exp=lambda e,name: (-1.0*e).elementwisemap(jnp.exp,label_fn=lambda s:name)
size=lambda w,o,name: (w.dot(w)+o**2).elementwisemap(jnp.sqrt,label_fn=lambda s:name)
outer=lambda a,b: Basis.einsum("i,j->ij",a,b)
def symbols_sym():
    h,d,ice,f=field("depth"),field("coast"),field("ice_cover",timed=True),field("f")
    u,v=field("ice_drift",1,timed=True),V(dim=2); I=identity_matrix_basis(2)
    eps=Basis.einsum("ij,->ij",EPS,f).elementwisemap(lambda a:a,label_fn=lambda s:"f*eps")             # the only way a 90-degree turn enters: f x Levi-Civita
    gh=h.d_x(); n=(gh*size(gh,1e-3,"|gh|").elementwisemap(lambda a:1/a,label_fn=lambda s:"1/|gh|")).elementwisemap(lambda a:a,label_fn=lambda s:"n")   # smooth unit normal to the depth contours
    nd=d.d_x()
    return h,d,ice,u,v,I,eps,n,nd,gh
def harmonics():                                  # longitude, only for the position-dependent fallback "l"
    return HARM
HARM={f"{n}{m}":(lambda x,g=g,m=m: g(m*jnp.arctan2(x[0],x[1]))) for m in range(1,5) for n,g in (("cos",jnp.cos),("sin",jnp.sin))}
def force_basis(extra=""):
    extra,_,drop=extra.partition("-")                 # "wc-ice": wind and current, without the ice terms
    h,d,ice,u,v,I,eps,n,nd,gh=symbols_sym(); one=ones_basis(dim=2)
    env=one & exp(2.0*h,"shallow") & exp(d,"near_coast") & ice          # scalars
    rel=(u-v).elementwisemap(lambda a:a,label_fn=lambda s:"(u-v)")
    turn=I & eps                                                        # invariant rank-2: mirror-even, mirror-odd x f
    lin=(turn.dot(env*v)) & (turn.dot(ice*rel)) & (turn.dot(env*gh)) & (turn.dot(env*nd))
    ten=(outer(n,n).dot(v)) & (ice*outer(n,n).dot(rel)) & (h.d_x().d_x().dot(v))   # contour-aligned friction, seabed curvature
    quad=size(v,1.,"|v|")*v & ice*(size(rel,1.,"|rel|")*rel)
    B=lin & ten & quad
    if "w" in extra: B=B & turn.dot((one & ice)*field("wind",1,timed=True))
    if "c" in extra: B=B & turn.dot(env*field("current",1,timed=True))
    if "l" in extra:
        L=None
        for k in harmonics(): L=field(k) if L is None else L & field(k)
        B=B & eps.dot(L*((one & exp(2.0*h,"shallow"))*gh & exp(d,"near_coast")*nd))
    if drop: B=B[[i for i,l in enumerate(B.labels) if not any(w in l for w in DROP[drop])]]
    return B
DROP=dict(ice=["ice_cover"],bed=["depth","coast","shallow","n·n"],turn=["f*eps"],slope=["∂ₓ(depth)","∂ₓ(coast)"])
def diff_basis():
    h,d,ice,u,v,I,eps,n,nd,gh=symbols_sym(); one=ones_basis(dim=2)
    env=one & exp(2.0*h,"shallow") & exp(d,"near_coast") & ice
    return env*I & outer(n,n) & outer(v,v) & ice*outer(u-v,u-v)
