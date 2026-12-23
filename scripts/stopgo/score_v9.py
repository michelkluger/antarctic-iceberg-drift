"""New against old version, moving and stuck bergs, all four windows: energy, median, average, lean along the path, huge misses, stopped share. usage: score_v9.py NEW [OLD]. Rule in PREREG.md."""
import sys, os, json, numpy as np
from coastal import R,FAM,past,G,grid_at
from missmap import es
from miss_shape import gm
NEW=sys.argv[1]; OLD=sys.argv[2] if len(sys.argv)>2 else "v8"; rng=np.random.default_rng(0)
def ld(w,v,s): return dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{v}{s}.npz",allow_pickle=True))
def boot(f,n=3000):
    u,i=np.unique(f,return_inverse=True); ix=[np.flatnonzero(i==k) for k in range(len(u))]; return [np.concatenate([ix[k] for k in rng.integers(0,len(u),len(u))]) for _ in range(n)]
ci=lambda v,p=1:f"[{np.percentile(v,2.5):+.{p}f}, {np.percentile(v,97.5):+.{p}f}]"
if __name__=="__main__":
    for h,s in ((30,""),(90,"_d90")):
        o=[]
        for w in "ABCF":
            a,b=ld(w,OLD,s),ld(w,NEW,s); assert (a["seg"]==b["seg"]).all() and np.array_equal(a["day0"],b["day0"]); P=past(a["seg"],a["day0"],a["x0"]); pm=np.hypot(*P.T); e=np.nan_to_num(P/np.maximum(pm,1e-9)[:,None])
            row=[np.full(len(pm),w),FAM.reindex(a["seg"]).to_numpy(object).astype(str),a["gpast"].astype(bool),pm,grid_at(np,G,"hs",a["x0"])]
            for z in (a,b): c=z["cl"].astype(float); g=gm(c); r=z["xe"]-g; row+=[es(c,z["xe"]),np.hypot(*r.T),(r*e).sum(1),r[:,1]*e[:,0]-r[:,0]*e[:,1],z["d2"]<=4.605]
            o.append(row)
        q=[np.concatenate(v) for v in zip(*o)]; w,f,g,pm,hs=q[:5]; A,B=q[5:10],q[10:15]
        for lab,k in (("moving",~g),("stuck",g)):
            J=boot(f[k]); pc=lambda x,y,F:(100*(F(y)/F(x)-1),[100*(F(y[j])/F(x[j])-1) for j in J]); print(f"\n== {h} days, {lab}, n={k.sum()}, families={len(np.unique(f[k]))}")
            for nm,i,F in (("ENERGY",0,np.mean),("median miss",1,np.median),("average miss",1,np.mean)):
                if F(A[i][k])<1e-6: print(" ",nm,"0 km before"); continue
                p,v=pc(A[i][k],B[i][k],F); print(f"  {nm}: {F(A[i][k]):.1f} -> {F(B[i][k]):.1f}, {p:+.1f}% {ci(v)} | "+" ".join(f"{x} {100*(F(B[i][k&(w==x)])/max(F(A[i][k&(w==x)]),1e-9)-1):+.1f}" for x in "ABCF"))
            print(f"  in 90% area {A[4][k].mean():.1%} -> {B[4][k].mean():.1%}")
            if lab=="moving":
                k=k&(pm>=15); J=boot(f[k]); a,b=A[2][k],B[2][k]; print(f"  LEAN along the path: {a.mean():+.1f} {ci([a[j].mean() for j in J])} -> {b.mean():+.1f} {ci([b[j].mean() for j in J])} km, change {ci([b[j].mean()-a[j].mean() for j in J])} | median {np.median(a):+.1f} -> {np.median(b):+.1f} | "+" ".join(f"{x} {a[w[k]==x].mean():+.0f}->{b[w[k]==x].mean():+.0f}" for x in "ABCF"))
                print("  over 3 spreads (along): "+" -> ".join(f"{np.mean(np.abs(v-v.mean())>3*v.std()):.1%} (sd {v.std():.0f})" for v in (a,b)))
    print("\n== stopped share, fast bergs, days 60-90 (under 0.5 km/day)")
    for lab,lo,hi in (("under 500 m",0,500),("500-2000 m",500,2000),("over 2000 m",2000,1e9)):
        o=[]
        for w in "ABCF":
            Z=[(ld(w,v,"_h60"),ld(w,v,"")) for v in (OLD+("hz" if OLD=="v8" else "_d90"),)]+[(ld(w,NEW+"_d90","_h60"),ld(w,NEW+"_d90",""))]; key=lambda z:{(a,int(b)):i for i,(a,b) in enumerate(zip(z["seg"],z["day0"]))}; m=[]
            for z6,z9 in Z:
                i6=key(z6); ks=[(i,i6[(a,int(b))]) for i,(a,b) in enumerate(zip(z9["seg"],z9["day0"])) if (a,int(b)) in i6]; i,j=np.array(ks).T; m.append((np.hypot(*(z9["cl"][i].astype(float)-z6["cl"][j]).transpose(2,0,1))/30<.5).mean(1))
            x=z9["x0"][i]; pm=np.hypot(*past(z9["seg"][i],z9["day0"][i],x).T); hs=grid_at(np,G,"hs",x); k=(pm>60)&(hs>=lo)&(hs<hi); o.append((np.hypot(*(z9["xe"][i]-z6["xe"][j]).T)[k]/30<.5,m[0][k],m[1][k],FAM.reindex(z9["seg"][i][k]).to_numpy(object).astype(str)))
        r,a,b,f=[np.concatenate(v) for v in zip(*o)]; J=boot(f); print(f"  {lab} n={len(r)}: real {r.mean():.0%} old {a.mean():.0%} new {b.mean():.0%} | excess {100*(a-r).mean():+.0f} -> {100*(b-r).mean():+.0f} {ci([100*(b-r)[j].mean() for j in J],0)}")
