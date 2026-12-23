"""Does the model (v8) forget a berg's speed too quickly near the coast? Rule in PREREG.md, 2026-12-23. Needs the v8hz runs (v8, days=90 hz=7,14,30,60)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts"); sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/stopgo")
from coastal import R,FAM,fx,past,G,grid_at,boot,fit
H=(7,14,30,60,90); IV=[(0,7),(7,14),(14,30),(30,60),(60,90)]; J0=np.random.default_rng(0)
def load():
    o=[]
    for w in "ABCF":
        Z={h:dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v8hz{'' if h==90 else f'_h{h}'}.npz",allow_pickle=True)) for h in H}; ref=np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v8_d90.npz",allow_pickle=True)
        assert np.array_equal(ref["cl"],Z[90]["cl"]) and (ref["seg"]==Z[90]["seg"]).all(), f"{w}: day 90 differs from the saved v8 run"
        ix={h:{(s,int(d)):i for i,(s,d) in enumerate(zip(z["seg"],z["day0"]))} for h,z in Z.items()}; keys=[k for k in ix[90] if all(k in ix[h] for h in H)]
        I={h:[ix[h][k] for k in keys] for h in H}; x=Z[90]["x0"][I[90]]; seg=Z[90]["seg"][I[90]]; day=Z[90]["day0"][I[90]]
        assert all(np.allclose(Z[h]["x0"][I[h]],x) for h in H)
        o.append(dict(w=np.full(len(x),w),x=x,seg=seg.astype(str),day=day.astype(float),P=past(seg,day,x)/30,hs=grid_at(np,G,"hs",x),f=FAM.reindex(seg).to_numpy(object).astype(str),
                      Y=np.stack([x]+[Z[h]["xe"][I[h]] for h in H],1),C=np.stack([np.repeat(x[:,None],Z[90]["cl"].shape[1],1)]+[Z[h]["cl"][I[h]].astype(float) for h in H],1)))
        print(w,"day 90 identical to saved v8;",len(ix[90]),"starts,",len(keys),"with all five days")
    return {k:np.concatenate([a[k] for a in o]) for k in o[0]}
ci=lambda v:"[%+.2f, %+.2f]"%tuple(np.nanpercentile(v,[2.5,97.5]))
def slopes(P,U,f,n=4000):                                # U: list of velocity arrays; slope of each on P, with one shared family bootstrap
    u,i=np.unique(f,return_inverse=True); J=np.random.default_rng(0).integers(0,len(u),(n,len(u))); pp=np.bincount(i,(P*P).sum(1)); o=[]
    for v in U: a=np.bincount(i,(P*v).sum(1)); o.append((a.sum()/pp.sum(),a[J].sum(1)/pp[J].sum(1)))
    return o
def table(q,k,lab):
    P,Y,C,f=q["P"][k],q["Y"][k],q["C"][k],q["f"][k]; T=(0,)+H; M=C.mean(2); ren=[]; mod=[]
    rv=lambda a,b:(Y[:,b]-Y[:,a])/(T[b]-T[a]); mv=lambda a,b:(M[:,b]-M[:,a])/(T[b]-T[a])
    U=[rv(j,j+1) for j in range(5)]+[mv(j,j+1) for j in range(5)]+[rv(3,5),mv(3,5)]; S=slopes(P,U,f)
    print(f"\n== {lab}: n={k.sum()} families={len(np.unique(f))}, past speed median {np.median(np.hypot(*P.T)):.1f} km/day")
    for j,(a,b) in enumerate(IV):
        cs=np.hypot(*(C[:,j+1]-C[:,j]).transpose(2,0,1))/(b-a); rs=np.hypot(*(Y[:,j+1]-Y[:,j]).T)/(b-a); mvg=cs>=.5; go=rs>=.5; d=(C[:,j+1]-C[:,j])/(b-a); dm=(d*mvg[...,None]).sum(1)/np.maximum(mvg.sum(1),1)[:,None]
        kr=(P[go]*U[j][go]).sum()/(P[go]**2).sum(); w_=mvg.mean(1); km=(w_*(P*dm).sum(1)).sum()/(w_*(P*P).sum(1)).sum()
        print(f"  days {a}-{b}: kept speed real {S[j][0]:+.2f} model {S[j+5][0]:+.2f}, gap {S[j][0]-S[j+5][0]:+.2f} {ci(S[j][1]-S[j+5][1])} | stopped real {1-go.mean():.0%} model {1-mvg.mean():.0%} | kept speed, moving only: real {kr:+.2f} model {km:+.2f}")
    r0,m0,r1,m1=S[0],S[5],S[10],S[11]; F=r1[0]/r0[0]-m1[0]/m0[0]; B=r1[1]/r0[1]-m1[1]/m0[1]
    print(f"  FADE (days 30-90 over days 0-7): real {r1[0]/r0[0]:.2f}, model {m1[0]/m0[0]:.2f}, difference {F:+.2f} {ci(B)}; smallest visible {2*np.nanstd(B):.2f}"); return np.nanpercentile(B,2.5)
if __name__=="__main__":
    q=load(); s=np.hypot(*q["P"].T)*30; co=q["hs"]<500; fast=co&(s>60)
    lo=table(q,fast,"PRIMARY: fast, under 500 m"); print("PRIMARY:","PASS" if lo>0 else "FAIL")
    for w in "ABCF": table(q,fast&(q["w"]==w),"fast coastal, window "+w)
    table(q,co&(s>=15)&(s<=60),"moved 15-60 km, under 500 m"); table(q,(q["hs"]>=500)&(s>60),"fast, over 500 m")
    a=fx.copy(); b=fx[["seg","day","x","y"]].copy(); b["day"]+=30; a=a[a.day.values%10==0].sort_values("day"); mm=pd.merge_asof(a[["seg","day","x","y"]],b.sort_values("day"),on="day",by="seg",direction="backward",tolerance=3,suffixes=("","p"))
    V=np.stack([mm.x-mm.xp,mm.y-mm.yp],-1)/30; ok=np.isfinite(V).all(1)&(np.hypot(*V.T)*30>=15); V,X,D,Fm=V[ok],mm[["x","y"]].values[ok],mm.day.values[ok],FAM.reindex(mm.seg.values[ok]).to_numpy(object).astype(str)
    for lab,k in (("fast coastal",fast),("all moving coastal",co&(s>=15))):
        n=np.flatnonzero(k); O=np.full((len(n),2),np.nan)
        for j,i in enumerate(n):
            m=(np.hypot(*(X-q["x"][i]).T)<100)&(np.abs(D-q["day"][i])>365)&(Fm!=q["f"][i])
            if len(np.unique(Fm[m]))>=2: O[j]=np.mean([V[m&(Fm==g)].mean(0) for g in np.unique(Fm[m])],0)
        h=np.isfinite(O).all(1); n=n[h]; O=O[h]; r=(q["Y"][n,5]-q["C"][n,5].mean(1))/90; P=q["P"][n]; f=q["f"][n]; b=fit(r,P,O); B=boot(r,(P,O),f); b1=fit(r,P)[0]; B1=boot(r,(P,),f)[:,0]
        print(f"\nCONTROL {lab}: n={len(n)} ({h.mean():.0%} have other bergs) families={len(np.unique(f))} | shortfall on own past {b[0]:+.2f} {ci(B[:,0])}, on other bergs' past there {b[1]:+.2f} {ci(B[:,1])} | own alone {b1:+.2f} {ci(B1)}")
