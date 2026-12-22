"""Frozen check of the miss correction on 2018-2026 (rule in PREREG.md): parameters of missmap2_C, past misses 2000-2017 + window misses that had ended."""
import numpy as np, missmap as mm
from missmap import R,H,fxa,past_move,predict,es,gm
from missmap90 import boot,en,md,rm,fam
q=np.load(R+"stopgo/missmap2_C.npz"); p,c=q["p"],q["c"]; size=lambda g:np.sqrt(c[0]+c[1]*g**2)
tp=np.load(R+"stopgo/trainpred_F_F_m_hykg.npz",allow_pickle=True); a=tp["a"].astype(int); assert (fxa.seg.values[a].astype(str)==tp["seg"].astype(str)).all(); x0=fxa[["x","y"]].values[a]; t=fxa.day.values[a].astype(float); sg=tp["seg"].astype(str); m=past_move(sg,t,x0)>=15; x0,t,sg,mu,xe=(v[m] for v in (x0,t,sg,tp["mu"],tp["xe"]))
L=lambda s: dict(np.load(f"{R}stopgo/detail_x_F_F_m_hykg{s}.npz",allow_pickle=True)); z=L(""); k0=~z["gpast"].astype(bool); X=z["x0"][k0]; day=z["day0"][k0].astype(float); S=z["seg"][k0].astype(str); M=z["cl"][k0].astype(float).mean(1); y=z["xe"][k0]; g=np.hypot(*(M-X).T)
ids={}; sid=lambda v: np.array([ids.setdefault(s,len(ids)) for s in v]); P=dict(x=np.r_[x0,X],t=np.r_[t,day],s=np.r_[sid(sg),sid(S)],z=np.r_[(xe-mu)/size(np.hypot(*(mu-x0).T))[:,None],(y-M)/size(g)[:,None]]); print("past misses",len(t),"to day",t.max(),"first test start",day.min())
for d,sf in ((90,"_d90"),(30,"")):
    w=L(sf); k=~w["gpast"].astype(bool); X_,D_,S_=w["x0"][k],w["day0"][k].astype(float),w["seg"][k].astype(str); C=w["cl"][k].astype(float); Y=w["xe"][k]; f=fam(w,k)
    if d==90:                                # the shift needs the size of the 30-day forecast move: take it from the 30-day run where it exists, else a third of the 90-day move
        g30=dict(zip(zip(S,day.astype(int)),g)); gg=np.array([g30.get((s,int(t_)),h/3) for s,t_,h in zip(S_,D_,np.hypot(*(C.mean(1)-X_).T))])
    else: gg=g
    Q=dict(x=X_,t=D_,s=sid(S_)); el=np.concatenate([np.broadcast_to(t[None]+H<=D_[:,None],(len(D_),len(t))),day[None]+H<=D_[:,None]],1); sh=predict(p,P,Q,el,size(gg)); T=np.exp(p[2]); fac=1. if d==30 else (1-np.exp(-90/T))/(1-np.exp(-30/T)); s=sh*fac
    e0,e1,ep=es(C,Y),es(C+s[:,None],Y),np.hypot(*(Y-X_).T); m0,m1=np.hypot(*(Y-gm(C)).T),np.hypot(*(Y-gm(C+s[:,None])).T)
    print(f"{d} d F: n={len(Y)} families {len(set(f))} | correction: energy {e0.mean():.2f} -> {e1.mean():.2f}, % {boot([(e0,e1,f)],en)} | median miss {np.median(m0):.0f} -> {np.median(m1):.0f} km, {boot([(m0,m1,f)],md)} | rms % {boot([(m0,m1,f)],rm)} | typical shift {np.median(np.hypot(*s.T)):.0f} km",flush=True)
    print(f"        hykg vs stays put: energy % {boot([(ep,e0,f)],en)} | median {np.median(ep):.0f} -> {np.median(m0):.0f} km | corrected vs stays put {boot([(ep,e1,f)],en)}",flush=True)
    print(f"        median miss hykg minus stays put km {boot([(ep,m0,f)],md)}",flush=True)
    for nm,off in (("no own-berg part",[0,0,1]),("fading place only",[1,0,1]),("lasting place only",[0,1,1]),("own berg only",[1,1,0])):   # after the result, descriptive
        r=p.copy(); r[4:]=np.where(np.array(off,bool),-30,r[4:]); e2=es(C+(predict(r,P,Q,el,size(gg))*fac)[:,None],Y); print(f"        {nm}: energy % {boot([(e0,e2,f)],en)}",flush=True)
