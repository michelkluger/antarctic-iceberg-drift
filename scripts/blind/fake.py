"""FINAL BLIND MODEL version of scripts/stopgo/fake_freeze.py. Fake bergs with known pushes: exact and with the freezes of the recorded tracks. Writes out/forces/fake_{exact,froz}{0,1}/fixes.parquet. usage: fake_freeze.py make [TAG] | read. Rule in PREREG.md, 2026-12-23."""
import os, sys, shutil; sys.path[:0]=["C:/Users/miche/iceberg-drift/scripts/stopgo","C:/Users/miche/iceberg-drift/scripts"]
import numpy as np, pandas as pd
from why_stops import R
from coastal import past
O=R+"blind_test/"; T=120; TAG=sys.argv[2] if len(sys.argv)>2 else ""   # TAG: tracks simulated with other numbers (fix_numbers.py), frozen version only
if sys.argv[1]=="make":
    d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); sg=d.seg.to_numpy(object); t=d.day.values; X=d[["x","y"]].values; row={k:i for i,k in enumerate(zip(sg,t))}
    z=dict(np.load(f"{O}detail_x_G_G_m_fk{TAG}.npz",allow_pickle=True)); n=len(z["seg"]); P=np.full((T+1,n,2,2),np.nan); P[0]=z["x0"][:,None]; P[T]=z["cl"]; ix={(s,int(q)):i for i,(s,q) in enumerate(zip(z["seg"],z["day0"]))}
    for h in range(1,T): q=np.load(f"{O}detail_x_G_G_m_fk{TAG}_h{h}.npz",allow_pickle=True); P[h][[ix[(s,int(c))] for s,c in zip(q["seg"],q["day0"])]]=q["cl"]
    mv=(np.hypot(*past(z["seg"],z["day0"],z["x0"]).T)>=15)&(np.nan_to_num(np.abs(P)).max((0,2,3))<9000)
    def at(s,q): i=row.get((s,q)); return X[i] if i is not None else np.array([np.nan,np.nan])
    fr=np.zeros((T+1,n),bool)
    for i in np.flatnonzero(mv):
        s,d0=z["seg"][i],int(z["day0"][i]); q=np.array([at(s,d0+h) for h in range(-5,T+6)]); step=np.hypot(*(q[5:T+6]-q[4:T+5]).T); wide=np.hypot(*(q[10:T+11]-q[:T+1]).T); fr[:,i]=(step<.2)&(wide>20)
    fr[0]=False; got=np.isfinite(P[:,:,0,0]); print(f"{mv.sum()} fake tracks of {T} days; frozen days {fr[:,mv][got[:,mv]].mean():.0%}")
    S={}
    for k in (0,1):
        for v in (("froz",) if TAG else ("exact","froz")):
            Q=P[:,:,k].copy()
            if v=="froz":
                for h in range(1,T+1): w=fr[h]&np.isfinite(Q[h-1,:,0]); Q[h,w]=Q[h-1,w]
            far=np.full((T+1,n),np.nan); far[:T-29]=np.hypot(*np.moveaxis(Q[30:]-Q[:-30],-1,0)); rows=[]
            for i in np.flatnonzero(mv): h=np.flatnonzero(got[:T-29,i]); j=row[(z["seg"][i],int(z["day0"][i]))]; rows.append(pd.DataFrame(dict(seg=f"f{i:05d}",day=int(z["day0"][i])+h,x=Q[h,i,0],y=Q[h,i,1],grounded=far[h,i]<15,src=j)))
            e=pd.concat(rows,ignore_index=True); f=d.iloc[e.src.values].reset_index(drop=True)
            for c in ("seg","day","x","y","grounded"): f[c]=e[c].values
            D=f"{R}fakeG_{v}{TAG}{k}/"; os.makedirs(D,exist_ok=True); f.to_parquet(D+"fixes.parquet"); shutil.copy(O+"exp_G_G_bm.npz",D)
            m=np.arange(5,36,5); p=Q[m][:,mv].transpose(1,0,2); ok=np.isfinite(p).all((1,2)); l=np.hypot(*np.moveaxis(np.diff(p[ok],axis=1),-1,0)); net=np.hypot(*(p[ok][:,-1]-p[ok][:,0]).T); st=np.diff(p[ok],axis=1); S[v,k]=((net/np.maximum(l.sum(1),1e-9)).mean(),((st[:,1:]*st[:,:-1]).sum(-1)<0).mean()); print(f"  {v}{k}: {len(f)} days, labelled stuck {f.grounded.mean():.1%}, straightness {S[v,k][0]:.3f}, turns over 90 degrees {S[v,k][1]:.3f}",flush=True)
else:
    g=lambda p:dict(np.load(p,allow_pickle=True)); tr=g(O+"exp_G_G_m_fit.npz"); un=[str(u) for u in tr["units"]]; print("units:",un)
    def show(l,z): c=z["c"].astype(float); D=np.diag(z["D"].astype(float)); NF=int(z["NF"]); Gm=c[NF:NF+4].reshape(2,2); print(f"{l:8s} D {D[0]:.1f} {D[1]:.1f} | map factor {c[0]:.3f} | memory {np.round(-1/np.real(np.linalg.eigvals(Gm)),2).tolist()} d | all numbers {np.round(c,3).tolist()}"); return c
    show("TRUTH",tr); [show(f"{v}{k}",g(f"{R}fakeG_{v}{k}/exp_G_G_m_fit.npz")) for v in ("exact","froz") for k in (0,1)]
