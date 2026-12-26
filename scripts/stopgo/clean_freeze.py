"""Take frozen days out of tracks before the fit. usage: clean_freeze.py make | read. Rule in PREREG.md, 2026-12-23."""
import os, sys, shutil, numpy as np, pandas as pd
from coastal import R
def frozen(d):                                                                    # d sorted by seg, day: moved under 0.2 km since yesterday, over 20 km from day-5 to day+5
    X=d[["x","y"]].values; I=pd.MultiIndex.from_arrays([d.seg,d.day]); at=lambda q:np.where((j:=I.get_indexer(pd.MultiIndex.from_arrays([d.seg,d.day+q])))[:,None]>=0,X[j],np.nan)
    return (np.hypot(*(X-at(-1)).T)<.2)&(np.hypot(*(at(5)-at(-5)).T)>20)
if __name__=="__main__":
    if sys.argv[1]=="make":
        for k in (0,1):
            d=pd.read_parquet(f"{R}fake_froz{k}/fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); e=pd.read_parquet(f"{R}fake_exact{k}/fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); f=frozen(d)
            true=np.hypot(d.x-e.x,d.y-e.y).values>0; print(f"set {k}: flagged {f.mean():.1%}, really frozen {true.mean():.1%}; found {f[true].mean():.0%} of them, wrongly flagged {(f&~true).sum()/f.sum():.1%}")
            a=d[~f].reset_index(drop=True); b=d.copy(); b.loc[f,["x","y"]]=np.nan; b[["x","y"]]=b.groupby("seg",sort=False)[["x","y"]].transform(lambda s:s.interpolate(limit_area="inside").ffill())
            r=lambda t:((t.day.values[3:]-t.day.values[:-3]==3)&(t.seg.values[3:]==t.seg.values[:-3])).sum(); print(f"  runs of 4 days in a row left after dropping: {r(a)/r(d):.0%}")
            for v,t in (("drop",a),("fill",b)): D=f"{R}fake_{v}{k}/"; os.makedirs(D,exist_ok=True); assert np.isfinite(t[["x","y"]].values).all(); t.to_parquet(D+"fixes.parquet"); shutil.copy(R+"stopgo/exp_A_A_hy.npz",D)
    else:
        def key(p): z=np.load(p,allow_pickle=True); n=int(z["NF"]); c=z["c"].astype(float); return np.array([np.diag(z["D"].astype(float)).mean(),(-1/np.real(np.linalg.eigvals(c[n:n+4].reshape(2,2)))).mean(),c[0]])
        K={(v,k):key(f"{R}fake_{v}{k}/exp_A_A_m_cf.npz") for v in ("exact","froz","drop","fill") for k in (0,1)}; t=(K["exact",0]+K["exact",1])/2; print("exact, mean: D %.2f memory %.2f map %.3f"%tuple(t))
        for (v,k),q in K.items(): p=100*(q/t-1); print(f"{v:6s}{k} D {q[0]:.2f} ({p[0]:+.0f}%) memory {q[1]:.2f} ({p[1]:+.0f}%) map {q[2]:.3f} ({p[2]:+.0f}%)",'' if v in ("exact","froz") else ("PASS" if np.abs(p).max()<=5 else "fail"))
