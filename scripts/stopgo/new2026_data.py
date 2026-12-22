"""Unscored test set: US National Ice Center weekly positions May-Dec 2026, made daily by straight lines, appended to fixes.parquet in out/forces/new2026."""
import glob, os, shutil, numpy as np, pandas as pd
from pyproj import Transformer
R="C:/Users/miche/iceberg-drift/"; OUT=R+"out/forces/new2026/"; os.makedirs(OUT+"logs",exist_ok=True); D0=pd.Timestamp("1976-01-01")
fx=pd.read_parquet(R+"out/forces/fixes.parquet"); print(fx.dtypes.to_string()); print("last fix",D0+pd.Timedelta(days=int(fx.day.max())))
rows=[]
for f in glob.glob(R+"raw/usnic_new/*.csv"): q=pd.read_csv(f,encoding="utf-8-sig"); q.columns=[c.strip() for c in q.columns]; rows.append(q)
U=pd.concat(rows); U["day"]=(pd.to_datetime(U["Last Update"],format="mixed",errors="coerce")-D0).dt.days; U["n"]=U.Iceberg.astype(str).str.strip().str.upper()
for c in ("Latitude","Longitude"): U[c]=pd.to_numeric(U[c],errors="coerce")
U=U.dropna(subset=["day","Latitude","Longitude"]).drop_duplicates(["n","day"]).sort_values(["n","day"]); U["day"]=U.day.astype(int); x,y=Transformer.from_crs(4326,3031,always_xy=True).transform(U.Longitude.values,U.Latitude.values); U["x"],U["y"]=np.array(x)/1000,np.array(y)/1000
U=U[U.day>=(pd.Timestamp("2026-03-15")-D0).days]; fam=fx.drop_duplicates("name").set_index("name").family; out=[]; rep=[]
for n,g in U.groupby("n"):
    t=g.day.values; piece=np.r_[0,np.cumsum(np.diff(t)>16)]
    for p in np.unique(piece):
        h=g[piece==p]
        if len(h)<3: continue
        dd=np.arange(h.day.iloc[0],h.day.iloc[-1]+1); xi,yi=np.interp(dd,h.day,h.x),np.interp(dd,h.day,h.y); s=np.hypot(np.diff(h.x),np.diff(h.y)); rep+=list(s)
        o=pd.DataFrame({c:pd.Series([np.nan]*len(dd),dtype="float64") if fx[c].dtype.kind=="f" else None for c in fx.columns}); o["name"]=n; o["day"]=dd; o["x"],o["y"]=xi,yi; o["seg"]=f"{n}/nic{p}"; o["sensor"]="nic"; o["family"]=fam.get(n,n[:-1] if n[-1].isalpha() and any(c.isdigit() for c in n) else n); o["real"]=np.isin(dd,h.day.values)
        lo,la=Transformer.from_crs(3031,4326,always_xy=True).transform(xi*1000,yi*1000)
        if "lon" in o: o["lon"]=lo
        if "lat" in o: o["lat"]=la
        out.append(o)
N=pd.concat(out,ignore_index=True); f=N[["seg","day","x","y"]].copy(); f["day"]-=30; m=pd.merge_asof(N[["seg","day"]].reset_index().sort_values("day"),f.sort_values("day"),on="day",by="seg",direction="forward",tolerance=3).set_index("index").sort_index(); N["grounded"]=(np.hypot(m.x-N.x,m.y-N.y)<15).values
print("weekly steps",len(rep),"exactly repeated positions",f"{np.mean(np.array(rep)==0):.0%}","bergs",N.name.nunique(),"days",D0+pd.Timedelta(days=int(N.day.min())),"to",D0+pd.Timedelta(days=int(N.day.max())))
N[["seg","day","x","y","real","family","name"]].to_parquet(OUT+"nic_real.parquet")
A=pd.concat([fx,N.drop(columns="real").reindex(columns=fx.columns)],ignore_index=True)
for c in fx.columns:
    if fx[c].dtype!=A[c].dtype and fx[c].dtype.kind in "bif": A[c]=A[c].astype(fx[c].dtype) if A[c].notna().all() else A[c]
assert len(A)==len(fx)+len(N) and A.grounded.dtype==bool; A.to_parquet(OUT+"fixes.parquet")
for r in ("hy","m_b1"): shutil.copy(R+f"out/forces/stopgo/exp_C_C_{r}.npz",OUT+f"exp_C_C_{r}.npz"); shutil.copy(R+f"out/forces/stopgo/exp_C_C_{r}.npz",OUT+f"exp_N_C_{r}.npz")
