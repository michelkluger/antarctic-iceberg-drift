"""One release per iceberg track for fig_to_the_end.py: first moving position from 2020 on, with a last position at least 365 days later."""
import numpy as np,pandas as pd
B="C:/Users/miche/iceberg-drift/out/forces/blind_test/"; q=pd.read_parquet(B+"fixes.parquet",columns=["seg","day","x","y"]); q["seg"]=q.seg.astype(str); T0=(pd.Timestamp("2020-01-01")-pd.Timestamp("1976-01-01")).days; o=[]
for s,g in q[q.seg.isin(q[q.day>=T0].seg.unique())].groupby("seg"):
    g=g.sort_values("day"); d,x=g.day.values.astype(float),g[["x","y"]].values.astype(float)
    for i in np.flatnonzero(d>=T0):
        j=np.searchsorted(d,d[i]-30,"right")-1
        if j>=0 and d[i]-33<=d[j] and np.hypot(*(x[i]-x[j]))>=15:
            if d[-1]-d[i]>=365: o.append((s,d[i],d[-1]))
            break
print(len(o),"releases; longest",max(b-a for _,a,b in o)); np.savez(B+"end_starts.npz",seg=np.array([a for a,_,_ in o],object),day0=np.array([a for _,a,_ in o]),last=np.array([a for _,_,a in o]))
