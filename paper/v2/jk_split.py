"""Twelve copies of the fit input, each without one group of families, plus one full copy (all) as a check."""
import os, numpy as np, pandas as pd
R = "C:/Users/miche/iceberg-drift/out/forces/"; f = pd.read_parquet(R + "fixes.parquet"); n = f.groupby("family").size().sort_values(ascending=False); load = np.zeros(12); grp = {}
for k, v in n.items(): i = int(load.argmin()); grp[k] = i; load[i] += v
g = f.family.map(grp).values
for i in range(12): os.makedirs(R + f"jk/{i}", exist_ok=True); f[g != i].to_parquet(R + f"jk/{i}/fixes.parquet")
os.makedirs(R + "jk/all", exist_ok=True); f.to_parquet(R + "jk/all/fixes.parquet"); print(len(n), "families; positions left out per group", load.astype(int).tolist())
