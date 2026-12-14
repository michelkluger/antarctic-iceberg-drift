"""Position noise per satellite, from daily drift residuals.

Real random pushes persist for days; position error makes a step and the next step anti-correlated.
With residual autocorrelations c1, c2, c3: persistence rho = c3/c2, true lag-1 = c2/rho,
and the missing lag-1 part is the noise: sigma^2 = (c2/rho - c1) * var.
Usage: noise_by_sensor.py out/forces
"""
import sys
import numpy as np, pandas as pd
from export_forces import Model

SRC = sys.argv[1]
fx = pd.read_parquet(f"{SRC}/fixes.parquet")
print("columns:", list(fx.columns))
fx = fx[~fx.grounded].sort_values(["seg", "day"]).reset_index(drop=True)
m = Model(f"{SRC}/fit.npz")
X = fx[["x", "y"]].values
ok = (fx.seg.values[1:] == fx.seg.values[:-1]) & (np.diff(fx.day.values) == 1)
i = np.flatnonzero(ok)
R = X[i + 1] - X[i] - m.drift(X[i])
sens = fx.sensor.values[i] if "sensor" in fx else fx.source.str.extract(r"\((\w+)\)$")[0].values[i]
year = (pd.Timestamp("1976-01-01") + pd.to_timedelta(fx.day.values[i], "D")).year

def lagc(r, ii, k):
    a, b = r[:-k], r[k:]
    cont = ii[k:] == ii[:-k] + k
    return (a * b).sum(1)[cont].mean() / 2

rows = []
for s in pd.unique(sens):
    k = sens == s
    r, ii = R[k], i[k]
    if len(r) < 500: continue
    v = (r ** 2).sum(1).mean() / 2
    c1, c2, c3 = (lagc(r, ii, L) / v for L in (1, 2, 3))
    rho = np.clip(c3 / c2, 0.05, 0.99) if c2 > 0 else np.nan
    s2 = max(0.0, (c2 / rho - c1) * v) if np.isfinite(rho) else np.nan
    rows.append(dict(sensor=s, years=f"{year[k].min()}-{year[k].max()}", steps=len(r), var_km2=round(v, 1),
                     c1=round(c1, 2), c2=round(c2, 2), c3=round(c3, 2), noise_km=round(float(np.sqrt(s2)), 1),
                     noise_share=f"{2 * s2 / v:.0%}"))
print(pd.DataFrame(rows).sort_values("years").to_string(index=False))
