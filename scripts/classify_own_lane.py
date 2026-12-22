"""Is the 'bergs have momentum' verdict (classify_dynamics) the same when every track piece has its own lane? The SFI docs say strided tests mix tracks packed end to end."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "C:/Users/miche/iceberg-drift/scripts")
from fit_forces import collection
import SFI
from SFI import TrajectoryCollection
d = pd.read_parquet("C:/Users/miche/iceberg-drift/out/forces/fixes.parquet"); d = d[~d.grounded.astype(bool)].sort_values(["seg", "day"])
P = 120; pieces = [p for _, g in d.groupby("seg") for _, p in g.groupby((g.day.values - g.day.values[0]) // P) if len(p) >= 3]
X = np.zeros((P, len(pieces), 2)); M = np.zeros(X.shape[:2], bool)
for n, p in enumerate(pieces): t = p.day.values.astype(int) - int(p.day.values[0]); X[t, n] = p[["x", "y"]].values; M[t, n] = True
assert M.sum() == sum(map(len, pieces))
for lab, c in (("packed end to end", collection(d)), ("one lane per piece", TrajectoryCollection.from_arrays(X=X, dt=1.0, mask=M))):
    r = SFI.classify_dynamics(c); print(lab, "| verdict", r.verdict, "| memory days", round(1 / float(r.fit["params"]["gamma"]), 2), "|", {k: (round(float(v), 4) if np.ndim(v) == 0 else v) for k, v in r.fit["params"].items()}, flush=True)
