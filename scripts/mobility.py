"""Does the berg's own recent speed (vs the local norm) tell how far SFI's cloud should go? Scale cloud displacement by (s_recent / s_local)^beta."""
import numpy as np, pandas as pd, sys
from scipy.spatial import cKDTree
SRC, NAME = sys.argv[1], sys.argv[2]; NB = 10; WINS = sys.argv[3].split(","); BETAS = [float(b) for b in sys.argv[4].split(",")]
f = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
yr = 1976 + f.day.values / 365.25
g = f.groupby("seg")
sp_ = np.hypot(g.x.diff(NB).values, g.y.diff(NB).values) / g.day.diff(NB).values      # km/day over the last NB rows
for w in WINS:
    TE = {"A": 2013, "B": 2009, "F": 2017}[w]
    a = np.load(f"{SRC}/detail_x_{w}_{w}_{NAME}.npz", allow_pickle=True)
    x0, xe, cl, seg = a["x0"], a["xe"], a["cl"].astype(float), a["seg"]
    ok = a["err"] < 1e4
    tr = (yr <= TE) & ~f.grounded.values & np.isfinite(sp_)
    kd = cKDTree(f[["x", "y"]].values[tr]); trs = sp_[tr]
    srec = np.full(len(x0), np.nan)
    for i in range(len(x0)):
        rows = np.where(f.seg.values == seg[i])[0]
        j = rows[np.argmin(np.hypot(f.x.values[rows] - x0[i, 0], f.y.values[rows] - x0[i, 1]))]
        srec[i] = sp_[j]
    sloc = np.array([max(np.median(trs[n]), 0.5) if len(n) > 20 else np.nan for n in kd.query_ball_point(x0, 100)])   # floor: stale repeated positions give a local median of 0
    r = np.clip(np.nan_to_num(srec / sloc, nan=1.0), 0.2, 3)
    lon = (np.degrees(np.arctan2(x0[:, 0], x0[:, 1])) + 360) % 360; east = (lon >= 90) & (lon < 135)
    print(w, "recent/local speed ratio, median all", np.median(r).round(2), "90-135E", np.median(r[east]).round(2))
    base = None
    for beta in BETAS:
        m = r[:, None, None] ** beta
        c2 = x0[:, None, :] + m * (cl - x0[:, None, :])
        mu = c2.mean(1); e = np.hypot(*(mu - xe).T); e[~ok] = 1e4
        d = c2 - mu[:, None, :]; C = np.einsum("nki,nkj->nij", d, d) / (d.shape[1] - 1) + 1e-6 * np.eye(2)
        z = xe - mu; d2 = np.einsum("ni,nij,nj->n", z, np.linalg.inv(C), z)
        if base is None: base = e
        if beta: np.savez(f"{SRC}/detail_x_{w}_{w}_{NAME}_mob{int(beta * 100)}.npz", err=e, d2=np.where(ok, d2, np.inf), x0=x0, seg=seg, xe=xe, mu=mu, cl=c2.astype(np.float32), **{k: a[k] for k in ("gpast", "gfut", "day0") if k in a.files})
        print(f"  beta {beta}: median {np.median(e):.1f} km, paired {np.median(e - base):+.1f}, in90 {np.mean(d2[ok] <= 4.605):.0%}, 90-135E {np.median(e[east]):.1f}, 0-45E {np.median(e[lon < 45]):.1f}")
