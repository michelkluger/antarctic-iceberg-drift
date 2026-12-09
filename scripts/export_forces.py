"""Turn the SFI fit into the page's data: gridded drift, error, spreading, coast, tracks, validation.

Usage: export_forces.py out/forces out/coast.geojson out/forces/forces.json
"""
import json, sys, zlib
import numpy as np, pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import shape, mapping
from shapely.ops import transform as sh_transform

GRID = 80.0              # km between display cells
MIN_NEAR = 40            # cells need this many moving fixes within 150 km to be shown
SIM_DAYS, SIM_N = 30, 400


def rbf(P, C, s):
    return np.exp(-((P[:, None, :] - C[None, :, :]) ** 2).sum(-1) / (2 * s * s))


class Model:
    def __init__(self, f):
        z = np.load(f)
        self.CF, self.CD, self.cF, self.cD = z["CF"], z["CD"], z["cF"], z["cD"]
        self.covF, self.sF, self.sD = z["covF"], float(z["sF"]), float(z["sD"])
        self.K = len(self.CF)

    def drift(self, P):
        phi = rbf(P, self.CF, self.sF)
        return np.stack([phi @ self.cF[: self.K], phi @ self.cF[self.K:]], -1)

    def drift_sd(self, P):
        phi = rbf(P, self.CF, self.sF); K = self.K
        vx = np.einsum("mi,ij,mj->m", phi, self.covF[:K, :K], phi)
        vy = np.einsum("mi,ij,mj->m", phi, self.covF[K:, K:], phi)
        return np.sqrt(np.clip(vx, 0, None) + np.clip(vy, 0, None))

    def spread(self, P):
        return np.clip(rbf(P, self.CD, self.sD) @ self.cD, 0.05, None)   # D floor: the fit can dip below 0 at edges


def simulate(m, x0, days, n, rng):
    """Euler-Maruyama, dt = 1 day, same scheme as the page."""
    X = np.repeat(np.asarray(x0, float)[None], n, 0)
    for _ in range(days):
        X = X + m.drift(X) + np.sqrt(2 * m.spread(X))[:, None] * rng.standard_normal(X.shape)
    return X


def validate(m, fixes):
    """Held-out bergs: 30-day forecasts from each moving piece start."""
    rng = np.random.default_rng(0)
    held = fixes[fixes.name.map(lambda s: zlib.crc32(s.encode()) % 5 == 0) & ~fixes.grounded]
    starts = []
    for _, g in held.groupby("seg"):
        d = g.day.values
        for i in range(0, len(g), 45):                      # one forecast every ~45 fixes
            j = np.searchsorted(d, d[i] + SIM_DAYS)
            if j < len(g) and d[j] == d[i] + SIM_DAYS:
                starts.append((g[["x", "y"]].values[i], g[["x", "y"]].values[j]))
    err_model, err_still, inside50, inside90 = [], [], 0, 0
    for x0, x1 in starts:
        cloud = simulate(m, x0, SIM_DAYS, SIM_N, rng)
        mu, S = cloud.mean(0), np.cov(cloud.T)
        r = x1 - mu
        d2 = r @ np.linalg.solve(S, r)
        inside50 += d2 <= 1.386; inside90 += d2 <= 4.605         # chi2(2) quantiles
        err_model.append(np.hypot(*r)); err_still.append(np.hypot(*(x1 - x0)))
    n = len(starts)
    return {"n": n, "days": SIM_DAYS, "err_model_km": float(np.median(err_model)),
            "err_still_km": float(np.median(err_still)),
            "inside50": inside50 / n, "inside90": inside90 / n, "bergs": int(held.name.nunique())}


def coast(path):
    tr = Transformer.from_crs(4326, 3031, always_xy=True)
    polys = []
    for f in json.load(open(path))["features"]:
        g = sh_transform(lambda x, y, z=None: tuple(v / 1000 for v in tr.transform(x, y)), shape(f["geometry"]))
        g = g.simplify(4.0)
        for p in getattr(g, "geoms", [g]):
            ring = np.round(np.asarray(p.exterior.coords), 0).astype(int)
            if len(ring) >= 4 and np.abs(ring).max() < 9000:
                polys.append({"k": f["properties"].get("kind", "land"), "r": ring.ravel().tolist()})
    return polys


def tracks(fixes, every=4):
    out = []
    for _, g in fixes[~fixes.grounded].groupby("seg"):
        d = g.day.values; xy = g[["x", "y"]].values
        brk = np.flatnonzero(np.diff(d) > 3) + 1                 # gaps stay gaps
        for a, b in zip(np.r_[0, brk], np.r_[brk, len(g)]):
            p = np.round(xy[a:b:every]).astype(int)
            if len(p) >= 2:
                out.append(p.ravel().tolist())
    return out


if __name__ == "__main__":
    src, coast_path, out = sys.argv[1:4]
    m = Model(f"{src}/fit.npz")
    fixes = pd.read_parquet(f"{src}/fixes.parquet")
    moving = fixes[~fixes.grounded][["x", "y"]].values
    L = float(np.ceil((np.abs(moving).max() + 200) / GRID) * GRID)
    g = np.arange(-L, L + GRID / 2, GRID)
    P = np.array([(x, y) for y in g for x in g])
    near = np.array([len(i) for i in cKDTree(moving).query_ball_point(P, 150.0)])
    ok = near >= MIN_NEAR
    F, sd, D = m.drift(P), m.drift_sd(P), m.spread(P)
    nan = lambda a: np.where(ok, np.round(a, 2), np.nan)
    grid = {"x0": -L, "step": GRID, "n": len(g),
            "fx": nan(F[:, 0]).tolist(), "fy": nan(F[:, 1]).tolist(), "sd": nan(sd).tolist(),
            "D": nan(D).tolist(), "near": near.tolist()}
    v = validate(Model(f"{src}/fit_holdout.npz"), fixes)
    print("validation:", v)
    speed = np.hypot(F[ok, 0], F[ok, 1])
    summary = {"fixes": int(len(fixes)), "moving": int(len(moving)), "bergs": int(fixes.name.nunique()),
               "grounded_share": float(fixes.grounded.mean()), "speed_p90": float(np.percentile(speed, 90)),
               "D_median": float(np.median(D[ok])), "validation": v}
    print("summary:", summary)
    js = json.dumps({"grid": grid, "coast": coast(coast_path), "tracks": tracks(fixes), "summary": summary},
                    separators=(",", ":")).replace("NaN", "null")
    open(out, "w").write(js)
    print(f"wrote {out} ({len(js) / 1e6:.1f} MB)")
