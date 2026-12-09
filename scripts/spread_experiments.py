"""Experiments on the forecast spread: which model or covariate makes the 30-day cloud honest?

All parameters are fitted on training bergs only (every 5th berg, by name hash, is held out),
then scored on the same held-out 30-day forecasts as export_forces.validate.
Usage: spread_experiments.py out/forces raw  [exp ...]
"""
import glob, json, os, sys, zlib
import numpy as np, pandas as pd
from pyproj import Transformer
from export_forces import Model

SRC, RAW = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3:]
DAYS, NP, KM_PER_MS = 30, 300, 86.4          # m/s -> km/day
rng0 = np.random.default_rng(0)
held = lambda s: zlib.crc32(s.encode()) % 5 == 0
to_ll = Transformer.from_crs(3031, 4326, always_xy=True)

m = Model(f"{SRC}/fit_holdout.npz")          # trained without held-out bergs
fx = pd.read_parquet(f"{SRC}/fixes.parquet")
fx = fx[~fx.grounded].sort_values(["seg", "day"]).reset_index(drop=True)
fx["held"] = fx.name.map(held)

# ---------- covariates at fixes (optional: present only if downloaded)
def berg_size(fx):
    """Length (km) from NIC reports nearest in time (+-120 days), else the berg's median."""
    t = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "iceberg_tracks.csv"), usecols=["name", "date", "length_nm"]).dropna()
    t["day"] = (pd.to_datetime(t.date) - pd.Timestamp("1976-01-01")).dt.days
    t["L"] = t.length_nm * 1.852
    out = np.full(len(fx), np.nan)
    for name, g in fx.groupby("name"):
        s = t[t.name == name]
        if s.empty:
            continue
        sd, sL = s.day.values, s.L.values
        o = np.argsort(sd); sd, sL = sd[o], sL[o]
        i = np.clip(np.searchsorted(sd, g.day.values), 1, len(sd) - 1) if len(sd) > 1 else np.zeros(len(g), int)
        j = np.where(np.abs(sd[i - 1 if len(sd) > 1 else i] - g.day.values) < np.abs(sd[i] - g.day.values), i - 1, i) if len(sd) > 1 else i
        L = np.where(np.abs(sd[j] - g.day.values) <= 120, sL[j], np.median(sL))
        out[g.index] = L
    return out

class Wind:
    def __init__(self):
        fs = sorted(glob.glob(f"{RAW}/wind/ncep_*.npz"))
        self.ok = len(fs) > 0
        if not self.ok:
            return
        zs = [np.load(f) for f in fs]
        self.lat, self.lon = zs[0]["lat"], zs[0]["lon"]
        self.day = np.concatenate([z["day"] for z in zs])
        self.u = np.concatenate([z["u"] for z in zs]); self.v = np.concatenate([z["v"] for z in zs])
        self.d0 = self.day[0]
    def at(self, x, y, day):
        """Wind (km/day) in EPSG:3031 x/y at positions (km) and integer days."""
        lon, lat = to_ll.transform(x * 1000, y * 1000)
        ti = np.clip(np.asarray(day) - self.d0, 0, len(self.day) - 1).astype(int)
        la = np.interp(lat, self.lat[::-1], np.arange(len(self.lat))[::-1])       # lat descending in NCEP
        lo = (np.asarray(lon) % 360) / (self.lon[1] - self.lon[0])
        i0, j0 = np.floor(la).astype(int), np.floor(lo).astype(int); a, b = la - i0, lo - j0
        i1, j1 = np.minimum(i0 + 1, len(self.lat) - 1), (j0 + 1) % len(self.lon)
        def bil(F):
            return ((1 - a) * (1 - b) * F[ti, i0, j0] + (1 - a) * b * F[ti, i0, j1] + a * (1 - b) * F[ti, i1, j0] + a * b * F[ti, i1, j1])
        u, v = bil(self.u), bil(self.v)
        r = np.radians(lon)
        return np.stack([u * np.cos(r) + v * np.sin(r), -u * np.sin(r) + v * np.cos(r)], -1) * KM_PER_MS

class Ice:
    def __init__(self):
        import netCDF4
        fs = sorted(glob.glob(f"{RAW}/seaice/sic_*.nc"))
        self.ok = len(fs) > 0
        if not self.ok:
            return
        cs, ms = [], []
        for f in fs:
            d = netCDF4.Dataset(f)
            c = np.asarray(d["cdr_seaice_conc_monthly"][:], dtype=np.float32)
            c[(c < 0) | (c > 1)] = np.nan
            t = netCDF4.num2date(d["time"][:], d["time"].units)
            cs.append(c); ms += [x.year * 12 + x.month - 1 for x in t]
            self.xg, self.yg = np.asarray(d["xgrid"][:]) / 1000, np.asarray(d["ygrid"][:]) / 1000
        self.c, self.month = np.concatenate(cs), np.array(ms)
        clim = np.stack([np.nanmean(self.c[self.month % 12 == k], 0) for k in range(12)])
        self.clim = clim
    def at(self, x, y, day, clim=False):
        dt = pd.Timestamp("1976-01-01") + pd.to_timedelta(np.atleast_1d(day), "D")
        mo = (dt.year * 12 + dt.month - 1).values
        xi = np.clip(np.round((x - self.xg[0]) / (self.xg[1] - self.xg[0])).astype(int), 0, len(self.xg) - 1)
        yi = np.clip(np.round((y - self.yg[0]) / (self.yg[1] - self.yg[0])).astype(int), 0, len(self.yg) - 1)
        k = np.searchsorted(self.month, mo); k = np.clip(k, 0, len(self.month) - 1)
        have = self.month[k] == mo
        val = np.where(have & (not clim), self.c[k, yi, xi], self.clim[mo % 12, yi, xi])
        return np.nan_to_num(val, nan=0.0)

want = lambda e: not ONLY or any(o.startswith(e) or o[0] in "78" for o in ONLY)
wind = Wind() if want("4") else type("W", (), {"ok": False})()
ice = Ice() if want("3") else type("I", (), {"ok": False})()
fx["L"] = berg_size(fx)
print(f"covariates: wind {'yes' if wind.ok else 'no'}, ice {'yes' if ice.ok else 'no'}, size known for {np.isfinite(fx.L).mean():.0%} of fixes", flush=True)

# ---------- daily residuals on training bergs: r = (x[t+1] - x[t]) - F(x[t]) for 1-day steps
X = fx[["x", "y"]].values
nxt = (fx.seg.values[1:] == fx.seg.values[:-1]) & (np.diff(fx.day.values) == 1)
i1 = np.flatnonzero(nxt)
R = X[i1 + 1] - X[i1] - m.drift(X[i1])
tr = ~fx.held.values[i1]
step = pd.DataFrame({"i": i1, "rx": R[:, 0], "ry": R[:, 1], "train": tr})
D_at = m.spread(X[i1])
if wind.ok:
    W = wind.at(X[i1, 0], X[i1, 1], fx.day.values[i1]); step["wx"], step["wy"] = W[:, 0], W[:, 1]
if ice.ok:
    step["sic"] = ice.at(X[i1, 0], X[i1, 1], fx.day.values[i1])
step["L"] = fx.L.values[i1]

def acf_params(r, idx_prev_ok):
    """Lag-1 and lag-2 correlation of consecutive residuals -> AR(1) persistence rho and its share a."""
    v = (r ** 2).mean()
    c1 = (r[1:] * r[:-1])[idx_prev_ok[1:]].mean() / v
    return v, c1

def ar_fit(df, cols=("rx", "ry")):
    """Persistence from the ACF of each consecutive residual run: ACF(k) = a rho^k for k >= 1."""
    r = df[list(cols)].values; ii = df.i.values
    cont1 = np.r_[False, (ii[1:] == ii[:-1] + 1)]
    cont2 = np.r_[False, False, (ii[2:] == ii[:-2] + 2) & cont1[2:] & cont1[1:-1]]
    var = (r ** 2).sum(1).mean() / 2
    c1 = (r[1:] * r[:-1]).sum(1)[cont1[1:]].mean() / 2 / var
    c2 = (r[2:] * r[:-2]).sum(1)[cont2[2:]].mean() / 2 / var
    rho = float(np.clip(c2 / c1, 0.0, 0.99)) if c1 > 0 else 0.0
    a = float(np.clip(c1 / rho, 0, 1)) if rho > 0 else 0.0
    return dict(var=float(var), c1=float(c1), c2=float(c2), rho=rho, a=a, n=int(len(df)))

trs = step[step.train]
base_ar = ar_fit(trs)
DBAR = D_at[tr].mean()
ratio = base_ar["var"] / (2 * DBAR)     # residual variance vs model 2D (per component)
print("training residuals:", json.dumps(base_ar), f"var / 2D = {ratio:.2f}", flush=True)

# ---------- wind regression: r = A w  (2x2 by least squares), training only
A = None
if wind.ok:
    Wt = trs[["wx", "wy"]].values; ok = np.isfinite(Wt).all(1)
    A = np.linalg.lstsq(Wt[ok], trs[["rx", "ry"]].values[ok], rcond=None)[0].T
    rr = trs[["rx", "ry"]].values[ok] - Wt[ok] @ A.T
    gain = np.hypot(*A[:, 0]) * 100; ang = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
    print(f"wind: A = {A.round(4).tolist()}, ~{gain:.1f}% of wind speed, turned {ang:.0f} deg; residual var {trs[['rx','ry']].values[ok].var():.1f} -> {rr.var():.1f}", flush=True)
    trw = trs[ok].copy(); trw[["rx", "ry"]] = rr
    wind_ar = ar_fit(trw)
    print("after wind:", json.dumps(wind_ar), flush=True)

# ---------- groups (size terciles, ice classes) for persistence and noise
def grouped(col, edges, df):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = df[(df[col] >= lo) & (df[col] < hi)]
        out.append((lo, hi, ar_fit(g)))
    return out
size_edges = np.r_[0, np.nanpercentile(trs.L, [33, 67]), np.inf]
size_groups = grouped("L", size_edges, trs[np.isfinite(trs.L)])
print("by size (km):", [(round(lo, 1), round(hi, 1), g["rho"], round(g["var"], 1), g["n"]) for lo, hi, g in size_groups], flush=True)
ice_groups = None
if ice.ok:
    ice_edges = np.array([0, 0.15, 0.7, 1.01])
    ice_groups = grouped("sic", ice_edges, trs)
    print("by ice:", [(lo, hi, g["rho"], round(g["var"], 1), g["n"]) for lo, hi, g in ice_groups], flush=True)

# ---------- forecast starts (same rule as export_forces.validate)
def starts(mask):
    out = []
    for _, g in fx[mask].groupby("seg"):
        d = g.day.values; idx = g.index.values
        for i in range(0, len(g), 45):
            j = np.searchsorted(d, d[i] + DAYS)
            if j < len(g) and d[j] == d[i] + DAYS:
                prev = idx[i] - 1 if i > 0 and d[i - 1] == d[i] - 1 else -1
                out.append((idx[i], idx[j], prev))
    return out
S_held = starts(fx.held.values)
S_train = starts(~fx.held.values)
S_train = [S_train[k] for k in rng0.choice(len(S_train), min(500, len(S_train)), replace=False)]
print(f"starts: held {len(S_held)}, train sample {len(S_train)}", flush=True)

# ---------- simulator
def sim(i0, prev, cfg, rng):
    x = np.repeat(X[i0][None], NP, 0).astype(float); d0 = fx.day.values[i0]
    L = fx.L.values[i0]
    u = np.zeros_like(x)
    if cfg.get("u0") and prev >= 0:                      # last observed 1-day residual
        r0 = X[i0] - X[prev] - m.drift(X[prev][None])[0]
        if cfg.get("wind") and wind.ok:
            r0 = r0 - (A @ wind.at(X[prev][None, 0], X[prev][None, 1], [d0 - 1])[0])
        u[:] = r0
    for t in range(DAYS):
        D = m.spread(x) * cfg.get("k", 1.0)
        mu = m.drift(x)
        if cfg.get("wind") and wind.ok:
            w = wind.at(x[:, 0], x[:, 1], np.full(len(x), d0 + t))
            mu = mu + np.nan_to_num(w) @ A.T
        ar = cfg.get("ar")
        if ar is not None:
            p = ar(x, d0 + t, L) if callable(ar) else ar
            rho, a, s2 = (np.broadcast_to(np.asarray(p[k], float), (len(x),)) for k in ("rho", "a", "var"))
            s2 = s2 * D / DBAR if cfg.get("local") else s2 * cfg.get("k", 1.0)   # local: keep the map's spatial pattern
            u = rho[:, None] * u + np.sqrt(a * s2 * (1 - rho ** 2))[:, None] * rng.standard_normal(x.shape)
            x = x + mu + u + np.sqrt((1 - a) * s2)[:, None] * rng.standard_normal(x.shape)
        else:
            x = x + mu + np.sqrt(2 * D)[:, None] * rng.standard_normal(x.shape)
    return x

def score(S, cfg, seed=1):
    rng = np.random.default_rng(seed)
    err, d2 = [], []
    for i0, i1_, prev in S:
        c = sim(i0, prev, cfg, rng)
        mu, C = c.mean(0), np.cov(c.T) + 1e-6 * np.eye(2)
        r = X[i1_] - mu
        err.append(np.hypot(*r)); d2.append(r @ np.linalg.solve(C, r))
    d2 = np.array(d2)
    return dict(err_km=float(np.median(err)), in50=float((d2 <= 1.386).mean()), in90=float((d2 <= 4.605).mean())), d2

def calibrate(cfg):
    """Scale k so that 90% of training forecasts fall inside the 90% area."""
    _, d2 = score(S_train, cfg)
    return float(np.quantile(d2, 0.9) / 4.605)

EXPS = {}
EXPS["0 baseline"] = {}
EXPS["1 momentum (AR1 on residuals)"] = {"ar": base_ar, "local": True}
EXPS["1b momentum + last observed velocity"] = {"ar": base_ar, "local": True, "u0": True}
EXPS["5 berg size: persistence by size"] = {"ar": lambda x, d, L: next((g for lo, hi, g in size_groups if lo <= (L if np.isfinite(L) else np.nanmedian(trs.L)) < hi), base_ar), "local": True, "u0": True}
if ice.ok:
    def by_ice(x, d, L):
        s = ice.at(x[:, 0], x[:, 1], np.full(len(x), d))
        k = np.digitize(s, ice_edges[1:-1])
        g = [ice_groups[j][2] for j in range(3)]
        return {key: np.array([g[j][key] for j in k]) for key in ("rho", "a", "var")}
    EXPS["3 sea ice: persistence by ice class"] = {"ar": by_ice, "u0": True}
if wind.ok:
    EXPS["4 wind (hindcast, known winds)"] = {"wind": True, "ar": wind_ar, "local": True, "u0": True}

if wind.ok and ice.ok:
    trw_ice = trw.assign(sic=trs.sic.values[ok], L=trs.L.values[ok])
    ice_w = grouped("sic", ice_edges, trw_ice)
    size_f = [g["var"] / base_ar["var"] for _, _, g in size_groups]
    def all_cov(x, d, L):
        s = ice.at(x[:, 0], x[:, 1], np.full(len(x), d)); k = np.digitize(s, ice_edges[1:-1])
        g = [ice_w[j][2] for j in range(3)]
        Lq = L if np.isfinite(L) else np.nanmedian(trs.L)
        f = size_f[int(np.digitize(Lq, size_edges[1:-1]))]
        return {"rho": np.array([g[j]["rho"] for j in k]), "a": np.array([g[j]["a"] for j in k]),
                "var": np.array([g[j]["var"] for j in k]) * f}
    print("ice classes after wind:", [(lo, hi, round(g["rho"], 3), round(g["var"], 1)) for lo, hi, g in ice_w], flush=True)
    EXPS["7 all combined (momentum+wind+ice+size)"] = {"ar": all_cov, "wind": True, "u0": True}
    EXPS["7b all combined, no last-velocity start"] = {"ar": all_cov, "wind": True}
results = {}
for name, cfg in EXPS.items():
    if ONLY and not any(name.startswith(o) for o in ONLY):
        continue
    s, _ = score(S_held, cfg)
    results[name] = s
    print(f"{name:42s} err {s['err_km']:6.1f} km  in50 {s['in50']:.0%}  in90 {s['in90']:.0%}", flush=True)
    if not name.startswith("1b") and not name.startswith("5") and not name.startswith("3"):
        pass
# 2: horizon calibration on top of baseline and of the best model so far
for name in [n for n in list(results) if n.startswith(("0", "1b", "4", "7"))]:
    cfg = dict(EXPS[name]); k = calibrate(cfg); cfg["k"] = k
    s, _ = score(S_held, cfg)
    nm = f"2 calibrated ({name.split(' ', 1)[1]}), k={k:.2f}"
    results[nm] = s
    print(f"{nm:42s} err {s['err_km']:6.1f} km  in50 {s['in50']:.0%}  in90 {s['in90']:.0%}", flush=True)

# ================= round 2: map-able models (no wind needed), seasonal drift, damped start velocity
if any(o.startswith("8") for o in ONLY):
    SEAS = {s: Model(f"{SRC}/fit_holdout_{s}.npz") for s in ["DJF", "MAM", "JJA", "SON"]}
    M2S = np.array(["DJF", "DJF", "MAM", "MAM", "MAM", "JJA", "JJA", "JJA", "SON", "SON", "SON", "DJF"])
    season_of = lambda day: M2S[(pd.Timestamp("1976-01-01") + pd.to_timedelta(np.atleast_1d(day), "D")).month.values - 1]
    def drift_at(x, day, seasonal):
        return SEAS[season_of(day)[0]].drift(x) if seasonal else m.drift(x)
    days1 = fx.day.values[i1]
    Rs = R.copy()
    for s, mod in SEAS.items():
        k = season_of(days1) == s
        Rs[k] = X[i1[k] + 1] - X[i1[k]] - mod.drift(X[i1[k]])
    sic_clim = ice.at(X[i1, 0], X[i1, 1], days1, clim=True) if ice.ok else None
    def build(seasonal, use_wind):
        df = pd.DataFrame({"i": i1, "rx": (Rs if seasonal else R)[:, 0], "ry": (Rs if seasonal else R)[:, 1],
                           "train": tr, "sic": sic_clim, "L": fx.L.values[i1]})
        if use_wind:
            df["wx"], df["wy"] = W[:, 0], W[:, 1]
        t_ = df[df.train & (np.isfinite(df[["wx", "wy"]]).all(1) if use_wind else True)]
        Aw = None
        if use_wind:
            Aw = np.linalg.lstsq(t_[["wx", "wy"]].values, t_[["rx", "ry"]].values, rcond=None)[0].T
            t_ = t_.copy(); t_[["rx", "ry"]] = t_[["rx", "ry"]].values - t_[["wx", "wy"]].values @ Aw.T
        base = ar_fit(t_)
        ig = [g for _, _, g in grouped("sic", ice_edges, t_)]
        sg = [g["var"] / base["var"] for _, _, g in grouped("L", size_edges, t_[np.isfinite(t_.L)])]
        return dict(A=Aw, ice=ig, size=sg, base=base)
    def sim2(i0, prev, P, cfg, rng):
        x = np.repeat(X[i0][None], NP, 0).astype(float); d0 = fx.day.values[i0]
        Lq = fx.L.values[i0]; Lq = Lq if np.isfinite(Lq) else np.nanmedian(trs.L)
        f = P["size"][int(np.digitize(Lq, size_edges[1:-1]))]
        u = np.zeros_like(x)
        if cfg.get("u0") and prev >= 0:
            r0 = X[i0] - X[prev] - drift_at(X[prev][None], d0 - 1, cfg.get("season"))[0]
            if P["A"] is not None:
                r0 = r0 - P["A"] @ wind.at(X[prev][None, 0], X[prev][None, 1], [d0 - 1])[0]
            sic0 = ice.at(X[i0][None, 0], X[i0][None, 1], [d0], clim=cfg.get("clim", True))
            a0 = P["ice"][int(np.digitize(sic0, ice_edges[1:-1])[0])]["a"]
            u[:] = a0 * r0 if cfg["u0"] == "damped" else r0          # damped: expected persistent part given a noisy reading
        for t in range(DAYS):
            mu = drift_at(x, d0 + t, cfg.get("season"))
            if P["A"] is not None:
                mu = mu + np.nan_to_num(wind.at(x[:, 0], x[:, 1], np.full(len(x), d0 + t))) @ P["A"].T
            s = ice.at(x[:, 0], x[:, 1], np.full(len(x), d0 + t), clim=cfg.get("clim", True))
            k = np.digitize(s, ice_edges[1:-1])
            rho = np.array([P["ice"][j]["rho"] for j in range(3)])[k]; a = np.array([P["ice"][j]["a"] for j in range(3)])[k]
            s2 = np.array([P["ice"][j]["var"] for j in range(3)])[k] * f * cfg.get("k", 1.0)
            u = rho[:, None] * u + np.sqrt(a * s2 * (1 - rho ** 2))[:, None] * rng.standard_normal(x.shape)
            x = x + mu + u + np.sqrt((1 - a) * s2)[:, None] * rng.standard_normal(x.shape)
        return x
    def score2(S, P, cfg, seed=1):
        rng = np.random.default_rng(seed); err, d2 = [], []
        for i0, i1_, prev in S:
            c = sim2(i0, prev, P, cfg, rng)
            mu, C = c.mean(0), np.cov(c.T) + 1e-6 * np.eye(2); r = X[i1_] - mu
            err.append(np.hypot(*r)); d2.append(r @ np.linalg.solve(C, r))
        d2 = np.array(d2)
        return dict(err_km=float(np.median(err)), in50=float((d2 <= 1.386).mean()), in90=float((d2 <= 4.605).mean())), d2
    R2 = {
        "8a momentum+ice(clim)+size, annual drift": (False, False, {"clim": True}),
        "8b + seasonal drift": (True, False, {"clim": True, "season": True}),
        "8c + seasonal drift + damped start velocity": (True, False, {"clim": True, "season": True, "u0": "damped"}),
        "8d 8c + known winds (hindcast)": (True, True, {"clim": False, "season": True, "u0": "damped"}),
    }
    best = {}
    R2 = {n: v for n, v in R2.items() if any(n.startswith(o) for o in ONLY)}
    for name, (seasonal, use_wind, cfg) in R2.items():
        P = build(seasonal, use_wind)
        s, _ = score2(S_held, P, cfg)
        _, d2t = score2(S_train, P, cfg); k = float(np.quantile(d2t, 0.9) / 4.605)
        sc, _ = score2(S_held, P, dict(cfg, k=k))
        results[name] = s; results[name + f" calibrated k={k:.2f}"] = sc
        print(f"{name:46s} err {s['err_km']:6.1f}  in50 {s['in50']:.0%}  in90 {s['in90']:.0%} | calibrated k={k:.2f}: err {sc['err_km']:6.1f}  in50 {sc['in50']:.0%}  in90 {sc['in90']:.0%}", flush=True)
        best[name] = dict(P=P, k=k, cfg=cfg)
    # parameters of the map model (8c without held-out: refit on all bergs is not needed, the classes are robust)
    Pm = next(iter(best.values()))   # the first model run is the map model (run with: 8a)
    json.dump({"ice_edges": ice_edges.tolist(), "size_edges_km": size_edges.tolist(), "k": Pm["k"],
               "ice": [{kk: g[kk] for kk in ("rho", "a", "var")} for g in Pm["P"]["ice"]], "size_factor": Pm["P"]["size"]},
              open(f"{SRC}/map_model.json", "w"), indent=1)
json.dump(results, open(f"{SRC}/spread_experiments.json", "w"), indent=1)
