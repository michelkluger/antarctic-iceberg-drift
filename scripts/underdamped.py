"""Underdamped SFI on the iceberg tracks.

Fits F(x, v) = drift field (same RBF centres as the overdamped map) + linear friction on velocity,
on 1978-2013, then scores 30-day forecasts on 2014-2017 exactly like spread_experiments.py sel.
Usage: underdamped.py OUT_DIR [preset]
"""
import os, sys, json, time, logging
import numpy as np, pandas as pd, jax.numpy as jnp
logging.basicConfig(format="%(message)s", stream=sys.stdout)
logging.getLogger("SFI.progress").setLevel(logging.INFO)    # stage and chunk lines (local SFI), read by monitor/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_forces import collection, H_F

SRC = sys.argv[1]
POS = [a for a in sys.argv[2:] if "=" not in a and a not in ("noerr", "pastis", "wind", "param", "all", "modern", "dedupe")]
MODERN = "modern" in sys.argv            # train on QuikSCAT + ASCAT only (1999+): fewer, cleaner positions
ALL = "all" in sys.argv                  # deployment refit on every year (no test: 2014+ would be in-sample)
PARAM = "param" in sys.argv              # exact parametric estimator (infer_force: shooting + errors-in-variables) instead of the linear one
WIND = "wind" in sys.argv                # 4 wind terms: force += A w, w = NCEP 10 m wind at the berg (km/day)
PRESET = POS[0] if POS else "constant-noise"
HF = next((float(a.split("=", 1)[1]) for a in sys.argv[2:] if a.startswith("hf=")), None)   # drift basis spacing (km)
COAST = next((float(a.split("=", 1)[1]) for a in sys.argv[2:] if a.startswith("coast=")), None)   # extra fine bumps near the coast (km)
MEM = next((float(a.split("=", 1)[1]) for a in sys.argv[2:] if a.startswith("mem=")), 1.0)   # SFI working-memory budget (GB)
COAST_BAND = 300.0                     # km from the coastline that gets the fine bumps
TAG = ("_dedupe" if "dedupe" in sys.argv else "") + ("_modern" if "modern" in sys.argv else "") + (f"_hf{HF:.0f}" if HF else "") + (f"_coast{COAST:.0f}" if COAST else "") + ("_wind" if WIND else "") + ("_noerr" if "noerr" in sys.argv else "") + ("_pastis" if "pastis" in sys.argv else "") + ("_param" if PARAM else "")
DAYS, NP, SUB = 30, 300, 4
fx = pd.read_parquet(f"{SRC}/fixes.parquet")
fx = fx[~fx.grounded].sort_values(["seg", "day"]).reset_index(drop=True)
year = (pd.Timestamp("1976-01-01") + pd.to_timedelta(fx.day, "D")).dt.year
TRAIN = ((year <= 2013).values | ALL) & (fx.sensor.isin(["qscat", "ascat"]).values | (not MODERN))
if "dedupe" in sys.argv:                 # a position repeated 3+ days in a row is carried over, not re-observed: keep its first day only
    same = np.r_[False, (fx.seg.values[1:] == fx.seg.values[:-1]) & (np.diff(fx.day.values) == 1) & (np.hypot(np.diff(fx.x.values), np.diff(fx.y.values)) < 0.01)]
    run = np.cumsum(~same); held = pd.Series(run).map(pd.Series(run).value_counts()).values
    TRAIN &= ~(same & (held >= 3))
if WIND:
    from wind import Wind
    wind = Wind(os.path.join(SRC, "..", "..", "raw")); assert wind.ok, "no raw/wind/ncep_*.npz"
    wind.climatology(2013)
    fx[["wx", "wy"]] = wind.at(fx.x.values, fx.y.values, fx.day.values)
NW = 4 if WIND else 0
if HF:
    from fit_forces import centres
    CF = centres(fx[TRAIN][["x", "y"]].values, HF); SIG = 0.8 * HF      # bumps only where training icebergs went
else:
    CF = np.load(f"{SRC}/fit.npz")["CF"]; SIG = 0.8 * H_F
SIGV = np.full(len(CF), SIG)
def coast_dist(P):
    """Distance (km) to the Antarctic coastline, from out/coast.geojson."""
    from pyproj import Transformer
    from shapely.geometry import shape
    from scipy.spatial import cKDTree
    tr = Transformer.from_crs(4326, 3031, always_xy=True); pts = []
    for f in json.load(open(os.path.join(SRC, "..", "coast.geojson")))["features"]:
        g = shape(f["geometry"])
        for p in getattr(g, "geoms", [g]):
            lon, lat = np.asarray(p.exterior.coords).T[:2]
            if lat.max() < -55:
                x, y = tr.transform(lon, lat); pts.append(np.c_[x, y] / 1000)
    return cKDTree(np.concatenate(pts)).query(P)[0]
if COAST:
    from fit_forces import centres
    Cf = centres(fx[(year <= 2013).values][["x", "y"]].values, COAST)
    Cf = Cf[coast_dist(Cf) < COAST_BAND]
    CF = np.concatenate([CF, Cf]); SIGV = np.concatenate([SIGV, np.full(len(Cf), 0.8 * COAST)])
    print(f"coast: {len(Cf)} extra bumps at {COAST:.0f} km within {COAST_BAND:.0f} km of the coast", flush=True)
K = len(CF)
print(f"basis: {K} centres, spacing {HF or H_F:.0f} km -> {2 * K + 4 + NW} terms", flush=True)

def basis():
    from SFI.statefunc import make_basis
    Cj, Sj = jnp.asarray(CF), jnp.asarray(SIGV)
    def terms(x, v):
        phi = jnp.exp(-jnp.sum((x[None, :] - Cj) ** 2, axis=1) / (2 * Sj ** 2)); z = jnp.zeros_like(phi)
        drift = jnp.concatenate([jnp.stack([phi, z]), jnp.stack([z, phi])], axis=1)            # (2, 2K)
        fric = jnp.stack([jnp.concatenate([v, jnp.zeros(2)]), jnp.concatenate([jnp.zeros(2), v])])   # (2, 4): friction matrix
        return drift, fric
    if WIND:
        def f(x, *, v, extras):
            w = extras["wind"]
            drift, fric = terms(x, v)
            wt = jnp.stack([jnp.concatenate([w, jnp.zeros(2)]), jnp.concatenate([jnp.zeros(2), w])])   # (2, 4): wind matrix A
            return jnp.concatenate([drift, fric, wt], axis=1)
        return make_basis(f, dim=2, rank=1, n_features=2 * K + 8, needs_v=True, extras_keys=("wind",), particle_extras=("wind",))
    def f(x, *, v):
        return jnp.concatenate(terms(x, v), axis=1)
    return make_basis(f, dim=2, rank=1, n_features=2 * K + 4, needs_v=True)

from SFI import UnderdampedLangevinInference
t0 = time.time()
print(f"training positions: {TRAIN.sum()} of {len(fx)} moving", flush=True)
inf = UnderdampedLangevinInference(collection(fx[TRAIN], extra_cols={"wind": ["wx", "wy"]} if WIND else None), max_memory_gb=MEM)
inf.compute_diffusion_constant()
if PARAM:
    inf.infer_force(basis())
else:
    inf.infer_force_linear(basis(), preset=PRESET, **({"errors": False} if "noerr" in sys.argv else {}))
if "pastis" in sys.argv:                 # PASTIS (Gerardos & Ronceray 2025): one unit per bump (its x and y drift), friction kept
    SFX = "" if TAG == "_pastis" else TAG      # the published model keeps the untagged names
    np.savez(f"{SRC}/pastis_scorer{SFX}.npz", M=np.asarray(inf.force_scorer.M), G=np.asarray(inf.force_scorer.G), K=K,
             c_full=np.asarray(inf.force_coefficients))          # PASTIS can be rerun (and benchmarked) without refitting
    if hasattr(inf, "save_force_selection"):                    # local SFI only (branch pastis/incremental)
        inf.save_force_selection(f"{SRC}/selection{SFX}")       # rerun with SFI.inference.base.sparsify_saved
    t1 = time.time()
    r = inf.sparsify_force(groups=[[i, K + i] for i in range(K)], protected=list(range(2 * K, 2 * K + 4 + NW)), max_k=60)
    sup = np.asarray(inf.force_support, int)
    full = np.zeros(2 * K + 4 + NW); full[sup] = np.asarray(inf.force_coefficients, float)   # SFI returns the support's coefficients
    kept = sorted({int(i) % K for i in sup if i < 2 * K})
    print(f"PASTIS {time.time() - t1:.0f}s: kept {len(kept)} of {K} bumps", flush=True)
    np.savez(f"{SRC}/pastis_result{SFX}.npz", support=sup, c=full, kept=np.array(kept))
    c = full
else:
    c = np.asarray(inf.force_coefficients, float)
rd = inf.report_dict()
D = np.asarray(rd.get("diffusion_average"), float).reshape(2, 2)
print(f"fit {time.time() - t0:.0f}s, preset {PRESET}; D (km2/day3) {D.round(2).tolist()}; Lambda {np.round(np.asarray(rd.get('Lambda'), float), 2).tolist()}", flush=True)
G = c[2 * K:2 * K + 4].reshape(2, 2)
A = c[2 * K + 4:].reshape(2, 2) if WIND else np.zeros((2, 2))
if WIND:
    ev = np.linalg.eigvals(A)
    print(f"wind matrix A (1/day): {A.round(4).tolist()} -> {100 * np.abs(ev).mean():.2f}%/day of wind speed, turned {np.degrees(np.angle(ev[0])):.0f} deg", flush=True)
print("friction matrix (1/day):", G.round(3).tolist(), "-> memory", (-1 / np.real(np.linalg.eigvals(G))).round(1).tolist(), "days", flush=True)
np.savez(f"{SRC}/fit_ud_{'all' if ALL else 'upto2013'}{TAG}.npz", CF=CF, c=c, D=D, sF=SIGV, A=A)
if ALL:
    sys.exit(0)

from drift_grid import DriftGrid
drift = DriftGrid(CF, SIGV, c[:K], c[K:2 * K])
def force(x, v, w=None):
    f = drift(x) + v @ G.T
    return f if w is None else f + w @ A.T

X = fx[["x", "y"]].values; seg, day = fx.seg.values, fx.day.values
def starts(mask):                      # same starts as spread_experiments.py
    out = []
    for _, g in fx[mask].groupby("seg"):
        d = g.day.values; idx = g.index.values
        for i in range(0, len(g), 45):
            j = np.searchsorted(d, d[i] + DAYS)
            if j < len(g) and d[j] == d[i] + DAYS:
                out.append((idx[i], idx[j]))
    return out
def v0(i, n):                          # mean daily step over up to n earlier days
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(X[j] - X[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)
L = np.linalg.cholesky(2 * D + 1e-9 * np.eye(2)); h = 1.0 / SUB
def score(S, n, seed=1, winds=None):
    """winds: None (no wind term), "known" (the real NCEP wind along each path) or "clim" (monthly mean)."""
    rng = np.random.default_rng(seed); err, d2 = [], []
    for i0, i1 in S:
        x = np.repeat(X[i0][None], NP, 0).astype(float); v = np.repeat(v0(i0, n)[None], NP, 0)
        for k in range(DAYS * SUB):
            w = None if winds is None else (wind.at if winds == "known" else wind.clim_at)(x[:, 0], x[:, 1], np.full(NP, day[i0] + k // SUB))
            v = v + force(x, v, w) * h + np.sqrt(h) * rng.standard_normal(x.shape) @ L.T
            x = x + v * h
        mu, C = x.mean(0), np.cov(x.T) + 1e-6 * np.eye(2); r = X[i1] - mu
        err.append(np.hypot(*r)); d2.append(r @ np.linalg.solve(C, r))
    d2 = np.array(d2); score.last = (np.array(err), d2)
    return dict(err_km=float(np.median(err)), in50=float((d2 <= 1.386).mean()), in90=float((d2 <= 4.605).mean()))
S = starts(year.between(2014, 2017).values)
assert len(S) == 377, len(S)           # identical forecast set to the overdamped screening
res = {}
i0s = np.array([a for a, _ in S])               # per-forecast detail, for eval_runs.py
if WIND:                                        # known winds first (best case), then monthly means (no wind information)
    for mode in ("known", "clim"):
        res[f"underdamped, 4-day start speed, {mode} wind"] = s = score(S, 4, winds=mode)
        print(f"{mode} wind: err {s['err_km']:6.1f}  in50 {s['in50']:.0%}  in90 {s['in90']:.0%}", flush=True)
        np.savez(f"{SRC}/detail_{PRESET}{TAG}_{mode}.npz", err=score.last[0], d2=score.last[1], x0=X[i0s], seg=seg[i0s])
    print(f"underdamped v0 4-day mean: err {s['err_km']:6.1f}  in50 {s['in50']:.0%}  in90 {s['in90']:.0%}", flush=True)   # = monthly-mean wind
else:
    for n in (1, 4):
        res[f"underdamped, start speed = mean of last {n} day(s)"] = s = score(S, n)
        print(f"underdamped v0 {n}-day mean: err {s['err_km']:6.1f}  in50 {s['in50']:.0%}  in90 {s['in90']:.0%}", flush=True)
    np.savez(f"{SRC}/detail_{PRESET}{TAG}.npz", err=score.last[0], d2=score.last[1], x0=X[i0s], seg=seg[i0s])
json.dump(res, open(f"{SRC}/underdamped_sel_{PRESET}{TAG}.json", "w"), indent=1)
