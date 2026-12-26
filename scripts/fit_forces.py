"""Fit an iceberg drift field F(x) and a spreading field D(x) with SFI.

dx = F(x) dt + sqrt(2 D(x)) dW, x in EPSG:3031 km, t in days.
Input: data/iceberg_tracks.csv. Output: out/forces/fit.npz (+ printed summary).
"""
import os, sys, time, zlib
os.environ.setdefault("JAX_ENABLE_X64", "1")      # km-scale positions: keep float64
import numpy as np, pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
import jax.numpy as jnp

SCAT = ["ascat", "qscat", "ers", "nscat", "seawinds", "sass"]   # daily scatterometer fixes only (NIC/USNIC are weekly)
H_F, H_D = 400.0, 700.0             # RBF spacing (km) for the drift and the spreading field
MIN_FIX = 150                        # a centre needs this many fixes within 1.5 spacings
GROUND_KM, GROUND_D = 15.0, 30      # grounded: moved < 15 km in 30 days


def load(path):
    df = pd.read_csv(path)
    df["sensor"] = df.source.str.extract(r"\((\w+)\)$")[0]
    df = df[df.sensor.isin(SCAT) & df.qc_flag.isna()].copy()
    df["day"] = (pd.to_datetime(df.date) - pd.Timestamp("1976-01-01")).dt.days.astype(int)
    x, y = Transformer.from_crs(4326, 3031, always_xy=True).transform(df.lon.values, df.lat.values)
    df["x"], df["y"] = x / 1000.0, y / 1000.0
    df["seg"] = df.name + "/" + df.sensor          # cross-sensor steps are never used: centres differ by sensor
    df = df.sort_values(["seg", "day"]).reset_index(drop=True)
    # grounded: the fix GROUND_D days later (same segment) is within GROUND_KM
    fwd = df[["seg", "day", "x", "y"]].copy(); fwd["day"] -= GROUND_D
    m = pd.merge_asof(df[["seg", "day"]].reset_index().sort_values("day"), fwd.sort_values("day"),
                      on="day", by="seg", direction="forward", tolerance=3).set_index("index").sort_index()
    moved = np.hypot(m.x - df.x, m.y - df.y)
    df["grounded"] = moved < GROUND_KM
    return df


SUBSETS = {   # season by month; periods hold about equal numbers of moving fixes
    "DJF": lambda d: d.dt.month.isin([12, 1, 2]), "MAM": lambda d: d.dt.month.isin([3, 4, 5]),
    "JJA": lambda d: d.dt.month.isin([6, 7, 8]), "SON": lambda d: d.dt.month.isin([9, 10, 11]),
    "1978-2002": lambda d: d.dt.year <= 2002, "2003-2009": lambda d: d.dt.year.between(2003, 2009),
    "2011-2017": lambda d: d.dt.year.between(2011, 2017), "2018-2026": lambda d: d.dt.year >= 2018,
    "upto2017": lambda d: d.dt.year <= 2017,   # time-split validation: train on the past, forecast 2018+
    "modern2017": lambda d: d.dt.year.between(1999, 2017),   # same, QuikSCAT + ASCAT only (see in_subset)
    "upto2013": lambda d: d.dt.year <= 2013,   # model choice: train on 1978-2013, test 2014-2017, keep 2018+ untouched
    "r0413": lambda d: d.dt.year.between(2004, 2013),   # recent decade only
}


def in_subset(df, name):
    t = pd.Timestamp("1976-01-01") + pd.to_timedelta(df.day, "D")
    k = np.logical_and.reduce([SUBSETS[n](t).values for n in name.split("+")])   # "DJF+upto2013" = both
    return k & df.sensor.isin(["qscat", "ascat"]) if name.startswith("modern") else k   # older tracks are smoothed


def is_heldout(name):
    return zlib.crc32(name.encode()) % 5 == 0


def centres(xy, h):
    g = np.arange(-6000, 6000 + h, h)
    C = np.array([(a, b) for a in g for b in g])
    n = np.array([len(i) for i in cKDTree(xy).query_ball_point(C, 1.5 * h)])
    return C[n >= MIN_FIX]


def drift_basis(C, sigma):
    from SFI.statefunc import make_basis
    Cj, K = jnp.asarray(C), len(C)
    def f(x):
        phi = jnp.exp(-jnp.sum((x[None, :] - Cj) ** 2, axis=1) / (2 * sigma**2))
        z = jnp.zeros_like(phi)
        return jnp.concatenate([jnp.stack([phi, z]), jnp.stack([z, phi])], axis=1)   # (2, 2K)
    return make_basis(f, dim=2, rank=1, n_features=2 * K)


def spread_basis(C, sigma):
    from SFI.statefunc import make_basis
    Cj, K = jnp.asarray(C), len(C)
    def f(x):
        psi = jnp.exp(-jnp.sum((x[None, :] - Cj) ** 2, axis=1) / (2 * sigma**2))
        return jnp.eye(2)[:, :, None] * psi[None, None, :]                            # (2, 2, K)
    return make_basis(f, dim=2, rank=2, n_features=K)


def collection(df, piece=120, extra_cols=None, pad=None):
    """Pack tracks into a compact (T, N) array.

    The field is assumed stationary, so absolute dates do not matter.  Each
    segment is cut into pieces of at most `piece` days (one step lost per cut),
    and pieces are stacked end to end in parallel lanes with a masked frame
    between them, so no increment spans two pieces.  Day gaps inside a piece
    stay masked frames.  SFI's cost grows with T x N, so this keeps it about
    the size of the data instead of 50 years x 400 bergs.
    extra_cols {name: [columns]} adds per-fix values as SFI time-series extras of shape (T, N, k).
    pad (T, N): fill up with masked frames and lanes to this shape; SFI compiles once per shape, so equal shapes save minutes.
    """
    from SFI import TrajectoryCollection
    pieces = []
    for _, g in df.groupby("seg"):
        d = g.day.values
        for _, p in g.groupby((d - d[0]) // piece):
            if len(p) >= 3:
                pieces.append(p)
    pieces.sort(key=lambda p: p.day.values[-1] - p.day.values[0], reverse=True)
    if os.environ.get("LANE_SEED"):          # layout test: same data, different lane packing; results should not change
        np.random.default_rng(int(os.environ["LANE_SEED"])).shuffle(pieces)
    span = sum(p.day.values[-1] - p.day.values[0] + 2 for p in pieces)
    lanes = max(1, int(np.ceil(span / (1.5 * piece))))
    cursor = np.zeros(lanes, dtype=int)
    extra_cols = extra_cols or {}
    lane, t, xy, ex = [], [], [], {k: [] for k in extra_cols}
    for p in pieces:
        k = int(np.argmin(cursor))
        tt = cursor[k] + (p.day.values - p.day.values[0])
        lane.append(np.full(len(p), k)); t.append(tt); xy.append(p[["x", "y"]].values)
        for name, cols in extra_cols.items():
            ex[name].append(p[cols].values)
        cursor[k] = tt[-1] + 1 + int(os.environ.get("PACK_GAP", 1))   # PACK_GAP: masked frames between pieces; SFI lags reach 7 frames (one-lane-one-record rule, SFI main 2026-12-12)
    lane, t, xy = np.concatenate(lane), np.concatenate(t), np.concatenate(xy)
    nT, nN = pad or (int(t.max()) + 1, lanes); assert nT > t.max() and nN >= lanes, "pad is smaller than the data"
    X = np.zeros((nT, nN, 2)); mask = np.zeros(X.shape[:2], bool)
    X[t, lane] = xy; mask[t, lane] = True
    assert mask.sum() == len(xy), "two fixes landed on one frame"
    extras = {}
    for name, cols in extra_cols.items():
        from SFI.trajectory.dataset import time_series_extra
        E = np.zeros(X.shape[:2] + (len(cols),)); E[t, lane] = np.concatenate(ex[name])
        extras[name] = time_series_extra(E)
    return TrajectoryCollection.from_arrays(X=X, dt=1.0, mask=mask, **({"extras_local": extras} if extras else {}))


T0 = time.time()


def stage(msg):
    import psutil
    peak = getattr(psutil.Process().memory_info(), "peak_wset", 0) / 2**30   # Windows-only field; 0 elsewhere
    print(f"[{time.time() - T0:7.0f}s, peak {peak:.1f} GB] {msg}", flush=True)


def benchmark(use, CF, CD, fracs=(0.05, 0.1, 0.2)):
    """Time the drift fit on growing slices; fit t = a * n^b; predict the full run."""
    segs = use.seg.drop_duplicates().sample(frac=1.0, random_state=0).values
    n, t = [], []
    for f in fracs:
        part = use[use.seg.isin(segs[: max(1, int(f * len(segs)))])]
        t0 = time.time(); fit(part, CF, CD, spread=False); t.append(time.time() - t0); n.append(len(part))
        stage(f"benchmark {f:.0%}: {n[-1]:,} fixes, {t[-1]:.0f}s")
    b, loga = np.polyfit(np.log(n), np.log(t), 1)
    stage(f"ETA full drift fit: {np.exp(loga) * len(use) ** b / 60:.1f} min (time ~ fixes^{b:.2f})")


def fit(df, CF, CD, spread=True):
    from SFI import OverdampedLangevinInference
    inf = OverdampedLangevinInference(collection(df))
    t0 = time.time()
    # 'legacy-clean': same-frame fit.  The default 'instrument' preset corrects position noise but
    # costs ~features^2 x rows here (> 25 min); scatterometer noise (~4 km) is tiny next to the
    # 240-km basis width, so its correction is negligible for F.  D below is still drift-corrected.
    inf.compute_diffusion_constant(method="WeakNoise")
    inf.infer_force_linear(drift_basis(CF, 0.8 * H_F), preset="legacy-clean")
    inf.compute_force_error()
    t1 = time.time()
    if not spread:
        return inf
    inf.infer_diffusion_linear(spread_basis(CD, 0.8 * H_D))
    print(f"  force fit {t1 - t0:.0f}s, spread fit {time.time() - t1:.0f}s", flush=True)
    return inf


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    df = load(src)
    print(f"{len(df):,} scatterometer fixes, {df.seg.nunique()} segments, {df.name.nunique()} bergs; "
          f"grounded {df.grounded.mean():.1%}", flush=True)
    use = df[~df.grounded]
    holdout = len(sys.argv) > 3 and sys.argv[3] == "holdout"
    if holdout:                                             # validation fit: every 5th berg (stable hash) left out
        use = use[~use.name.map(is_heldout)]
    subset = next((a.split("=", 1)[1] for a in sys.argv[3:] if a.startswith("subset=")), None)
    if subset:                                              # same centres as the full fit, so maps compare cell by cell
        use = use[in_subset(use, subset)]
        z = np.load(os.path.join(out, "fit.npz")); CF, CD = z["CF"], z["CD"]
    else:
        CF, CD = centres(use[["x", "y"]].values, H_F), centres(use[["x", "y"]].values, H_D)
    hf = next((float(a.split("=", 1)[1]) for a in sys.argv[3:] if a.startswith("hf=")), None)
    if hf:                                                  # sharper drift basis (model-choice screening)
        H_F = hf; CF = centres(use[["x", "y"]].values, H_F)
    print(f"drift centres {len(CF)} ({2 * len(CF)} features), spread centres {len(CD)}", flush=True)
    stage(f"drift centres {len(CF)} ({2 * len(CF)} terms), spread centres {len(CD)}")
    if "bench" in sys.argv:
        benchmark(use, CF, CD); sys.exit()
    stage("fitting drift + spreading")
    inf = fit(use, CF, CD)
    stage("fit done")
    rd = inf.report_dict()
    print("D avg (km2/day):", np.round(np.asarray(rd.get("diffusion_average")), 2).tolist())
    print("Lambda (km2):", np.round(np.asarray(rd.get("Lambda")), 2).tolist())
    print("predicted force MSE:", rd.get("force_predicted_MSE"))
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, f"fit_{'holdout_' if holdout else ''}{subset}{'_hf%d' % hf if hf else ''}.npz" if subset else "fit_holdout.npz" if holdout else "fit.npz"), CF=CF, CD=CD,
             cF=np.asarray(inf.force_coefficients), covF=np.asarray(inf.force_coefficients_covariance),
             cD=np.asarray(inf.diffusion_coefficients), sF=0.8 * H_F, sD=0.8 * H_D)
    if subset:
        sys.exit()
    if not holdout:
        df.to_parquet(os.path.join(out, "fixes.parquet"))
    stage("saved; running residual diagnostics")
    issues = inf.diagnose().flag_issues()
    print("diagnostics:", issues if issues else "all residual tests pass")
