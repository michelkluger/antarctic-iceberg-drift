"""One harness for the drift-model experiments: same data, same forecasts, one switch per idea.

Usage: experiments.py OUT_DIR NAME [win=A|B|F] [basis=bumps|polar|profile|none] [hf=400] [kr=250] [m=8] [season=H]
                      [seasons4] [drag] [shalfric] [wind] [isobath] [deepslow=600] [step=15] [preset=model-free] [err] [pastis] [diag] [mem=1]
seasons4: one copy of the drift field per season (Dec-Feb, Mar-May, Jun-Aug, Sep-Nov) via SFI datasets: stays on SFI's fast path.
win A: train <=2013, validate 2014-2017.  B: train <=2009, validate 2010-2013.  F: train <=2017, final test 2018-2026.
Writes OUT_DIR/detail_x_{win}_{NAME}.npz (per-forecast errors, read by eval_runs.py) and OUT_DIR/exp_{win}_{NAME}.npz (the fit).
"""
import os, sys, time, json, logging, warnings
if "f32" not in sys.argv:                    # float64 unless asked: the 2000-term Gram is ill-conditioned (cond ~1e10); fit_forces sets this only after jax is imported
    os.environ.setdefault("JAX_ENABLE_X64", "1")
import numpy as np, pandas as pd, jax.numpy as jnp
logging.basicConfig(format="%(message)s", stream=sys.stdout)
logging.getLogger("SFI.progress").setLevel(logging.INFO)   # "progress: <stage> | chunk i/n | s" lines from our local SFI copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_forces import collection, centres
from bathy import grid_at
_PT = {}
def prog(stage, i, n, every=1):                 # same line format as SFI's progress logs (read by the status line)
    _PT.setdefault(stage, time.time())
    if i % every == 0 or i == n: print(f"progress: {stage} | chunk {i}/{n} | {time.time() - _PT[stage]:.1f}s", flush=True)
_T0 = time.time()
def stage(name): print(f"stage: {name} | t={time.time() - _T0:.0f}s", flush=True)

SRC, NAME = sys.argv[1], sys.argv[2]
A = dict(a.split("=", 1) if "=" in a else (a, "1") for a in sys.argv[3:])
WIN, BASIS = A.get("win", "A"), A.get("basis", "bumps")
def coast_dist(P):                           # km to the coastline (same as eval_runs.py)
    from pyproj import Transformer
    from shapely.geometry import shape
    from scipy.spatial import cKDTree
    tr_ = Transformer.from_crs(4326, 3031, always_xy=True); pts = []
    for f_ in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "coast.geojson")))["features"]:
        g_ = shape(f_["geometry"])
        for p_ in getattr(g_, "geoms", [g_]):
            lo_, la_ = np.asarray(p_.exterior.coords).T[:2]
            if la_.max() < -55:
                x_, y_ = tr_.transform(lo_, la_); pts.append(np.c_[x_, y_] / 1000)
    return cKDTree(np.concatenate(pts)).query(P)[0]
HF, KR, M, H = float(A.get("hf", 400)), float(A.get("kr", 250)), int(A.get("m", 8)), int(A.get("season", 0))
MEMSH = "memsh" in A                          # memsh: push along the velocity of the past ~memtau days, in shallow water only (2x2 matrix x exp(-depth/500 m))
DRAG, SHF, WIND, ISO, PASTIS = ("drag" in A), ("shalfric" in A), ("wind" in A), ("isobath" in A), ("pastis" in A)
ERR, S4, DIAG, SPRO = ("err" in A) or PASTIS, ("seasons4" in A), ("diag" in A), ("sprofile" in A)   # PASTIS needs the error step
ALLENDS, GROUND = ("allends" in A), ("ground" in A)   # allends: score against the real position 30 days on, grounded or not; ground: bergs can ground and break free
RIDGE = float(A.get("ridge", 0)); RABS = "ridgeabs" in A    # ridgeabs: one flat penalty (x median diagonal), so only data-poor bumps shrink                        # ridge on the drift-field coefficients only: c = (G + l diag(G))^-1 M
FINE, BAND = float(A.get("fine", 0)), float(A.get("band", 300))   # extra finer bumps inside the coastal band, where data are dense
ISOEW = ("isoew" in A)                                     # extra depth-contour terms for East Antarctica (0-180E, x > 0): strength east = base + extra
FD = int(A.get("fourierdepth", 0))                      # yearly Fourier modes (cos, sin) on the two depth-contour terms only
EASTSE = A.get("eastseas")                           # eastseas=east|top: that half (x > 0; top = y > 0, a control split) gets its own seasonal strength of the two depth-contour terms, 4 seasons x 2 numbers
assert EASTSE in (None, "east", "top") and (not EASTSE or ("sisobath" in A and "batch" in A)), "eastseas needs sisobath and batch"
half = lambda xp, x: (x[..., 0 if EASTSE == "east" else 1] > 0) * 1.0
DEEPS = A.get("deepseas")                           # deepseas=deep|shal: extra strength of the fixed drift map per season (4 numbers), over 2000 m south of 60S (shal: under 2000 m, a control)
DEEPN = 1 if DEEPS == "shalone" else 4             # shalone: one all-year number instead of four, control for the season
if DEEPN == 1: DEEPS = "shal"
assert DEEPS in (None, "deep", "shal") and (not DEEPS or (BASIS == "fixed" and "batch" in A)), "deepseas needs basis=fixed and batch"
deepf = lambda xp, x: ((grid_at(xp, JGRID if xp is jnp else GRID, "hs", x) >= 2000) == (DEEPS == "deep")) * (xp.sqrt((x ** 2).sum(-1)) < 3333) * 1.0
SISO, WSH = ("sisobath" in A), ("windshallow" in A)     # seasonal factors on the two depth-contour terms; wind x shallow-water factor
STRIDE = int(A["stride"]) if "stride" in A else None    # SFI stride: use every n-th day (tests the daily-sampling limit)
NOISE, DSCALE = A.get("noise", "gauss"), float(A.get("dscale", 1.0))   # forecast noise: gauss or tN (Student t, N dof, same variance)
WMODES = A.get("wmodes", "known").split(",")            # forecast winds: known (real), persist (day-0 wind kept), clim (monthly mean), lead7 (real 7 days, then clim)
assert not WSH or WIND, "windshallow needs wind"
assert not SISO or ISO, "sisobath needs isobath"
# sprofile: seasonal corrections (Mar-May, Jun-Aug, Sep-Nov vs Dec-Feb) on a small ring profile only (radial + along-ring flow vs distance from the pole)
assert not (S4 and H), "use either seasons4 or season=H"
SEASON_OF = lambda d: ((pd.Timestamp("1976-01-01") + pd.to_timedelta(np.asarray(d), "D")).month.values % 12) // 3   # 0 DJF 1 MAM 2 JJA 3 SON
DEEP, STEP, PRESET, MEM = float(A.get("deepslow", 0)), int(A.get("step", 15)), A.get("preset", "model-free"), float(A.get("mem", 1))
TRAIN_END, V0Y, V1Y = {"A": (2013, 2014, 2017), "B": (2009, 2010, 2013), "F": (2017, 2018, 2026), "C": (2017, 1992, 1999), "N": (2017, 2026, 2026), "I": (2009, 2010, 2014), "J": (2014, 2015, 2019), "G": (2019, 2020, 2026), "M": (2019, 2026, 2026), "ALL": (2100, None, None)}[WIN]
if "testyr" in A: V0Y, V1Y = map(int, A["testyr"].split("-"))   # testyr=2000-2009: forecast from other starts with the same fit (calibration on training years)
# C: clean backcast test, trained on 2000-2017   # ALL: deployment fit, no test
DAYS, NP, SUB, OMEGA = int(A.get("days", 30)), int(A.get("np", 300)), 4, 2 * np.pi / 365.25   # np=N: paths per forecast (fewer for quick tuning)   # days=N: forecast horizon
HO = A.get("holdout")                                      # holdout=W:E,W:E (deg E): no training data inside these longitude sectors; test starts only inside them
DRF, THIN = ("drifter" in A), ("thin" in A)                # drifter: NOAA drifter surface-current map as an input (2x2 matrix); thin: where training data are thin the force fades, so the berg keeps its velocity
HTAG = "_ho" if HO else ""
SIZE, ICEF = ("size" in A), ("icefric" in A)        # size: drift map and friction scale with berg size (log length); icefric: friction changes with sea-ice cover
SEED, DSUF = int(A.get("seed", 0)), ("" if int(A.get("days", 30)) == 30 else f"_d{A['days']}")   # seed=N: another noise draw (fit unchanged)
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw")
Bz = np.load(os.path.join(RAW, "bathy", "depth_3031_10km.npz" if A.get("bathy", "etopo") == "etopo" else f"depth_3031_10km_{A['bathy']}.npz")); GRID = {k: Bz[k].astype(np.float64) for k in Bz.files}   # bathy=ibcso: IBCSO v2 grid (bathy_ibcso.py)
JGRID = {k: jnp.asarray(v) for k, v in GRID.items()}

stage("load data")
allfx = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
yr = lambda d: (pd.Timestamp("1976-01-01") + pd.to_timedelta(d, "D")).dt.year.values
keep = ~allfx.grounded.values
if DEEP:                                   # "grounded" (slow) but in water too deep for a giant berg's keel: it is floating
    keep |= grid_at(np, GRID, "h", allfx[["x", "y"]].values) > DEEP
TRAINFROM, BANDED = int(A.get("trainfrom", 2000 if WIN in "CN" else 0)), ("banded" in A)   # trainfrom: first training year (small-data tests); banded: SFI-private joint fit infer()
def insec(lon, ho=HO):                     # inside any held-out sector (longitudes in deg E, sectors may wrap)
    lon = np.asarray(lon, float); m = np.zeros(len(lon), bool)
    for s_ in (ho.split(",") if ho else []):
        w_, e_ = map(float, s_.split(":")); m |= ((lon - w_) % 360) <= ((e_ - w_) % 360)
    return m
assert insec([-100.0, 0.0], "-120:-80").tolist() == [True, False] and insec([175.0, -175.0, 0.0], "170:-170").tolist() == [True, True, False]
HOM = insec(allfx.lon.values)
if SIZE:                                     # one size per track: median NIC length (km), else its family's, else the overall median; s = log(length / median)
    Lk = allfx.length_nm * 1.852; Ls = Lk.groupby(allfx.seg).transform("median"); Lf = Lk.groupby(allfx.family).transform("median")
    L_ = Ls.fillna(Lf).fillna(Lk.median()).values; SZ = np.log(L_ / np.median(L_)); assert np.isfinite(SZ).all()
    print(f"size: median length {np.median(L_):.0f} km; tracks with own size {Ls.notna().groupby(allfx.seg).first().mean():.0%}", flush=True)
if ICEF:                                     # sea-ice concentration of the month (training); forecasts use the start month's map (the future is unknown)
    from seaice import Ice
    ice_f = Ice(RAW); assert ice_f.ok, "no raw/seaice"
    IC = np.nan_to_num(ice_f.at(allfx.x.values, allfx.y.values, allfx.day.values)); assert IC.min() >= 0 and IC.max() <= 1.01, (IC.min(), IC.max())
tr = allfx[keep & (yr(allfx.day) <= TRAIN_END) & (yr(allfx.day) >= TRAINFROM) & ~HOM].copy()
if "cleanfree" in A:                         # cleanfree: the flag looks 30 days ahead, so the end of every stop is labelled free; drop those days from the force fit
    from stopgo.why_stops import spells
    _on = spells(allfx)[0]; print(f"cleanfree: {_on[tr.index.values].mean():.1%} of {len(tr)} training fixes lie inside a stop, dropped", flush=True); tr = tr[~_on[tr.index.values]].copy()
fx = allfx[~allfx.grounded.values].reset_index(drop=True)            # validation starts: the usual moving positions
season = lambda d: np.stack([f((h + 1) * OMEGA * np.asarray(d, float)) for h in range(H) for f in (np.cos, np.sin)], -1)
EX = {}
if H:
    tr[[f"s{j}" for j in range(2 * H)]] = season(tr.day.values); EX["season"] = [f"s{j}" for j in range(2 * H)]
if FD:
    tr[[f"f{j}" for j in range(2 * FD)]] = np.stack([f((h + 1) * OMEGA * tr.day.values) for h in range(FD) for f in (np.cos, np.sin)], -1)
    EX["fourier"] = [f"f{j}" for j in range(2 * FD)]
SE_H, SEHF = int(A.get("seaseast", 0)), float(A.get("sehf", 400))   # seaseast: yearly cycle of an extra drift field, East Antarctica only (centres at x > 0)
FRH, SLH = float(A.get("frloc", 0)), float(A.get("slope", 0))   # frloc: friction that varies in space (bumps x velocity); slope: regional slope-current strength by depth band
NSE = 3 if SE_H else 0                       # MAM, JJA, SON corrections relative to DJF, via SFI's per-season datasets (fast path, like sisobath)
if WIND:
    from wind import Wind
    wind = Wind(RAW, A.get("windsrc", "ncep")); assert wind.ok        # windsrc=era5: ERA5 (fetch_era5.py, 1999+) instead of NCEP
    tr[["wx", "wy"]] = wind.at(tr.x.values, tr.y.values, tr.day.values); EX["wind"] = ["wx", "wy"]
BATCH_ARG = "batch" in A
MTAU, MEMH = float(A.get("memtau", 0)), float(A.get("memh", 0))
HTAU = float(A.get("head", 0))                      # head=N: past heading, the running-mean velocity with an N-day e-folding time, as its own input
assert not HTAU or MTAU, "head needs memtau (shares its velocity diffs)"
assert not SIZE or A.get("starts") == "past", "size needs starts=past (fx = allfx)"
MOBCLS = ("mobcls" in A); MCF = A.get("mobcls") == "fric"   # mobcls=fric: the classes change only friction (4 terms each), not the drift map                        # mobility classes (normal/slow/fast, from the memory velocity vs the local usual) as separate SFI datasets: fast path, no extras
assert not MOBCLS or MTAU, "mobcls needs memtau"
assert not (MOBCLS and MEMH), "mobcls and memh: units order not set up for both"   # memtau: the berg's own past velocity, averaged with an e-folding time of memtau days, as an extra state; memh: its push varies by place (bumps of memh km)
if SIZE: tr["sz"] = SZ[tr.index.values]; EX["size"] = ["sz"]
if ICEF: tr["ic"] = IC[tr.index.values]; EX["ice"] = ["ic"]
SAM = "sam" in A                                  # sam: monthly Southern Annular Mode (NOAA AAO index) scales the drift map and friction; a forecast holds the last complete month
if SAM:
    SAMD = {(int(a_), int(b_)): c_ for a_, b_, c_ in np.loadtxt(os.path.join(RAW, "sam", "aao_noaa.txt"))}
    def samv(d):
        t_ = pd.Timestamp("1976-01-01") + pd.to_timedelta(np.asarray(d, float), "D")
        return np.array([SAMD.get((y_, m_), 0.0) for y_, m_ in zip(t_.year, t_.month)])
    def samprev(d):                              # the month before the start month: complete, so known at the start
        t_ = pd.Timestamp("1976-01-01") + pd.Timedelta(days=float(d)); p_ = t_.replace(day=1) - pd.Timedelta(days=1)
        return SAMD.get((p_.year, p_.month), 0.0)
    tr["sam"] = samv(tr.day.values); EX["sam"] = ["sam"]
ICED = "iced" in A                                # iced: mean sea-ice drift of the month x mean ice cover (OSI-455, NSIDC; training years only) as a push (2x2 matrix)
if ICED:
    from seaice import Ice
    zi_ = np.load(os.path.join(RAW, "icemotion.npz")); ti_ = pd.Timestamp("1976-01-01") + pd.to_timedelta(zi_["day"], "D"); oki_ = (ti_.year >= max(TRAINFROM, 1991)) & (ti_.year <= TRAIN_END); vi_ = zi_["v"]
    icd_ = Ice(RAW); yi_ = icd_.month // 12; okc_ = (yi_ >= max(TRAINFROM, 1979)) & (yi_ <= TRAIN_END); XI, YI = zi_["x"], zi_["y"]; Xg_, Yg_ = np.meshgrid(XI, YI); IVG = np.zeros((12, len(YI), len(XI), 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # cells that never have ice: mean of nothing, set to 0
        for k_ in range(12):
            q_ = np.nan_to_num(np.nanmean(vi_[oki_ & (ti_.month == k_ + 1)].astype(np.float32), 0)); cc_ = np.nan_to_num(np.nanmean(icd_.c[okc_ & (icd_.month % 12 == k_)], 0))
            a_ = np.clip(np.round((Xg_ - icd_.xg[0]) / (icd_.xg[1] - icd_.xg[0])).astype(int), 0, len(icd_.xg) - 1); b_ = np.clip(np.round((Yg_ - icd_.yg[0]) / (icd_.yg[1] - icd_.yg[0])).astype(int), 0, len(icd_.yg) - 1); IVG[k_] = q_ * cc_[b_, a_][..., None]
    MOD_ = (pd.Timestamp("1976-01-01") + pd.to_timedelta(np.arange(0, 22000), "D")).month.values - 1
    def icev(x, d):                              # km/day at positions x (km) and days d, bilinear
        fx_ = np.clip((x[:, 0] - XI[0]) / (XI[1] - XI[0]), 0, len(XI) - 1.001); fy_ = np.clip((x[:, 1] - YI[0]) / (YI[1] - YI[0]), 0, len(YI) - 1.001); i_, j_ = fx_.astype(int), fy_.astype(int); a_, b_ = (fx_ - i_)[:, None], (fy_ - j_)[:, None]; m_ = MOD_[np.asarray(d).astype(int)]
        return (1 - a_) * (1 - b_) * IVG[m_, j_, i_] + a_ * (1 - b_) * IVG[m_, j_, i_ + 1] + (1 - a_) * b_ * IVG[m_, j_ + 1, i_] + a_ * b_ * IVG[m_, j_ + 1, i_ + 1]
    tr[["ivx", "ivy"]] = icev(tr[["x", "y"]].values, tr.day.values); EX["icev"] = ["ivx", "ivy"]
    print(f"ice drift push: {np.mean(np.hypot(tr.ivx, tr.ivy) > 0.1):.0%} of training positions, median there {np.median(np.hypot(tr.ivx, tr.ivy)[np.hypot(tr.ivx, tr.ivy) > 0.1]):.1f} km/day", flush=True)
if MTAU:
    sg_, dd_ = allfx.seg.to_numpy(object), allfx.groupby("seg", sort=False)["day"].diff().values
    vv_ = np.c_[allfx.groupby("seg", sort=False)["x"].diff().values, allfx.groupby("seg", sort=False)["y"].diff().values] / dd_[:, None]
    MA = np.zeros((len(allfx), 2)); fresh = True     # running mean of daily velocity along each track, from past positions only
    stage("memory velocity")
    for k_ in range(len(allfx)):
        if k_ == 0 or sg_[k_] != sg_[k_ - 1]:
            fresh = True; continue
        if fresh:
            MA[k_] = vv_[k_]; fresh = False
        else:
            a_ = np.exp(-dd_[k_] / MTAU); MA[k_] = a_ * MA[k_ - 1] + (1 - a_) * vv_[k_]
    assert np.isfinite(MA).all()
    if not MOBCLS or MEMSH:
        tr[["mx", "my"]] = MA[tr.index.values]; EX["mem"] = ["mx", "my"]
    MFX = MA[~allfx.grounded.values]                  # aligned with fx rows (forecast starts)
    if HTAU:
        HA = np.zeros((len(allfx), 2)); fresh = True
        for k_ in range(len(allfx)):
            if k_ == 0 or sg_[k_] != sg_[k_ - 1]:
                fresh = True; continue
            if fresh:
                HA[k_] = vv_[k_]; fresh = False
            else:
                a_ = np.exp(-dd_[k_] / HTAU); HA[k_] = a_ * HA[k_ - 1] + (1 - a_) * vv_[k_]
        assert np.isfinite(HA).all()
        tr[["hx", "hy"]] = HA[tr.index.values]; EX["head"] = ["hx", "hy"]; HFX = HA[~allfx.grounded.values]
if MOBCLS:                                      # usual memory speed per 100 km cell, from training positions; class by ratio
    CELL = 100.0; sp_ = np.hypot(*MA[tr.index.values].T)
    ck_ = np.floor(tr[["x", "y"]].values / CELL).astype(int)
    LOC = pd.Series(sp_).groupby([ck_[:, 0], ck_[:, 1]]).median().to_dict()
    MED0 = float(np.median(sp_))
    def mclass(x, m):                            # 0 normal, 1 slow, 2 fast
        k = np.floor(x / CELL).astype(int); loc = np.array([LOC.get((a, b), MED0) for a, b in k])
        r = np.hypot(*m.T) / np.maximum(loc, 0.5)
        return np.where(r < 0.7, 1, np.where(r > 1.4, 2, 0))
    tr["mcls"] = mclass(tr[["x", "y"]].values, MA[tr.index.values])
    print("mobility classes (normal, slow, fast):", np.bincount(tr.mcls.values, minlength=3).tolist(), flush=True)

if DRF or THIN:
    from scipy.ndimage import gaussian_filter
    ij = lambda xy: (np.clip(np.round((xy[:, 1] + 5000) / 10).astype(int), 0, 1000), np.clip(np.round((xy[:, 0] + 5000) / 10).astype(int), 0, 1000))
if THIN:                                     # weight 1 where no training fixes within ~100 km, ~0 where plenty (cut 50 fixes, as in the 1992-99 diagnosis)
    cnt_ = np.zeros((1001, 1001)); np.add.at(cnt_, ij(tr[["x", "y"]].values), 1)
    n100 = gaussian_filter(cnt_, 5.0) * np.pi * 100          # smoothed fixes per 10 km cell x cells in a 100 km disc
    TG = {"w": np.exp(-n100 / 50.0)}
    print(f"thin weight: median at training fixes {np.median(grid_at(np, TG, 'w', tr[['x', 'y']].values)):.3f}", flush=True)
if DRF:                                      # drogued NOAA drifters (15 m water), training years only, daily velocity binned and smoothed at ~50 km
    from pyproj import Transformer
    dr_ = pd.read_parquet(os.path.join(RAW, "drifters", "gdp_daily_s50.parquet"))
    dr_ = dr_[dr_.drogue.values & (dr_.time.dt.year.values <= TRAIN_END) & (dr_.time.dt.year.values >= TRAINFROM)].sort_values(["id", "time"])
    xy_ = np.array(Transformer.from_crs(4326, 3031, always_xy=True).transform(dr_.lon.values, dr_.lat.values)).T / 1000
    dd_d = np.diff(dr_.time.values).astype("timedelta64[h]").astype(float) / 24
    same_ = (dr_.id.values[1:] == dr_.id.values[:-1]) & (dd_d == 1)
    vel_, mid_ = (xy_[1:] - xy_[:-1])[same_], ((xy_[1:] + xy_[:-1]) / 2)[same_]
    ok_ = np.hypot(*vel_.T) < 100; vel_, mid_ = vel_[ok_], mid_[ok_]
    nn_ = np.zeros((1001, 1001)); su_ = np.zeros((2, 1001, 1001)); I_ = ij(mid_)
    np.add.at(nn_, I_, 1); np.add.at(su_[0], I_, vel_[:, 0]); np.add.at(su_[1], I_, vel_[:, 1])
    gn_ = gaussian_filter(nn_, 5.0); U_ = np.stack([gaussian_filter(s, 5.0) for s in su_]) / np.maximum(gn_, 1e-12)
    U_ *= (gn_ * np.pi * 100 >= 30)                          # no current where fewer than ~30 drifter-days within ~100 km
    DG = {"x": U_[0], "y": U_[1]}; JDG = {k: jnp.asarray(v) for k, v in DG.items()}
    print(f"drifter current: {len(vel_)} drifter-days to {TRAIN_END}, map covers {(np.abs(U_[0]) > 0).mean():.0%} of the grid, "
          f"median speed {np.median(np.hypot(*U_[:, np.abs(U_[0]) > 0])):.1f} km/day", flush=True)
dcur = lambda xp, x: xp.stack([grid_at(xp, JDG if xp is jnp else DG, k, x) for k in "xy"], -1)
# ---- static vector fields (position only) ------------------------------------------------------------
units = []                                  # (label, feature indices) for PASTIS and reporting
if BASIS == "bumps":
    CF = centres(tr[["x", "y"]].values, HF); SIG = np.full(len(CF), 0.8 * HF)
    if FINE:                                 # same data rule as the coarse bumps (enough fixes nearby), finer spacing, only near the coast
        xy = tr[["x", "y"]].values; CFf = centres(xy[coast_dist(xy) < BAND], FINE); CFf = CFf[coast_dist(CFf) < BAND]
        CF, SIG = np.r_[CF, CFf], np.r_[SIG, np.full(len(CFf), 0.8 * FINE)]
        print(f"fine bumps: {len(CFf)} at {FINE:.0f} km within {BAND:.0f} km of the coast", flush=True)
    K = len(CF)
    units += [(f"bump{i}", [i, K + i]) for i in range(K)]; NB = 2 * K
elif BASIS == "fixed":                      # two-stage: the drift map of a saved bumps fit becomes ONE term; its scale is refit next to friction, depth terms, wind
    z0 = np.load(f"{SRC}/exp_{WIN}_{A['fixfrom']}.npz", allow_pickle=True)
    C0 = z0["CF"]; K0 = len(C0); S0 = np.broadcast_to(np.asarray(z0["SIG"], float), (K0,)); c0 = z0["c"][:2 * K0]
    g_ = -5000.0 + 10.0 * np.arange(1001); P0g = np.stack(np.meshgrid(g_, g_), -1).reshape(-1, 2)
    def _bf(P):
        phi = np.exp(-((P[:, 0, None] - C0[:, 0]) ** 2 + (P[:, 1, None] - C0[:, 1]) ** 2) / (2 * S0 ** 2)); return np.c_[phi @ c0[:K0], phi @ c0[K0:]]
    _fc = f"{SRC}/fixgrid_{WIN}_{A['fixfrom']}.npz"     # the map on the forecast grid takes ~50 s; cached until the fit file changes
    if os.path.exists(_fc) and os.path.getmtime(_fc) > os.path.getmtime(f"{SRC}/exp_{WIN}_{A['fixfrom']}.npz"):
        F0 = np.load(_fc)["F0"]
    else:
        F0 = np.concatenate([_bf(P0g[i:i + 20000]) for i in range(0, len(P0g), 20000)]).reshape(1001, 1001, 2) + (z0["DF0"] if "DF0" in z0.files else 0.0); np.savez(_fc, F0=F0)
    G0 = {"x": F0[..., 0], "y": F0[..., 1]}; JG0 = {k: jnp.asarray(v) for k, v in G0.items()}
    units += [("fixed drift map", [0])]; NB = 1
    print(f"fixed drift map from exp_{WIN}_{A['fixfrom']}.npz ({K0} bumps)", flush=True)
elif BASIS in ("polar", "profile"):
    rr = np.hypot(tr.x.values, tr.y.values)
    RK = np.arange(np.percentile(rr, 0.5) - KR, np.percentile(rr, 99.5) + KR, KR); MM = 0 if BASIS == "profile" else M
    NA = 1 + 2 * MM; NPHI = len(RK) * NA; NB = 2 * NPHI
    for k in range(len(RK)):
        for m in range(MM + 1):
            a = [0] if m == 0 else [2 * m - 1, 2 * m]
            units.append((f"r{RK[k]:.0f}km_m{m}", [k * NA + j for j in a] + [NPHI + k * NA + j for j in a]))
else:
    NB = 0
if ISO:
    units += [("downslope", [NB]), ("along-isobath", [NB + 1])]
JET = "jet" in A                              # jet: along-slope current off East Antarctica, 8 longitude sectors x 5 depths (slope_jet.py); map stage only
if JET:
    units += [(f"jet{i}", [NB + 2 * ISO + i]) for i in range(40)]; _g = -5000.0 + 10.0 * np.arange(1001); _p = np.stack(np.meshgrid(_g, _g), -1).reshape(-1, 2)
    _s = np.stack([grid_at(np, GRID, "gx", _p), grid_at(np, GRID, "gy", _p)], -1); _s /= np.maximum(np.hypot(*_s.T), 1e-9)[:, None]
    _w = 1 / (1 + np.exp(-np.clip(_p[:, 0] / 50, -50, 50))) / (1 + np.exp(np.clip((coast_dist(_p) - 600) / 50, -50, 50)))
    JTG = {"x": (-_s[:, 1] * _w).reshape(1001, 1001), "y": (_s[:, 0] * _w).reshape(1001, 1001)}; JJTG = {k: jnp.asarray(v) for k, v in JTG.items()}; np.savez(f"{SRC}/jetgrid.npz", **JTG)
def jetf(xp, x):                             # (..., 2, 40)
    G_ = JJTG if xp is jnp else JTG; q = xp.log(xp.clip(grid_at(xp, JGRID if xp is jnp else GRID, "hs", x), 1, None)); L_ = xp.arctan2(x[..., 0], x[..., 1])
    w_ = xp.exp(-(L_[..., None] - np.linspace(0, np.pi, 8)) ** 2 / (2 * .35 ** 2)); z_ = xp.exp(-(q[..., None] - np.log([300, 500, 900, 1600, 2800])) ** 2 / (2 * .35 ** 2))
    B_ = (w_[..., :, None] * z_[..., None, :]).reshape(x.shape[:-1] + (40,)); return xp.stack([B_ * grid_at(xp, G_, k, x)[..., None] for k in "xy"], -2)
NF = NB + 2 * ISO + 40 * JET
FIELD_UNITS = list(units)
CE, NE = np.zeros((0, 2)), 0
if SE_H:
    CE = centres(tr[["x", "y"]].values, SEHF); CE = CE[CE[:, 0] > 0]; NE = 2 * len(CE)
    print(f"East seasonal bumps: {len(CE)} at {SEHF:.0f} km, 3 season corrections", flush=True)
CR = centres(tr[["x", "y"]].values, FRH) if FRH else np.zeros((0, 2)); NR = len(CR)
CS = centres(tr[["x", "y"]].values, SLH) if SLH else np.zeros((0, 2)); NS = len(CS)
DB = np.log(np.array([500.0, 1500.0, 3000.0]))          # depth bands (m) for the slope current, Gaussian in log depth
if FRH or SLH:
    print(f"space-varying friction: {NR} bumps at {FRH:.0f} km; slope current: {NS} regions at {SLH:.0f} km x {len(DB)} depth bands", flush=True)
def gbump(xp, x, C, s):
    return xp.exp(-((x[..., 0, None] - C[:, 0]) ** 2 + (x[..., 1, None] - C[:, 1]) ** 2) / (2 * s ** 2))
def locfric(xp, x, v):                       # (..., 2, 4*NR): a 2x2 friction matrix per bump, weighted by the bump
    phi = gbump(xp, x, CR, 0.8 * FRH); vx, vy = v[..., 0, None] * phi, v[..., 1, None] * phi; z = vx * 0
    return xp.stack([xp.concatenate([vx, vy, z, z], -1), xp.concatenate([z, z, vx, vy], -1)], -2)
def slopef(xp, x):                           # (..., 2, 2*NS*3): down-slope and along-isobath push, per region and depth band
    I = iso_fields(xp, x)
    hs = xp.clip(grid_at(xp, JGRID if xp is jnp else GRID, "hs", x), 50, None)
    bands = xp.exp(-(xp.log(hs)[..., None] - DB) ** 2 / (2 * 0.5 ** 2))
    w = (gbump(xp, x, CS, 0.8 * SLH)[..., :, None] * bands[..., None, :]).reshape(x.shape[:-1] + (NS * len(DB),))
    return (I[..., :, :, None] * w[..., None, None, :]).reshape(x.shape[:-1] + (2, 2 * NS * len(DB)))
CM = centres(tr[["x", "y"]].values, MEMH) if MEMH else np.zeros((0, 2)); NM = len(CM)
def memf(xp, x, m):                          # (..., 2, 4*NM): a 2x2 matrix on the memory velocity per bump
    phi = gbump(xp, x, CM, 0.8 * MEMH); mx, my = m[..., 0, None] * phi, m[..., 1, None] * phi; z = mx * 0
    return xp.stack([xp.concatenate([mx, my, z, z], -1), xp.concatenate([z, z, mx, my], -1)], -2)
def ebumps(xp, x):
    X, Y = x[..., 0], x[..., 1]
    phi = xp.exp(-((X[..., None] - CE[:, 0]) ** 2 + (Y[..., None] - CE[:, 1]) ** 2) / (2 * (0.8 * SEHF) ** 2)); z = phi * 0
    return xp.stack([xp.concatenate([phi, z], -1), xp.concatenate([z, phi], -1)], -2)

def fields(xp, x):
    G = JGRID if xp is jnp else GRID
    X, Y = x[..., 0], x[..., 1]; out = []
    if BASIS == "bumps":
        phi = xp.exp(-((X[..., None] - CF[:, 0]) ** 2 + (Y[..., None] - CF[:, 1]) ** 2) / (2 * SIG ** 2)); z = phi * 0
        out.append(xp.stack([xp.concatenate([phi, z], -1), xp.concatenate([z, phi], -1)], -2))
    elif BASIS == "fixed":
        G_ = JG0 if xp is jnp else G0
        out.append(xp.stack([grid_at(xp, G_, "x", x), grid_at(xp, G_, "y", x)], -1)[..., None])
    elif BASIS in ("polar", "profile"):
        r = xp.sqrt(X ** 2 + Y ** 2) + 1e-9; th = xp.arctan2(Y, X)
        g = xp.exp(-(r[..., None] - RK) ** 2 / (2 * KR ** 2))
        ang = xp.stack([xp.ones_like(th)] + [f(m * th) for m in range(1, MM + 1) for f in (xp.cos, xp.sin)], -1)
        phi = (g[..., :, None] * ang[..., None, :]).reshape(g.shape[:-1] + (NPHI,))
        ex, ey = (X / r)[..., None], (Y / r)[..., None]          # radial unit vector; azimuthal = (-ey, ex)
        out.append(xp.stack([xp.concatenate([phi * ex, -phi * ey], -1), xp.concatenate([phi * ey, phi * ex], -1)], -2))
    if ISO:
        out.append(iso_fields(xp, x))
    if JET: out.append(jetf(xp, x))
    return xp.concatenate(out, -1)

def iso_fields(xp, x):                       # slope of the 50 km-smoothed depth (units of 50 m per km): down-slope, along-isobath
    G = JGRID if xp is jnp else GRID
    gx, gy = grid_at(xp, G, "gx", x) / 50, grid_at(xp, G, "gy", x) / 50
    return xp.stack([xp.stack([gx, -gy], -1), xp.stack([gy, gx], -1)], -2)

rr0 = np.hypot(tr.x.values, tr.y.values)
RKP = np.arange(np.percentile(rr0, 0.5) - 250.0, np.percentile(rr0, 99.5) + 250.0, 250.0)
def ring(xp, x):                             # (..., 2, 2*len(RKP)): radial and along-ring flow as smooth functions of distance from the pole
    X, Y = x[..., 0], x[..., 1]; r = xp.sqrt(X ** 2 + Y ** 2) + 1e-9
    g = xp.exp(-(r[..., None] - RKP) ** 2 / (2 * 250.0 ** 2)); ex, ey = (X / r)[..., None], (Y / r)[..., None]
    return xp.stack([xp.concatenate([g * ex, -g * ey], -1), xp.concatenate([g * ey, g * ex], -1)], -2)

def mat(xp, u):                              # (..., 2) -> (..., 2, 4): a free 2x2 matrix acting on u
    z = u * 0
    return xp.stack([xp.concatenate([u, z], -1), xp.concatenate([z, u], -1)], -2)
shallow = lambda xp, x: xp.exp(-xp.clip(grid_at(xp, JGRID if xp is jnp else GRID, "hs", x), 0, None) / float(A.get("shscale", 500)))

def feats(xp, x, v, ex):
    F = fields(xp, x); blocks = [F]
    for j in range(2 * H):
        blocks.append(F * ex["season"][..., j, None, None])
    if S4:                                    # one field per season; the constant block above is dropped below
        blocks = [F * (ex["dataset_index"] % 4 == s) for s in range(4)]
    blocks.append(mat(xp, v))
    if DRAG: blocks.append(mat(xp, v * xp.sqrt((v ** 2).sum(-1, keepdims=True) + 1e-6)))
    if SHF: blocks.append(mat(xp, v * shallow(xp, x)[..., None]))
    if WIND: blocks.append(mat(xp, ex["wind"]))
    if WSH: blocks.append(mat(xp, ex["wind"] * shallow(xp, x)[..., None]))
    if DRF: blocks.append(mat(xp, dcur(xp, x)))
    if SISO:
        I = iso_fields(xp, x); blocks += [I * (ex["dataset_index"] % 4 == s) for s in (1, 2, 3)]
    if FD:
        I = iso_fields(xp, x); blocks += [I * ex["fourier"][..., j, None, None] for j in range(2 * FD)]
    if ISOEW:
        blocks.append(iso_fields(xp, x) * ((x[..., 0] > 0) * 1.0)[..., None, None])
    if EASTSE:
        I = iso_fields(xp, x) * half(xp, x)[..., None, None]; blocks += [I * (ex["dataset_index"] % 4 == s) for s in range(4)]
    if DEEPS:
        F1 = F[..., :1] * deepf(xp, x)[..., None, None]; blocks += [F1 * (ex["dataset_index"] % 4 == s) for s in range(4)] if DEEPN == 4 else [F1]
    if SPRO:
        R = ring(xp, x); blocks += [R * (ex["dataset_index"] % 4 == s) for s in (1, 2, 3)]
    if SE_H:
        E = ebumps(xp, x); blocks += [E * (ex["dataset_index"] % 4 == s) for s in (1, 2, 3)]
    if FRH: blocks.append(locfric(xp, x, v))
    if SLH: blocks.append(slopef(xp, x))
    if MTAU and not MOBCLS: blocks.append(mat(xp, ex["mem"]))
    if MEMH: blocks.append(memf(xp, x, ex["mem"]))
    if MOBCLS:
        for k in (1, 2):
            on = (ex["dataset_index"] // 4 == k) * 1.0
            blocks += ([] if MCF else [F * on]) + [mat(xp, v) * on]
    if HTAU: blocks.append(mat(xp, ex["head"]))
    if SIZE: blocks += [F * ex["size"][..., None], mat(xp, v * ex["size"])]
    if ICEF: blocks.append(mat(xp, v * ex["ice"]))
    if SAM: blocks += [F * ex["sam"][..., None], mat(xp, v * ex["sam"])]
    if ICED: blocks.append(mat(xp, ex["icev"]))
    if MEMSH: blocks.append(mat(xp, ex["mem"] * shallow(xp, x)[..., None]))
    return xp.concatenate(blocks, -1)

NBLK = 4 if S4 else 1 + 2 * H
OFF = NF * NBLK
if S4:
    units = [(f"{'DJF MAM JJA SON'.split()[s]}*{lab}", [NF * s + i for i in idx]) for s in range(4) for lab, idx in FIELD_UNITS]
for h in range(H):
    for lab, idx in FIELD_UNITS:
        units.append((f"season{h + 1}*{lab}", [NF * (1 + 2 * h) + i for i in idx] + [NF * (2 + 2 * h) + i for i in idx]))
PROTECTED = list(range(OFF, OFF + 4)); o = OFF + 4
for flag, lab in ((DRAG, "quadratic drag"), (SHF, "shallow-water friction"), (WIND, "wind"), (WSH, "wind x shallow"), (DRF, "drifter current")):
    if flag:
        units.append((lab, list(range(o, o + 4)))); o += 4
if SISO:
    for s in (1, 2, 3):
        units.append((f"{'DJF MAM JJA SON'.split()[s]} depth-contour change", list(range(o, o + 2)))); o += 2
FD_OFF = o
for j in range(2 * FD):
    units.append((f"depth-contour x {'cos sin'.split()[j % 2]}{j // 2 + 1}(year)", list(range(o, o + 2)))); o += 2
EW_OFF = o
if ISOEW:
    units.append(("East Antarctica depth-contour extra", list(range(o, o + 2)))); o += 2
ESE_OFF = o
if EASTSE:
    for s in range(4):
        units.append((f"{EASTSE} {'DJF MAM JJA SON'.split()[s]} depth-contour extra", list(range(o, o + 2)))); o += 2
DS_OFF = o
if DEEPS:
    for s in range(DEEPN):
        units.append((f"{DEEPS} {'DJF MAM JJA SON'.split()[s]} drift map extra", [o])); o += 1
NPR = 2 * len(RKP)
if SPRO:
    for s in (1, 2, 3):
        units.append((f"{'DJF MAM JJA SON'.split()[s]} ring correction", list(range(o, o + NPR)))); o += NPR
SE_OFF = o
for s in range(1, NSE + 1):
    units.append((f"East {'DJF MAM JJA SON'.split()[s]} drift correction", list(range(o, o + NE)))); o += NE
FR_OFF = o
if FRH: units.append(("space-varying friction", list(range(o, o + 4 * NR)))); o += 4 * NR
SL_OFF = o
if SLH: units.append(("regional slope current", list(range(o, o + 2 * NS * len(DB))))); o += 2 * NS * len(DB)
MEM_OFF = o
if MTAU and not MOBCLS: units.append(("memory velocity", list(range(o, o + 4)))); o += 4
CL_OFF = o
if MOBCLS:
    for k in ("slow", "fast"):
        if not MCF: units.append((f"{k} bergs: drift correction", list(range(o, o + NF)))); o += NF
        units.append((f"{k} bergs: friction correction", list(range(o, o + 4)))); o += 4
MH_OFF = o
if MEMH: units.append(("memory velocity by place", list(range(o, o + 4 * NM)))); o += 4 * NM
HD_OFF = o
if HTAU: units.append(("past heading", list(range(o, o + 4)))); o += 4
SZ_OFF = o
if SIZE: units += [("size x drift map", list(range(o, o + NF))), ("size x friction", list(range(o + NF, o + NF + 4)))]; o += NF + 4 if SIZE else 0
IF_OFF = o
if ICEF: units.append(("sea ice x friction", list(range(o, o + 4)))); o += 4
SAM_OFF = o
if SAM: units += [("SAM x drift map", list(range(o, o + NF))), ("SAM x friction", list(range(o + NF, o + NF + 4)))]; o += NF + 4
IV_OFF = o
if ICED: units.append(("sea-ice drift", list(range(o, o + 4)))); o += 4
MS_OFF = o
if MEMSH: units.append(("recent velocity x shallow", list(range(o, o + 4)))); o += 4
NT = o
print(f"[{WIN}] {NAME}: basis {BASIS}, {NT} terms ({NF} field x {NBLK} season blocks + {NT - OFF} velocity/wind); "
      f"training {len(tr)} positions to {TRAIN_END}", flush=True)

import inspect
from SFI.statefunc import make_basis
from SFI import UnderdampedLangevinInference
keys = tuple(EX)
if keys or S4 or SPRO or SISO or SE_H or MOBCLS:
    basis = make_basis(lambda x, *, v, extras: feats(jnp, x, v, extras), dim=2, rank=1, n_features=NT, needs_v=True,
                       extras_keys=keys + (("dataset_index",) if S4 or SPRO or SISO or SE_H or MOBCLS else ()), particle_extras=keys or None)
else:
    basis = make_basis(lambda x, *, v: feats(jnp, x, v, {}), dim=2, rank=1, n_features=NT, needs_v=True)
REUSE = A.get("reuse")                       # reuse=NAME: take coefficients from exp_{WIN}_{NAME}.npz (same layout flags), no refit: rescore only
def samesize(parts):                          # one shape for all groups: SFI builds its program once per shape (fit 198 -> 52 s, same coefficients to 2e-12)
    cs = [collection(p, extra_cols=EX or None) for p in parts]; pad = tuple(int(q) for q in np.max([ds.X.shape[:2] for c_ in cs for ds in c_.datasets], 0))
    return [collection(p, extra_cols=EX or None, pad=pad) for p in parts]
if not REUSE:
    stage("SFI fit"); t0 = time.time()
    if MOBCLS:                                    # dataset index = 4 * class + season
        sidx = SEASON_OF(tr.day.values) if (S4 or SPRO or SISO or SE_H) else np.zeros(len(tr), int)
        cs = samesize([tr[(sidx == s) & (tr.mcls.values == k)] for k in range(3) for s in range(4)])
        coll = cs[0].concat(cs[1:])
    elif S4 or SPRO or SISO or SE_H:
        sidx = SEASON_OF(tr.day.values); cs = samesize([tr[sidx == s] for s in range(4)])
        coll = cs[0].concat(cs[1:])
    else:
        coll = collection(tr, extra_cols=EX or None)
    inf = UnderdampedLangevinInference(coll, max_memory_gb=MEM)
    inf.compute_diffusion_constant()
    if BANDED:
        assert all(ds.X.shape[1] == 1 for ds in coll.datasets), "infer(): give each independent track its own dataset (N=1); lanes with tracks laid end to end are wrong here"
        inf.infer(basis, D="constant", Lambda="fit")
    else:
        inf.infer_force_linear(basis, preset=PRESET, **({} if ERR or "errors" not in inspect.signature(inf.infer_force_linear).parameters else {"errors": False}), **({"stride": STRIDE} if STRIDE else {}))   # errors=False: our local copy only (skips error bars); upstream SFI has no such option
    c = np.asarray(inf.force_coefficients, float); se = np.full(NT, np.nan)
    if ERR:
        inf.compute_force_error(); se = np.asarray(inf.force_coefficients_stderr, float).reshape(-1)
    if "onlynew" in A:                           # onlynew=NAME: keep the coefficients and D of a saved fit; solve only for the terms added after them
        zo_ = np.load(f"{SRC}/exp_{WIN}_{A['onlynew']}.npz", allow_pickle=True); co_ = zo_["c"].astype(float); no_ = len(co_); Gn_, Mn_ = np.asarray(inf.force_G_full, float), np.asarray(inf.force_moments, float).reshape(-1)
        assert no_ < NT and Gn_.shape == (NT, NT); D_ONLY = zo_["D"].astype(float); print(f"refit of all: new terms {c[no_:].round(4).tolist()}; largest change of an old term {np.abs(c[:no_] - co_).max():.3f}", flush=True)
        np.savez(f"{SRC}/exp_{WIN}_{NAME}_all.npz", c=c, se=se, D=np.asarray(inf.diffusion_average, float).reshape(2, 2))   # the joint refit, for reuse=
        c = np.r_[co_, np.linalg.solve(Gn_[no_:, no_:], Mn_[no_:] - Gn_[no_:, :no_] @ co_)]; print(f"only the new terms: {c[no_:].round(4).tolist()}", flush=True)
    if "dumpg" in A: np.savez(f"{SRC}/GMV_{WIN}.npz", G=np.asarray(inf.force_G_full, float), M=np.asarray(inf.force_moments, float).reshape(-1), c=c, units=np.array([u[0] for u in units]), idx=np.array([",".join(map(str, u[1])) for u in units]), OFF=OFF)   # dumpg: the solved system, for knobs.py
    if RIDGE: stage("ridge solve")
    if RIDGE:                                    # bumps with little data get huge opposite coefficients that cancel only where data exists
        Gm_, Mm_ = np.asarray(inf.force_G_full, float), np.asarray(inf.force_moments, float).reshape(-1)
        assert Gm_.shape == (NT, NT) and Mm_.shape == (NT,), (Gm_.shape, Mm_.shape)
        if "dump" in A: np.savez(f"{SRC}/GM_{WIN}.npz", G=Gm_, M=Mm_, OFF=OFF, NT=NT, CF=CF, SIG=SIG, D0=np.array(blk0_ := OFF + 4 * (1 + DRAG + SHF + WIND + WSH)), U=np.stack([DG["x"], DG["y"]], -1), xy=tr[["x", "y"]].values)
        pen = np.zeros(NT); pen[:OFF] = RIDGE * (np.median(np.diag(Gm_)[:OFF]) if RABS else np.diag(Gm_)[:OFF])
        for a_, b_ in ((FR_OFF, 4 * NR), (SL_OFF, 2 * NS * len(DB)), (MH_OFF, 4 * NM)) + (((CL_OFF, NF), (CL_OFF + NF + 4, NF)) if MOBCLS and not MCF else ()):     # same relative penalty on the new terms, scaled to their own size
            if b_: pen[a_:a_ + b_] = RIDGE * np.median(np.diag(Gm_)[a_:a_ + b_])
        if JET: pen[NF - 40:NF] = RIDGE * np.median(np.diag(Gm_)[NF - 40:NF])
        if SE_H: pen[SE_OFF:SE_OFF + NSE * NE] = RIDGE * (np.median(np.diag(Gm_)[:OFF]) if RABS else np.diag(Gm_)[SE_OFF:SE_OFF + NSE * NE])
        c_ols = c; c = np.linalg.solve(Gm_ + np.diag(pen), Mm_)
        print(f"ridge {RIDGE}: check OLS reproduces SFI {np.abs(np.linalg.solve(Gm_, Mm_) - c_ols).max() / np.abs(c_ols).max():.1e}; "
              f"field coef rms {np.sqrt((c_ols[:OFF] ** 2).mean()):.2f} -> {np.sqrt((c[:OFF] ** 2).mean()):.2f}", flush=True)
    c_full = c.copy()                            # significance is read from the full fit: z = coefficient / standard error
    kept = None
    if PASTIS:
        inf.sparsify_force(groups=[u[1] for u in units], protected=PROTECTED, max_k=len(units))
        sup = np.asarray(inf.force_support, int); full = np.zeros(NT); full[sup] = np.asarray(inf.force_coefficients, float); c = full
        kept = [lab for lab, idx in units if set(idx) & set(sup.tolist())]
        print(f"PASTIS kept {len(kept)} of {len(units)} units: {kept}", flush=True)
    if DIAG:
        dg = inf.diagnose(); dg.print_summary()
        try:
            print("flags:", dg.flag_issues(alpha=0.01), flush=True)
        except Exception as e:
            print("flag_issues failed:", e, flush=True)
    rd = inf.report_dict(); D = np.asarray(rd.get("diffusion_average"), float).reshape(2, 2)
    if "onlynew" in A: D = D_ONLY
    Gm = c[OFF:OFF + 4].reshape(2, 2); mem_days = (-1 / np.real(np.linalg.eigvals(Gm))).round(1).tolist()
    fit_s = time.time() - t0
else:
    z_ = np.load(f"{SRC}/exp_{WIN}_{REUSE}.npz", allow_pickle=True)
    assert len(z_["c"]) == NT and (BASIS != "bumps" or np.allclose(z_["CF"], CF)), "reuse: these flags do not rebuild the saved basis"
    c, se, D = z_["c"].astype(float), z_["se"].astype(float), z_["D"].astype(float)
    c_full, kept, fit_s = c.copy(), None, 0.0
    rd = {"Lambda": np.full(4, np.nan)}      # not stored in the exp file
    Gm = c[OFF:OFF + 4].reshape(2, 2); mem_days = (-1 / np.real(np.linalg.eigvals(Gm))).round(1).tolist()
    print(f"reuse: coefficients from exp_{WIN}_{REUSE}.npz (no refit)", flush=True)
print(f"fit {fit_s:.0f}s; D {np.diag(D).round(1).tolist()}; Lambda {np.round(np.diag(np.asarray(rd.get('Lambda'), float).reshape(2, 2)), 1).tolist()}; "
      f"memory {mem_days} days", flush=True)
if ERR or PASTIS:                            # interpretable units: size and significance
    for lab, idx in units:
        if not (BASIS == "bumps" and lab.startswith(("bump", "season"))):
            z = c_full[idx] / se[idx]
            sel = "" if not PASTIS else ("kept   " if lab in (kept or []) else "dropped")
            print(f"  {lab:28s} {sel} |z| max {np.nanmax(np.abs(z)):6.1f}  coef {np.round(c_full[idx][:4], 4).tolist()}", flush=True)
blk = [o2 for o2 in range(OFF + 4, NT, 4)]
mats = {lab: c[i:i + 4].reshape(2, 2) for (lab, _), i in zip([u for u in units if u[0] in ("quadratic drag", "shallow-water friction", "wind", "wind x shallow", "drifter current")], blk)}
SISO_OFF = OFF + 4 * (1 + DRAG + SHF + WIND + WSH + DRF)
np.savez(f"{SRC}/exp_{WIN}_{NAME}.npz", c=c, se=se, D=D, NF=NF, H=H, SISO=SISO, SISO_OFF=SISO_OFF, RIDGE=RIDGE, units=np.array([u[0] for u in units]), kept=np.array(kept or []),
         CF=CF if BASIS == "bumps" else np.zeros((0, 2)), SIG=SIG if BASIS == "bumps" else 0.0, ISO=ISO, SHF=SHF, WIND=WIND, DRAG=DRAG)
if WIN == "ALL" or "fitonly" in A:
    sys.exit(0)

# ---- forecasts -------------------------------------------------------------------------------------------
N1, X0, DX = 1001, -5000.0, 10.0
g = X0 + DX * np.arange(N1); P = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
stage("force grids")
FG = []                                      # one force grid per season block: F_b(x) = fields(x) @ c_b
for b in range(NBLK):
    prog("force grids", b, NBLK)
    cb = c[b * NF:(b + 1) * NF]
    Fb = np.concatenate([fields(np, P[i:i + 20000]) @ cb for i in range(0, len(P), 20000)]).reshape(N1, N1, 2) if NF else np.zeros((N1, N1, 2))
    FG.append({"x": Fb[..., 0], "y": Fb[..., 1]})
FGC = {}
if MOBCLS and not MCF:                       # drift corrections of the slow and fast classes on the forecast grid
    for kk, o_ in ((1, CL_OFF), (2, CL_OFF + NF + 4)):
        Fk = np.concatenate([fields(np, P[i:i + 20000]) @ c[o_:o_ + NF] for i in range(0, len(P), 20000)]).reshape(N1, N1, 2)
        FGC[kk] = {"x": Fk[..., 0], "y": Fk[..., 1]}
PAST = A.get("starts") == "past"            # starts=past: every start in the test years, grounded or not (the old rule picked starts by the NEXT 30 days)
assert not PAST or ALLENDS, "starts=past needs allends"
if PAST:
    fx = allfx
    if MTAU: MFX = MA
    if HTAU: HFX = HA
_b = fx[["seg", "day", "x", "y"]].copy(); _b["day"] += 30     # stuck by the past only: moved < 15 km since the fix 30-33 days earlier
_m = pd.merge_asof(fx[["seg", "day"]].reset_index().sort_values("day"), _b.sort_values("day"), on="day", by="seg",
                   direction="backward", tolerance=3).set_index("index").sort_index()
GPAST = (np.hypot(_m.x.values - fx.x.values, _m.y.values - fx.y.values) < 15.0)   # no fix 30 days back: False
Xv = fx[["x", "y"]].values; seg, day = fx.seg.to_numpy(object), fx.day.values; yv = yr(fx.day)
def force(x, v, t, w, m=None, hd=None, sz=None, ic=None, sm=None):
    s = np.eye(4)[SEASON_OF([int(t)])[0]] if S4 else (np.r_[1.0, season(t)] if H else [1.0])
    f = sum(s[b] * np.stack([grid_at(np, FG[b], "x", x), grid_at(np, FG[b], "y", x)], -1) for b in range(NBLK) if s[b]) + v @ Gm.T
    if DRAG: f = f + (v * np.sqrt((v ** 2).sum(-1, keepdims=True) + 1e-6)) @ mats["quadratic drag"].T
    if SHF: f = f + (v * shallow(np, x)[:, None]) @ mats["shallow-water friction"].T
    if WIND: f = f + w @ mats["wind"].T
    if WSH: f = f + (w * shallow(np, x)[:, None]) @ mats["wind x shallow"].T
    if DRF: f = f + dcur(np, x) @ mats["drifter current"].T
    if SISO:
        s = SEASON_OF([int(t)])[0]
        if s: f = f + iso_fields(np, x) @ c[SISO_OFF + 2 * (s - 1):SISO_OFF + 2 * s]
    if FD:
        hm = np.array([fn((h + 1) * OMEGA * t) for h in range(FD) for fn in (np.cos, np.sin)])
        f = f + iso_fields(np, x) @ sum(hm[j] * c[FD_OFF + 2 * j:FD_OFF + 2 * j + 2] for j in range(2 * FD))
    if ISOEW:
        f = f + (iso_fields(np, x) * (x[:, 0] > 0)[:, None, None]) @ c[EW_OFF:EW_OFF + 2]
    if SPRO:
        s = SEASON_OF([int(t)])[0]
        if s: f = f + np.einsum("nij,j->ni", ring(np, x), c[SE_OFF - 3 * NPR + (s - 1) * NPR:SE_OFF - 3 * NPR + s * NPR])
    if SE_H:
        s = SEASON_OF([int(t)])[0]
        if s: f = f + np.einsum("nij,j->ni", ebumps(np, x), c[SE_OFF + (s - 1) * NE:SE_OFF + s * NE])
    if FRH: f = f + np.einsum("nij,j->ni", locfric(np, x, v), c[FR_OFF:FR_OFF + 4 * NR])
    if SLH: f = f + np.einsum("nij,j->ni", slopef(np, x), c[SL_OFF:SL_OFF + 2 * NS * len(DB)])
    if MTAU and not MOBCLS: f = f + m @ c[MEM_OFF:MEM_OFF + 4].reshape(2, 2).T
    if MOBCLS:
        k = mclass(x, m)
        NFc = 0 if MCF else NF
        for kk, o_ in ((1, CL_OFF), (2, CL_OFF + NFc + 4)):
            sel = k == kk
            if sel.any():
                if not MCF: f[sel] = f[sel] + np.stack([grid_at(np, FGC[kk], "x", x[sel]), grid_at(np, FGC[kk], "y", x[sel])], -1)
                f[sel] = f[sel] + v[sel] @ c[o_ + NFc:o_ + NFc + 4].reshape(2, 2).T
    if MEMH: f = f + np.einsum("nij,j->ni", memf(np, x, m), c[MH_OFF:MH_OFF + 4 * NM])
    if HTAU: f = f + hd @ c[HD_OFF:HD_OFF + 4].reshape(2, 2).T
    if SIZE: f = f + sz[:, None] * (fields(np, x) @ c[SZ_OFF:SZ_OFF + NF] + v @ c[SZ_OFF + NF:SZ_OFF + NF + 4].reshape(2, 2).T)
    if ICEF: f = f + (v * ic[:, None]) @ c[IF_OFF:IF_OFF + 4].reshape(2, 2).T
    if SAM: f = f + sm * (fields(np, x) @ c[SAM_OFF:SAM_OFF + NF] + v @ c[SAM_OFF + NF:SAM_OFF + NF + 4].reshape(2, 2).T)
    if THIN: f = f * (1 - grid_at(np, TG, "w", x))[:, None]    # no data nearby: no learned push or friction, the berg coasts on its own velocity
    return f
S = []
for _, gg in fx[(yv >= V0Y) & (yv <= V1Y)].groupby("seg"):
    d, idx = gg.day.values, gg.index.values
    for i in range(0, len(gg), STEP):
        j = np.searchsorted(d, d[i] + DAYS)
        if j < len(gg) and d[j] == d[i] + DAYS:
            S.append((idx[i], idx[j]))
if ALLENDS:                                  # same starts (moving bergs); the end may be a grounded position
    end = {(s_, d_): k_ for k_, (s_, d_) in enumerate(zip(allfx.seg.to_numpy(object), allfx.day.values))}
    S = [(a, end[(seg[a], day[a] + DAYS)]) for _, gg in fx[(yv >= V0Y) & (yv <= V1Y)].groupby("seg") for a in gg.index.values[::STEP]
         if (seg[a], day[a] + DAYS) in end]
    XE = allfx[["x", "y"]].values[[b for _, b in S]]
    print(f"all-ends test set: {len(S)} forecasts, {allfx.grounded.values[[b for _, b in S]].mean():.0%} end grounded", flush=True)
else:
    XE = Xv[[b for _, b in S]]
if HO:                                       # spatial holdout: score only starts inside the held-out sectors
    ks_ = [k for k, (a, _) in enumerate(S) if insec([fx.lon.values[a]])[0]]
    S, XE = [S[k] for k in ks_], XE[ks_]; print(f"holdout {HO}: {len(S)} test starts inside the held-out sectors", flush=True)
if GROUND:                                   # daily chances to ground / break free by smoothed depth, from training years only
    E_G = [200, 400, 600, 1000, 2000]
    hsA = grid_at(np, GRID, "hs", allfx[["x", "y"]].values); bA = np.digitize(hsA, E_G)
    nx_ = (allfx.seg.to_numpy(object)[1:] == allfx.seg.to_numpy(object)[:-1]) & (np.diff(allfx.day.values) == 1) & (yr(allfx.day)[:-1] <= TRAIN_END) & (yr(allfx.day)[:-1] >= TRAINFROM) & ~HOM[:-1]
    g0_, g1_, b0_ = allfx.grounded.values[:-1][nx_], allfx.grounded.values[1:][nx_], bA[:-1][nx_]
    STOPS = "stops" in A                      # stops: entries and exits measured on the same real stops (stopgo/why_stops.py); without it exits of new stops use the rate of bergs already still for 30 days
    if STOPS:
        assert "relseason" in A and "relreal" in A, "stops needs relseason and relreal"
        from stopgo.why_stops import spells
        on_, beg_ = spells(allfx)
        MINSTOP = int(A.get("minstop", 1))    # minstop=10: shorter recorded stops are loops of drifting bergs (stopgo/false_stops.py) and count as free; simulated stops last at least as long
        if MINSTOP > 1:
            k_ = np.flatnonzero(on_); len_ = pd.Series(allfx.day.values[k_]).groupby([allfx.seg.to_numpy(object)[k_], beg_[k_]]).transform("max").values - beg_[k_] + 1
            sh_ = k_[len_ < MINSTOP]; on_[sh_] = False; beg_[sh_] = np.nan; print(f"minstop: {len(sh_)} of {len(k_)} stopped days are in stops under {MINSTOP} days, now free", flush=True)
        same_ = on_[1:] & on_[:-1] & (beg_[1:] == beg_[:-1])
        g0_, g1_ = same_[nx_], on_[1:][nx_]
        a0_ = (allfx.day.values - beg_)[:-1][nx_]; yng_ = on_[:-1][nx_] & (a0_ < 60) & (a0_ >= MINSTOP - 1)
    PASTMOVE = "pastmove" in A                # pastmove: entries and exits of stops also by the net distance covered in the past 30 days, a state each path carries
    assert not PASTMOVE or STOPS, "pastmove needs stops"
    E_PM = [15, 30, 60, 120]
    PGM = [float(q_) for q_ in A["pgm"].split(",")] if "pgm" in A else None   # pgm=a,b: multiplier on the daily stop chance under / over 600 m, set on training starts
    LEAVE15 = "leave15" in A                  # leave15: a released path cannot stop again within 15 km of its last stop, as recorded stops are counted
    assert not LEAVE15 or PASTMOVE, "leave15 needs pastmove"
    PG = np.array([((~g0_) & g1_ & (b0_ == q)).sum() / max(((~g0_) & (b0_ == q)).sum(), 1) for q in range(6)])
    PF = np.array([(g0_ & (~g1_) & (b0_ == q)).sum() / max((g0_ & (b0_ == q)).sum(), 1) for q in range(6)])
    print("ground/day", PG.round(4).tolist(), "free/day", PF.round(4).tolist(), flush=True)
HDUR, E_AGE = "hdur" in A, [60, 180, 365]      # hdur: break-free hazard by stuck age (days)
HCURE = "hcure" in A                            # hcure: a share of the bergs stuck at the start never leave (by depth); the rest free at a constant rate
V4 = "v4" in A                                  # v4: stuck-start chance also by the last 4 days' speed (<1, 1-3, >3 km/day)
STUCK0, TWO = "stuck0" in A, "twostate" in A   # twostate: start stuck with P0(past 30-day move, depth); break free by depth x sea ice (last month)
assert not STUCK0 or (GROUND and PAST), "stuck0 needs ground and starts=past"
GV = GROUND and ("groundv" in A)                  # slow bergs ground more often: daily ground chance by depth and recent speed
if GV:
    E_V = [1, 2, 4, 8]                            # km/day
    gs_ = allfx.groupby("seg")
    spd = np.hypot(gs_["x"].diff(4).values, gs_["y"].diff(4).values) / gs_["day"].diff(4).values
    spd1 = np.hypot(gs_["x"].diff(1).values, gs_["y"].diff(1).values) / gs_["day"].diff(1).values
    spd = np.nan_to_num(np.where(np.isfinite(spd), spd, spd1), nan=5.0)
    s0_ = np.digitize(spd, E_V)[:-1][nx_]
    def _pg(q, s):
        m_ = (~g0_) & (b0_ == q) & (s0_ == s)
        return (m_ & g1_).sum() / m_.sum() if m_.sum() >= 50 else PG[q]   # too few days in a cell: depth-only chance
    PGV = np.array([[_pg(q, s) for s in range(len(E_V) + 1)] for q in range(6)])
    GV4 = "gv4" in A                              # gv4: look the chance up with the path's own net speed over the last 4 days, as it was measured (without it: the speed at that instant)
    DX4 = np.stack([gs_["x"].diff(4).values, gs_["y"].diff(4).values], -1) / gs_["day"].diff(4).values[:, None]; DX1 = np.stack([gs_["x"].diff(1).values, gs_["y"].diff(1).values], -1) / gs_["day"].diff(1).values[:, None]
    DX4 = np.nan_to_num(np.where(np.isfinite(DX4), DX4, DX1))   # km/day before the start; no past: 0
    print("ground/day by depth x speed", PGV.round(4).tolist(), flush=True)
assert not TWO or (GV and PAST), "twostate needs ground groundv starts=past"
if TWO:                                       # all rates from training years; the start state uses only the past
    from seaice import Ice
    ice = Ice(RAW); assert ice.ok, "no raw/seaice"; ice.clim = np.stack([np.nanmean(ice.c[(ice.month % 12 == k) & (ice.month // 12 <= TRAIN_END)], 0) for k in range(12)])
    E_D30, E_I = [5, 15, 30, 60], [0.15, 0.7]
    _b2 = allfx[["seg", "day", "x", "y"]].copy(); _b2["day"] += 30
    _m2 = pd.merge_asof(allfx[["seg", "day"]].reset_index().sort_values("day"), _b2.sort_values("day"), on="day", by="seg",
                        direction="backward", tolerance=3).set_index("index").sort_index()
    d30A = np.hypot(_m2.x.values - allfx.x.values, _m2.y.values - allfx.y.values)         # NaN: no fix 30 days back
    kA = np.where(np.isfinite(d30A), np.digitize(np.nan_to_num(d30A), E_D30), len(E_D30) + 1) * 6 + bA   # 6 move bins (last: unknown) x 6 depth bins
    trn = (yr(allfx.day) <= TRAIN_END) & (yr(allfx.day) >= TRAINFROM) & ~HOM; gl = allfx.grounded.values
    dep_only = np.array([gl[trn & (bA == q)].mean() for q in range(6)])
    P0 = np.array([gl[trn & (kA == k)].mean() if (trn & (kA == k)).sum() >= 30 else dep_only[k % 6] for k in range(36)])
    iceA = ice.at(allfx.x.values, allfx.y.values, allfx.day.values - 30)                     # last month's ice: known at the start
    i0_ = np.digitize(iceA, E_I)[:-1][nx_]
    def _pf(q, s):
        m_ = g0_ & (b0_ == q) & (i0_ == s)
        return (m_ & ~g1_).sum() / m_.sum() if m_.sum() >= 50 else PF[q]
    PFI = np.array([[_pf(q, s) for s in range(3)] for q in range(6)])
    if "h30" in A:                            # rates from real 30-day outcomes, only where the fix 30 days on exists (missing ones no longer count as "moved")
        _f2 = allfx[["seg", "day", "x", "y"]].copy(); _f2["day"] -= 30
        _n2 = pd.merge_asof(allfx[["seg", "day"]].reset_index().sort_values("day"), _f2.sort_values("day"), on="day", by="seg",
                            direction="forward", tolerance=3).set_index("index").sort_index()
        fwd = np.hypot(_n2.x.values - allfx.x.values, _n2.y.values - allfx.y.values); known = trn & np.isfinite(fwd); still = fwd < 15.0
        P0 = np.array([still[known & (kA == k)].mean() if (known & (kA == k)).sum() >= 30 else still[known & (bA == k % 6)].mean() for k in range(36)])
        ps = known & (np.nan_to_num(d30A, nan=1e9) < 15.0); ibA = np.digitize(iceA, E_I)    # stuck by the past: chance still stuck 30 days on -> daily hazard
        def _h(q, s):
            m_ = ps & (bA == q) & (ibA == s); m_ = m_ if m_.sum() >= 30 else ps & (bA == q)
            return 1 - np.clip(still[m_].mean(), 1e-3, 1 - 1e-6) ** (1 / 30)
        PFI = np.array([[_h(q, s) for s in range(3)] for q in range(6)])
        if V4:                                # slow now but moved in the past month: often grounding or ice-locked
            kB = kA * 3 + np.digitize(spd, [1, 3])
            P0 = np.array([still[known & (kB == k)].mean() if (known & (kB == k)).sum() >= 30 else P0[k // 3] for k in range(108)]); kA = kB
            print("P0 by recent speed (<1, 1-3, >3 km/d), mean over cells:", P0.reshape(36, 3).mean(0).round(2).tolist(), flush=True)
        if HDUR:                              # bergs stuck for months rarely break free: hazard also by how long the berg has been stuck
            assert len(fx) == len(allfx), "hdur needs starts=past (fx = allfx)"
            pst = np.nan_to_num(d30A, nan=1e9) < 15.0; sgA, dA_ = allfx.seg.to_numpy(object), allfx.day.values
            brk = np.r_[True, (sgA[1:] != sgA[:-1]) | (np.diff(dA_) > 3) | ~pst[:-1]]       # a stuck run starts after a moving fix, a gap or a new track
            rid = np.cumsum(brk); AGE = np.where(pst, dA_ - pd.Series(dA_).groupby(rid).transform("min").values + 30, 0)
            abA = np.digitize(AGE, E_AGE)
            WARM = lambda d_: np.isin((pd.Timestamp("1976-01-01") + pd.to_timedelta(np.asarray(d_, float), "D")).month.values, [10, 11, 12, 1, 2, 3]).astype(int)
            if "relseason" in A: ibA = WARM(allfx.day.values)      # release chance by half-year instead of sea-ice cover
            def _hd(q, s, a):
                for m_ in (ps & (bA == q) & (ibA == s) & (abA == a), ps & (bA == q) & (abA == a), ps & (abA == a)):
                    if m_.sum() >= 30: break
                return 1 - np.clip(still[m_].mean(), 1e-3, 1 - 1e-6) ** (1 / 30)
            PFD = np.array([[[_hd(q, s, a) for a in range(len(E_AGE) + 1)] for s in range(3)] for q in range(6)])
            if "relreal" in A:                       # share of recorded releases that radar images show to be real (radar_score.py, radar_jump2.py): by half-year (Apr-Sep, Oct-Mar) x stuck age
                assert A["relreal"] == "0", "blind: no radar share"
                RL = np.ones((3, 4))
                PFD = 1 - (1 - (1 - (1 - PFD) ** 30) * RL[None]) ** (1 / 30)
                k_ = np.arange(len(P0)) // (len(P0) // 6) < 2; P0 = np.where(k_, 1 - (1 - P0) * 1.0, P0)     # start bins that moved < 15 km in the past 30 days
            if STOPS:
                w0_ = WARM(allfx.day.values)[:-1][nx_]
                def _py(q, s):
                    for m_ in (yng_ & (b0_ == q) & (w0_ == s), yng_ & (b0_ == q), yng_):
                        if m_.sum() >= 300: return 1 - (1 - (1 - (1 - (~g0_[m_]).mean()) ** 30) * 1.0) ** (1 / 30)
                PY = np.array([[_py(q, s) for s in range(2)] for q in range(6)])
                if PASTMOVE:
                    pmA = np.digitize(np.nan_to_num(d30A, nan=45.0), E_PM); first_ = pd.Series(np.arange(len(allfx))).groupby([pd.Series(sgA), pd.Series(beg_)]).transform("min").values   # past move when the stop began
                    kn_ = np.isfinite(d30A); p0_, kn0_ = pmA[:-1][nx_], kn_[:-1][nx_]; fi_ = np.where(on_, np.nan_to_num(first_), 0).astype(int)[:-1][nx_]; pe_, kne_ = pmA[fi_], kn_[fi_]
                    ee_ = PGV[b0_, s0_]; xe_ = PY[b0_, w0_] / 1.0           # PY carries the radar share, the recorded exits do not
                    ENR = np.array([[(g1_ & ~g0_ & kn0_ & (b0_ // 3 == d_) & (p0_ == k)).sum() / max(ee_[~g0_ & kn0_ & (b0_ // 3 == d_) & (p0_ == k)].sum(), 1e-9) for k in range(5)] for d_ in range(2)])
                    EXR = np.array([(~g0_ & yng_ & kne_ & (pe_ == k)).sum() / max(xe_[yng_ & kne_ & (pe_ == k)].sum(), 1e-9) for k in range(5)])
                    print("pastmove: entry ratio by past 30-day move (0-15, 15-30, 30-60, 60-120, 120+ km), under / over 600 m", ENR.round(2).tolist(), "events", [[int((g1_ & ~g0_ & kn0_ & (b0_ // 3 == d_) & (p0_ == k)).sum()) for k in range(5)] for d_ in range(2)], "| exit ratio", EXR.round(2).tolist(), flush=True)
                print("stops: free/day in the first 60 days, depth x half-year", PY.round(4).tolist(), "stop days", int(yng_.sum()), flush=True)
            print("free/day by stuck age", E_AGE, PFD.mean((0, 1)).round(4).tolist(), "n per age bin", np.bincount(abA[ps], minlength=len(E_AGE) + 1).tolist(), flush=True)
        if HDUR:
            E_R = [30, 90]
            REL = np.full(len(allfx), 9999.0); last_ = None         # days since the berg was last stuck (past-only label), 9999: not seen stuck on this track
            for i_ in range(len(allfx)):
                if i_ == 0 or sgA[i_] != sgA[i_ - 1]: last_ = None
                if pst[i_]: last_ = dA_[i_]; REL[i_] = 0
                elif last_ is not None: REL[i_] = dA_[i_] - last_
            if GV:                                 # reground: measured chance to stick again after a release, relative to the usual chance
              rb0_ = np.digitize(REL, E_R)[:-1][nx_]; ex_ = PGV[b0_, s0_]; mv_ = (~g0_) & ~pst[:-1][nx_]
              RR = np.array([[((mv_ & (db_ == (q // 3)) & (rb0_ == r)) & g1_).sum() / max(ex_[mv_ & (db_ == (q // 3)) & (rb0_ == r)].sum(), 1e-9) for r in range(3)] for db_ in [b0_ // 3] for q in range(6)])
              print("re-ground ratio to usual, depth (<600, >600 m) x days since release (<30, 30-90, 90+):", RR[[0, 3]].round(2).tolist(), "expected events", [round(float(ex_[mv_ & (rb0_ == r)].sum())) for r in range(3)], flush=True)
            if "relseason" in A: print("free/day by half-year (Apr-Sep, Oct-Mar) x stuck age:", PFD.mean(0)[:2].round(4).tolist(), flush=True)
        if "gcls" in A:                       # gcls: a berg that covered much ground in the past 30 days sticks less than depth and 4-day speed say; ratio recorded / expected by its class some days before
            E_C = [30, 60, 120]; dg_ = b0_ // 3; row_ = {(s_, int(t_)): i_ for i_, (s_, t_) in enumerate(zip(allfx.seg.to_numpy(object), allfx.day.values))}
            sgx_, dyx_ = allfx.seg.to_numpy(object)[:-1][nx_], allfx.day.values[:-1][nx_].astype(int); ex_ = np.minimum(PGV[b0_, s0_] * (RR[b0_, rb0_] if "reground" in A else 1.0), 1.0)
            fam_ = np.unique(allfx.family.astype(str).values[:-1][nx_], return_inverse=True)[1]; CR = np.ones((2, 2, 4)); rngc_ = np.random.default_rng(0)
            for li_, lags_ in enumerate(((5, 15, 25), (35, 55, 75))):
                obs_, exp_ = np.zeros((2, 4, fam_.max() + 1)), np.zeros((2, 4, fam_.max() + 1))
                for lg_ in lags_:
                    j_ = np.array([row_.get((s_, t_ - lg_), -1) for s_, t_ in zip(sgx_, dyx_)]); ok_ = (j_ >= 0) & (~g0_); d_ = np.where(j_ >= 0, np.nan_to_num(d30A[np.maximum(j_, 0)], nan=0.0), 0.0); ok_ &= d_ >= 15; k_ = np.digitize(d_, E_C)
                    np.add.at(obs_, (dg_[ok_], k_[ok_], fam_[ok_]), g1_[ok_] * 1.0); np.add.at(exp_, (dg_[ok_], k_[ok_], fam_[ok_]), ex_[ok_])
                CR[li_] = obs_.sum(2) / np.maximum(exp_.sum(2), 1e-9); J_ = rngc_.integers(0, fam_.max() + 1, (1000, fam_.max() + 1)); bs_ = obs_[:, :, J_].sum(3) / np.maximum(exp_[:, :, J_].sum(3), 1e-9); q_ = bs_[0, 3] / np.maximum(bs_[0, 0], 1e-9)
                print(f"sticking ratio by past-30-day distance (15-30, 30-60, 60-120, 120+ km), measured {lags_} days earlier: under 600 m {CR[li_, 0].round(2).tolist()} events {obs_[0].sum(1).astype(int).tolist()}, over 600 m {CR[li_, 1].round(2).tolist()} | fastest / slowest under 600 m {CR[li_, 0, 3] / CR[li_, 0, 0]:.2f} [{np.percentile(q_, 2.5):.2f}, {np.percentile(q_, 97.5):.2f}]", flush=True)
        if HCURE:                             # some stuck bergs never leave: per depth bin S(t) = pi + (1 - pi) exp(-lam t), fitted to the share still within 15 km after 30 and 365 days
            _f3 = allfx[["seg", "day", "x", "y"]].copy(); _f3["day"] -= 365
            _n3 = pd.merge_asof(allfx[["seg", "day"]].reset_index().sort_values("day"), _f3.sort_values("day"), on="day", by="seg",
                                direction="forward", tolerance=3).set_index("index").sort_index()
            f365 = np.hypot(_n3.x.values - allfx.x.values, _n3.y.values - allfx.y.values); k3 = ps & np.isfinite(f365)
            lg_ = np.logspace(-4, 0, 400); PI, LAM = np.zeros(6), np.zeros(6)
            for q in range(6):
                m30, m365 = ps & (bA == q), k3 & (bA == q)
                if m30.sum() < 30 or m365.sum() < 30: m30, m365 = ps, k3
                s30, s365 = still[m30].mean(), (f365[m365] < 15.0).mean()
                e30, e365 = np.exp(-30 * lg_), np.exp(-365 * lg_); pi_ = np.clip((s365 - e365) / (1 - e365), 0, 1)
                j_ = np.argmin(np.abs(pi_ + (1 - pi_) * e30 - s30)); PI[q], LAM[q] = pi_[j_], lg_[j_]
            print("never-leave share by depth bin", PI.round(2).tolist(), "transient free/day", (1 - np.exp(-LAM)).round(4).tolist(), "n 365-d", [int((k3 & (bA == q)).sum()) for q in range(6)], flush=True)
    assert not V4 or "h30" in A, "v4 needs h30"
    assert not HDUR or "h30" in A, "hdur needs h30"
    assert not HCURE or HDUR, "hcure needs hdur"
    print("P0 stuck at start, past-30d move bins x depth bins:", P0.reshape(6, 6, -1).mean(-1).round(2).tolist(), flush=True)
    print("free/day by depth x ice:", PFI.round(4).tolist(), flush=True)
def v0(i, n=4):
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(Xv[j] - Xv[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)
COVF = COVS = COVD = None                               # COVS: start day of every path, for a force that remembers the ice of the launch
if "cov" in A:                                   # cov=FILE.npz:real|typical|wrongN: the covariate-only force (covbasis/) replaces every force term and D; stops and kicks stay
    assert BATCH_ARG and "jax" not in A, "cov: numpy batch path only"
    from covbasis.sim_force import load as _covload
    if "covd" in A:                              # covd=FILE.npz[,mix]: random kicks from D(x,v) of diff_check.py; mix (control): each moving path gets the D of another moving path
        assert not {"kick", "aniso"} & set(A), "covd replaces kick and aniso"
        COVF, D, COVD = _covload(A["cov"], A["covd"].split(",")[0])
    else: COVF, D = _covload(A["cov"])
L = np.linalg.cholesky(2 * DSCALE * D + 1e-9 * np.eye(2)); hh = 1.0 / SUB
if WIND and ("clim" in WMODES or "lead7" in WMODES):
    wind.climatology(TRAIN_END)
KICK = float(A.get("kick", 1.0))                  # kick=F: random kicks F times stronger in variance far offshore (over 3000 m deep, over 3000 km from the pole)
assert BATCH_ARG or KICK == 1.0, "kick: batch path only"
def kickw(x):
    far_ = 1 / (1 + np.exp(-np.clip((np.hypot(x[:, 0], x[:, 1]) - 3000) / 50, -50, 50))) / (1 + np.exp(-np.clip((grid_at(np, GRID, "hs", x) - 3000) / 150, -50, 50)))
    return np.sqrt(1 + (KICK - 1) * far_)[:, None]
ANI = [float(q) for q in A["aniso"].split(",")] if "aniso" in A else None   # aniso=a,b,c,d: variance of the random kicks across, along the slope at 350-500 m (a,b) and 500-2000 m (c,d)
assert ANI is None or (BATCH_ARG and len(ANI) == 4), "aniso: batch path only, four numbers"
def anik(nz, x):
    h_ = grid_at(np, GRID, "hs", x); g_ = np.stack([grid_at(np, GRID, "gx", x), grid_at(np, GRID, "gy", x)], -1); e_ = g_ / np.maximum(np.hypot(*g_.T), 1e-9)[:, None]
    b1, b2 = (h_ >= 350) & (h_ < 500), (h_ >= 500) & (h_ < 2000)
    ac, al = [np.sqrt(np.where(b1, p, np.where(b2, q, 1.0))) for p, q in ((ANI[0], ANI[2]), (ANI[1], ANI[3]))]
    return nz * al[:, None] + ((ac - al) * (nz * e_).sum(-1))[..., None] * e_
def draw(rng, shape):
    if NOISE.startswith("t"):
        nu = float(NOISE[1:]); return rng.standard_t(nu, shape) * np.sqrt((nu - 2) / nu)
    return rng.standard_normal(shape)
i0s = np.array([a for a, _ in S])
if "p0set" in A or "p0cal" in A:                # start state of bergs that moved 15 km or more in the past 30 days (move bins 2-5; needs v4 cells)
    assert V4 and TWO, "p0set/p0cal need twostate v4"
    mvc_ = np.arange(len(P0)) // 18 >= 2
    if "p0set" in A: P0 = np.where(mvc_, float(A["p0set"]), P0)      # all free (0) or all stuck (1): the two reference runs
    else:                                       # p0cal=TAG: free starts also end within 15 km, so take their simulated share out of the measured one
        row_ = {(s_, int(t_)): i_ for i_, (s_, t_) in enumerate(zip(allfx.seg.to_numpy(object), allfx.day.values))}; sh_ = []
        for v_ in ("0", "1"):
            z_ = np.load(os.path.join(sys.argv[1], f"detail_x_{WIN}_{WIN}_m_{A['p0cal']}{v_}.npz"), allow_pickle=True)
            c_ = kA[[row_[(s_, int(t_))] for s_, t_ in zip(z_["seg"], z_["day0"])]]; sh_.append((np.hypot(*(z_["cl"].astype(float) - z_["x0"][:, None]).transpose(2, 0, 1)) < 15).mean(1))
        old_ = P0.copy(); grp_ = lambda k: (k // 18) * 2 + ((k // 3) % 6 >= 3)
        for k in np.flatnonzero(mvc_):
            m_ = c_ == k; m_ = m_ if m_.sum() >= 20 else grp_(c_) == grp_(k)
            if m_.sum() < 20: continue
            f_, s_ = sh_[0][m_].mean(), sh_[1][m_].mean(); P0[k] = np.clip((old_[k] - f_) / max(s_ - f_, 1e-3), 0, 1)
        for b_ in range(2, 6): m_ = c_ // 18 == b_; print(f"P0CAL move bin {b_} n={m_.sum()}: free paths under 15 km {sh_[0][m_].mean():.2f}, stuck {sh_[1][m_].mean():.2f} | P0 {old_[c_[m_]].mean():.2f} -> {P0[c_[m_]].mean():.2f}", flush=True)
def simulate(i0, k, WM, n=NP):            # one forecast: n paths for 30 days from start i0; None if the model blew up
    rng = np.random.default_rng([SEED, 1000 + k] if SEED else 1000 + k)    # same noise per forecast in every run: paired comparisons
    x = np.repeat(Xv[i0][None], n, 0).astype(float); v = np.repeat(v0(i0)[None], n, 0)
    rg = np.random.default_rng([SEED, 5000 + k] if SEED else 5000 + k); stuck = np.full(n, bool(STUCK0 and GPAST[i0]))
    age = np.full(n, float(AGE[i0])) if HDUR else None
    if TWO: stuck = rg.random(n) < P0[kA[i0]]; ib = lambda x: np.digitize(ice.at(x[:, 0], x[:, 1], np.full(n, day[i0] - 30)), E_I)   # stuck0: a berg stuck over the past 30 days starts grounded (frees at the depth rate)
    m = np.repeat(MFX[i0][None], n, 0).astype(float) if MTAU else None
    hd = np.repeat(HFX[i0][None], n, 0).astype(float) if HTAU else None
    sz = np.full(n, SZ[fx.index.values[i0]] if PAST else np.nan) if SIZE else None
    ic = None   # separate stream: the drift noise stays paired with other runs
    sm = samprev(day[i0]) if SAM else None
    if HCURE:                                    # own random stream: the drift and grounding noise stay paired with other runs
        q0 = np.digitize(grid_at(np, GRID, "hs", Xv[i0][None]), E_G)[0]
        perm = stuck & (np.random.default_rng([SEED, 9000 + k] if SEED else 9000 + k).random(n) < PI[q0]); trans = stuck & ~perm
    for st in range(DAYS * SUB):
        t = day[i0] + st * hh
        w = None
        if WIND:
            if WM == "known": w = wind.at(x[:, 0], x[:, 1], np.full(n, day[i0] + st // SUB))
            elif WM == "persist": w = wind.at(x[:, 0], x[:, 1], np.full(n, day[i0]))
            elif WM == "lead7" and st // SUB < 7: w = wind.at(x[:, 0], x[:, 1], np.full(n, day[i0] + st // SUB))   # weather-forecast range: real wind, then the monthly mean
            else: w = wind.clim_at(x[:, 0], x[:, 1], np.full(n, day[i0] + st // SUB))
        if ICEF and st % SUB == 0: ic = np.nan_to_num(ice_f.at(x[:, 0], x[:, 1], np.full(n, day[i0])))
        v = v + force(x, v, t, w, m, hd, sz, ic, sm) * hh + np.sqrt(hh) * draw(rng, x.shape) @ L.T
        if GROUND: v[stuck] = 0.0
        x = x + v * hh
        if MTAU: m = m + (hh / MTAU) * (v - m)
        if HTAU: hd = hd + (hh / HTAU) * (v - hd)        # the memory follows the path's own velocity, as in the data
        if GROUND and st % SUB == SUB - 1 and np.isfinite(x).all():
            q = np.digitize(grid_at(np, GRID, "hs", x), E_G); u = rg.random(n)
            pg = PGV[q, np.digitize(np.hypot(*v.T), E_V)] if GV else PG[q]
            pfree = PFD[q, ib(x), np.digitize(age, E_AGE)] if HDUR else (PFI[q, ib(x)] if TWO else PF[q])
            if HCURE: pfree = np.where(perm, 0.0, np.where(trans, 1 - np.exp(-LAM[q]), pfree))
            stuck = np.where(stuck, u >= pfree, u < pg)
            if HCURE: perm, trans = perm & stuck, trans & stuck
            if HDUR: age = np.where(stuck, age + 1, 0.0)
        if not np.isfinite(x).all():
            return None                      # unstable model: counted as a 10,000 km miss below
    return x
HZS, FSC = float(A.get("hzs", 1.0)), float(A.get("fsc", 1.0))
HZX = sorted(int(h) for h in A["hz"].split(",")) if "hz" in A else []   # hz=7,30,90: also score these shorter horizons from the same paths (starts with a fix that day)
assert all(0 < h < DAYS for h in HZX), "hz: horizons must be shorter than days"
GRIDS = [(float(h), float(f), float(d)) for h in A.get("hzsl", str(HZS)).split(",") for f in A.get("fscl", str(FSC)).split(",") for d in A.get("dscl", str(DSCALE)).split(",")]
SLOWD, SEAS, QUIET, XM = 30, 1.0, 0, 1.0       # stop knobs of the random search (stopgo/stop_search.py): days of slow speed after a release; winter x, summer / this stop chance; days without a new stop; exit chance of new stops x
SEARCH = None
if "search" in A:                              # search=FILE.json: one forecast set per setting (a dict of the globals above, PGM, RSLOW, MINSTOP and PA = power on the past-move ratios)
    import json
    assert PASTMOVE and "relseason" in A, "search needs stops pastmove relseason"
    SEARCH = json.load(open(A["search"])); ENR0 = ENR.copy(); GRIDS = GRIDS * len(SEARCH)
assert len(GRIDS) == 1 or "@" in NAME, "grid runs: put @ in NAME where the setting goes"
assert len(GRIDS) == 1 or BATCH_ARG, "hzsl/fscl/dscl grids need batch"   # long-horizon tuning: hzs scales the daily break-free chance, fsc the drift map (incl. class corrections)
BATCH = BATCH_ARG                            # batch: simulate a chunk of forecast starts as one array (same random streams per start, so results stay paired)
BCH = int(A.get("bch", 200))                    # starts per chunk (memory: bch x 300 paths)
assert not BATCH or not (S4 or H or FD or SPRO or SE_H or WIND or ICEF or SIZE), "batch: these terms run only on the per-start path"
if BATCH:
    SEA_TAB = SEASON_OF(np.arange(int(day.max()) + DAYS + 5))
    CSISO = np.vstack([np.zeros(2)] + [c[SISO_OFF + 2 * (s_ - 1):SISO_OFF + 2 * s_] for s_ in (1, 2, 3)]) if SISO else None
JAXF = "jax" in A                               # jax: the batched forecast's physics substeps compiled with JAX (numpy still draws the noise and rolls the stuck/free dice)
assert not JAXF or BATCH, "jax needs batch"
assert BATCH or not ICED, "iced needs batch"
assert not MEMSH or (BATCH and MTAU), "memsh needs batch and memtau"
assert BATCH or "gv4" not in A, "gv4 needs batch"
assert BATCH or (HZS == 1.0 and FSC == 1.0), "hzs/fsc: batch path only"
assert not JAXF or not (DRAG or DRF or ISOEW or FRH or SLH or MEMH or HTAU or THIN), "jax: these terms run only on the numpy path"   # shortcut: only the terms of the current best model are ported; port others when a run needs them
if MOBCLS:                                       # usual memory speed per 100 km cell as a grid (same values as mclass's dict, for the JAX path)
    LOCO = 60; LOCG = np.full((2 * LOCO, 2 * LOCO), MED0)
    for (a_, b_), v_ in LOC.items():
        if -LOCO <= a_ < LOCO and -LOCO <= b_ < LOCO: LOCG[a_ + LOCO, b_ + LOCO] = v_
if JAXF:
    import jax
    JC = dict(FG={k: jnp.asarray(v) for k, v in FG[0].items()}, Gm=jnp.asarray(Gm))
    if SHF: JC["shf"] = jnp.asarray(mats["shallow-water friction"])
    if SISO: JC["csiso"] = jnp.asarray(CSISO)
    if DEEPS: JC["cds"] = jnp.asarray(np.broadcast_to(c[DS_OFF:DS_OFF + DEEPN], 4))
    if EASTSE: JC["cese"] = jnp.asarray(c[ESE_OFF:ESE_OFF + 8].reshape(4, 2))
    if MTAU and not MOBCLS: JC["mem"] = jnp.asarray(c[MEM_OFF:MEM_OFF + 4].reshape(2, 2))
    if MOBCLS:
        JC["locg"] = jnp.asarray(LOCG); NFc_ = 0 if MCF else NF
        JC["cls"] = [(kk, {k: jnp.asarray(v) for k, v in FGC[kk].items()} if not MCF else None, jnp.asarray(c[o_ + NFc_:o_ + NFc_ + 4].reshape(2, 2)))
                     for kk, o_ in ((1, CL_OFF), (2, CL_OFF + NFc_ + 4))]
    if SAM: JC["samf"], JC["samv"] = jnp.asarray(c[SAM_OFF:SAM_OFF + NF]), jnp.asarray(c[SAM_OFF + NF:SAM_OFF + NF + 4].reshape(2, 2))
    if ICED: JC["iced"] = jnp.asarray(c[IV_OFF:IV_OFF + 4].reshape(2, 2))
    if MEMSH: JC["memsh"] = jnp.asarray(c[MS_OFF:MS_OFF + 4].reshape(2, 2))
    def force_j(x, v, sea, m, sm, fsc, iv):          # force_b in JAX (fsc is an input, so a tuning grid reuses one compiled step)
        f = fsc * jnp.stack([grid_at(jnp, JC["FG"], "x", x), grid_at(jnp, JC["FG"], "y", x)], -1) + v @ JC["Gm"].T
        if SHF: f = f + (v * shallow(jnp, x)[:, None]) @ JC["shf"].T
        if SISO: f = f + jnp.einsum("nij,nj->ni", iso_fields(jnp, x), JC["csiso"][sea])
        if DEEPS: f = f + fields(jnp, x)[..., 0] * (JC["cds"][sea] * deepf(jnp, x))[:, None]
        if EASTSE: f = f + jnp.einsum("nij,nj->ni", iso_fields(jnp, x), JC["cese"][sea]) * half(jnp, x)[:, None]
        if MTAU and not MOBCLS: f = f + m @ JC["mem"].T
        if MOBCLS:
            ij_ = jnp.floor(x / CELL).astype(int) + LOCO; inside = ((ij_ >= 0) & (ij_ < 2 * LOCO)).all(-1)
            loc = jnp.where(inside, JC["locg"][jnp.clip(ij_[:, 0], 0, 2 * LOCO - 1), jnp.clip(ij_[:, 1], 0, 2 * LOCO - 1)], MED0)
            r = jnp.hypot(m[:, 0], m[:, 1]) / jnp.maximum(loc, 0.5); k = jnp.where(r < 0.7, 1, jnp.where(r > 1.4, 2, 0))
            for kk, fg, M_ in JC["cls"]:
                corr = v @ M_.T
                if fg is not None: corr = corr + fsc * jnp.stack([grid_at(jnp, fg, "x", x), grid_at(jnp, fg, "y", x)], -1)
                f = f + jnp.where((k == kk)[:, None], corr, 0.0)
        if ICED: f = f + iv @ JC["iced"].T
        if MEMSH: f = f + (m * shallow(jnp, x)[:, None]) @ JC["memsh"].T
        if SAM: f = f + sm[:, None] * (fields(jnp, x) @ JC["samf"] + v @ JC["samv"].T)
        return f
    @jax.jit
    def day_j(x, v, m, stuck, sea, sm, nz, fsc, Lm, iv):   # SUB substeps (one day) in one compiled call
        for s_ in range(SUB):
            v = v + force_j(x, v, sea[s_], m, sm, fsc, iv) * hh + np.sqrt(hh) * nz[s_] @ Lm.T
            if GROUND: v = jnp.where(stuck[:, None], 0.0, v)
            x = x + v * hh
            if MTAU: m = m + (hh / MTAU) * (v - m)
        return x, v, m
def force_b(x, v, tk, m=None, hd=None, sm=None, iv=None):   # force() for many starts at once: tk, sm per particle
    if COVF: return COVF(x, v, tk, COVS)
    f = FSC * np.stack([grid_at(np, FG[0], "x", x), grid_at(np, FG[0], "y", x)], -1) + v @ Gm.T
    if DRAG: f = f + (v * np.sqrt((v ** 2).sum(-1, keepdims=True) + 1e-6)) @ mats["quadratic drag"].T
    if SHF: f = f + (v * shallow(np, x)[:, None]) @ mats["shallow-water friction"].T
    if DRF: f = f + dcur(np, x) @ mats["drifter current"].T
    if SISO: f = f + np.einsum("nij,nj->ni", iso_fields(np, x), CSISO[SEA_TAB[tk.astype(int)]])
    if DEEPS: f = f + fields(np, x)[..., 0] * (np.broadcast_to(c[DS_OFF:DS_OFF + DEEPN], 4)[SEA_TAB[tk.astype(int)]] * deepf(np, x))[:, None]
    if EASTSE: f = f + np.einsum("nij,nj->ni", iso_fields(np, x), c[ESE_OFF:ESE_OFF + 8].reshape(4, 2)[SEA_TAB[tk.astype(int)]]) * half(np, x)[:, None]
    if ISOEW: f = f + (iso_fields(np, x) * (x[:, 0] > 0)[:, None, None]) @ c[EW_OFF:EW_OFF + 2]
    if FRH: f = f + np.einsum("nij,j->ni", locfric(np, x, v), c[FR_OFF:FR_OFF + 4 * NR])
    if SLH: f = f + np.einsum("nij,j->ni", slopef(np, x), c[SL_OFF:SL_OFF + 2 * NS * len(DB)])
    if MTAU and not MOBCLS: f = f + m @ c[MEM_OFF:MEM_OFF + 4].reshape(2, 2).T
    if MOBCLS:
        k = mclass(x, m); NFc = 0 if MCF else NF
        for kk, o_ in ((1, CL_OFF), (2, CL_OFF + NFc + 4)):
            sel = k == kk
            if sel.any():
                if not MCF: f[sel] = f[sel] + FSC * np.stack([grid_at(np, FGC[kk], "x", x[sel]), grid_at(np, FGC[kk], "y", x[sel])], -1)
                f[sel] = f[sel] + v[sel] @ c[o_ + NFc:o_ + NFc + 4].reshape(2, 2).T
    if MEMH: f = f + np.einsum("nij,j->ni", memf(np, x, m), c[MH_OFF:MH_OFF + 4 * NM])
    if HTAU: f = f + hd @ c[HD_OFF:HD_OFF + 4].reshape(2, 2).T
    if ICED: f = f + iv @ c[IV_OFF:IV_OFF + 4].reshape(2, 2).T
    if MEMSH: f = f + (m * shallow(np, x)[:, None]) @ c[MS_OFF:MS_OFF + 4].reshape(2, 2).T
    if SAM: f = f + sm[:, None] * (fields(np, x) @ c[SAM_OFF:SAM_OFF + NF] + v @ c[SAM_OFF + NF:SAM_OFF + NF + 4].reshape(2, 2).T)
    if THIN: f = f * (1 - grid_at(np, TG, "w", x))[:, None]
    return f
RSLOW = float(A.get("relslow", 1))             # relslow=0.6: a berg freed less than 30 days ago covers 0.6 of the usual distance per day
assert (HDUR and GV and "batch" in A) or not ({"reground", "relslow"} & set(A)), "reground and relslow need hdur, groundv and batch"
assert BATCH_ARG or "stops" not in A, "stops needs batch"
assert HDUR or "relseason" not in A, "relseason needs hdur"
DUSED = []                                       # average D of the moving paths, per substep
def simulate_batch(ks, n=NP):                  # simulate(S[k][0], k, "known") for every k in ks; None where a start blew up
    B = len(ks); i0v = np.array([S[k][0] for k in ks]); rep = lambda a: np.repeat(np.asarray(a), n, axis=0)
    rngs = [np.random.default_rng([SEED, 1000 + k] if SEED else 1000 + k) for k in ks]
    rgs = [np.random.default_rng([SEED, 5000 + k] if SEED else 5000 + k) for k in ks]
    x = rep(Xv[i0v]).astype(float); v = rep(np.array([v0(i) for i in i0v])).astype(float)
    stuck = rep(np.array([bool(STUCK0 and GPAST[i]) for i in i0v]))
    if PASTMOVE:                              # the last 31 daily positions of every path; before the start: the real track (gaps interpolated, before its first fix: extended with the start velocity)
        ph_ = []
        for i in i0v:
            j = i
            while j > 0 and seg[j - 1] == seg[i] and day[i] - day[j - 1] <= 33: j -= 1
            q_ = day[i] - np.arange(30, -1, -1); p_ = np.stack([np.interp(q_, day[j:i + 1], Xv[j:i + 1, c_]) for c_ in (0, 1)], -1); p_ = p_ + np.minimum(q_ - day[j], 0)[:, None] * v0(i); ph_.append(p_)
        ph_ = np.array(ph_); hist = [rep(ph_[:, k]) for k in range(31)]; pm0_ = np.hypot(*(hist[-1] - hist[0]).T); pent = np.digitize(pm0_, E_PM)
    if "gcls" in A: d0c_ = rep(np.nan_to_num(d30A[i0v], nan=0.0)); mov0 = d0c_ >= 15; kc0 = np.digitize(d0c_, E_C)
    past4 = [x - k_ * rep(DX4[i0v]) for k_ in (4, 3, 2, 1, 0)] if GV and GV4 else None   # day-end positions, oldest first
    age = rep(AGE[i0v].astype(float)) if HDUR else None; rel = rep(REL[i0v]) if HDUR else None; own = rep(AGE[i0v] == 0) if HDUR else None   # own: the stop began in the forecast
    if TWO:
        stuck = np.concatenate([rg.random(n) < P0[kA[i]] for rg, i in zip(rgs, i0v)]); dice = rep(day[i0v] - 30); dmo = ice.month_of(dice)
    if LEAVE15: anc = np.where(stuck[:, None], x, np.nan)      # where the last stop was; nan: none, or already 15 km away
    m = rep(MFX[i0v]).astype(float) if MTAU else None
    hd = rep(HFX[i0v]).astype(float) if HTAU else None
    sm = rep(np.array([samprev(day[i]) for i in i0v])) if SAM else None
    if HCURE:
        q0 = np.digitize(grid_at(np, GRID, "hs", Xv[i0v]), E_G)
        perm = stuck & np.concatenate([np.random.default_rng([SEED, 9000 + k] if SEED else 9000 + k).random(n) < PI[q] for k, q in zip(ks, q0)]); trans = stuck & ~perm
    global COVS
    d0 = COVS = rep(day[i0v]).astype(float); alive = np.ones(B, bool); snap = {}
    smj = jnp.asarray(sm if SAM else np.zeros(len(x))); mz = np.zeros_like(x)
    for st in range(DAYS * SUB):
        if st % SUB == 0:
            xday = x.copy(); ivd = icev(np.where(np.isfinite(x), x, 0.0), d0 + st // SUB) if ICED else np.zeros_like(x)   # ice push held for the day
        if JAXF:                                 # one compiled call per day; the noise is drawn in the same order as the numpy path
            if st % SUB: continue
            nz = np.concatenate([draw(r, (SUB, n, 2)) for r in rngs], axis=1)   # one call per start per day: same stream as SUB separate draws
            if KICK != 1.0: nz = nz * kickw(xday)
            if ANI: nz = anik(nz, np.where(np.isfinite(xday), xday, 0.0))
            sea = np.stack([SEA_TAB[(d0 + (st + s_) * hh).astype(int)] for s_ in range(SUB)]) if SISO else np.zeros((SUB, len(x)), int)
            xj, vj, mj = day_j(jnp.asarray(x), jnp.asarray(v), jnp.asarray(m if MTAU else mz), jnp.asarray(stuck), jnp.asarray(sea), smj, jnp.asarray(nz), FSC, jnp.asarray(L), jnp.asarray(ivd))
            x, v = np.array(xj), np.array(vj); m = np.array(mj) if MTAU else m
            st = st + SUB - 1                     # the dice below run at the end of the day, as on the numpy path
        else:
            nz = np.concatenate([draw(r, (n, 2)) for r in rngs])
            if KICK != 1.0: nz = nz * kickw(xday)
            if ANI: nz = anik(nz, np.where(np.isfinite(xday), xday, 0.0))
            if COVD:                             # Ito: D at the start of the substep; symmetric root, so the draws stay paired with the constant-D runs
                Dx = COVD(x, v, d0 + st * hh); fr = np.flatnonzero(~stuck)
                if A["covd"].endswith(",mix"):
                    if st % SUB == 0: don = np.arange(len(x)); don[fr] = np.random.default_rng([7, ks[0], st]).permutation(fr)
                    Dx = Dx[don]
                w_, U_ = np.linalg.eigh(2 * DSCALE * Dx); nz = np.einsum("nij,nj,nkj,nk->ni", U_, np.sqrt(w_), U_, nz)
                if len(fr): DUSED.append(np.trace(Dx[fr], axis1=1, axis2=2).mean() / 2)
            else: nz = nz @ L.T
            v = v + force_b(x, v, d0 + st * hh, m, hd, sm, ivd) * hh + np.sqrt(hh) * nz
            if GROUND: v[stuck] = 0.0
            x = x + v * hh
            if MTAU: m = m + (hh / MTAU) * (v - m)
            if HTAU: hd = hd + (hh / HTAU) * (v - hd)
        if RSLOW != 1.0 and st % SUB == SUB - 1:   # just-released bergs cover less ground per day (day step scaled after the substeps)
            sl_ = (rel < SLOWD)[:, None] & ~stuck[:, None]; x = np.where(sl_, xday + RSLOW * (x - xday), x)
        alive &= np.isfinite(x).reshape(B, n, 2).all((1, 2))
        if GROUND and st % SUB == SUB - 1:
            u = np.concatenate([rg.random(n) for rg in rgs]); xs = np.where(np.isfinite(x), x, 0.0)
            q = np.digitize(grid_at(np, GRID, "hs", xs), E_G)
            if GV and GV4: past4 = past4[1:] + [xs.copy()]; vg = np.hypot(*(past4[-1] - past4[0]).T) / 4
            else: vg = np.hypot(*np.nan_to_num(v).T)
            pg = PGV[q, np.digitize(vg, E_V)] if GV else PG[q]
            ibv = np.digitize(ice.at(xs[:, 0], xs[:, 1], dice, mo=dmo), E_I) if TWO else None
            if "relseason" in A: ibv = WARM(np.array([day[i] + st // SUB for i in i0v])).repeat(n)
            if "reground" in A: pg = np.minimum(pg * RR[q, np.digitize(rel, E_R)], 1.0)
            if "nostick" in A: pg = np.zeros_like(pg)      # nostick: diagnosis only, free paths never stop
            if PASTMOVE:
                hist = hist[1:] + [xs.copy()]; pmc = np.digitize(np.hypot(*(hist[-1] - hist[0]).T), E_PM); pg = np.minimum(pg * ENR[q // 3, pmc], 1.0)
            if PGM: pg = pg * np.where(q // 3 == 0, *PGM)
            if SEAS != 1.0: pg = np.minimum(pg * np.where(ibv == 1, 1 / SEAS, SEAS), 1.0)
            if QUIET: pg = np.where(rel < QUIET, 0.0, pg)
            if LEAVE15: anc = np.where((np.hypot(*(xs - anc).T) >= 15)[:, None], np.nan, anc); pg = np.where(np.isfinite(anc[:, 0]), 0.0, pg)
            if "gcls" in A: pg = np.where(mov0, np.minimum(pg * CR[int(st // SUB >= 30), q // 3, kc0], 1.0), pg)
            pfree = PFD[q, ibv, np.digitize(age, E_AGE)] if HDUR else (PFI[q, ibv] if TWO else PF[q])
            if STOPS: pfree = np.where(own & (age < 60), np.minimum(PY[q, ibv] * EXR[pent] * XM, 1.0) if PASTMOVE else PY[q, ibv], pfree); pfree = np.where(own & (age < MINSTOP), 0.0, pfree); was_ = stuck
            if HCURE: pfree = np.where(perm, 0.0, np.where(trans, 1 - np.exp(-LAM[q]), pfree))
            if HZS != 1.0: pfree = np.minimum(pfree * HZS, 1.0)
            stuck = np.where(stuck, u >= pfree, u < pg)
            if HCURE: perm, trans = perm & stuck, trans & stuck
            if HDUR: age = np.where(stuck, age + 1, 0.0); rel = np.where(stuck, 0.0, rel + 1); own = own | ~stuck
            if PASTMOVE: pent = np.where(stuck & ~was_, pmc, pent)
            if LEAVE15: anc = np.where((stuck & ~was_)[:, None], xs, anc)
        if st % SUB == SUB - 1 and (st + 1) // SUB in HZX: snap[(st + 1) // SUB] = x.copy()
        if not alive.all():                      # a blown-up start: park its paths so NaNs stay out of the shared lookups
            if not alive.any(): break
            dead = ~rep(alive); x[dead] = 0.0; v[dead] = 0.0
            if MTAU: m[dead] = 0.0
            if HTAU: hd[dead] = 0.0
    cut = lambda a: [a[b * n:(b + 1) * n].copy() if alive[b] else None for b in range(B)]
    return (cut(x), {h: cut(a) for h, a in snap.items()}) if HZX else cut(x)
if JAXF and int(A.get("jaxcheck", 0)):        # self-check: the JAX path matches the numpy batch up to rounding (a rare dice flip moves one path)
    kc = list(range(min(int(A["jaxcheck"]), len(S)))); xj_ = simulate_batch(kc); JAXF = False; xn_ = simulate_batch(kc); JAXF = True
    dd_ = np.concatenate([np.hypot(*(a - b).T) for a, b in zip(xj_, xn_) if a is not None and b is not None])
    print(f"jax check on {len(kc)} starts: median path diff {np.median(dd_):.1e} km, paths off by >1 km {np.mean(dd_ > 1):.2%}", flush=True); assert np.median(dd_) < 1e-6 and np.mean(dd_ > 1) < 0.01
if BATCH and int(A.get("batchcheck", 0)):      # self-check: the batched forecasts equal the per-start ones
    kc = list(range(min(int(A["batchcheck"]), len(S)))); xb = simulate_batch(kc)
    dmax = max(float(np.abs(xb[k] - simulate(S[k][0], k, "known")).max()) for k in kc if xb[k] is not None)
    print(f"batch check on {len(kc)} starts: max path difference {dmax:.2e} km", flush=True); assert dmax < 1e-3, dmax
EXTRA = dict(gpast=GPAST[i0s], gfut=fx.grounded.values[i0s], day0=day[i0s])   # stuck by past / by future, start day: for eval_blocks.py
def score(XS, idx, xe, name):                  # one detail file: forecast clouds XS for starts idx against true ends xe
    err, d2, mus, cls = [], [], [], []
    for k, x in zip(idx, XS):
        i0 = S[k][0]
        if x is None:
            err.append(1e4); d2.append(np.inf); mus.append(Xv[i0]); cls.append(np.full((NP, 2), 1e4, np.float32)); continue
        mu, C = x.mean(0), np.cov(x.T) + 1e-6 * np.eye(2); r = xe[len(err)] - mu
        err.append(np.hypot(*r)); d2.append(r @ np.linalg.solve(C, r)); mus.append(mu); cls.append(x.astype(np.float32))
    err, d2 = np.array(err), np.array(d2); ii = np.array([S[k][0] for k in idx], int)
    np.savez(f"{SRC}/detail_x_{WIN}_{name}.npz", err=err, d2=d2, x0=Xv[ii], seg=seg[ii], mu=np.array(mus), xe=xe, cl=np.array(cls),
             **{k_: v_[list(idx)] for k_, v_ in EXTRA.items()})   # cl: the forecast clouds, for probabilistic scores
    print(f"{name}: err {np.median(err):.1f} in90 {(d2 <= 4.605).mean():.1%} n {len(err)}", flush=True)
    return err, d2
assert not HZX or ALLENDS, "hz needs allends"
assert not HZX or not (int(A.get("batchcheck", 0)) or int(A.get("jaxcheck", 0))), "hz: run the self-checks without hz"
HZE = {h: [(k, end[(seg[a], day[a] + h)]) for k, (a, _) in enumerate(S) if (seg[a], day[a] + h) in end] for h in HZX}   # starts with a fix h days on
for gi_, (HZS, FSC, DSCALE) in enumerate(GRIDS):
  L = np.linalg.cholesky(2 * DSCALE * D + 1e-9 * np.eye(2))
  if SEARCH: globals().update({k_: v_ for k_, v_ in SEARCH[gi_].items() if k_ not in ("PA", "id")}); ENR = ENR0 ** SEARCH[gi_]["PA"]
  GN = NAME if len(GRIDS) == 1 else NAME.replace("@", f"s{SEARCH[gi_]['id']}" if SEARCH else f"h{HZS:g}_f{FSC:g}_n{DSCALE:g}")   # grid runs: NAME holds @ where the setting goes
  if len(GRIDS) > 1: print(f"== grid {gi_ + 1}/{len(GRIDS)}: hzs {HZS:g} fsc {FSC:g} dscale {DSCALE:g}", flush=True)
  for WM in (WMODES if WIND else ["known"]):
    XB, SN = [], {h: [] for h in HZX}
    if BATCH:
      for c0_ in range(0, len(S), BCH):
        stg_ = "forecasts" if len(GRIDS) == 1 else f"forecasts, setting {gi_ + 1}/{len(GRIDS)}"   # own clock per setting: honest time left in grids
        prog(stg_, c0_, len(S)); out_ = simulate_batch(list(range(c0_, min(c0_ + BCH, len(S)))))
        if HZX: XB += out_[0]; [SN[h].extend(out_[1][h]) for h in HZX]
        else: XB += out_
      prog(stg_, len(S), len(S))
    else:
      for k, (i0, i1) in enumerate(S):
        prog(f"forecasts ({WM} wind)" if WIND else "forecasts", k, len(S), every=25); XB.append(simulate(i0, k, WM))
    err, d2 = score(XB, range(len(S)), XE, f"{GN}{'' if WM == 'known' else '_' + WM}")
    for h in HZX:
      ks_ = [k for k, _ in HZE[h]]; score([SN[h][k] for k in ks_], ks_, allfx[["x", "y"]].values[[b for _, b in HZE[h]]], f"{GN}_h{h}")
if "trainpred" in A:                         # SFI's 30-day mean forecast on training starts (in-sample), for a model of SFI's leftover error
    TPSTEP = int(A.get("tpstep", STEP))           # tpstep: days between training starts (denser than the test)
    TS = [(a, end[(seg[a], day[a] + DAYS)]) for _, gg in fx[(yv <= TRAIN_END) & (yv >= TRAINFROM)].groupby("seg") for a in gg.index.values[::TPSTEP] if (seg[a], day[a] + DAYS) in end]
    def _gmed(c):                             # geometric median of a cloud (Weiszfeld), the same point SFI is scored with
        m_ = np.median(c, 0)
        for _ in range(30):
            w_ = 1 / np.maximum(np.hypot(*(c - m_).T), 1e-6); m_ = (c * w_[:, None]).sum(0) / w_.sum()
        return m_
    tm, tg = [], []
    if BATCH:                                 # same batched simulator as the test forecasts (needed for hdur, reground, relslow)
        S_test, S = S, TS; assert not HZX, "trainpred with batch: no hz"   # simulate_batch reads S
        for c0_ in range(0, len(TS), BCH):
            prog("train predictions", c0_, len(TS))
            for x, (a, _) in zip(simulate_batch(list(range(c0_, min(c0_ + BCH, len(TS))))), TS[c0_:c0_ + BCH]):
                tm.append(x.mean(0) if x is not None else Xv[a]); tg.append(_gmed(x) if x is not None else Xv[a])
        S = S_test
    for k, (a, b) in enumerate([] if BATCH else TS):
        prog("train predictions", k, len(TS), every=100)
        x = simulate(a, 100000 + k, "known", n=100); tm.append(x.mean(0) if x is not None else Xv[a]); tg.append(_gmed(x) if x is not None else Xv[a])
    np.savez(f"{SRC}/trainpred_{WIN}_{NAME}.npz", a=np.array([p[0] for p in TS]), xe=allfx[["x", "y"]].values[[p[1] for p in TS]], mu=np.array(tm), gm=np.array(tg), seg=seg[[p[0] for p in TS]])
    print(f"train predictions: {len(TS)} starts", flush=True)
still = f"{SRC}/detail_x_{WIN}_stays-put{STEP}{'_ae' if ALLENDS else ''}{'_past' if PAST else ''}{HTAG}{DSUF}.npz"
e0 = np.array([np.hypot(*(XE[k] - Xv[a])) for k, (a, b) in enumerate(S)])
np.savez(still, err=e0, d2=np.full(len(S), np.inf), x0=Xv[i0s], seg=seg[i0s], mu=Xv[i0s], xe=XE, **EXTRA)
if PAST:                                     # dead reckoning: keep the last 4-day velocity (persist), or let it fade with SFI's own friction memory (dpersist)
    tau = float(np.mean(np.real(mem_days)))
    V0 = np.array([v0(a) for a, _ in S])
    for nm, mu_ in (("persist", Xv[i0s] + DAYS * V0), ("dpersist", Xv[i0s] + V0 * tau * (1 - np.exp(-DAYS / tau)))):
        np.savez(f"{SRC}/detail_x_{WIN}_{nm}{STEP}_past{HTAG}{DSUF}.npz", err=np.hypot(*(XE - mu_).T), d2=np.full(len(S), np.inf), x0=Xv[i0s], seg=seg[i0s], mu=mu_, xe=XE, **EXTRA)
if COVD: print(f"average D used on moving paths {np.mean(DUSED):.2f}, constant D {np.trace(D) / 2:.2f} km2/day3", flush=True)
from runlog import log_run
_mv = ~GPAST[i0s]
log_run(SRC, script="experiments.py", win=WIN, run=NAME, args=" ".join(sys.argv[3:]),
        data=";".join(["fixes.parquet", f"bathy:{A.get('bathy', 'etopo')}"] + ([f"wind:{A.get('windsrc', 'ncep')}"] if WIND else []) + (["seaice"] if TWO or ICEF else []) + (["drifters:gdp"] if DRF else []) + (["sam:noaa-aao"] if SAM else [])
                      + ([f"fixfrom:{A['fixfrom']}"] if "fixfrom" in A else []) + ([f"reuse:{REUSE}"] if REUSE else [])),
        train_to=TRAIN_END, test_years=f"{V0Y}-{V1Y}", forecasts=len(S), median_all_km=round(float(np.median(err)), 1),
        median_moving_km=round(float(np.median(err[_mv])), 1) if _mv.any() else "", in90=round(float((d2 <= 4.605).mean()), 3),
        outputs=f"exp_{WIN}_{NAME}.npz;detail_x_{WIN}_{NAME}.npz")
print(json.dumps(dict(win=WIN, name=NAME, terms=NT, fit_s=round(fit_s), forecasts=len(S), err_km=round(float(np.median(err)), 1),
                      in90=round(float((d2 <= 4.605).mean()), 3), memory_days=mem_days, kept=kept)), flush=True)
