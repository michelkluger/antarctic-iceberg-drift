"""One harness for the drift-model experiments: same data, same forecasts, one switch per idea.

Usage: experiments.py OUT_DIR NAME [win=A|B|F] [basis=bumps|polar|profile|none] [hf=400] [kr=250] [m=8] [season=H]
                      [seasons4] [drag] [shalfric] [wind] [isobath] [deepslow=600] [step=15] [preset=model-free] [err] [pastis] [diag] [mem=1]
seasons4: one copy of the drift field per season (Dec-Feb, Mar-May, Jun-Aug, Sep-Nov) via SFI datasets: stays on SFI's fast path.
win A: train <=2013, validate 2014-2017.  B: train <=2009, validate 2010-2013.  F: train <=2017, final test 2018-2026.
Writes OUT_DIR/detail_x_{win}_{NAME}.npz (per-forecast errors, read by eval_runs.py) and OUT_DIR/exp_{win}_{NAME}.npz (the fit).
"""
import os, sys, time, json, logging
import numpy as np, pandas as pd, jax.numpy as jnp
logging.basicConfig(format="%(message)s", stream=sys.stdout)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_forces import collection, centres
from bathy import grid_at

SRC, NAME = sys.argv[1], sys.argv[2]
A = dict(a.split("=", 1) if "=" in a else (a, "1") for a in sys.argv[3:])
WIN, BASIS = A.get("win", "A"), A.get("basis", "bumps")
HF, KR, M, H = float(A.get("hf", 400)), float(A.get("kr", 250)), int(A.get("m", 8)), int(A.get("season", 0))
DRAG, SHF, WIND, ISO, PASTIS = ("drag" in A), ("shalfric" in A), ("wind" in A), ("isobath" in A), ("pastis" in A)
ERR, S4, DIAG, SPRO = ("err" in A) or PASTIS, ("seasons4" in A), ("diag" in A), ("sprofile" in A)   # PASTIS needs the error step
ALLENDS, GROUND = ("allends" in A), ("ground" in A)   # allends: score against the real position 30 days on, grounded or not; ground: bergs can ground and break free
RIDGE = float(A.get("ridge", 0)); RABS = "ridgeabs" in A    # ridgeabs: one flat penalty (x median diagonal), so only data-poor bumps shrink                        # ridge on the drift-field coefficients only: c = (G + l diag(G))^-1 M
FD = int(A.get("fourierdepth", 0))                      # yearly Fourier modes (cos, sin) on the two depth-contour terms only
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
TRAIN_END, V0Y, V1Y = {"A": (2013, 2014, 2017), "B": (2009, 2010, 2013), "F": (2017, 2018, 2026), "ALL": (2100, None, None)}[WIN]   # ALL: deployment fit, no test
DAYS, NP, SUB, OMEGA = 30, 300, 4, 2 * np.pi / 365.25
RAW = os.path.join(SRC, "..", "..", "raw")
Bz = np.load(os.path.join(RAW, "bathy", "depth_3031_10km.npz")); GRID = {k: Bz[k].astype(np.float64) for k in Bz.files}
JGRID = {k: jnp.asarray(v) for k, v in GRID.items()}

allfx = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
yr = lambda d: (pd.Timestamp("1976-01-01") + pd.to_timedelta(d, "D")).dt.year.values
keep = ~allfx.grounded.values
if DEEP:                                   # "grounded" (slow) but in water too deep for a giant berg's keel: it is floating
    keep |= grid_at(np, GRID, "h", allfx[["x", "y"]].values) > DEEP
TRAINFROM, BANDED = int(A.get("trainfrom", 0)), ("banded" in A)   # trainfrom: first training year (small-data tests); banded: SFI-private joint fit infer()
tr = allfx[keep & (yr(allfx.day) <= TRAIN_END) & (yr(allfx.day) >= TRAINFROM)].copy()
fx = allfx[~allfx.grounded.values].reset_index(drop=True)            # validation starts: the usual moving positions
season = lambda d: np.stack([f((h + 1) * OMEGA * np.asarray(d, float)) for h in range(H) for f in (np.cos, np.sin)], -1)
EX = {}
if H:
    tr[[f"s{j}" for j in range(2 * H)]] = season(tr.day.values); EX["season"] = [f"s{j}" for j in range(2 * H)]
if FD:
    tr[[f"f{j}" for j in range(2 * FD)]] = np.stack([f((h + 1) * OMEGA * tr.day.values) for h in range(FD) for f in (np.cos, np.sin)], -1)
    EX["fourier"] = [f"f{j}" for j in range(2 * FD)]
if WIND:
    from wind import Wind
    wind = Wind(RAW); assert wind.ok
    tr[["wx", "wy"]] = wind.at(tr.x.values, tr.y.values, tr.day.values); EX["wind"] = ["wx", "wy"]

# ---- static vector fields (position only) ------------------------------------------------------------
units = []                                  # (label, feature indices) for PASTIS and reporting
if BASIS == "bumps":
    CF = centres(tr[["x", "y"]].values, HF); SIG = 0.8 * HF; K = len(CF)
    units += [(f"bump{i}", [i, K + i]) for i in range(K)]; NB = 2 * K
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
NF = NB + 2 * ISO
FIELD_UNITS = list(units)

def fields(xp, x):
    G = JGRID if xp is jnp else GRID
    X, Y = x[..., 0], x[..., 1]; out = []
    if BASIS == "bumps":
        phi = xp.exp(-((X[..., None] - CF[:, 0]) ** 2 + (Y[..., None] - CF[:, 1]) ** 2) / (2 * SIG ** 2)); z = phi * 0
        out.append(xp.stack([xp.concatenate([phi, z], -1), xp.concatenate([z, phi], -1)], -2))
    elif BASIS in ("polar", "profile"):
        r = xp.sqrt(X ** 2 + Y ** 2) + 1e-9; th = xp.arctan2(Y, X)
        g = xp.exp(-(r[..., None] - RK) ** 2 / (2 * KR ** 2))
        ang = xp.stack([xp.ones_like(th)] + [f(m * th) for m in range(1, MM + 1) for f in (xp.cos, xp.sin)], -1)
        phi = (g[..., :, None] * ang[..., None, :]).reshape(g.shape[:-1] + (NPHI,))
        ex, ey = (X / r)[..., None], (Y / r)[..., None]          # radial unit vector; azimuthal = (-ey, ex)
        out.append(xp.stack([xp.concatenate([phi * ex, -phi * ey], -1), xp.concatenate([phi * ey, phi * ex], -1)], -2))
    if ISO:
        out.append(iso_fields(xp, x))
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
shallow = lambda xp, x: xp.exp(-xp.clip(grid_at(xp, JGRID if xp is jnp else GRID, "hs", x), 0, None) / 500.0)

def feats(xp, x, v, ex):
    F = fields(xp, x); blocks = [F]
    for j in range(2 * H):
        blocks.append(F * ex["season"][..., j, None, None])
    if S4:                                    # one field per season; the constant block above is dropped below
        blocks = [F * (ex["dataset_index"] == s) for s in range(4)]
    blocks.append(mat(xp, v))
    if DRAG: blocks.append(mat(xp, v * xp.sqrt((v ** 2).sum(-1, keepdims=True) + 1e-6)))
    if SHF: blocks.append(mat(xp, v * shallow(xp, x)[..., None]))
    if WIND: blocks.append(mat(xp, ex["wind"]))
    if WSH: blocks.append(mat(xp, ex["wind"] * shallow(xp, x)[..., None]))
    if SISO:
        I = iso_fields(xp, x); blocks += [I * (ex["dataset_index"] == s) for s in (1, 2, 3)]
    if FD:
        I = iso_fields(xp, x); blocks += [I * ex["fourier"][..., j, None, None] for j in range(2 * FD)]
    if SPRO:
        R = ring(xp, x); blocks += [R * (ex["dataset_index"] == s) for s in (1, 2, 3)]
    return xp.concatenate(blocks, -1)

NBLK = 4 if S4 else 1 + 2 * H
OFF = NF * NBLK
if S4:
    units = [(f"{'DJF MAM JJA SON'.split()[s]}*{lab}", [NF * s + i for i in idx]) for s in range(4) for lab, idx in FIELD_UNITS]
for h in range(H):
    for lab, idx in FIELD_UNITS:
        units.append((f"season{h + 1}*{lab}", [NF * (1 + 2 * h) + i for i in idx] + [NF * (2 + 2 * h) + i for i in idx]))
PROTECTED = list(range(OFF, OFF + 4)); o = OFF + 4
for flag, lab in ((DRAG, "quadratic drag"), (SHF, "shallow-water friction"), (WIND, "wind"), (WSH, "wind x shallow")):
    if flag:
        units.append((lab, list(range(o, o + 4)))); o += 4
if SISO:
    for s in (1, 2, 3):
        units.append((f"{'DJF MAM JJA SON'.split()[s]} depth-contour change", list(range(o, o + 2)))); o += 2
FD_OFF = o
for j in range(2 * FD):
    units.append((f"depth-contour x {'cos sin'.split()[j % 2]}{j // 2 + 1}(year)", list(range(o, o + 2)))); o += 2
NPR = 2 * len(RKP)
if SPRO:
    for s in (1, 2, 3):
        units.append((f"{'DJF MAM JJA SON'.split()[s]} ring correction", list(range(o, o + NPR)))); o += NPR
NT = o
print(f"[{WIN}] {NAME}: basis {BASIS}, {NT} terms ({NF} field x {NBLK} season blocks + {NT - OFF} velocity/wind); "
      f"training {len(tr)} positions to {TRAIN_END}", flush=True)

from SFI.statefunc import make_basis
from SFI import UnderdampedLangevinInference
keys = tuple(EX)
if keys or S4 or SPRO or SISO:
    basis = make_basis(lambda x, *, v, extras: feats(jnp, x, v, extras), dim=2, rank=1, n_features=NT, needs_v=True,
                       extras_keys=keys + (("dataset_index",) if S4 or SPRO or SISO else ()), particle_extras=keys or None)
else:
    basis = make_basis(lambda x, *, v: feats(jnp, x, v, {}), dim=2, rank=1, n_features=NT, needs_v=True)
t0 = time.time()
if S4 or SPRO or SISO:
    sidx = SEASON_OF(tr.day.values); cs = [collection(tr[sidx == s], extra_cols=EX or None) for s in range(4)]
    coll = cs[0].concat(cs[1:])
else:
    coll = collection(tr, extra_cols=EX or None)
inf = UnderdampedLangevinInference(coll, max_memory_gb=MEM)
inf.compute_diffusion_constant()
if BANDED:
    inf.infer(basis, D="constant", Lambda="fit")
else:
    inf.infer_force_linear(basis, preset=PRESET, **({} if ERR else {"errors": False}), **({"stride": STRIDE} if STRIDE else {}))
c = np.asarray(inf.force_coefficients, float); se = np.full(NT, np.nan)
if ERR:
    inf.compute_force_error(); se = np.asarray(inf.force_coefficients_stderr, float).reshape(-1)
if RIDGE:                                    # bumps with little data get huge opposite coefficients that cancel only where data exists
    Gm_, Mm_ = np.asarray(inf.force_G_full, float), np.asarray(inf.force_moments, float).reshape(-1)
    assert Gm_.shape == (NT, NT) and Mm_.shape == (NT,), (Gm_.shape, Mm_.shape)
    pen = np.zeros(NT); pen[:OFF] = RIDGE * (np.median(np.diag(Gm_)[:OFF]) if RABS else np.diag(Gm_)[:OFF])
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
Gm = c[OFF:OFF + 4].reshape(2, 2); mem_days = (-1 / np.real(np.linalg.eigvals(Gm))).round(1).tolist()
fit_s = time.time() - t0
print(f"fit {fit_s:.0f}s; D {np.diag(D).round(1).tolist()}; Lambda {np.round(np.diag(np.asarray(rd.get('Lambda'), float).reshape(2, 2)), 1).tolist()}; "
      f"memory {mem_days} days", flush=True)
if ERR or PASTIS:                            # interpretable units: size and significance
    for lab, idx in units:
        if not (BASIS == "bumps" and lab.startswith(("bump", "season"))):
            z = c_full[idx] / se[idx]
            sel = "" if not PASTIS else ("kept   " if lab in (kept or []) else "dropped")
            print(f"  {lab:28s} {sel} |z| max {np.nanmax(np.abs(z)):6.1f}  coef {np.round(c_full[idx][:4], 4).tolist()}", flush=True)
blk = [o2 for o2 in range(OFF + 4, NT, 4)]
mats = {lab: c[i:i + 4].reshape(2, 2) for (lab, _), i in zip([u for u in units if u[0] in ("quadratic drag", "shallow-water friction", "wind", "wind x shallow")], blk)}
SISO_OFF = OFF + 4 * (1 + DRAG + SHF + WIND + WSH)
np.savez(f"{SRC}/exp_{WIN}_{NAME}.npz", c=c, se=se, D=D, NF=NF, H=H, SISO=SISO, SISO_OFF=SISO_OFF, RIDGE=RIDGE, units=np.array([u[0] for u in units]), kept=np.array(kept or []),
         CF=CF if BASIS == "bumps" else np.zeros((0, 2)), SIG=SIG if BASIS == "bumps" else 0.0, ISO=ISO, SHF=SHF, WIND=WIND, DRAG=DRAG)
if WIN == "ALL":
    sys.exit(0)

# ---- forecasts -------------------------------------------------------------------------------------------
N1, X0, DX = 1001, -5000.0, 10.0
g = X0 + DX * np.arange(N1); P = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
FG = []                                      # one force grid per season block: F_b(x) = fields(x) @ c_b
for b in range(NBLK):
    cb = c[b * NF:(b + 1) * NF]
    Fb = np.concatenate([fields(np, P[i:i + 20000]) @ cb for i in range(0, len(P), 20000)]).reshape(N1, N1, 2) if NF else np.zeros((N1, N1, 2))
    FG.append({"x": Fb[..., 0], "y": Fb[..., 1]})
Xv = fx[["x", "y"]].values; seg, day = fx.seg.values, fx.day.values; yv = yr(fx.day)
def force(x, v, t, w):
    s = np.eye(4)[SEASON_OF([int(t)])[0]] if S4 else (np.r_[1.0, season(t)] if H else [1.0])
    f = sum(s[b] * np.stack([grid_at(np, FG[b], "x", x), grid_at(np, FG[b], "y", x)], -1) for b in range(NBLK) if s[b]) + v @ Gm.T
    if DRAG: f = f + (v * np.sqrt((v ** 2).sum(-1, keepdims=True) + 1e-6)) @ mats["quadratic drag"].T
    if SHF: f = f + (v * shallow(np, x)[:, None]) @ mats["shallow-water friction"].T
    if WIND: f = f + w @ mats["wind"].T
    if WSH: f = f + (w * shallow(np, x)[:, None]) @ mats["wind x shallow"].T
    if SISO:
        s = SEASON_OF([int(t)])[0]
        if s: f = f + iso_fields(np, x) @ c[SISO_OFF + 2 * (s - 1):SISO_OFF + 2 * s]
    if FD:
        hm = np.array([fn((h + 1) * OMEGA * t) for h in range(FD) for fn in (np.cos, np.sin)])
        f = f + iso_fields(np, x) @ sum(hm[j] * c[FD_OFF + 2 * j:FD_OFF + 2 * j + 2] for j in range(2 * FD))
    if SPRO:
        s = SEASON_OF([int(t)])[0]
        if s: f = f + np.einsum("nij,j->ni", ring(np, x), c[NT - 3 * NPR + (s - 1) * NPR:NT - 3 * NPR + s * NPR])
    return f
S = []
for _, gg in fx[(yv >= V0Y) & (yv <= V1Y)].groupby("seg"):
    d, idx = gg.day.values, gg.index.values
    for i in range(0, len(gg), STEP):
        j = np.searchsorted(d, d[i] + DAYS)
        if j < len(gg) and d[j] == d[i] + DAYS:
            S.append((idx[i], idx[j]))
if ALLENDS:                                  # same starts (moving bergs); the end may be a grounded position
    end = {(s_, d_): k_ for k_, (s_, d_) in enumerate(zip(allfx.seg.values, allfx.day.values))}
    S = [(a, end[(seg[a], day[a] + DAYS)]) for _, gg in fx[(yv >= V0Y) & (yv <= V1Y)].groupby("seg") for a in gg.index.values[::STEP]
         if (seg[a], day[a] + DAYS) in end]
    XE = allfx[["x", "y"]].values[[b for _, b in S]]
    print(f"all-ends test set: {len(S)} forecasts, {allfx.grounded.values[[b for _, b in S]].mean():.0%} end grounded", flush=True)
else:
    XE = Xv[[b for _, b in S]]
if GROUND:                                   # daily chances to ground / break free by smoothed depth, from training years only
    E_G = [200, 400, 600, 1000, 2000]
    hsA = grid_at(np, GRID, "hs", allfx[["x", "y"]].values); bA = np.digitize(hsA, E_G)
    nx_ = (allfx.seg.values[1:] == allfx.seg.values[:-1]) & (np.diff(allfx.day.values) == 1) & (yr(allfx.day)[:-1] <= TRAIN_END)
    g0_, g1_, b0_ = allfx.grounded.values[:-1][nx_], allfx.grounded.values[1:][nx_], bA[:-1][nx_]
    PG = np.array([((~g0_) & g1_ & (b0_ == q)).sum() / max(((~g0_) & (b0_ == q)).sum(), 1) for q in range(6)])
    PF = np.array([(g0_ & (~g1_) & (b0_ == q)).sum() / max((g0_ & (b0_ == q)).sum(), 1) for q in range(6)])
    print("ground/day", PG.round(4).tolist(), "free/day", PF.round(4).tolist(), flush=True)
def v0(i, n=4):
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(Xv[j] - Xv[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)
L = np.linalg.cholesky(2 * DSCALE * D + 1e-9 * np.eye(2)); hh = 1.0 / SUB
if WIND and ("clim" in WMODES or "lead7" in WMODES):
    wind.climatology(TRAIN_END)
def draw(rng, shape):
    if NOISE.startswith("t"):
        nu = float(NOISE[1:]); return rng.standard_t(nu, shape) * np.sqrt((nu - 2) / nu)
    return rng.standard_normal(shape)
i0s = np.array([a for a, _ in S])
def simulate(i0, k, WM, n=NP):            # one forecast: n paths for 30 days from start i0; None if the model blew up
    rng = np.random.default_rng(1000 + k)    # same noise per forecast in every run: paired comparisons
    x = np.repeat(Xv[i0][None], n, 0).astype(float); v = np.repeat(v0(i0)[None], n, 0)
    rg = np.random.default_rng(5000 + k); stuck = np.zeros(n, bool)   # separate stream: the drift noise stays paired with other runs
    for st in range(DAYS * SUB):
        t = day[i0] + st * hh
        w = None
        if WIND:
            if WM == "known": w = wind.at(x[:, 0], x[:, 1], np.full(n, day[i0] + st // SUB))
            elif WM == "persist": w = wind.at(x[:, 0], x[:, 1], np.full(n, day[i0]))
            elif WM == "lead7" and st // SUB < 7: w = wind.at(x[:, 0], x[:, 1], np.full(n, day[i0] + st // SUB))   # weather-forecast range: real wind, then the monthly mean
            else: w = wind.clim_at(x[:, 0], x[:, 1], np.full(n, day[i0] + st // SUB))
        v = v + force(x, v, t, w) * hh + np.sqrt(hh) * draw(rng, x.shape) @ L.T
        if GROUND: v[stuck] = 0.0
        x = x + v * hh
        if GROUND and st % SUB == SUB - 1 and np.isfinite(x).all():
            q = np.digitize(grid_at(np, GRID, "hs", x), E_G); u = rg.random(n)
            stuck = np.where(stuck, u >= PF[q], u < PG[q])
        if not np.isfinite(x).all():
            return None                      # unstable model: counted as a 10,000 km miss below
    return x
for WM in (WMODES if WIND else ["known"]):
  err, d2, mus, cls = [], [], [], []
  for k, (i0, i1) in enumerate(S):
    x = simulate(i0, k, WM)
    if x is None:
        err.append(1e4); d2.append(np.inf); mus.append(Xv[i0]); cls.append(np.full((NP, 2), 1e4, np.float32)); continue
    mu, C = x.mean(0), np.cov(x.T) + 1e-6 * np.eye(2); r = XE[k] - mu
    err.append(np.hypot(*r)); d2.append(r @ np.linalg.solve(C, r)); mus.append(mu); cls.append(x.astype(np.float32))
  err, d2 = np.array(err), np.array(d2)
  np.savez(f"{SRC}/detail_x_{WIN}_{NAME}{'' if WM == 'known' else '_' + WM}.npz", err=err, d2=d2, x0=Xv[i0s], seg=seg[i0s], mu=np.array(mus), xe=XE, cl=np.array(cls))   # cl: the forecast clouds, for probabilistic scores
  print(f"wind {WM}: err {np.median(err):.1f} in90 {(d2 <= 4.605).mean():.1%}", flush=True)
if "trainpred" in A:                         # SFI's 30-day mean forecast on training starts (in-sample), for a model of SFI's leftover error
    TS = [(a, end[(seg[a], day[a] + DAYS)]) for _, gg in fx[yv <= TRAIN_END].groupby("seg") for a in gg.index.values[::STEP] if (seg[a], day[a] + DAYS) in end]
    tm = []
    for k, (a, b) in enumerate(TS):
        x = simulate(a, 100000 + k, "known", n=100); tm.append(x.mean(0) if x is not None else Xv[a])
    np.savez(f"{SRC}/trainpred_{WIN}_{NAME}.npz", a=np.array([p[0] for p in TS]), xe=allfx[["x", "y"]].values[[p[1] for p in TS]], mu=np.array(tm), seg=seg[[p[0] for p in TS]])
    print(f"train predictions: {len(TS)} starts", flush=True)
still = f"{SRC}/detail_x_{WIN}_stays-put{STEP}{'_ae' if ALLENDS else ''}.npz"
if True:
    e0 = np.array([np.hypot(*(XE[k] - Xv[a])) for k, (a, b) in enumerate(S)]); np.savez(still, err=e0, d2=np.full(len(S), np.inf), x0=Xv[i0s], seg=seg[i0s])
print(json.dumps(dict(win=WIN, name=NAME, terms=NT, fit_s=round(fit_s), forecasts=len(S), err_km=round(float(np.median(err)), 1),
                      in90=round(float((d2 <= 4.605).mean()), 3), memory_days=mem_days, kept=kept)), flush=True)
