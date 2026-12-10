"""Underdamped SFI on the iceberg tracks.

Fits F(x, v) = drift field (same RBF centres as the overdamped map) + linear friction on velocity,
on 1978-2013, then scores 30-day forecasts on 2014-2017 exactly like spread_experiments.py sel.
Usage: underdamped.py OUT_DIR [preset]
"""
import os, sys, json, time
import numpy as np, pandas as pd, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_forces import collection, H_F

SRC = sys.argv[1]
POS = [a for a in sys.argv[2:] if "=" not in a and a not in ("noerr", "pastis")]
PRESET = POS[0] if POS else "constant-noise"
HF = next((float(a.split("=", 1)[1]) for a in sys.argv[2:] if a.startswith("hf=")), None)   # drift basis spacing (km)
TAG = (f"_hf{HF:.0f}" if HF else "") + ("_noerr" if "noerr" in sys.argv else "") + ("_pastis" if "pastis" in sys.argv else "")
DAYS, NP, SUB = 30, 300, 4
fx = pd.read_parquet(f"{SRC}/fixes.parquet")
fx = fx[~fx.grounded].sort_values(["seg", "day"]).reset_index(drop=True)
year = (pd.Timestamp("1976-01-01") + pd.to_timedelta(fx.day, "D")).dt.year
if HF:
    from fit_forces import centres
    CF = centres(fx[(year <= 2013).values][["x", "y"]].values, HF); SIG = 0.8 * HF
else:
    CF = np.load(f"{SRC}/fit.npz")["CF"]; SIG = 0.8 * H_F
K = len(CF)
print(f"basis: {K} centres, spacing {HF or H_F:.0f} km -> {2 * K + 4} terms", flush=True)

def basis():
    from SFI.statefunc import make_basis
    Cj = jnp.asarray(CF)
    def f(x, *, v):
        phi = jnp.exp(-jnp.sum((x[None, :] - Cj) ** 2, axis=1) / (2 * SIG ** 2)); z = jnp.zeros_like(phi)
        drift = jnp.concatenate([jnp.stack([phi, z]), jnp.stack([z, phi])], axis=1)            # (2, 2K)
        fric = jnp.stack([jnp.concatenate([v, jnp.zeros(2)]), jnp.concatenate([jnp.zeros(2), v])])   # (2, 4): friction matrix
        return jnp.concatenate([drift, fric], axis=1)
    return make_basis(f, dim=2, rank=1, n_features=2 * K + 4, needs_v=True)

from SFI import UnderdampedLangevinInference
t0 = time.time()
inf = UnderdampedLangevinInference(collection(fx[(year <= 2013).values]))
inf.compute_diffusion_constant()
inf.infer_force_linear(basis(), preset=PRESET, **({"errors": False} if "noerr" in sys.argv else {}))
if "pastis" in sys.argv:                 # PASTIS (Gerardos & Ronceray 2025): one unit per bump (its x and y drift), friction kept
    np.savez(f"{SRC}/pastis_scorer.npz", M=np.asarray(inf.force_scorer.M), G=np.asarray(inf.force_scorer.G), K=K,
             c_full=np.asarray(inf.force_coefficients))          # PASTIS can be rerun (and benchmarked) without refitting
    t1 = time.time()
    r = inf.sparsify_force(groups=[[i, K + i] for i in range(K)], protected=list(range(2 * K, 2 * K + 4)))
    sup = np.asarray(inf.force_support, int)
    full = np.zeros(2 * K + 4); full[sup] = np.asarray(inf.force_coefficients, float)   # SFI returns the support's coefficients
    kept = sorted({int(i) % K for i in sup if i < 2 * K})
    print(f"PASTIS {time.time() - t1:.0f}s: kept {len(kept)} of {K} bumps", flush=True)
    np.savez(f"{SRC}/pastis_result.npz", support=sup, c=full, kept=np.array(kept))
    c = full
else:
    c = np.asarray(inf.force_coefficients, float)
rd = inf.report_dict()
D = np.asarray(rd.get("diffusion_average"), float).reshape(2, 2)
print(f"fit {time.time() - t0:.0f}s, preset {PRESET}; D (km2/day3) {D.round(2).tolist()}; Lambda {np.round(np.asarray(rd.get('Lambda'), float), 2).tolist()}", flush=True)
G = c[2 * K:].reshape(2, 2)
print("friction matrix (1/day):", G.round(3).tolist(), "-> memory", (-1 / np.real(np.linalg.eigvals(G))).round(1).tolist(), "days", flush=True)
np.savez(f"{SRC}/fit_ud_upto2013{TAG}.npz", CF=CF, c=c, D=D, sF=SIG)

def force(x, v):
    phi = np.exp(-((x[:, None, :] - CF[None]) ** 2).sum(-1) / (2 * SIG ** 2))
    return np.stack([phi @ c[:K], phi @ c[K:2 * K]], -1) + v @ G.T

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
def score(S, n, seed=1):
    rng = np.random.default_rng(seed); err, d2 = [], []
    for i0, i1 in S:
        x = np.repeat(X[i0][None], NP, 0).astype(float); v = np.repeat(v0(i0, n)[None], NP, 0)
        for _ in range(DAYS * SUB):
            v = v + force(x, v) * h + np.sqrt(h) * rng.standard_normal(x.shape) @ L.T
            x = x + v * h
        mu, C = x.mean(0), np.cov(x.T) + 1e-6 * np.eye(2); r = X[i1] - mu
        err.append(np.hypot(*r)); d2.append(r @ np.linalg.solve(C, r))
    d2 = np.array(d2)
    return dict(err_km=float(np.median(err)), in50=float((d2 <= 1.386).mean()), in90=float((d2 <= 4.605).mean()))
S = starts(year.between(2014, 2017).values)
assert len(S) == 377, len(S)           # identical forecast set to the overdamped screening
res = {}
for n in (1, 4):
    res[f"underdamped, start speed = mean of last {n} day(s)"] = s = score(S, n)
    print(f"underdamped v0 {n}-day mean: err {s['err_km']:6.1f}  in50 {s['in50']:.0%}  in90 {s['in90']:.0%}", flush=True)
json.dump(res, open(f"{SRC}/underdamped_sel_{PRESET}{TAG}.json", "w"), indent=1)
