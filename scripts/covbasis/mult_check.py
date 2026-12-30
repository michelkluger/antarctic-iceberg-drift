"""Is the linear pair (Ito acceleration, D(v)) good enough to simulate from, at our time step? No fields, known truth. Rule in stopgo/PREREG.md, 2026-12-28."""
import os; os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np
from SFI import TrajectoryCollection, UnderdampedLangevinInference
from SFI.bases import V, identity_matrix_basis
from SFI.statefunc.basis import Basis
G, S2, B2 = 0.26, 14.85, 0.1756
def step(v, g, s2, b2, dt, r):                      # exact covariance 2 dt (s2 I + b2 v v^T)
    return v - g * v * dt + np.sqrt(2 * dt * s2) * r.normal(size=v.shape) + np.sqrt(2 * dt * b2) * v * r.normal(size=(len(v), 1))
def paths(g, s2, b2, n, days, r, h, burn=30, v=None):
    x = np.zeros((n, 2)); v = r.normal(0, 6, (n, 2)) if v is None else v.copy(); out = []; k = round(1 / h)
    for d in range(days + burn):
        if d == burn: x[:] = 0
        if d >= burn: out.append(x.copy())
        for _ in range(k): v = step(v, g, s2, b2, h, r); x = x + v * h
    return np.stack(out, 1)
v_ = V(dim=2); Q = identity_matrix_basis(2) & Basis.einsum("i,j->ij", v_, v_)
print("true: friction", G, "s2", S2, "b2", B2)
for noise in (0., 2.6):
    for method in ("model-free", "drift-corrected"):
        R = []
        for seed in range(31, 36):
            r = np.random.default_rng(seed); X = paths(G, S2, B2, 200, 200, r, .02); X = X + r.normal(0, noise, X.shape)
            inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=X.transpose(1, 0, 2), t=np.arange(200.), time_origin=0), max_memory_gb=2)
            inf.compute_diffusion_constant(); inf.infer_force_linear(v_, preset="model-free"); inf.infer_diffusion_linear(Q, method=method)
            R.append([-float(np.ravel(inf.force_coefficients)[0]), *np.ravel(inf.diffusion_coefficients).astype(float), float(np.trace(np.reshape(inf.report_dict()["diffusion_average"], (2, 2)))) / 2])
        R = np.array(R); m = R.mean(0); print(f"noise {noise} {method:15s} friction {m[0]:.3f} s2 {m[1]:.2f} b2 {m[2]:.4f} constant D {m[3]:.2f}   sd over seeds", R.std(0, ddof=1).round(4), flush=True)
        r = np.random.default_rng(9); q = lambda P, d: np.percentile(np.hypot(*P[:, d].T), [50, 90, 99]).round(0)
        T = {"truth": paths(G, S2, B2, 20000, 91, r, .02), "pair, D(v)": paths(m[0], m[1], m[2], 20000, 91, r, .25), "same drift, constant D": paths(m[0], m[3], 0., 20000, 91, r, .25)}
        for n, P in T.items(): print(f"    {n:24s} distance km, 50/90/99%: 10 d {q(P, 10)}  30 d {q(P, 30)}  90 d {q(P, 90)}", flush=True)
print("DONE")
