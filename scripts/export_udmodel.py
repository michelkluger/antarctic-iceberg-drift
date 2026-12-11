"""Forecast model for the map: underdamped SFI (model-free preset) with the drift bumps plus two depth terms
(flow along depth contours, extra friction in shallow water), refit on every year 1978-2026:
    experiments.py out/forces ALL_combo win=ALL basis=bumps hf=400 isobath shalfric
The test numbers come from the same setup trained on 1978-2017 and tested once on 2018-2026 (win=F).

Adds "ud" and "ud_val" to docs/forces/model.json; the page simulates
    dv = (F(x) + E(x) + Gf v + s(x) Sf v) dt + L dW,   dx = v dt
F: bumps (C, ax, ay, sF); E: depth-contour force and s: shallow-water factor, both on a coarse grid (dg).
Usage: export_udmodel.py out/forces docs/forces/model.json RAW_DIR
"""
import base64, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bathy import grid_at

src, out, raw = sys.argv[1:4]
f = np.load(f"{src}/exp_ALL_ALL_best.npz")   # experiments.py out/forces ALL_best win=ALL basis=bumps hf=400 isobath shalfric sisobath ridge=0.1 ridgeabs
c, D, CF, SIG = f["c"], f["D"], f["CF"], float(f["SIG"])
assert bool(f["ISO"]) and bool(f["SHF"]) and bool(f["SISO"]) and not bool(f["WIND"]) and not bool(f["DRAG"])
SO = int(f["SISO_OFF"]); S3 = c[SO:SO + 6].reshape(3, 2)     # extra along-contour / down-slope force in MAM, JJA, SON (DJF is the base)
K = len(CF); NF = 2 * K + 2
iso, Gf, Sf = c[2 * K:2 * K + 2], c[NF:NF + 4].reshape(2, 2), c[NF + 4:NF + 8].reshape(2, 2)
L = np.linalg.cholesky(2 * D + 1e-9 * np.eye(2))
B = np.load(os.path.join(raw, "bathy", "depth_3031_10km.npz")); G = {k: B[k].astype(float) for k in B.files}
X0, ST, N = -4500.0, 30.0, 301
g = X0 + ST * np.arange(N); P = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
gx, gy = grid_at(np, G, "gx", P) / 50, grid_at(np, G, "gy", P) / 50
ex, ey = iso[0] * gx - iso[1] * gy, iso[0] * gy + iso[1] * gx          # down-slope and along-contour terms
bump = lambda Q: np.exp(-((Q[:, None, :] - CF[None]) ** 2).sum(-1) / (2 * SIG ** 2))
ex, ey = ex + bump(P) @ c[:K], ey + bump(P) @ c[K:2 * K]                 # bake the drift bumps in: the page only looks the force up
# self-check: bilinear lookup of the baked grid vs the exact bump sum, at random points inside the grid
Q = np.random.default_rng(0).uniform(-3000, 3000, (2000, 2)); fi = (Q - X0) / ST; i0 = np.floor(fi).astype(int); t = fi - i0
bil = lambda A: sum(A.reshape(N, N)[i0[:, 1] + dj, i0[:, 0] + di] * (t[:, 0] if di else 1 - t[:, 0]) * (t[:, 1] if dj else 1 - t[:, 1]) for di in (0, 1) for dj in (0, 1))
gq = lambda nm: grid_at(np, G, nm, Q) / 50
exq = bump(Q) @ c[:K] + iso[0] * gq("gx") - iso[1] * gq("gy")
print("baked grid vs exact force: median abs diff", round(float(np.median(np.abs(bil(np.round(100 * ex) / 100) - exq))), 4), "km/day^2; force median", round(float(np.median(np.abs(exq))), 3))
sh = np.exp(-np.clip(grid_at(np, G, "hs", P), 0, None) / 500.0)
def fin(name):                                # final test 2018-2026, all 30-day ends (grounded or not); see experiments.py allends
    z = np.load(f"{src}/detail_x_{name}.npz", allow_pickle=True); return z
B_, P_, S_ = fin("F_F_ae_best"), fin("F_F_ae_combo"), fin("F_stays-put15_ae")
m = json.load(open(out))
m["ud"] = {"S3": np.round(S3, 4).tolist(), "Gf": Gf.tolist(), "Sf": Sf.tolist(), "L": L.tolist(), "sF": SIG, "K": K,
           "dg": {"x0": X0, "step": ST, "n": N, "ex": np.round(100 * ex).astype(int).tolist(), "ey": np.round(100 * ey).astype(int).tolist(),
                  "sh": np.round(1000 * sh).astype(int).tolist(),
                  "gx": np.round(1000 * gx).astype(int).tolist(), "gy": np.round(1000 * gy).astype(int).tolist()},   # slope /50, x1000: seasonal depth force              # ex, ey x100; sh x1000
           # land and ice shelves (ETOPO ice surface above sea level) on the 10 km grid, as a base64 bitmask, row-major from X0=-5000
           "land": {"x0": -5000.0, "step": 10.0, "n": int(G["h"].shape[0]), "bits": base64.b64encode(np.packbits((G["h"] <= 0).ravel())).decode()}}
m["ud_val"] = {"err": round(float(np.median(B_["err"])), 1), "in90": round(float((B_["d2"] <= 4.605).mean()), 3),
               "err_prev": round(float(np.median(P_["err"])), 1), "err_still": round(float(np.median(S_["err"])), 1),
               "forecasts": int(len(B_["err"])), "bergs": int(len({s.split("/")[0] for s in B_["seg"]}))}
m["ud"]["gr"] = json.load(open(f"{src}/grounding_rates.json"))     # daily ground / break-free chances by depth (grounding_rates.py)
json.dump(m, open(out, "w"), separators=(",", ":"))
print("wrote", out, K, "bumps; along-contour", np.round(iso, 3), "; shallow friction", Sf.round(2).tolist(), m["ud_val"])
