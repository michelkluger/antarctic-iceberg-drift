"""Forecast model for the map: underdamped SFI, model-free preset, all drift bumps, refit on every year 1978-2026
(scripts/underdamped.py ... model-free noerr all). The test numbers come from the same setup trained on 1978-2013.

Adds "ud" (centres, drift coefficients, friction matrix, noise Cholesky) and "ud_val" (2014-2017 test, with the
PASTIS and known-wind runs for comparison) to docs/forces/model.json; the page simulates
dv = (F(x) + Gf v) dt + L dW, dx = v dt with it.
Usage: export_udmodel.py out/forces docs/forces/model.json
"""
import json, sys
import numpy as np

src, out = sys.argv[1:3]
f = np.load(f"{src}/fit_ud_all_noerr.npz")
CF, c, D, sF = f["CF"], f["c"], f["D"], np.unique(f["sF"])
assert len(sF) == 1, "the page assumes one bump width"
K = len(CF)
Gf = c[2 * K:2 * K + 4].reshape(2, 2)
L = np.linalg.cholesky(2 * D + 1e-9 * np.eye(2))
res = lambda name, key: json.load(open(f"{src}/underdamped_sel_{name}.json"))[key]
k4 = "underdamped, start speed = mean of last 4 day(s)"
full, pas = res("model-free_noerr", k4), res("constant-noise_pastis", k4)
wind = res("model-free_wind_noerr", "underdamped, 4-day start speed, known wind")
m = json.load(open(out))
m["ud"] = {"C": np.round(CF, 1).tolist(), "ax": np.round(c[:K], 5).tolist(), "ay": np.round(c[K:2 * K], 5).tolist(),
           "Gf": Gf.tolist(), "L": L.tolist(), "sF": float(sF[0]), "K": K}
m["ud_val"] = {"err": full["err_km"], "in90": full["in90"], "err_pastis": pas["err_km"], "in90_pastis": pas["in90"], "kept": 13,
               "err_wind": wind["err_km"], "err_still": 93.0, "forecasts": 377, "bergs": 55}   # stays-put and counts: 2014-2017 screening
json.dump(m, open(out, "w"), separators=(",", ":"))
print("wrote", out, K, "bumps, memory", (-1 / np.linalg.eigvals(Gf).real).round(1), "days", m["ud_val"])
