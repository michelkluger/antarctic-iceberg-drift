"""Forecast model for the map: underdamped SFI pruned with PASTIS (scripts/underdamped.py ... pastis).

Adds "ud" (kept centres, their drift coefficients, friction matrix, noise Cholesky) and "ud_val" (2014-2017 test) to
docs/forces/model.json; the page simulates dv = (F(x) + Gf v) dt + L dW, dx = v dt with it.
Usage: export_udmodel.py out/forces docs/forces/model.json
"""
import json, sys
import numpy as np

src, out = sys.argv[1:3]
f = np.load(f"{src}/fit_ud_upto2013_pastis.npz")
CF, c, D, sF = f["CF"], f["c"], f["D"], float(f["sF"])
K = len(CF)
kept = [int(k) for k in np.load(f"{src}/pastis_result.npz")["kept"]]
Gf = c[2 * K:].reshape(2, 2)
L = np.linalg.cholesky(2 * D + 1e-9 * np.eye(2))
key = "underdamped, start speed = mean of last 4 day(s)"
sel = json.load(open(f"{src}/underdamped_sel_constant-noise_pastis.json"))[key]
full = json.load(open(f"{src}/underdamped_sel_constant-noise.json"))[key]
m = json.load(open(out))
m["ud"] = {"C": np.round(CF[kept], 1).tolist(), "ax": c[kept].tolist(), "ay": c[[K + k for k in kept]].tolist(),
           "Gf": Gf.tolist(), "L": L.tolist(), "sF": sF, "K": K}
m["ud_val"] = {"err": sel["err_km"], "in90": sel["in90"], "err_full": full["err_km"], "in90_full": full["in90"],
               "err_still": 93.0, "forecasts": 377, "bergs": 55, "kept": len(kept)}   # stays-put and counts: 2014-2017 screening
json.dump(m, open(out, "w"), separators=(",", ":"))
print("wrote", out, "kept", len(kept), "of", K, m["ud_val"])
