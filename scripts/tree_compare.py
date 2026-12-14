"""SFI vs boosted trees, per test window and region, on the same 30-day forecasts.

diff = model median - best SFI median, 95% interval from resampling whole track pieces.
Region from the start position's longitude (EPSG:3031: lon = atan2(x, y)).
Usage: tree_compare.py OUT_DIR OUT_JSON
"""
import json, os, sys
import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
WIN = {"A": "2014-17", "B": "2010-13", "F": "2018-26"}
BEST = "ae_fine100_mob25"
MODELS = [(BEST, "Best SFI (coastal bumps + mobility)"), ("ae_fine100_sl_mob25", "SFI + slope current + mobility"),
          ("mc_trees", "Boosted trees (tuned)"), ("ml_gbt", "Boosted trees (default)")]
REG = [("All", lambda l: np.ones_like(l, bool)), ("East 90-135E", lambda l: (l >= 90) & (l < 135)),
       ("East 0-45E", lambda l: (l >= 0) & (l < 45)), ("Rest of Antarctica", lambda l: ~(((l >= 90) & (l < 135)) | ((l >= 0) & (l < 45))))]

def load(run, w):
    for f in (f"detail_x_{w}_{w}_{run}.npz", f"detail_x_{w}_{run}.npz"):
        if os.path.exists(os.path.join(SRC, f)):
            return np.load(os.path.join(SRC, f), allow_pickle=True)

rng = np.random.default_rng(0)
rows = []
for w in WIN:
    a = load(BEST, w)
    if a is None:
        continue
    x0 = np.asarray(a["x0"], float).reshape(len(a["err"]), -1)
    lon = np.degrees(np.arctan2(x0[:, 0], x0[:, 1])) % 360
    for run, label in MODELS:
        b = load(run, w)
        if b is None or len(b["err"]) != len(a["err"]) or not np.array_equal(b["seg"], a["seg"]):
            continue
        for reg, f in REG:
            k0 = np.where(f(lon))[0]
            seg = a["seg"][k0]; us = np.unique(seg); idx = {s: k0[seg == s] for s in us}
            r = dict(window=w, years=WIN[w], region=reg, run=run, label=label, n=int(len(k0)),
                     median=round(float(np.median(b["err"][k0])), 1), sfi_median=round(float(np.median(a["err"][k0])), 1),
                     diff=None, lo=None, hi=None, verdict="reference")
            if run != BEST:
                bs = []
                for _ in range(1000):
                    k = np.concatenate([idx[s] for s in rng.choice(us, len(us))])
                    bs.append(np.median(b["err"][k]) - np.median(a["err"][k]))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                r.update(diff=round(r["median"] - r["sfi_median"], 1), lo=round(float(lo), 1), hi=round(float(hi), 1),
                         verdict="beats SFI" if hi < 0 else "worse than SFI" if lo > 0 else "tie")
            rows.append(r)

assert rows and all(r["n"] > 0 for r in rows)
meta = [{"label": "tree_compare.py", "value": open(__file__, encoding="utf-8").read(), "type": "code", "lang": "python"},
        {"label": "Input", "value": "detail_x_*.npz forecast files (experiments.py, mobility.py, models_compare.py)"}]
json.dump({"rows": rows, "meta": meta}, open(OUT, "w", encoding="utf-8"), indent=0)
for r in rows:
    print(r["window"], r["region"][:12].ljust(12), r["run"][:20].ljust(20), r["n"], r["median"], r["diff"], r["lo"], r["hi"], r["verdict"])
