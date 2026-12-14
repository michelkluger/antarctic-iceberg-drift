"""Summary of every forecast experiment for the knowledge dashboard.

For each run and test window: median 30-day miss (km), share inside the 90% area, and the change in median
against the run it was built on, with a 95% interval from resampling whole track pieces (as dmed.py).
verdict: better / worse when the interval excludes zero, else noise.
Usage: summarize_experiments.py OUT_DIR OUT_JSON
"""
import json, os, sys
import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
WIN = {"A": "2014-17", "B": "2010-13", "F": "2018-26"}
K, T, M, O = "Kept: current model, step by step", "Tried: no clear gain", "Black-box models vs current best", "Earlier tests (older, smaller scoring set)"
SPEC = [  # run, label, group, reference run (None = baseline)
    ("stays-put15_ae", "Stays put (no model)", "Baseline", None),
    ("ae_combo", "400 km drift bumps + depth terms", K, "stays-put15_ae"),
    ("ae_best", "+ seasonal depth terms + ridge", K, "ae_combo"),
    ("ae_hf200_r1", "200 km drift bumps", K, "ae_best"),
    ("ae_fine100", "+ 100 km bumps near the coast", K, "ae_hf200_r1"),
    ("ae_fine100_mob25", "+ berg mobility (recent speed)", K, "ae_fine100"),
    ("ae_fine100_sl", "Slope-current basis (new)", T, "ae_fine100"),
    ("ae_fine100_sl_mob25", "Slope current + mobility", T, "ae_fine100_mob25"),
    ("ae_fine100_fr", "Friction that varies by place (new)", T, "ae_fine100"),
    ("ae_fine100_fr_mob25", "Place friction + mobility", T, "ae_fine100_mob25"),
    ("ae_fine100_se", "Seasonal drift, East only", T, "ae_fine100"),
    ("ae_fine100_gv", "Speed-aware grounding", T, "ae_fine100"),
    ("ae_fine60", "60 km coastal bumps", T, "ae_fine100"),
    ("ae_fine100_mob50", "Stronger mobility (power 0.5)", T, "ae_fine100_mob25"),
    ("ae_hf150_r1", "150 km drift bumps", T, "ae_hf200_r1"),
    ("ae_hf200_r0.1", "Weaker ridge (0.1)", T, "ae_hf200_r1"),
    ("ae_combo_ground", "Grounding inside forecasts", T, "ae_combo"),
    ("ae_best_wind", "Wind as input (known wind)", T, "ae_best"),
    ("ae_best_wind_lead7", "Wind as input (7-day forecast)", T, "ae_best"),
    ("ae_best_wind_clim", "Wind as input (climatology)", T, "ae_best"),
    ("ae_best_fd", "Seasonal cycle on depth terms", T, "ae_best"),
    ("mc_trees", "Boosted trees (tuned)", M, "ae_fine100_mob25"),
    ("ml_gbt", "Boosted trees (default)", M, "ae_fine100_mob25"),
    ("mc_forest", "Random forest", M, "ae_fine100_mob25"),
    ("mc_analogs", "Nearest past analogs", M, "ae_fine100_mob25"),
    ("mc_torchnet", "PyTorch neural net", M, "ae_fine100_mob25"),
    ("ml_mlp", "scikit-learn neural net", M, "ae_fine100_mob25"),
    ("bumps_iso", "Push along depth contours", O, "bumps"),
    ("bumps_shf", "Shallow-water friction", O, "bumps"),
    ("combo", "Both depth terms", O, "bumps"),
    ("combo_siso", "+ seasonal depth terms", O, "combo"),
    ("combo_r1", "+ ridge", O, "combo"),
    ("polar_m8", "Polar grid instead of bumps", O, "bumps"),
    ("bumps_s4", "Four seasonal drift maps", O, "bumps"),
    ("combo_wind3", "Wind as input", O, "combo"),
    ("combo_fdepth", "Fourier seasons on depth terms", O, "combo"),
]
LADDER = {"stays-put15_ae", "ae_combo", "ae_best", "ae_hf200_r1", "ae_fine100", "ae_fine100_mob25", "ae_fine100_sl_mob25", "mc_trees", "ml_gbt"}

def load(run, w):
    for f in (f"detail_x_{w}_{w}_{run}.npz", f"detail_x_{w}_{run}.npz"):
        p = os.path.join(SRC, f)
        if os.path.exists(p):
            return np.load(p, allow_pickle=True)

rng = np.random.default_rng(0)
rows = []
for run, label, group, ref in SPEC:
    for w in WIN:
        b = load(run, w)
        if b is None:
            continue
        e = b["err"]
        r = dict(run=run, label=label, group=group, window=w, years=WIN[w], ladder=run in LADDER, n=int(len(e)),
                 median=round(float(np.median(e)), 1), in90=round(float(np.mean(b["d2"] <= 4.605)), 3) if "d2" in b.files else None,
                 ref=ref, ref_median=None, change=None, lo=None, hi=None, verdict="baseline" if ref is None else "not comparable")
        a = load(ref, w) if ref else None
        if a is not None and len(a["err"]) == len(e) and np.array_equal(a["seg"], b["seg"]):
            seg = a["seg"]; us = np.unique(seg); idx = {s: np.where(seg == s)[0] for s in us}
            bs = []
            for _ in range(1000):
                k = np.concatenate([idx[s] for s in rng.choice(us, len(us))])
                bs.append(np.median(e[k]) - np.median(a["err"][k]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            r.update(ref_median=round(float(np.median(a["err"])), 1), change=round(float(np.median(e) - np.median(a["err"])), 1),
                     lo=round(float(lo), 1), hi=round(float(hi), 1), verdict="better" if hi < 0 else "worse" if lo > 0 else "noise")
        rows.append(r)

assert rows and all(r["verdict"] != "not comparable" or r["ref"] for r in rows)
meta = [{"label": "summarize_experiments.py", "value": open(__file__, encoding="utf-8").read(), "type": "code", "lang": "python"},
        {"label": "Input", "value": "detail_x_*.npz: one 30-day forecast per test start, from experiments.py, mobility.py and models_compare.py"}]
json.dump({"rows": rows, "meta": meta}, open(OUT, "w", encoding="utf-8"), indent=0)
print(len(rows), "rows;", sum(r["verdict"] == "not comparable" for r in rows), "not comparable")
