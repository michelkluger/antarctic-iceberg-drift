"""Pre-registered pick: for each side, the candidate with the lowest geometric mean of the median miss (all starts) at 7, 30, 90 days on window A.
Usage: select_best.py OUT_DIR [OUT_NAME]  -> writes OUT_DIR/choice.json (or OUT_NAME, so a later extended pick never overwrites the pre-registered one)"""
import sys, json, numpy as np
S = sys.argv[1]
d = lambda h: "" if h == 30 else f"_d{h}"
SFI = {"2b": "A_full_nowind{d}_past_gm", "mtc10": "A_mtc10_v4{d}_past_gm", "mtc10h": "A_mtc10h{d}_past_gm"}
ML = {f"{f}{t}": f"mc_{f}{t}_past{{d}}" for f in ("trees", "forest", "analogs", "torchnet", "lgbm", "xgb", "catboost", "ngboost", "gp", "gru") for t in ("plus", "plushist")}
out, n0 = {}, {}
for side, C in (("sfi", SFI), ("ml", ML)):
    sc = {}
    for k, pat in C.items():
        try:
            m = [np.median(np.load(f"{S}/detail_x_A_{pat.format(d=d(h))}.npz")["err"]) for h in (7, 30, 90)]
            ns = [len(np.load(f"{S}/detail_x_A_{pat.format(d=d(h))}.npz")["err"]) for h in (7, 30, 90)]
        except FileNotFoundError as e:
            print("missing", k, e); continue
        for h, n in zip((7, 30, 90), ns): assert n0.setdefault(h, n) == n, f"{k}: start set differs at {h} d"
        sc[k] = float(np.exp(np.mean(np.log(m)))); print(side, k, np.round(m, 1).tolist(), "geo mean", round(sc[k], 2))
    out[side] = min(sc, key=sc.get); out[side + "_scores"] = sc
json.dump(out, open(f"{S}/{sys.argv[2] if len(sys.argv) > 2 else 'choice.json'}", "w"), indent=1); print("CHOICE", out["sfi"], out["ml"])
