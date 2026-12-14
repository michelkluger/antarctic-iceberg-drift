"""Score the long-horizon tuning grid (run_tune.sh) on window A and print the pick (pre-registered: lowest mean log median miss, all bergs, 90 d + 1 y)."""
import glob, os, re, sys
import numpy as np
S = sys.argv[1]
def med(f, sel):
    z = np.load(f, allow_pickle=True); e = z["err"]; g = z["gpast"]
    m = {"all": np.ones(len(e), bool), "moving": ~g, "stuck": g}[sel] & np.isfinite(e)
    return float(np.median(e[m]))
rows = {}
for f in glob.glob(f"{S}/detail_x_A_A_tn_h*_d90_gm.npz"):
    key = re.search(r"A_tn_(h[\d.]+_f[\d.]+_n[\d.]+)_d90", f).group(1); f2 = f.replace("_d90_gm", "_d365_gm")
    if "hc" in key or not os.path.exists(f2): continue
    rows[key] = [med(f, s) for s in ("all", "moving", "stuck")] + [med(f2, s) for s in ("all", "moving", "stuck")]
assert rows, "no grid results"
score = {k: 0.5 * (np.log(v[0]) + np.log(v[3])) for k, v in rows.items()}
print(f"{'setting':22s} 90d all/moving/stuck | 1y all/moving/stuck | score")
for k in sorted(rows, key=score.get):
    v = rows[k]; print(f"{k:22s} {v[0]:6.1f} {v[1]:6.1f} {v[2]:5.1f} | {v[3]:6.1f} {v[4]:6.1f} {v[5]:5.1f} | {score[k]:.3f}")
best = min(score, key=score.get); print("PICK", best, "of", len(rows))
