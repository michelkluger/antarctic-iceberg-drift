"""Data for docs/story.html: everything projected to world pixels (EPSG:3031 km -> px). Writes docs/story-data.js.
Usage: story_data.py"""
import json, numpy as np, pandas as pd
R = r"C:/Users/miche/iceberg-drift/"
CX, CY, S = 2600, 1500, 0.315          # world px of the pole, px per km (map radius ~4600 km)
def px(x, y): return CX + np.asarray(x)*S, CY - np.asarray(y)*S
def rdp(P, eps):
    if len(P) < 3: return P
    keep = np.zeros(len(P), bool); keep[0] = keep[-1] = True; st = [(0, len(P)-1)]
    while st:
        a, b = st.pop(); A, B = P[a], P[b]; seg = B - A; L = np.hypot(*seg); idx = np.arange(a+1, b)
        if not len(idx): continue
        d = np.abs(seg[0]*(P[idx,1]-A[1]) - seg[1]*(P[idx,0]-A[0]))/L if L > 0 else np.hypot(*(P[idx]-A).T)
        i = idx[np.argmax(d)]
        if d.max() > eps: keep[i] = True; st += [(a, i), (i, b)]
    return P[keep]
def path(P, nd=0): return "M" + " ".join(f"{x:.{nd}f},{y:.{nd}f}" for x, y in P)
inside = lambda P: np.hypot(P[:,0]-CX, P[:,1]-CY) < 1460
out = {"CX": CX, "CY": CY, "S": S}
F = json.load(open(R + "out/forces/artifact/forces.json"))
out["coast"] = [path(rdp(np.c_[px(c["r"][0::2], c["r"][1::2])], 0.6)) for c in F["coast"] if len(c["r"]) >= 8]
fx = pd.read_parquet(R + "out/forces/fixes.parquet").sort_values(["seg", "day"])
fx["year"] = pd.to_datetime(fx["date"]).dt.year
tr, tr9 = [], []
for seg, g in fx.groupby("seg", sort=False):
    P = np.c_[px(g.x.to_numpy(), g.y.to_numpy())]; P = P[inside(P)]
    if len(P) < 3: continue
    p = path(rdp(P, 0.9)); tr.append(p)
    if 1992 <= g.year.min() <= 1999: tr9.append(p)
out["tracks"], out["tracks9299"] = "".join(tr), "".join(tr9)
# A68a: daily fixes and a 5-day running mean
a = fx[fx.name.str.lower() == "a68a"].drop_duplicates("day")
if a.empty: a = fx[fx.name.str.upper().str.startswith("A68")].drop_duplicates("day")
ax, ay = px(a.x.to_numpy(), a.y.to_numpy())
sm = pd.DataFrame({"x": ax, "y": ay}).rolling(7, center=True, min_periods=1).mean()
out["a68"] = {"name": str(a.name.iloc[0]), "d0": str(a.date.iloc[0])[:10], "d1": str(a.date.iloc[-1])[:10], "n": len(a),
              "pts": [[round(float(x), 2), round(float(y), 2)] for x, y in zip(ax, ay)],
              "smooth": [[round(float(x), 2), round(float(y), 2)] for x, y in zip(sm.x, sm.y)],
              "dates": [str(d)[:10] for d in a.date]}
# grounded fixes, one dot per 25 km cell
gr = fx[fx.grounded.astype(bool)]
gx, gy = px(gr.x.to_numpy(), gr.y.to_numpy())
cells = pd.DataFrame({"i": (gr.x//25).astype(int), "j": (gr.y//25).astype(int), "x": gx, "y": gy}).drop_duplicates(["i", "j"])
out["grounded"] = [[round(float(x), 1), round(float(y), 1)] for x, y in zip(cells.x, cells.y)]
# densest grounded 200 km box
H = pd.DataFrame({"i": (gr.x//200).astype(int), "j": (gr.y//200).astype(int)}).value_counts()
bi, bj = H.index[0]; bx, by = px((bi+0.5)*200, (bj+0.5)*200); out["bank"] = [float(bx), float(by)]
# learned drift field, every 2nd cell where data is near
g = F["grid"]; n = g["n"]; X0, st = g["x0"], g["step"]
fxv, fyv, near = (np.array(g[k], float).reshape(n, n) for k in ("fx", "fy", "near"))
arr = []
thr = np.nanpercentile(near[near > 0], 40)
for j in range(0, n, 2):
    for i in range(0, n, 2):
        if not np.isfinite(fxv[j, i]) or near[j, i] < thr: continue
        x, y = X0 + (i+0.5)*st, X0 + (j+0.5)*st
        wx, wy = px(x, y)
        if np.hypot(wx-CX, wy-CY) > 1450: continue
        arr.append([round(float(wx), 1), round(float(wy), 1), round(float(fxv[j, i]), 2), round(float(-fyv[j, i]), 2)])
out["field"] = arr; out["field_note"] = f"grid {st:.0f} km, every 2nd cell, near >= p40"
# drifters
def dlines(df, key, eps, every=1):
    ids = df[key].unique()[::every]; d = df[df[key].isin(ids)]; res = []
    for k, q in d.groupby(key, sort=False):
        lat, lon = q.lat.to_numpy(), q.lon.to_numpy()
        rho = 12430.0*np.tan(np.pi/4 + np.radians(lat)/2)
        P = np.c_[px(rho*np.sin(np.radians(lon))*(6378.137/6378.137), rho*np.cos(np.radians(lon)))]; P = P[inside(P)]
        if len(P) > 2: res.append(path(rdp(P, eps)))
    return "".join(res)
out["seaice"] = dlines(pd.read_parquet(R + "raw/drifters/pangaea_seaice.parquet").sort_values(["id", "time"]), "id", 2.0)
out["noaa"] = dlines(pd.read_parquet(R + "raw/drifters/gdp_daily_s50.parquet").sort_values(["id", "time"]), "id", 2.5, 3)
lat, lon = np.array([-74.5]*11 + [-68]*11), np.r_[np.arange(-120, -79, 4), np.arange(-80, -121, -4)]
rho = 12430.0*np.tan(np.pi/4 + np.radians(lat)/2); gp = np.c_[px(rho*np.sin(np.radians(lon)), rho*np.cos(np.radians(lon)))]
out["gap"] = path(gp) + "Z"; out["gapc"] = [float(gp[:, 0].mean()), float(gp[:, 1].mean())]
out["summary"] = F["summary"]
open(R + "docs/story-data.js", "w").write("const D = " + json.dumps(out, separators=(",", ":")) + ";\n")
print({k: (len(v) if hasattr(v, "__len__") else v) for k, v in out.items() if k not in ("summary",)})
print("a68", out["a68"]["name"], out["a68"]["d0"], out["a68"]["d1"], out["a68"]["n"], "bank", out["bank"], "kB", len(json.dumps(out))//1024)
