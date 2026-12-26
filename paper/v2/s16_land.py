"""How often do simulated end points of moving icebergs lie on land or ice shelf? Control: the observed starts and ends on the same 10 km grid. Same starts as the forecast scores (30-day history known)."""
from common import *
S = R + "out/forces/stopgo/detail_x_"; f = pd.read_parquet(OUT + "tracks.parquet"); T = Tracks(f); d = f.day.values; h30 = np.isfinite(T.at(T.id, d - 30, 2)).all(1)
ax_ = np.arange(-5000, 5001, 10); H = G["h"]
def land(x, y):
    i = np.clip(np.round((x + 5000) / 10).astype(int), 0, 1000); j = np.clip(np.round((y + 5000) / 10).astype(int), 0, 1000); return ~(H[j, i] > 0)
assert land(np.array([0.]), np.array([0.]))[0] and not land(np.array([0.]), np.array([3500.]))[0]
for L in (30, 90):
    E = T.at(T.id, d + L)
    s, o, x0, n = [], [], [], 0
    for p in sorted(glob.glob(R + "out/forces/stopgo/detail_x_?_?_m_v14" + {30: "", 90: "_d90"}[L] + ".npz")):
        z = np.load(p, allow_pickle=True); x0_, xe, day = z["x0"].astype(float), z["xe"].astype(float), z["day0"].astype(int)
        q = pd.DataFrame(dict(day=day, i=np.arange(len(day)), a=x0_[:, 0], b=x0_[:, 1])).merge(pd.DataFrame(dict(day=d, j=np.arange(len(d)), x=T.P[:, 0], y=T.P[:, 1])), on="day"); q["r"] = np.hypot(q.x - q.a, q.y - q.b); q = q[q.r < .5].sort_values("r").drop_duplicates("i").drop_duplicates("j"); i, j = q.i.values, q.j.values
        k = h30[j] & (f.past30.values[j] >= 15) & np.isfinite(E[j]).all(1); k[k] = np.hypot(*(E[j[k]] - xe[i[k]]).T) <= 1; m = i[k]; cl = z["cl"].astype(float)[m]; e = xe[m]; b = x0_[m]
        s.append(land(cl[..., 0], cl[..., 1]).mean(1)); o.append(land(e[:, 0], e[:, 1])); x0.append(land(b[:, 0], b[:, 1])); print(p.split("detail_")[-1], len(m), "simulated", s[-1].mean().round(4), "observed end", o[-1].mean().round(4), "start", x0[-1].mean().round(4))
    s, o, x0 = map(np.concatenate, (s, o, x0)); print(L, "ALL n", len(s), "simulated on land %.3f" % s.mean(), "observed on land %.3f" % o.mean(), "starts %.3f" % x0.mean())