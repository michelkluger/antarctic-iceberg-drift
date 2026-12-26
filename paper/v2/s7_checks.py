from common import *
import json
E = pd.read_csv(OUT + "releases.csv"); dt = dates(E.day); E["m"], E["dom"], E["y"] = dt.month, dt.day, dt.year; E["sensor"] = E.berg.str.split("/").str[1].str.split("#").str[0]; X = pd.read_csv(OUT + "release_month.csv")
print("January releases by day of month", E[E.m == 1].dom.value_counts().sort_index().to_dict()); print("all by day of month, 1-3:", E.dom.value_counts().sort_index().head(3).to_dict(), "mean per day", round(len(E) / 30.4, 1)); print("1 Jan by year", E[(E.m == 1) & (E.dom <= 2)].y.value_counts().sort_index().to_dict())
print("exit step km quantiles", E.step.quantile([.1, .25, .5, .75, .9]).round(1).tolist(), "gap>1 d", (E.gap > 1).sum(), "by sensor", E.sensor.value_counts().to_dict()); print("same-day releases on many tracks", E.groupby("day").size().sort_values(ascending=False).head(8).to_dict())
f = pd.read_parquet(OUT + "tracks.parquet"); g = f.groupby("seg"); s = np.hypot(g.x.diff(), g.y.diff()); one = (g.day.diff() == 1) & (f.past30 < 15); D = dates(f.day); jj = one & (s > 10); print("one-day jumps over 10 km by stuck bergs", int(jj.sum()), "of", int(one.sum()), "| by month per 10,000 days", {m: round(1e4 * (jj & (D.month == m)).sum() / (one & (D.month == m)).sum(), 1) for m in range(1, 13)}); j1 = (D.month == 1) & (D.day == 1); print("on 1 Jan", int((jj & j1).sum()), "of", int((one & j1).sum()))
def rr(k, w):
    F_ = np.unique(f.family); fam = f.family
    c = lambda a: a.groupby(fam).sum().reindex(F_).fillna(0).values * 1.
    e1, e0, x1, x0 = c(k & w), c(k & ~w), c(ok & w), c(ok & ~w); J = np.random.default_rng(0).integers(0, len(F_), (2000, len(F_))); r = lambda i: (e1[i].sum() / x1[i].sum()) / (e0[i].sum() / x0[i].sum()); return int(k.sum()), round(r(slice(None)), 2), np.nanpercentile([r(i) for i in J], [2.5, 97.5]).round(2)
# second definition, close to the project's: at rest for 90 days (never over 15 km from today's place), then over 25 km away 30 days later
T = Tracks(f); d = f.day.values; rest = np.ones(len(f), bool)
for q in range(10, 91, 10): z = np.hypot(*(T.P - T.at(T.id, d - q, 2)).T); rest &= z < 15
nx = np.hypot(*(T.at(T.id, d + 30, 2) - T.P).T); ok = pd.Series(rest & np.isfinite(nx) & (d % 5 == 0) & ~((D.month == 1) & (D.day <= 2)), index=f.index); go = ok & (nx > 25); w = pd.Series(np.isin(D.month, (10, 11, 12, 1, 2, 3)), index=f.index)
print("starts at rest 90+ d", int(ok.sum()), "leave in 30 d", rr(go, w)); big = f.assign(b=(s > 10) & (g.day.diff() <= 3)).b.values; cs = np.r_[0, np.cumsum(big)]
i0 = np.arange(len(f)); key = T.id.astype(np.int64) * 100000 + d + 30; i1 = np.clip(np.searchsorted(T.key, key, side="right") - 1, i0, None); jump = cs[i1 + 1] - cs[i0 + 1] > 0
print("  without any one-step jump over 10 km", rr(go & ~jump, w)); y = D.year
for a, b in ((1992, 2008), (2009, 2026)): ok_ = ok; ok = ok_ & (y >= a) & (y <= b); print("  ", a, b, rr(go & ok, w), "no jump", rr(go & ok & ~jump, w)); ok = ok_
P = dict(zip(range(1, 13), [round(100 * go[ok & (D.month == m)].mean(), 2) for m in range(1, 13)])); print("  % leaving in 30 d by start month", P); pd.DataFrame(dict(month=range(1, 13), leave=[go[ok & (D.month == m)].mean() for m in range(1, 13)], leave_nojump=[(go & ~jump)[ok & (D.month == m)].mean() for m in range(1, 13)])).to_csv(OUT + "leave_month.csv", index=False)
# radar labels, recounted (AI-judged)
for n, lab, key_ in ((1, "radar_labels.json", "radar_chips"), (2, "radar_labels2.json", "radar_chips2")):
    L = json.load(open(R + "scripts/stopgo/" + lab))["labels"]; K = pd.DataFrame(json.load(open(RAW + key_ + "/key.json"))); K["lab"] = [L[str(q)] for q in K.n]; c = K[K.lab.isin(list("GMS"))]; lv = c[c.leave]; r = lv.lab.isin(["G", "M"]).values; print("radar set", n, "cases", len(K), "leavers clear", len(lv), "real", int(r.sum()), boot(lv.fam.values, lambda q: r[q].mean()).round(2), "summer real", int(r[lv.month.isin([10, 11, 12, 1, 2, 3])].sum()), int(lv.month.isin([10, 11, 12, 1, 2, 3]).sum()), "stayers still there", int((c[~c.leave].lab == "S").sum()), int((~c.leave).sum()), "nothing at place", int((K[K.leave].lab == "N").sum()), int((K[~K.leave].lab == "N").sum()), "families", lv.fam.nunique())
