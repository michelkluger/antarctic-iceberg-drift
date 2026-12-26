from common import *
f = pd.read_parquet(OUT + "tracks.parquet"); T = Tracks(f); d = f.day.values; fam = f.family.values; past = f.past30.values; st = past < 15; mv = past >= 15
dep = bat("h", T.P); s5 = d % 5 == 0; R_ = []
for a, b in ((0, 200), (200, 350), (350, 500), (500, 1000), (1000, 2000), (2000, 9000)):
    k = np.flatnonzero(s5 & (st | mv) & (dep >= a) & (dep < b)); ci = boot(fam[k], lambda q: st[k][q].mean()); R_.append(dict(what="stuck share", lo_=a, hi_=b, n=len(k), fam=len(set(fam[k])), v=st[k].mean(), lo=ci[0], hi=ci[1])); print(R_[-1])
# chance that a moving berg is stuck 30 days later, by how far it moved in the past 30 days
key = T.id.astype(np.int64) * 100000 + d + 30; i = np.clip(np.searchsorted(T.key, key), 0, len(d) - 1); h = T.key[i] == key; nxt = np.where(h, past[i], np.nan); al = np.isfinite(nxt)
for lab, z in (("all", np.ones(len(d), bool)), ("under 500 m", dep < 500), ("over 500 m", dep >= 500)):
    for a, b in ((15, 30), (30, 60), (60, 120), (120, 240), (240, 2000)):
        k = np.flatnonzero(s5 & al & z & (past >= a) & (past < b)); y = nxt[k] < 15; ci = boot(fam[k], lambda q: y[q].mean()); R_.append(dict(what="stuck in 30 d, " + lab, lo_=a, hi_=b, n=len(k), fam=len(set(fam[k])), v=y.mean(), lo=ci[0], hi=ci[1])); print(R_[-1])
# long rests: 90+ days within 10 km of the running rest place; release = first day over 15 km away that is still over 15 km away 10 days on
ev, ex = [], []
for s in range(len(T.names)):
    j = np.flatnonzero(T.id == s); D, P = d[j], T.P[j]; a = 0
    while a < len(j):
        r = np.hypot(*(P[a:] - P[a]).T); o = np.flatnonzero(r > 15); real = None
        for q in o:
            w = np.flatnonzero((D[a:] >= D[a + q] + 5) & (D[a:] <= D[a + q] + 15))
            if len(w) and np.median(r[w]) > 15: real = q; break
        e = a + (real if real is not None else len(r) - 1); L = D[e] - D[a]
        if L >= 90:
            z = np.arange(a, e + 1); z = z[D[z] >= D[a] + 90]; ex.append(pd.DataFrame(dict(day=D[z], dt=np.minimum(np.diff(D[z], append=D[z][-1]), 5), family=fam[j[0]], depth=dep[j[z]])))
            if real is not None: ev.append(dict(day=D[e], family=fam[j[0]], berg=T.names[s], rest=L, step=np.hypot(*(P[e] - P[e - 1])), gap=D[e] - D[e - 1], depth=dep[j[e - 1]]))
        a = max(e, a + 1) if real is not None else len(j)
E, X = pd.DataFrame(ev), pd.concat(ex); X["w"] = np.isin(dates(X.day).month, (10, 11, 12, 1, 2, 3)); E["w"] = np.isin(dates(E.day).month, (10, 11, 12, 1, 2, 3)); print("long rests releases", len(E), "families", E.family.nunique(), "rest years", round(X.dt.sum() / 365.25), "median rest d", E.rest.median()); E.to_csv(OUT + "releases.csv", index=False)
def rr(ev_):
    F_ = np.unique(X.family); q = lambda t, c: t.groupby("family")[c].sum().reindex(F_).fillna(0).values; e1, e0 = q(ev_.assign(a=ev_.w * 1.), "a"), q(ev_.assign(a=~ev_.w * 1.), "a"); x1, x0 = q(X.assign(a=X.dt * X.w), "a"), q(X.assign(a=X.dt * ~X.w), "a")
    r = lambda i: (e1[i].sum() / x1[i].sum()) / (e0[i].sum() / x0[i].sum()); J = np.random.default_rng(0).integers(0, len(F_), (2000, len(F_))); return int(len(ev_)), round(r(slice(None)), 2), np.nanpercentile([r(i) for i in J], [2.5, 97.5]).round(2)
print("Oct-Mar / Apr-Sep release rate: all", rr(E), "| no one-step jump over 10 km", rr(E[(E.step <= 10)]), "| no data gap over 5 d", rr(E[E.gap <= 5]), "| no gap, no jump", rr(E[(E.gap <= 5) & (E.step <= 10)]), "| to 2008", rr(E[dates(E.day).year <= 2008]), "| 2009+ (exposure all years, ratio only)", rr(E[dates(E.day).year > 2008]))
mo = dates(E.day).month; xm = dates(X.day).month; print("per 100 rest-years by month", {m: round((mo == m).sum() / (X.dt[xm == m].sum() / 36525), 1) for m in range(1, 13)}); pd.DataFrame(dict(month=range(1, 13), n=[(mo == m).sum() for m in range(1, 13)], n_nojump=[((mo == m) & (E.step <= 10)).sum() for m in range(1, 13)], years=[X.dt[xm == m].sum() / 365.25 for m in range(1, 13)])).to_csv(OUT + "release_month.csv", index=False)
pd.DataFrame(R_).to_csv(OUT + "stops.csv", index=False)
