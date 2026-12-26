from common import *
f = build_tracks(); print("raw positions", len(f), "bergs", f.berg.nunique(), "families", f.family.nunique(), "segments", f.seg.nunique(), dates(f.day.min()), dates(f.day.max()))
# 1 impossible jumps
g = f.groupby("seg"); dd = g.day.diff().values; st = np.hypot(g.x.diff(), g.y.diff()).values; v = st / dd
print("steps over 60 km/day", int((v > 60).sum()), "over 30", int((v > 30).sum()), "one-day steps", int((dd == 1).sum()))
# 2 twins: same day, under 1 km apart, 20+ days
q = f[["seg", "day", "x", "y"]].copy(); q["cx"], q["cy"] = np.round(q.x), np.round(q.y); m = q.merge(q, on=["day", "cx", "cy"]); m = m[m.seg_x < m.seg_y]; tw = m.groupby(["seg_x", "seg_y"]).size(); print("twins", tw[tw >= 20].to_dict())
# 3 repeated positions
same = (dd == 1) & (st < 0.2); print("one-day steps under 0.2 km", round(same.sum() / (dd == 1).sum(), 3)); yr = dates(f.day).year.values
print(pd.DataFrame(dict(y=yr, one=dd == 1, same=same)).groupby("y").sum().assign(share=lambda t: (t.same / t.one).round(2)).share.to_dict())
drop = [b for (a, b) in tw[tw >= 200].index]; print("dropping twin tracks", drop); f = f[~f.seg.isin(drop)].copy(); g = f.groupby("seg")
# cut a segment at impossible jumps
v = np.hypot(g.x.diff(), g.y.diff()) / g.day.diff(); f["seg"] = f.seg + "#" + (v > 60).groupby(f.seg).cumsum().astype(str); f["fresh"] = ~((g.day.diff() == 1) & (np.hypot(g.x.diff(), g.y.diff()) < 0.2)); f = f.sort_values(["seg", "day"]).reset_index(drop=True)
T = Tracks(f); d = f.day.values; past = np.hypot(*(T.P - T.at(T.id, d - 30, 2)).T); f["past30"] = past
print("state from the past 30 days: moving", int((past >= 15).sum()), "stuck", int((past < 15).sum()), "unknown", int(np.isnan(past).sum()))
f.to_parquet(OUT + "tracks.parquet"); print(f.groupby("sensor").agg(n=("day", "size"), bergs=("berg", "nunique"), a=("day", lambda s: dates(s.min()).year), b=("day", lambda s: dates(s.max()).year)))
o = pd.read_parquet(R + "out/forces/fixes.parquet"); o["berg"] = o.name.str.lower(); j = f.merge(o[["berg", "sensor", "day", "x", "y"]], on=["berg", "sensor", "day"], how="outer", suffixes=("", "2"), indicator=True); print("against project tracks", j._merge.value_counts().to_dict(), "max difference km", np.nanmax(np.hypot(j.x - j.x2, j.y - j.y2)))
print("bergs with a length", f[f.length.notna()].berg.nunique(), "length quartiles km", f.groupby("berg").length.max().quantile([.1, .5, .9]).round(0).tolist())
