from common import *
f = pd.read_parquet(OUT + "tracks.parquet"); T = Tracks(f); d = f.day.values; H = 10
E = T.at(T.id, d + H); fresh_end = np.zeros(len(f), bool); k = T.id.astype(np.int64) * 100000 + d + H; i = np.clip(np.searchsorted(T.key, k), 0, len(k) - 1); h = T.key[i] == k; fresh_end[h] = f.fresh.values[i[h]]
m = f[["seg", "family", "berg", "sensor", "day", "x", "y", "length", "past30", "fresh"]].copy(); m["x2"], m["y2"], m["fresh2"] = E[:, 0], E[:, 1], fresh_end
p10 = T.P - T.at(T.id, d - 10, 1); m["px"], m["py"] = p10.T; m = m[m.x2.notna() & (m.day % 5 == 0)].reset_index(drop=True)
P = m[["x", "y"]].values; m["depth"], m["gx"], m["gy"] = bat("hs", P), bat("gx", P), bat("gy", P); m["ice"] = IceCover().at(P, m.day.values); dt = dates(m.day); m["month"], m["year"] = dt.month.values, dt.year.values
lon, lat = INV.transform(m.x * 1000, m.y * 1000); m["lon"], m["lat"] = lon, lat; m["sp"] = np.hypot(m.x2 - m.x, m.y2 - m.y) / H
print("10-day moves", len(m), "moving", (m.past30 >= 15).sum(), "families", m[m.past30 >= 15].family.nunique(), "speed>40", (m.sp > 40).sum()); m = m[m.sp <= 40]; m.to_parquet(OUT + "moves.parquet")
