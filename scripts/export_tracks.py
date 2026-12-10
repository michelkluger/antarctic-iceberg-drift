"""Every daily position the fit used, for the map's "Raw tracks" layer (loaded on demand), with each piece's
start year (the layer colours tracks by year).

Usage: export_tracks.py out/forces docs/forces/tracks.json
"""
import json, sys
import numpy as np
import pandas as pd

src, out = sys.argv[1:3]
fixes = pd.read_parquet(f"{src}/fixes.parquet")
tracks, years = [], []
for _, g in fixes[~fixes.grounded].groupby("seg"):                 # same pieces as export_forces.tracks(every=1)
    d = g.day.values; xy = g[["x", "y"]].values
    brk = np.flatnonzero(np.diff(d) > 3) + 1                       # gaps over 3 days stay gaps
    for a, b in zip(np.r_[0, brk], np.r_[brk, len(g)]):
        if b - a >= 2:
            tracks.append(np.round(xy[a:b]).astype(int).ravel().tolist())
            years.append(int(pd.Timestamp(g.date.values[a]).year))
order = np.argsort(years, kind="stable")                          # oldest first: recent tracks draw on top
tracks, years = [tracks[i] for i in order], [years[i] for i in order]
json.dump({"tracks": tracks, "year": years, "n": sum(len(a) // 2 for a in tracks)}, open(out, "w"), separators=(",", ":"))
print(len(tracks), "pieces,", sum(len(a) // 2 for a in tracks), "daily positions,", min(years), "-", max(years))
