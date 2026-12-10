"""Every daily position the fit used, for the map's "Raw tracks" layer (loaded on demand).

Usage: export_tracks.py out/forces docs/forces/tracks.json
"""
import json, sys
import pandas as pd
from export_forces import tracks

src, out = sys.argv[1:3]
fixes = pd.read_parquet(f"{src}/fixes.parquet")
t = tracks(fixes, every=1)                       # free-floating fixes, split at gaps over 3 days
json.dump({"tracks": t, "n": sum(len(a) // 2 for a in t)}, open(out, "w"), separators=(",", ":"))
print(len(t), "pieces,", sum(len(a) // 2 for a in t), "daily positions")
