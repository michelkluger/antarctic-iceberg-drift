"""NIC ice charts (raw/nic_charts/*.zip) -> fast-ice masks on a 5 km EPSG:3031 grid: raw/fastice_nic.npz. Usage: uv run --with pyshp --with rasterio --with pyproj python -I fastice_grid.py RAW_DIR"""
import sys, os, io, re, glob, zipfile
import numpy as np, shapefile, pandas as pd
from pyproj import CRS, Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
RAW = sys.argv[1]; STEP, LIM = 5., 3000.; n = int(2 * LIM / STEP); T = from_origin(-LIM, LIM, STEP, STEP)   # row 0 = north edge (y = +LIM)
NOPRJ = CRS.from_proj4("+proj=stere +lat_0=-90 +lat_ts=-60 +lon_0=180 +datum=WGS84 +units=m")                 # charts before 2007 carry no projection file; same extent as the later ones
def rings(s, tr):
    p = np.array(s.points)[:, :2]; x, y = tr.transform(p[:, 0], p[:, 1]); q = np.c_[x, y] / 1000; e = list(s.parts) + [len(q)]
    return [q[a:b].tolist() for a, b in zip(e[:-1], e[1:]) if b - a >= 4]
def area(r): r = np.array(r); return ((r[1:, 0] - r[:-1, 0]) * (r[1:, 1] + r[:-1, 1])).sum() / 2               # > 0 = clockwise
days, fast, ice, bad = [], [], [], []
for f in sorted(glob.glob(f"{RAW}/nic_charts/ANTARC*.zip")):
    d = re.search(r"(\d{8})", os.path.basename(f)).group(1)
    try:
        z = zipfile.ZipFile(f); nm = {x.lower(): x for x in z.namelist()}; b = [x for x in nm if x.endswith(".shp")][0][:-4]; g = lambda e: io.BytesIO(z.read(nm[b + e]))
        r = shapefile.Reader(shp=g(".shp"), dbf=g(".dbf"), shx=g(".shx")); crs = CRS.from_wkt(z.read(nm[b + ".prj"]).decode()) if b + ".prj" in nm else NOPRJ; tr = Transformer.from_crs(crs, 3031, always_xy=True)
        F, I = [], []
        for s, q in zip(r.iterShapes(), r.iterRecords()):
            q = q.as_dict(); ty = str(q.get("POLY_TYPE") or "").strip()
            if ty != "I" or not s.points: continue
            form = str(q.get("FP") or "").strip() if "FP" in q else str(q.get("CF") or "").strip()[:2]
            R = rings(s, tr)
            for sign, val in ((1, 1), (-1, 0)):                                                               # shapefile outer rings are clockwise, holes the other way
                I += [({"type": "Polygon", "coordinates": [a]}, val) for a in R if np.sign(area(a)) == sign]
            if form == "08": F += [{"type": "Polygon", "coordinates": [a]} for a in R if area(a) > 0]
        m = rasterize(F, (n, n), transform=T, dtype="uint8") if F else np.zeros((n, n), "uint8")
        # shortcut: holes in a fast-ice polygon count as fast ice (islands, bergs); the ring test only uses sea cells, so land holes drop out
        i_ = rasterize([a for a in I if a[1] == 1], (n, n), transform=T, dtype="uint8")
        days.append((pd.Timestamp(d) - pd.Timestamp("1976-01-01")).days); fast.append(np.packbits(m)); ice.append(np.packbits(i_))
        if len(days) % 60 == 1: print(d, "fast ice 1000 km2:", round(m.sum() * STEP**2 / 1e3), "ice polys", len(I), flush=True)
    except Exception as e: bad.append((d, repr(e)[:90]))
print("charts", len(days), "unreadable", len(bad), bad[:8])
np.savez_compressed(f"{RAW}/fastice_nic.npz", day=np.array(days), fast=np.array(fast), ice=np.array(ice), n=n, step=STEP, lim=LIM)
