"""Daily 10 m winds (raw/wind/{src}_YEAR.npz: NCEP, or ERA5 from fetch_era5.py) at iceberg positions, in EPSG:3031 x/y and km/day."""
import glob
import numpy as np
import pandas as pd
from pyproj import Transformer

KM_PER_MS = 86.4                       # m/s -> km/day
to_ll = Transformer.from_crs(3031, 4326, always_xy=True)


class Wind:
    def __init__(self, raw, src="ncep"):
        fs = sorted(glob.glob(f"{raw}/wind/{src}_*.npz"))
        self.ok = len(fs) > 0
        if not self.ok:
            return
        zs = [np.load(f) for f in fs]
        self.lat, self.lon = zs[0]["lat"], zs[0]["lon"]
        self.day = np.concatenate([z["day"] for z in zs])          # days since 1976-01-01, like fixes.day
        self.u = np.concatenate([z["u"] for z in zs]); self.v = np.concatenate([z["v"] for z in zs])
        self.d0 = self.day[0]
        self.month = (pd.Timestamp("1976-01-01") + pd.to_timedelta(self.day, "D")).month.values - 1

    def _bil(self, U, V, x, y, ti):
        lon, lat = to_ll.transform(np.asarray(x) * 1000, np.asarray(y) * 1000)
        la = np.interp(lat, self.lat[::-1], np.arange(len(self.lat))[::-1])       # lat descending in NCEP
        lo = (np.asarray(lon) % 360) / (self.lon[1] - self.lon[0])
        i0, j0 = np.floor(la).astype(int), np.floor(lo).astype(int); a, b = la - i0, lo - j0
        i1, j1 = np.minimum(i0 + 1, len(self.lat) - 1), (j0 + 1) % len(self.lon)
        def bil(F):
            return (1 - a) * (1 - b) * F[ti, i0, j0] + (1 - a) * b * F[ti, i0, j1] + a * (1 - b) * F[ti, i1, j0] + a * b * F[ti, i1, j1]
        u, v = bil(U), bil(V)
        r = np.radians(lon)
        return np.stack([u * np.cos(r) + v * np.sin(r), -u * np.sin(r) + v * np.cos(r)], -1) * KM_PER_MS

    def at(self, x, y, day):
        """Wind (km/day) in EPSG:3031 x/y at positions (km) and integer days."""
        ti = np.clip(np.asarray(day) - self.d0, 0, len(self.day) - 1).astype(int)
        return self._bil(self.u, self.v, x, y, ti)

    def climatology(self, last_year):
        """Monthly-mean wind over the years up to last_year: the best guess when the real wind is unknown."""
        yr = (pd.Timestamp("1976-01-01") + pd.to_timedelta(self.day, "D")).year.values
        keep = yr <= last_year
        self.cu = np.stack([self.u[keep & (self.month == m)].mean(0) for m in range(12)])
        self.cv = np.stack([self.v[keep & (self.month == m)].mean(0) for m in range(12)])

    def clim_at(self, x, y, day):
        ti = self.month[np.clip(np.asarray(day) - self.d0, 0, len(self.day) - 1).astype(int)]
        return self._bil(self.cu, self.cv, x, y, ti)
