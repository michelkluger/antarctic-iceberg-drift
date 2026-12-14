"""Monthly GLORYS currents averaged over 0-250 m (scripts/get_currents.py), km/day in EPSG:3031 x/y."""
import glob, os
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from wind import KM_PER_MS, to_ll


class Currents:
    def __init__(self, raw, fill=False):     # fill: land cells take the nearest ocean value, so coastal interpolation is not pulled to 0
        fs = sorted(glob.glob(f"{raw}/currents/glorys_*.npz"))
        self.d = {}
        for f in fs:
            z = np.load(f); y = int(os.path.basename(f)[7:11])
            self.lat, self.lon = z["lat"], z["lon"]
            for k, mo in enumerate(z["month"]):
                u, v = z["u"][k], z["v"][k]
                if fill and np.isnan(u).any():
                    ii = distance_transform_edt(np.isnan(u), return_distances=False, return_indices=True); u, v = u[tuple(ii)], v[tuple(ii)]
                self.d[(y, int(mo))] = (np.nan_to_num(u), np.nan_to_num(v))
        self.clim = {mo: tuple(np.mean([v[c] for (yy, mm), v in self.d.items() if mm == mo], 0) for c in (0, 1)) for mo in range(1, 13)}
        print(f"currents: {len(fs)} years, {len(self.d)} months", flush=True)

    def _bil(self, U, V, x, y):
        lon, lat = to_ll.transform(np.asarray(x) * 1000, np.asarray(y) * 1000)
        la = np.interp(lat, self.lat, np.arange(len(self.lat)))
        lo = np.interp(np.asarray(lon), self.lon, np.arange(len(self.lon)))
        i0, j0 = np.floor(la).astype(int), np.floor(lo).astype(int); a, b = la - i0, lo - j0
        i1, j1 = np.minimum(i0 + 1, len(self.lat) - 1), np.minimum(j0 + 1, len(self.lon) - 1)
        bil = lambda F: (1 - a) * (1 - b) * F[i0, j0] + (1 - a) * b * F[i0, j1] + a * (1 - b) * F[i1, j0] + a * b * F[i1, j1]
        u, v = bil(U), bil(V); r = np.radians(lon)
        return np.stack([u * np.cos(r) + v * np.sin(r), -u * np.sin(r) + v * np.cos(r)], -1) * KM_PER_MS

    def _month(self, day):
        t = pd.Timestamp("1976-01-01") + pd.Timedelta(days=int(day)); return t.year, t.month

    def at(self, x, y, day):
        """That month's current; months not downloaded fall back to the month's mean."""
        yr, mo = self._month(day)
        return self._bil(*self.d.get((yr, mo), self.clim[mo]), x, y)

    def anomaly(self, x, y, day):
        """That month's current minus the month's 2014-2025 mean: what a mean drift map cannot know."""
        yr, mo = self._month(day)
        U, V = self.d.get((yr, mo), self.clim[mo]); CU, CV = self.clim[mo]
        return self._bil(U - CU, V - CV, x, y)
