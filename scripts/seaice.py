"""NSIDC CDR monthly sea-ice concentration (raw/seaice/sic_YYYY.nc) on the EPSG:3031 grid, looked up at (x km, y km, day)."""
import glob
import numpy as np, pandas as pd


class Ice:
    def __init__(self, raw):
        import netCDF4
        fs = sorted(glob.glob(f"{raw}/seaice/sic_*.nc"))
        self.ok = len(fs) > 0
        if not self.ok:
            return
        cs, ms = [], []
        for f in fs:
            d = netCDF4.Dataset(f)
            c = np.asarray(d["cdr_seaice_conc_monthly"][:], dtype=np.float32)
            c[(c < 0) | (c > 1)] = np.nan
            t = netCDF4.num2date(d["time"][:], d["time"].units)
            cs.append(c); ms += [x.year * 12 + x.month - 1 for x in t]
            self.xg, self.yg = np.asarray(d["xgrid"][:]) / 1000, np.asarray(d["ygrid"][:]) / 1000
        self.c, self.month = np.concatenate(cs), np.array(ms)
        clim = np.stack([np.nanmean(self.c[self.month % 12 == k], 0) for k in range(12)])
        self.clim = clim
    @staticmethod
    def month_of(day):                       # months since year 0 for model days; precompute it when the days stay fixed
        dt = pd.Timestamp("1976-01-01") + pd.to_timedelta(np.atleast_1d(day), "D")
        return (dt.year * 12 + dt.month - 1).values
    def at(self, x, y, day, clim=False, mo=None):
        mo = self.month_of(day) if mo is None else mo
        xi = np.clip(np.round((x - self.xg[0]) / (self.xg[1] - self.xg[0])).astype(int), 0, len(self.xg) - 1)
        yi = np.clip(np.round((y - self.yg[0]) / (self.yg[1] - self.yg[0])).astype(int), 0, len(self.yg) - 1)
        k = np.searchsorted(self.month, mo); k = np.clip(k, 0, len(self.month) - 1)
        have = self.month[k] == mo
        val = np.where(have & (not clim), self.c[k, yi, xi], self.clim[mo % 12, yi, xi])
        return np.nan_to_num(val, nan=0.0)
