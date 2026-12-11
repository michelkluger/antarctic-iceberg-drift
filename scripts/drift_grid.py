"""The drift map (a sum of Gaussian bumps) precomputed on a fine grid and read back by bilinear lookup.

Forecast scoring evaluates the map 300 paths x 120 steps x 377 forecasts times; summing every bump each time
dominated the scoring.  At 20 km the lookup differs from the exact sum by far less than the map's own error.
"""
import numpy as np


class DriftGrid:
    def __init__(self, CF, sig, cx, cy, step=20.0, pad=1500.0):
        sig = np.broadcast_to(np.asarray(sig, float), (len(CF),))
        lo, hi = CF.min(0) - pad, CF.max(0) + pad      # 1500 km is > 4 bump widths: the map is ~0 beyond
        self.x0, self.y0, self.step = lo[0], lo[1], step
        xs, ys = np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step)
        self.F = np.empty((len(ys), len(xs), 2))
        for j, y in enumerate(ys):                       # one grid row at a time keeps memory small
            P = np.c_[xs, np.full(len(xs), y)]
            phi = np.exp(-((P[:, None, :] - CF[None]) ** 2).sum(-1) / (2 * sig ** 2))
            self.F[j] = np.c_[phi @ cx, phi @ cy]

    def __call__(self, P):
        ny, nx = self.F.shape[:2]
        gx = np.clip((P[:, 0] - self.x0) / self.step, 0, nx - 1.000001)
        gy = np.clip((P[:, 1] - self.y0) / self.step, 0, ny - 1.000001)
        i, j = gy.astype(int), gx.astype(int); a, b = (gy - i)[:, None], (gx - j)[:, None]
        F = self.F
        return (1 - a) * (1 - b) * F[i, j] + (1 - a) * b * F[i, j + 1] + a * (1 - b) * F[i + 1, j] + a * b * F[i + 1, j + 1]


if __name__ == "__main__":                              # self-check against the exact sum
    rng = np.random.default_rng(0)
    CF = rng.uniform(-2000, 2000, (50, 2)); cx, cy = rng.normal(size=50), rng.normal(size=50)
    g = DriftGrid(CF, 320.0, cx, cy)
    P = rng.uniform(-2500, 2500, (1000, 2))
    phi = np.exp(-((P[:, None, :] - CF[None]) ** 2).sum(-1) / (2 * 320.0 ** 2))
    exact = np.c_[phi @ cx, phi @ cy]
    err = np.abs(g(P) - exact).max() / np.abs(exact).max()
    assert err < 1e-3, err
    print(f"ok: max relative error {err:.1e}")
