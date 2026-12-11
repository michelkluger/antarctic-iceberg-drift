"""Which black box forecasts the 30-day position best? Each model is tuned on the last 4 training years
(trained on the years before), refit on all training years with the chosen settings, then scored once on the test.
Same features and test pairs as ml_baseline.py; writes detail_x_{WIN}_mc_{model}.npz for eval_runs.py.
Usage: models_compare.py OUT_DIR WIN
"""
import sys, time, itertools
import numpy as np, pandas as pd, torch
from bathy import grid_at
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

SRC, WIN = sys.argv[1], sys.argv[2]
TRAIN_END, V0Y, V1Y = {"A": (2013, 2014, 2017), "B": (2009, 2010, 2013)}[WIN]
DAYS, STEP = 30, 15
Bz = np.load(f"{SRC}/../../raw/bathy/depth_3031_10km.npz"); GRID = {k: Bz[k].astype(np.float64) for k in Bz.files}
allfx = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
yr = lambda d: (pd.Timestamp("1976-01-01") + pd.to_timedelta(d, "D")).dt.year.values
fx = allfx[~allfx.grounded.values].reset_index(drop=True)
Xv = fx[["x", "y"]].values; seg, day = fx.seg.values, fx.day.values; yv = yr(fx.day)
end = {(s_, d_): k_ for k_, (s_, d_) in enumerate(zip(allfx.seg.values, allfx.day.values))}
XA = allfx[["x", "y"]].values

def v0(i, n=4):
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(Xv[j] - Xv[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)
def feats(I):
    m = (pd.Timestamp("1976-01-01") + pd.to_timedelta(day[I], "D")).month.values
    return np.c_[Xv[I], np.array([v0(i) for i in I]), np.cos(2 * np.pi * m / 12), np.sin(2 * np.pi * m / 12), grid_at(np, GRID, "hs", Xv[I])]
def pairs(mask, step):
    S = [(a, end[(seg[a], day[a] + DAYS)]) for _, gg in fx[mask].groupby("seg") for a in gg.index.values[::step] if (seg[a], day[a] + DAYS) in end]
    a, b = np.array([p[0] for p in S]), np.array([p[1] for p in S]); return a, XA[b] - Xv[a], XA[b]

tra, Ytr, _ = pairs(yv <= TRAIN_END, 1); Ftr = feats(tra); ytr = yv[tra]
tea, _, tey = pairs((yv >= V0Y) & (yv <= V1Y), STEP); Fte = feats(tea)
fit_m, val_m = ytr <= TRAIN_END - 4, ytr > TRAIN_END - 4        # inner split for tuning: last 4 training years
val_every = np.zeros(len(tra), bool); val_every[np.flatnonzero(val_m)[::STEP]] = True   # one start per 15 days, like the test
med = lambda P, F, Y: float(np.median(np.hypot(*(P - Y).T)))

class Torch:                                  # small MLP, standardized inputs/targets, L1 loss (we score the median), early stop on a held-out 10%
    def __init__(self, width, wd): self.width, self.wd = width, wd
    def fit(self, X, Y):
        torch.manual_seed(0); self.mx, self.sx, self.my, self.sy = X.mean(0), X.std(0) + 1e-9, Y.mean(0), Y.std(0)
        Xt, Yt = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32), torch.tensor((Y - self.my) / self.sy, dtype=torch.float32)
        n = len(Xt); idx = torch.randperm(n); va, trn = idx[: n // 10], idx[n // 10:]
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.width), torch.nn.SiLU(), torch.nn.Linear(self.width, self.width), torch.nn.SiLU(),
                                       torch.nn.Linear(self.width, self.width), torch.nn.SiLU(), torch.nn.Linear(self.width, 2))
        opt = torch.optim.AdamW(self.net.parameters(), 2e-3, weight_decay=self.wd); best, bad, state = 1e9, 0, None
        for ep in range(200):
            self.net.train()
            for b in trn[torch.randperm(len(trn))].split(512):
                opt.zero_grad(); torch.nn.functional.l1_loss(self.net(Xt[b]), Yt[b]).backward(); opt.step()
            self.net.eval()
            with torch.no_grad(): v = torch.nn.functional.l1_loss(self.net(Xt[va]), Yt[va]).item()
            if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= 15: break
        self.net.load_state_dict(state); return self
    def predict(self, X):
        with torch.no_grad(): return self.net(torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)).numpy() * self.sy + self.my

class PerAxis:                                # one single-output model per axis
    def __init__(self, mk): self.mk = mk
    def fit(self, X, Y): self.m = [self.mk().fit(X, Y[:, k]) for k in range(2)]; return self
    def predict(self, X): return np.c_[self.m[0].predict(X), self.m[1].predict(X)]

class Analog:                                 # nearest past starts: position, season (scaled to km) and recent motion (scaled)
    def __init__(self, k, ws, wv): self.k, self.ws, self.wv = k, ws, wv
    def z(self, X): return np.c_[X[:, :2], self.wv * X[:, 2:4], self.ws * X[:, 4:6]]
    def fit(self, X, Y): self.m = KNeighborsRegressor(self.k, weights="distance").fit(self.z(X), Y); return self
    def predict(self, X): return self.m.predict(self.z(X))

grids = {
    "trees": [lambda lr=lr, lf=lf, loss=loss: PerAxis(lambda: HistGradientBoostingRegressor(loss=loss, max_iter=600, learning_rate=lr, max_leaf_nodes=lf, l2_regularization=1.0, random_state=0))
              for lr, lf, loss in itertools.product([0.03, 0.1], [15, 63], ["squared_error", "absolute_error"])],
    "forest": [lambda leaf=leaf: RandomForestRegressor(300, min_samples_leaf=leaf, max_features=0.6, n_jobs=-1, random_state=0) for leaf in [5, 20, 80]],
    "analogs": [lambda k=k, ws=ws, wv=wv: Analog(k, ws, wv) for k, ws, wv in itertools.product([20, 80, 200], [0, 200, 600], [0, 10])],
    "torch net": [lambda w=w, wd=wd: Torch(w, wd) for w, wd in itertools.product([64, 256], [0.0, 1e-3])],
}
print(f"[{WIN}] train {len(tra)} pairs (tuning: fit {fit_m.sum()}, check {val_every.sum()} starts), test {len(tea)} forecasts", flush=True)
for name, cands in grids.items():
    t0 = time.time(); scores = []
    for c in cands:
        m = c().fit(Ftr[fit_m], Ytr[fit_m]); scores.append(med(m.predict(Ftr[val_every]), None, Ytr[val_every]))
    bi = int(np.argmin(scores)); m = cands[bi]().fit(Ftr, Ytr); P = m.predict(Fte)
    err = np.hypot(*(Xv[tea] + P - tey).T)
    np.savez(f"{SRC}/detail_x_{WIN}_mc_{name.replace(' ', '')}.npz", err=err, d2=np.full(len(err), np.nan), x0=Xv[tea], seg=seg[tea])
    print(f"{name:9s} tuning scores {np.round(scores, 1).tolist()} -> pick #{bi}; test median {np.median(err):.1f} km ({time.time() - t0:.0f}s)", flush=True)
