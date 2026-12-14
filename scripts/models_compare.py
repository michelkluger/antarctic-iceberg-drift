"""Which black box forecasts the 30-day position best? Each model is tuned on the last 4 training years
(trained on the years before), refit on all training years with the chosen settings, then scored once on the test.
Same features and test pairs as ml_baseline.py; writes detail_x_{WIN}_mc_{model}.npz for eval_runs.py.
Usage: models_compare.py OUT_DIR WIN [past] [days=N] [step=N] [only=MODEL]
"""
import sys, time, itertools
import numpy as np, pandas as pd, torch
from bathy import grid_at
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors

SRC, WIN = sys.argv[1], sys.argv[2]
TRAIN_END, V0Y, V1Y = {"A": (2013, 2014, 2017), "B": (2009, 2010, 2013), "F": (2017, 2018, 2026), "C": (2017, 1992, 1999)}[WIN]   # C: clean backcast test
TRAINFROM = 2000 if WIN == "C" else 0
KW = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
DAYS, STEP = int(KW.get("days", 30)), int(KW.get("step", 15))   # step: days between test starts
DSUF = "" if DAYS == 30 else f"_d{DAYS}"
Bz = np.load(f"{SRC}/../../raw/bathy/depth_3031_10km.npz"); GRID = {k: Bz[k].astype(np.float64) for k in Bz.files}
allfx = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
yr = lambda d: (pd.Timestamp("1976-01-01") + pd.to_timedelta(d, "D")).dt.year.values
PAST = "past" in sys.argv                    # every start, grounded or not (as experiments.py starts=past); trees then also train on stuck bergs
fx = allfx if PAST else allfx[~allfx.grounded.values].reset_index(drop=True)
Xv = fx[["x", "y"]].values; seg, day = fx.seg.values, fx.day.values; yv = yr(fx.day)
end = {(s_, d_): k_ for k_, (s_, d_) in enumerate(zip(allfx.seg.values, allfx.day.values))}
XA = allfx[["x", "y"]].values

def v0(i, n=4):
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(Xv[j] - Xv[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)
PLUS = "plus" in sys.argv                    # plus: also past 30- and 10-day drift (stuck or not), last month's sea ice; wider tuning grid
if PLUS:
    from seaice import Ice
    ice = Ice(f"{SRC}/../../raw"); assert ice.ok, "no raw/seaice"
    def back(dd):                             # displacement over the past dd days (NaN when no fix then: trees handle NaN)
        b = allfx[["seg", "day", "x", "y"]].copy(); b["day"] += dd
        m = pd.merge_asof(fx[["seg", "day"]].reset_index().sort_values("day"), b.sort_values("day"), on="day", by="seg",
                          direction="backward", tolerance=3).set_index("index").sort_index()
        return Xv - m[["x", "y"]].values
    D30, D10 = back(30), back(10); ICE = ice.at(Xv[:, 0], Xv[:, 1], day - 30)
    HIST = np.concatenate([back(dd) for dd in (2, 5, 15, 20)], 1) if "hist" in sys.argv else np.zeros((len(Xv), 0))   # hist: more of the track's past
    SEQ = np.concatenate([back(dd) for dd in range(1, 31)], 1) if KW.get("only") == "gru" else np.zeros((len(Xv), 0))   # gru: the whole last 30 days, day by day (last 60 columns)
    assert np.isfinite(D30).mean() > 0.5 and np.isfinite(ICE).mean() > 0.5, "plus features mostly missing"
def feats(I):
    m = (pd.Timestamp("1976-01-01") + pd.to_timedelta(day[I], "D")).month.values
    F = np.c_[Xv[I], np.array([v0(i) for i in I]), np.cos(2 * np.pi * m / 12), np.sin(2 * np.pi * m / 12), grid_at(np, GRID, "hs", Xv[I])]
    return np.c_[F, D30[I], np.hypot(*D30[I].T), D10[I], ICE[I], HIST[I], SEQ[I]] if PLUS else F
def pairs(mask, step):
    S = [(a, end[(seg[a], day[a] + DAYS)]) for _, gg in fx[mask].groupby("seg") for a in gg.index.values[::step] if (seg[a], day[a] + DAYS) in end]
    a, b = np.array([p[0] for p in S]), np.array([p[1] for p in S]); return a, XA[b] - Xv[a], XA[b]

tra, Ytr, _ = pairs((yv <= TRAIN_END) & (yv >= TRAINFROM), 1); Ftr = feats(tra); ytr = yv[tra]
tea, _, tey = pairs((yv >= V0Y) & (yv <= V1Y), STEP); Fte = feats(tea)
SFIRUN = KW.get("sfi")                        # sfi=NAME sfitest=RUN: hybrid, SFI's own 30-day forecast (geometric median, displacement) as two more inputs
if SFIRUN:
    tp = np.load(f"{SRC}/trainpred_{WIN}_{SFIRUN}.npz"); det = np.load(f"{SRC}/detail_x_{WIN}_{KW['sfitest']}.npz")
    assert np.allclose(det["x0"], Xv[tea]), "SFI test starts differ"
    kk = np.isin(tra, tp["a"]); tra, Ytr, Ftr, ytr = tra[kk], Ytr[kk], Ftr[kk], ytr[kk]
    dsp = dict(zip(tp["a"], tp["gm"] - Xv[tp["a"]])); Ftr = np.c_[Ftr, np.array([dsp[a] for a in tra])]; Fte = np.c_[Fte, det["mu"] - Xv[tea]]
    assert np.isfinite(Ftr[:, -2:]).all() and np.isfinite(Fte[:, -2:]).all(); print(f"hybrid: {len(tra)} training starts with an SFI forecast", flush=True)
fit_m, val_m = ytr <= TRAIN_END - 4, ytr > TRAIN_END - 4        # inner split for tuning: last 4 training years
val_every = np.zeros(len(tra), bool); val_every[np.flatnonzero(val_m)[::STEP]] = True   # one start per 15 days, like the test
med = lambda P, F, Y: float(np.median(np.hypot(*(P - Y).T)))

nanfill = lambda X: np.c_[np.nan_to_num(X), np.isnan(X).any(1)]   # nets cannot take NaN: zero plus a "something missing" flag
class Torch:                                  # small MLP, standardized inputs/targets, L1 loss (we score the median), early stop on a held-out 10%
    def __init__(self, width, wd): self.width, self.wd = width, wd
    def fit(self, X, Y):
        X = nanfill(X); torch.manual_seed(0); self.mx, self.sx, self.my, self.sy = X.mean(0), X.std(0) + 1e-9, Y.mean(0), Y.std(0)
        Xt, Yt = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32), torch.tensor((Y - self.my) / self.sy, dtype=torch.float32)
        n = len(Xt); idx = torch.randperm(n); va, trn = idx[: n // 10], idx[n // 10:]
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.width), torch.nn.SiLU(), torch.nn.Linear(self.width, self.width), torch.nn.SiLU(),
                                       torch.nn.Linear(self.width, self.width), torch.nn.SiLU(), torch.nn.Linear(self.width, 2))
        opt = torch.optim.AdamW(self.net.parameters(), 2e-3, weight_decay=self.wd); best, bad, state = 1e9, 0, None
        torch.set_num_threads(2)
        for ep in range(40):                  # shortcut: compute cap (was 200) so 6 net runs fit one night; early stopping usually ends sooner
            self.net.train()
            for b in trn[torch.randperm(len(trn))].split(512):
                opt.zero_grad(); torch.nn.functional.l1_loss(self.net(Xt[b]), Yt[b]).backward(); opt.step()
            self.net.eval()
            with torch.no_grad(): v = torch.nn.functional.l1_loss(self.net(Xt[va]), Yt[va]).item()
            if v < best - 1e-4: best, bad, state = v, 0, {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= 6: break
        self.net.load_state_dict(state); return self
    def predict(self, X):
        X = nanfill(X)
        with torch.no_grad(): return self.net(torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)).numpy() * self.sy + self.my

class GRUNet:                                 # sequence model: a GRU reads the last 30 days of track (oldest first), joined with the other inputs; L1 loss
    def __init__(self, hid): self.hid = hid
    def split(self, X):
        S = X[:, -60:].reshape(len(X), 30, 2)[:, ::-1]; M = np.isnan(S).any(-1, keepdims=True)
        return np.concatenate([np.nan_to_num(S) / 100.0, M], -1).astype(np.float32), nanfill(X[:, :-60])
    def fit(self, X, Y):
        assert X.shape[1] > 60, "gru needs the SEQ columns (run with plus and only=gru)"
        S, Z = self.split(X); torch.manual_seed(0); torch.set_num_threads(4)
        self.mz, self.sz, self.my, self.sy = Z.mean(0), Z.std(0) + 1e-9, Y.mean(0), Y.std(0)
        St, Zt = torch.tensor(S), torch.tensor((Z - self.mz) / self.sz, dtype=torch.float32); Yt = torch.tensor((Y - self.my) / self.sy, dtype=torch.float32)
        self.rnn = torch.nn.GRU(3, self.hid, batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.Linear(self.hid + Z.shape[1], 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 2))
        ps = list(self.rnn.parameters()) + list(self.head.parameters()); opt = torch.optim.AdamW(ps, 2e-3, weight_decay=1e-4)
        n = len(St); idx = torch.randperm(n); va, trn = idx[: n // 10], idx[n // 10:]; best, bad, state = 1e9, 0, None
        for ep in range(20):                  # shortcut: compute cap of 20 epochs on CPU, early stop usually sooner; raise if it still improves at 20
            self.rnn.train(); self.head.train()
            for b in trn[torch.randperm(len(trn))].split(512):
                opt.zero_grad(); torch.nn.functional.l1_loss(self.net(St[b], Zt[b]), Yt[b]).backward(); opt.step()
            self.rnn.eval(); self.head.eval()
            with torch.no_grad(): v = torch.nn.functional.l1_loss(self.net(St[va], Zt[va]), Yt[va]).item()
            if v < best - 1e-4: best, bad, state = v, 0, ({k: t.clone() for k, t in self.rnn.state_dict().items()}, {k: t.clone() for k, t in self.head.state_dict().items()})
            else:
                bad += 1
                if bad >= 4: break
        print(f"    gru: {ep + 1} epochs, val L1 {best:.3f}", flush=True)
        self.rnn.load_state_dict(state[0]); self.head.load_state_dict(state[1]); return self
    def net(self, S, Z): return self.head(torch.cat([self.rnn(S)[1][-1], Z], 1))
    def predict(self, X):
        S, Z = self.split(X)
        with torch.no_grad(): return self.net(torch.tensor(S), torch.tensor((Z - self.mz) / self.sz, dtype=torch.float32)).numpy() * self.sy + self.my

class GP:                                     # Gaussian process (ARD RBF + noise) on a random subset: exact GPs cost n^3
    def __init__(self, n): self.n = n
    def fit(self, X, Y):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
        X = nanfill(X); self.mx, self.sx, self.my, self.sy = X.mean(0), X.std(0) + 1e-9, Y.mean(0), Y.std(0)
        i = np.random.default_rng(0).choice(len(X), min(self.n, len(X)), replace=False)   # shortcut: 2000-point subset, use a sparse GP for all data
        k = ConstantKernel(1.0) * RBF(np.full(X.shape[1], 3.0), (0.05, 1e3)) + WhiteKernel(0.5)
        self.m = GaussianProcessRegressor(k, random_state=0).fit((X[i] - self.mx) / self.sx, (Y[i] - self.my) / self.sy); return self
    def predict(self, X): return self.m.predict((nanfill(X) - self.mx) / self.sx) * self.sy + self.my

class NGB:                                    # NGBoost (natural-gradient boosting, Normal), one per axis; its mean is the point
    def __init__(self, n): self.n = n
    def fit(self, X, y):
        from ngboost import NGBRegressor
        self.m = NGBRegressor(n_estimators=self.n, learning_rate=0.03, verbose=False, random_state=0).fit(nanfill(X)[::3], y[::3]); return self   # shortcut: every 3rd daily start (neighbours are near-copies), all would take hours
    def predict(self, X): return self.m.predict(nanfill(X))

class PerAxis:                                # one single-output model per axis
    def __init__(self, mk): self.mk = mk
    def fit(self, X, Y): self.m = [self.mk().fit(X, Y[:, k]) for k in range(2)]; return self
    def predict(self, X): return np.c_[self.m[0].predict(X), self.m[1].predict(X)]

class Analog:                                 # nearest past starts: position, season (scaled to km) and recent motion (scaled)
    def __init__(self, k, ws, wv): self.k, self.ws, self.wv = k, ws, wv
    def z(self, X): X = np.nan_to_num(X); return np.c_[X[:, :2], self.wv * X[:, 2:4], self.ws * X[:, 4:6], self.wv / 30 * X[:, 7:9]]   # + past 30-day drift when given (plus)
    def fit(self, X, Y): self.m = KNeighborsRegressor(self.k, weights="distance").fit(self.z(X), Y); return self
    def predict(self, X): return self.m.predict(self.z(X))

grids = {
    "trees": [lambda lr=lr, lf=lf, loss=loss: PerAxis(lambda: HistGradientBoostingRegressor(loss=loss, max_iter=600, learning_rate=lr, max_leaf_nodes=lf, l2_regularization=1.0, random_state=0))
              for lr, lf, loss in itertools.product([0.03, 0.1], [15, 63], ["squared_error", "absolute_error"])] if not PLUS else
             [lambda lr=lr, lf=lf, loss=loss, ml=ml: PerAxis(lambda: HistGradientBoostingRegressor(loss=loss, max_iter=800, learning_rate=lr, max_leaf_nodes=lf, min_samples_leaf=ml, l2_regularization=1.0, random_state=0))
              for lr, lf, loss, ml in itertools.product([0.03, 0.1], [15, 63], ["absolute_error"], [20, 100])],   # squared error lost every tuning check (A 30 d)
    "forest": [lambda leaf=leaf: RandomForestRegressor(300, min_samples_leaf=leaf, max_features=0.6, n_jobs=-1, random_state=0) for leaf in [5, 20, 80]],
    "analogs": [lambda k=k, ws=ws, wv=wv: Analog(k, ws, wv) for k, ws, wv in itertools.product([20, 80, 200], [0, 200, 600], [0, 10])],
    "torch net": [lambda w=w, wd=wd: Torch(w, wd) for w, wd in itertools.product([64, 256], [0.0, 1e-3])],
    "lgbm": [lambda lr=lr, nl=nl: PerAxis(lambda: __import__("lightgbm").LGBMRegressor(objective="l1", n_estimators=800, learning_rate=lr, num_leaves=nl, min_child_samples=50,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=0, verbose=-1, n_jobs=4)) for lr, nl in itertools.product([0.03, 0.1], [15, 63])],
    "xgb": [lambda lr=lr, d=d: PerAxis(lambda: __import__("xgboost").XGBRegressor(objective="reg:absoluteerror", n_estimators=800, learning_rate=lr, max_depth=d, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=20, reg_lambda=1.0, tree_method="hist", n_jobs=4, random_state=0)) for lr, d in itertools.product([0.03, 0.1], [4, 8])],
    "catboost": [lambda lr=lr, d=d: PerAxis(lambda: __import__("catboost").CatBoostRegressor(loss_function="MAE", iterations=800, learning_rate=lr, depth=d, verbose=0,
                 random_seed=0, thread_count=4)) for lr, d in itertools.product([0.05, 0.15], [6, 8])],
    "ngboost": [lambda n=n: PerAxis(lambda: NGB(n)) for n in [300, 800]],
    "gp": [lambda: GP(2000)],
    "gru": [lambda: GRUNet(64)],              # one setting: each fit costs minutes on CPU
}
print(f"[{WIN}] train {len(tra)} pairs (tuning: fit {fit_m.sum()}, check {val_every.sum()} starts), test {len(tea)} forecasts", flush=True)
for name, cands in grids.items():
    if KW.get("only", name) != name: continue
    t0 = time.time(); scores = []
    for ci_, c in enumerate(cands):          # progress line for the status line and `ice` bars; the final refit counts as the last step
        print(f"progress: {name} tuning | chunk {ci_}/{len(cands) + 1} | {time.time() - t0:.1f}s", flush=True)
        m = c().fit(Ftr[fit_m], Ytr[fit_m]); scores.append(med(m.predict(Ftr[val_every]), None, Ytr[val_every]))
    print(f"progress: {name} final fit | chunk {len(cands)}/{len(cands) + 1} | {time.time() - t0:.1f}s", flush=True)
    bi = int(np.argmin(scores)); m = cands[bi]().fit(Ftr, Ytr); P = m.predict(Fte)
    err = np.hypot(*(Xv[tea] + P - tey).T); xtra = {}
    if "cloud" in sys.argv:                   # an area for ML too: its point + the out-of-fold errors of the 300 most similar training starts
        fold, oof = ytr % 5, np.zeros_like(Ytr)
        for f_ in range(5):
            mf = fold == f_; oof[mf] = cands[bi]().fit(Ftr[~mf], Ytr[~mf]).predict(Ftr[mf])
        R = Ytr - oof; mz, sz = np.nanmean(Ftr, 0), np.nanstd(Ftr, 0) + 1e-9
        zf = lambda F_: np.nan_to_num((F_ - mz) / sz)
        NNm = NearestNeighbors(n_neighbors=300).fit(zf(Ftr)); idx = NNm.kneighbors(zf(Fte), return_distance=False)
        cl = (Xv[tea] + P)[:, None, :] + R[idx]
        # spread scale from training years only: clouds for 3000 training starts (neighbours from other tracks), scaled to cover 90%
        ks = np.random.default_rng(0).choice(len(tra), 3000, replace=False); nb = NNm.kneighbors(zf(Ftr[ks]), 900, return_distance=False)
        d2t = []
        for j, row in zip(ks, nb):
            rr = R[row[seg[tra[row]] != seg[tra[j]]][:300]]; c_ = rr.mean(0); Ct = np.cov(rr.T) + 1e-6 * np.eye(2); e_ = R[j] - c_
            d2t.append(e_ @ np.linalg.solve(Ct, e_))
        sc_ = float(np.sqrt(np.quantile(d2t, 0.9) / 4.605)); cm = cl.mean(1, keepdims=True); cl = cm + sc_ * (cl - cm)
        print(f"  cloud spread scale from training years: {sc_:.2f}", flush=True)
        r_ = tey - cl.mean(1); Cc = np.einsum("nki,nkj->nij", cl - cl.mean(1, keepdims=True), cl - cl.mean(1, keepdims=True)) / 299 + 1e-6 * np.eye(2)
        d2 = np.einsum("ni,ni->n", r_, np.linalg.solve(Cc, r_[..., None])[..., 0])
        assert cl.shape == (len(tea), 300, 2) and np.isfinite(d2).all()
        xtra = dict(cl=cl.astype(np.float32)); print(f"  cloud: in 90% {np.mean(d2 <= 4.605):.0%}, oof median {np.median(np.hypot(*R.T)):.1f} km", flush=True)
    else:
        d2 = np.full(len(err), np.nan)
    tag = ('plus' if PLUS else '') + ('hist' if 'hist' in sys.argv else '') + ('hyb' if SFIRUN else '')
    np.savez(f"{SRC}/detail_x_{WIN}_mc_{name.replace(' ', '')}{tag}{'_past' if PAST else ''}{DSUF}.npz", err=err, d2=d2, x0=Xv[tea], seg=seg[tea], mu=Xv[tea] + P, xe=tey, day0=day[tea], **xtra)
    print(f"{name:9s} tuning scores {np.round(scores, 1).tolist()} -> pick #{bi}; test median {np.median(err):.1f} km ({time.time() - t0:.0f}s)", flush=True)
    from runlog import log_run
    log_run(SRC, script="models_compare.py", win=WIN, run=f"mc_{name.replace(' ', '')}{tag}{'_past' if PAST else ''}{DSUF}", args=" ".join(sys.argv[3:]),
            data=";".join(["fixes.parquet", "bathy:etopo"] + (["seaice"] if PLUS else []) + ([f"sfi:{SFIRUN}"] if SFIRUN else [])), train_to=TRAIN_END, test_years=f"{V0Y}-{V1Y}",
            forecasts=len(err), median_all_km=round(float(np.median(err)), 1), in90=round(float(np.mean(d2 <= 4.605)), 3) if np.isfinite(d2).any() else "",
            outputs=f"detail_x_{WIN}_mc_{name.replace(' ', '')}{tag}{'_past' if PAST else ''}{DSUF}.npz")
