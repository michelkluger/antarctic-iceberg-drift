# Adversarial review: iceberg drift with SFI (2026-12-12)

Scope: ~/iceberg-drift (scripts, out/forces results, README, talk deck), ~/sfi-review-2026-12-09.md, notes/literature-check.
Numbers below were recomputed from out/forces/detail_x_*.npz unless stated.

## A. Weak points a reviewer will attack (worst first)

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 1 | **Test starts are picked with future knowledge** | `grounded` = moved < 15 km in the *next* 30 days (fit_forces.py load). All forecast starts use `fx = ~grounded` (experiments.py:69, underdamped.py, models_compare.py). So every test case is a berg already known to move >= 15 km during the forecast window. "allends" fixes only the end point | Define grounded from the *past* 30 days only, or score every start. Re-run stays-put and best model |
| 2 | **"Stays put" is a weak baseline, and #1 handicaps it** | Its good cases (bergs that stay put) are removed by construction | Add: velocity persistence (last 4-day speed kept), climatological drift, Wagner physics on all windows |
| 3 | **Black boxes tie or beat SFI on the final test** | 2018-26: forest 55.1, boosted trees 56.2-57.4, best SFI 57.5 km | Lead with interpretability + calibrated spread, not accuracy. Report energy score (prob_score.py) on F too |
| 4 | **The "untouched" final test was used 22 times** | 22 detail_x_F_* files, incl. mob25 variants picked on A/B then run on F | Freeze one model, declare F burned, get a new test (e.g. 2026 fixes after the freeze, or leave-one-region-out) |
| 5 | **Validation window A reused ~68 times** | 68 detail_x_A_* runs; deck says "tested on years it never saw" | Say "validation", report all runs, correct for model search (or nested CV) |
| 6 | **Best model has a post-hoc fudge factor** | mobility.py scales the whole cloud by (recent/local speed)^beta; beta tried directly on test windows. Not part of SFI | Fit beta on training years only, or make speed a model input |
| 7 | **Error bars too narrow (dependent samples)** | Bootstrap resamples `seg` = berg/sensor. Fragments of one parent (A68a/b/c), same berg on two sensors, overlapping 30-day windows every 15 days, shared yearly forcing | Block bootstrap by parent family and by year |
| 8 | **"Underdamped, ~3-day memory" may be a data artifact** | BYU daily positions come from multi-day image composites on some sensors; carried-over repeats exist (`dedupe` flag) | Fit on ASCAT only + dedupe; check memory vs sensor composite window; simulate composited synthetic tracks |
| 9 | **Spreading map uses the wrong model** | Published D(x) map is from the overdamped fit, but the paper says dynamics are underdamped | Refit D(x) underdamped, or convert to effective diffusivity (Lagrangian integral time) |
| 10 | **Basis centres partly from test years** | underdamped.py default loads CF from fit.npz = all-years fit | Always build centres from training years only (hf= path does this) |
| 11 | **Coastal current is unresolved** | 400 km spacing, sigma 320 km; coastal current is ~50-100 km wide. Finer bumps overfit | Bathymetry-following basis (done partly: isobath terms) as the main model; report resolution limit |
| 12 | **Stationary field over 48 years** | Sea-ice decline, satellite changes, few giant bergs dominate fixes | Period-split skill; weight per berg; size as covariate in the fit (not only in the browser sim) |
| 13 | **Wind factor looks unphysical** | 0.2-0.3% of wind speed vs ~1-3% in literature; learned field likely absorbs mean wind; NCEP is 2.5 deg | Report as anomaly coefficient; try ERA5; fit wind before the mean field |
| 14 | **Physics comparison looks unfair** | GLORYS currents made forecasts worse; Wagner 78.5 km. Reviewer will suspect setup (0-250 m mean, vector rotation, monthly means) | Unit test the vector rotation; try daily currents, keel-depth by size; check against Wagner paper numbers |
| 15 | **Coverage assumes a Gaussian cloud** | in90 = Mahalanobis from cloud covariance; clouds near capes are bimodal | Use sample-based regions (highest-density) + PIT/energy score |
| 16 | **Distances in projected km** | EPSG:3031 scale error ~4% at 60S, ~10% at 50S | Score with geodesic distance |
| 17 | **SFI result can depend on how tracks are packed into lanes** | sfi-review round 2: instrument preset moves up to 1 SE with layout | Show invariance: shuffle lanes, refit, compare |
| 18 | **Unphysical PASTIS fits dropped quietly** | Friction memory 0.0-0.2 d or 48 d; coastal PASTIS crashed | Report as a negative result; constrain friction to be stable |
| 19 | **Numbers disagree across outputs** | README: 80 km holdout / 38 deg / 3 d. Deck: 70 km / 87%. Brief: 88%, 68.2 vs 68.1. Review: 28 deg, 2.5 d. README never updated after PR #4-22 | One results table generated from the run log, used by README, deck and paper |
| 20 | **Can't be reproduced** | Needs unpublished SFI patches on local branches in a Temp scratchpad; 33 untracked scripts | Publish patched SFI fork + tag; commit scripts; one `make paper` |
| 21 | **Deck claim vs record** | Deck: "patches + repro guide for the library author". Review: "nothing sent to maintainer" (may have changed, check ~/sfi-handoff) | Make the wording match what was sent |
| 22 | **Small effective sample** | 45-110 segments per window; a few giant bergs dominate | Report per-berg skill and the count of independent families |

## B. Improvements

### Our investigation
1. Re-run the core comparison with past-only grounding (A1). Everything else depends on it.
2. Freeze model + pre-register one final test; log every look (A4).
3. Baselines: velocity persistence, climatology, Wagner on all windows, trees with same features.
4. Lead metric: energy score / CRPS + coverage, not median error alone. Add mean and 90th percentile.
5. Ablation table: what each piece adds (friction, coastal bumps, isobath, wind, mobility), on validation only.
6. Synthetic test: simulate tracks from a known field + composite noise, check SFI recovers field, friction, D.
7. Errors-in-variables / position-noise model (~3-4 km) for the underdamped fit.
8. Leave-one-region-out to test spatial generalisation (where bumps have no data).
9. Physics prior: SFI on the residual after Wagner (hybrid) instead of replacing physics.

### SFI itself (beyond the 18 findings already in sfi-review)
1. Warn at fit time when lag-1 residual correlation is strong (overdamped on underdamped data).
2. Fix layout dependence in the instrument preset, or document it.
3. Stability constraint on friction in PASTIS / linear fits (negative-definite Gamma).
4. Built-in forecast validation: simulate from the fit, rolling-origin CV, energy score.
5. Grouped (block) error bars for correlated trajectories (shared forcing, sibling tracks).
6. Batched fast path for time-varying extras (wind fit 22 s -> 12 min today).
7. Smoothness priors for spatial bases (GP / penalised splines) instead of plain ridge.
8. Memory estimate + progress for long fits (partly done locally); upstream it.

## C. Making the agentic work more efficient

| Problem seen | Change |
|---|---|
| 144 result files, cryptic names (ae_fine100_sl_mob25), numbers drift | One `runs.tsv`: git hash, flags, window, metrics, appended by the harness. README/deck tables generated from it |
| ~40 CLI switches in one 495-line script | One small config file per experiment, committed |
| Test sets peeked at freely | Harness refuses `win=F` without `--final` and logs each use |
| Long fits on a 16 GB laptop, battery throttling | Dev slice (10%) for screening; full fits only for finalists; optional cloud VM |
| 22 PRs in 2 days, README stale, 33 untracked scripts | Commit science scripts with each result; README update in the same PR as the number |
| SFI branches in a Temp folder | Push to a private fork today |
| No stopping rule | Before each batch, write hypothesis + expected effect + "stop if"; agent stops when 3 ideas in a row fail |
| Review only at the end | Adversarial review (this) at each milestone, before results go in deck/paper |


## Results after fixes (2026-12-12 evening)

Starts are now every fix in the test years. A berg counts as "stuck" from the **past** 30 days only (moved < 15 km since the fix 30–33 days earlier). Error bars come from a block bootstrap over iceberg families (A68a/b/c resample together). Scripts: `experiments.py starts=past reuse=… [stuck0]`, `eval_blocks.py`, `acf_sensor.py`, `wagner_final.py past`, `models_compare.py WIN past`. Logs are in out/forces/past_*.txt and eval_F_past.txt.

**The old rule removed 54–62% of test starts.** They were bergs that turned out to barely move in the next 30 days. Window A: 2,975 starts now, 1,369 before.

### Final test 2018–26 (used once; model frozen on 2010–13 + 2014–17)
Frozen model: SFI fine100 + mobility 0.25, with "stays put" when the berg was stuck over the past 30 days.

| Model | Median km | Mean km | P90 km | Energy | In 90% |
|---|---|---|---|---|---|
| Stays put | **5.0** | 45.5 | 147 | 45.5 | – |
| Boosted trees | 7.6 | 39.3 | 117 | 39.3 | – |
| Wagner 2017 physics | 72.8 | 90.8 | 179 | 90.8 | – |
| SFI + mobility | 36.0 | 53.5 | 112 | 38.0 | 95% |
| **SFI + mobility + stuck rule** | 10.5 | **37.7** | **104** | **28.6** | 95% |

Moving bergs only (n=1,546): stays put 50.2, SFI 50.7 (+0.4, CI −10.9 to +13.3), trees 46.4 (−3.9, CI −9.7 to +1.7), Wagner 78.0. SFI's mean is 72.2 against 89.0 for stays put, and its P90 is 149 against 226.

### What changed in the story
- **The "25% better than stays put" claim does not survive.** On honestly chosen moving bergs the median gain is 0 to 6 km (A: −5.6, B: −21.8, F: +0.4), and no family CI excludes 0.
- **SFI's real value is in the large misses and the spread.** It cuts the 90th-percentile error by 30–35% and has the best energy score in every window, with 88–95% inside the 90% area (B moving: 84%, a bit overconfident).
- **Trees win the median.** None of their medians is significantly better than SFI's.
- **Wagner physics is worse than stays put** on moving bergs (78 vs 50 km). Its setup still needs checking (A14).
- **The mobility factor is mostly a "stuck detector".** On all starts beta 0.5 beats 0.25 (picked on A/B). The explicit stuck rule does the same job and is easier to defend.
- **stuck0** (paths start grounded when stuck over the past 30 days, freed at SFI's depth-based rate): F all-starts median 21.7, energy 30.4. Better than plain SFI, worse than the hard stuck rule.

### Data artifact check (A8)
Lag correlation of daily steps, track mean removed: ASCAT +0.23 / +0.20 / +0.10 at 1 / 2 / 3 days (e-fold 2.6 d); QuikSCAT 2.8 d; ERS +0.85 at 1 day (4.1 d, smoothed by 6-day images). **The ~3-day memory is real in ASCAT.** ERS inflates it.

### New problems found
- **experiments.py ran SFI in float32.** jax was imported before fit_forces set JAX_ENABLE_X64. SFI warned that 1,151 of 2,108 directions are rounding noise, and the ridge check "OLS reproduces SFI" failed: 0.54 on A, **48** on F. Fixed: float64 by default; `f32` keeps the old behaviour. Refit results are below.
- Item A10 (centres from test years) was already measured last session at 0.2 km. Minor.
- Year blocks: only 3–9 years per window, so the year CI is a rough guide. The family CI is the main one.


## Model improvements round (2026-12-12/13): validation windows A (2014–17) and B (2010–13) only; 2018–26 not touched

| Step | Change | Result | Verdict |
|---|---|---|---|
| 1 | Float64 refit; shuffled-lane refit | 54.3 / 54.4 km vs 54.4 (energy 50.7 both) | No effect: precision and lane layout don't matter |
| 2 | Free/stuck model, rates from daily flag changes (`twostate`) | Energy A 35.1, B 41.8 vs hard rule 33.9 / 39.2 | Worse: label flips are not a break-free rate |
| 2b | Same, rates from real 30-day outcomes (`twostate h30`) | Energy A **33.4**, B 40.1 vs 33.9 / 39.2; mean A 48.6 vs 43.9 | Ties the hard rule on energy, worse on mean |
| 3 | Mobility factor replaced by step 2b | Moving bergs: A 56.5 vs 57.4, B 70.9 vs 68.0 | Equal within noise; no extra factor needed |
| 4 | Two-stage wind (map = 1 fixed term + friction, depth, wind; NCEP; real wind 7 days then monthly mean) | Moving bergs: −0.3 (A), −0.8 (B) km, CI includes 0 | No gain. ERA5 untested: needs a Copernicus Climate (CDS) key |
| 5 | Spread scale picked on one window, checked on the other; coverage per satellite | Best scale 1.00 both ways; all test starts are ASCAT | Spread already right; B's 84% on moving bergs is a window effect |

**Current best, principled:** fine100 SFI + free/stuck state trained on 30-day outcomes (`twostate h30`), no mobility factor.
**Best on numbers:** the hard rule ("stays put" if stuck over the past 30 days, else SFI + mobility 0.25), still ahead on mean error.
On moving bergs no model clearly beats "stays put" (family CIs include 0). SFI's edge is the tails (P90) and calibrated clouds.

New code: `experiments.py` options `twostate [h30]`, `basis=fixed fixfrom=NAME`; `scripts/seaice.py` (moved out of spread_experiments.py), `scripts/calib.py`. Results: out/forces/eval_two30_AB.txt, eval_wind_AB.txt, past_refits.txt.


### 2b point forecast: cloud mean vs geometric median (2026-12-13)
The 2b cloud is a mix of stuck paths (at the start) and free paths. Its mean lands between the two, so it misses both. The geometric median follows the majority.

| Window | Point | All: median / mean km | Moving: median / mean | Stuck: median / mean |
|---|---|---|---|---|
| A | cloud mean | 26.2 / 48.6 | 56.5 / 78.4 | 12.7 / 20.9 |
| A | **geometric median** | **12.4 / 42.4** | **51.9 / 75.4** | 4.1 / 11.9 |
| B | cloud mean | 26.9 / 57.5 | 70.9 / 97.6 | 9.7 / 18.6 |
| B | **geometric median** | **11.9 / 52.0** | 71.9 / 96.4 | 4.5 / 8.9 |

For comparison, hard rule A 16.9 / 43.9, B 15.6 / 51.3; trees A 14.5 / 48.0, B 24.3 / 64.6. The geometric median was picked out of 4 options on A+B, so it needs a fresh test set to confirm (2018–26 is used up). Script: scratchpad pointest.py (to move into eval_blocks.py).


### Wind data status (2026-12-13 03:10)
- ERA5 10 m wind, daily mean of 00/06/12/18 UTC on the WeatherBench2 1.5 deg grid, south of 43.5 S: **1978-2022 in raw/wind/era5_*.npz, no gaps** (scripts/fetch_era5_wb2.py). NCEP 1978-2026 also complete.
- 2023-2026: scripts/fetch_era5_arco.py (Google ARCO 0.25 deg averaged to the same grid; seam check vs WeatherBench2 passed, corr 1.0000, rms 0.03 m/s). Not downloaded yet: the run was stopped by low memory. Rerun: `uv run --no-project --python 3.13 --with xarray --with zarr --with gcsfs --with dask --with numpy --with pandas python -I scripts/fetch_era5_arco.py raw/wind 2023 2026` (~35 min).
- Wind comparison (twostate h30, fixed map, A/B only) was stopped by low memory. Done before the stop: A nowind (trained 1999+), B NCEP (lead7 29.7 vs known 29.9 km cloud-mean error). Rerun scripts: scratchpad run_era5cmp.sh (1999+) and run_era5_after.sh (1978+, full ERA5); run A and B one after the other, not in parallel.


### Wind comparison, trained from 1978 (2026-12-13 16:00), 2b model, A and B only
Median km on moving bergs (change vs no wind, family-block 95% CI):
| Window | No wind | NCEP 7-day | ERA5 7-day | NCEP known | ERA5 known |
|---|---|---|---|---|---|
| A moving | 56.4 | -0.9 (-1.9..+1.3) | -0.3 (-1.5..+1.6) | -1.8 (-3.0..+0.4) | -1.6 (-2.8..+0.8) |
| B moving | 70.4 | -1.1 (-2.4..+2.1) | -0.9 (-2.5..+2.0) | -2.0 (-3.8..+0.7) | -2.7 (-4.0..+0.5) |
| A stuck | 13.2 | +0.7 | +0.9 | +1.0 | +1.1 (all CIs above 0) |
Verdict: ERA5 = NCEP. Even perfectly known wind gains only ~2 km on moving bergs (not significant by family) and costs ~1 km on stuck bergs. Wind is not the missing piece. Coverage unchanged (in90 ~92% A, ~91% B).
Data: ERA5 1978-2025 complete in raw/wind (1.5 deg daily). 2026 fetch failed on a DNS error (internet down at 15:58); rerun: `uv run --no-project --python 3.13 --with xarray --with zarr --with gcsfs --with dask --with numpy --with pandas python -I scripts/fetch_era5_arco.py raw/wind 2026 2026`.


## Pre-registration: best ML vs best SFI (written 2026-12-14 00:30 WET, before any 1992–1999 forecast was run)

**Question.** Which forecasts iceberg positions better from 7 to 180 days, the best machine-learning model or the best SFI model, when both get the same inputs, the same selection rule and one clean test?

**Inputs (both sides).** Position, last 4 days of motion, past 30- and 10-day drift (stuck or not), month, smoothed depth, last month's sea ice. ML may also get 2/5/15/20-day past drift ("hist"). No wind for either (wind gave no significant gain, 5.17).

**Candidates.**
- SFI: 2b (free/stuck, h30); mtc10 (2b + recent-speed stuck start + slow memory with speed classes); mtc10h (mtc10 + break-free rate by how long the berg has been stuck).
- ML: gradient-boosted trees, random forest, nearest-neighbour analogs, neural net (MLP); each with "plus" and "plus+hist" inputs. Hyperparameters per family tuned on the last 4 training years only (inner split), as before. Every ML model also gives a cloud: its point plus the out-of-fold errors (5 folds by year) of the 300 most similar training starts.

**Selection rule (same for both).** On window A (2014–17, trained ≤2013), the candidate with the lowest geometric mean over 7, 30 and 90 days of the median miss on all starts. Automated: scripts/select_best.py writes out/forces/choice.json.

**Final test (one shot).** Window C = 1992–1999, never scored before by any model. Both sides retrain on 2000–2017 only (rates, maps, trees, everything). Horizons 7, 30, 90, 180 days; a start every 15 days.
- Primary: median miss, all starts, 30 days. Secondary: the other horizons; moving / stuck split; energy score; 90% coverage; paired SFI−ML difference with family-block bootstrap CI (scripts/pair_ci.py); baselines stays put and damped persistence.
- No change to models or pipeline after C results are seen. Any bug fixed afterwards is reported as such, with both numbers.

**Known caveats, stated in advance.**
1. Model structure (SFI terms, flags, ML feature lists) was developed on fits whose training years included 1992–1999; only coefficients and tuning are clean. Same for both sides.
2. SFI had many more development iterations than ML; the ML side gets 4 families × 2 input sets as partial compensation.
3. 1992–1999 is mostly ERS (6-day image composites smooth the tracks) plus NSCAT/QuikSCAT; scores will differ from recent years for both.
4. B (2010–13) was seen during SFI development, so it is not used for selection or the final test.

**References for the design.** Gneiting & Raftery 2007 (energy score, proper scoring); Diebold & Mariano 1995 (paired forecast comparison); Kapoor & Narayanan 2023, Patterns (leakage in ML-based science); Bouthillier et al. 2021, MLSys (benchmark variance, tuning budgets); Rasp et al. 2024 WeatherBench 2 (shared protocol for ML vs physics). Domain: IDRIFTNET (arXiv 2507.00036, physics + NN, Antarctic bergs A23A/B22A); C-CORE POAC21-085 (gradient-boosted trees hybrid for iceberg drift); Brolly 2022 (arXiv 1909.12895, probabilistic NN beats stochastic drifter models); Ocean Science 22:49 (2026, random forest beats linear leeway models).


## Results of the pre-registered test (run 2026-12-14 02:53–03:59)

**Automated pick on A (geo-mean of median miss, 7/30/90 d):** SFI = mtc10 (11.83), ML = trees + hist inputs (12.97). Others: SFI 2b 12.40, mtc10h 12.26; trees plus 13.20; net 14.17–14.29; forest 18.9–19.1; analogs 23.1.

**Clean test C (1992–1999, both retrained on 2000–2017), median miss in km:**

| Horizon | Bergs | Stays put | Trees+ | SFI | SFI − trees (family CI) |
|---|---|---|---|---|---|
| 7 d | moving | 20.7 | **15.1** | 16.1 | +1.0 (−0.3 to +1.9) |
| 30 d | moving | 77.4 | **52.2** | 58.5 | +6.2 (−1.2 to +11.4) |
| 90 d | moving | 192.6 | **118.6** | 125.6 | +7.0 (−15.4 to +25.6) |
| 180 d | moving | 397.3 | **188.6** | 192.7 | +4.2 (−19.6 to +77.8) |
| 90 d | stuck | 0.0 | 1.6 | **0.0** | −1.6 (−3.1 to −0.5) |
| 180 d | stuck | 0.0 | 25.6 | **4.0** | −21.6 (−46.9 to −3.3) |
| 180 d | all | 9.5 | 54.9 | **16.3** | −38.5 (−67.9 to −3.2) |

- Energy score (all starts): trees 7.4 / 25.4 / 59.2 / 107.8; SFI 7.7 / 25.3 / 59.1 / 105.9 (7/30/90/180 d): a tie.
- 90% coverage, moving: SFI 88 / 84 / 78 / 73%; trees (Gaussian / cloud) 91/87, 90/84, 89/79, 90/81%.
- **Primary metric failed as designed:** on C, 58–65% of starts are stuck bergs whose ERS-era positions repeat exactly, so the median miss over all starts is 0 km for stays put and SFI at 7–30 d. Pre-registered primary (30 d, all): SFI 0.0 vs trees 3.0, diff −3.0 (−3.1 to +2.4): not informative. Lesson: next pre-registration should use moving bergs, or the mean, as primary.
- **Verdict:** a tie overall. Trees are a little better on moving bergs at every horizon (never significant); SFI is significantly better on stuck bergs at 90–180 d and on all starts at 180 d.
- **The window-A advantage did not replicate.** On A, SFI beat trees+ on moving bergs at 90 d (−21.9 km, CI −32.7 to −4.2). On the clean test it trails by 7 km (n.s.). Likely part selection/development on A, part different era (ERS smoothing, more stuck bergs).
- Exploratory (not used for the pick), C at 30 d moving: trees plus 53.5, net 63.3, SFI 2b 60.2, mtc10h 58.5. The pick did not matter much on either side.

**1-year check of the stuck-age fix (mtc10h vs 2b):** stuck bergs A 33.9 vs 71.9 km, B 21.3 vs 46.7 km (stays put 16.5 / 11.6); moving bergs slightly worse (A 432.6 vs 423.4, B 645.1 vs 600.8). Trees+ at 1 year: moving A 411.6, B 597.5; stuck A 100.8, B 129.7.

**Compute caps (reported for fairness):** neural net capped at 40 epochs (patience 6) after the first run took 1.5 h; trees+ grid trimmed to absolute-error loss (squared error lost every inner tuning check).

**Exploratory hybrid (not pre-registered):** trees+ with SFI's own 30-day forecast (geometric median) as two extra inputs, trained on 35–37k training starts with in-sample SFI forecasts (every 5th day). Moving bergs, 30 d: A 51.1 (trees 51.5, SFI 49.4); C 53.3 (trees 52.2, SFI 58.5; hybrid − SFI −5.2, CI −10.2 to −3.1). Stuck bergs get worse (+1.2 km on C). Energy score on C: hybrid 24.5, SFI 25.3, trees 25.4. Verdict: the hybrid ≈ trees; adding SFI's forecast as an input adds little.


## Pre-registration: region holdout, drifter current, thin-data fallback (written 2026-12-14 07:58, before any run)

Question: do (a) a NOAA drifter surface-current map and (b) a thin-data fallback help SFI where it has no berg training data?
- Holdout: longitude sectors -120:-80 (Amundsen/Bellingshausen), 20:60 (Dronning Maud/Enderby), 140:180 (Wilkes/western Ross). Training drops every fix inside them (drift map, stuck model, speed classes, thin map); test starts only inside them. Windows A (test 2014-17, train <=2013) and B (2010-13, <=2009). 30 days.
- Base = best SFI (mtc10: v4 memtau=10 mobcls, twostate h30), both stages refit without the sectors.
- Versions: 1 base; 2 base + thin (same fit; force fades by exp(-fixes within ~100 km / 50), fixed formula, not tuned); 3 + drifter current (2x2 matrix on the drogued-drifter map, drifters up to the training end only, refit); 4 = 3 + thin.
- Primary: median miss, moving bergs (not stuck over the past 30 days), cloud geometric median. Secondary: mean miss, all starts, energy score, 90% coverage.
- Decision: a version helps if it beats base in BOTH windows on the primary metric, and the paired family-block CI excludes 0 in at least one window. Otherwise: no evidence it helps.


### Result (08:20): neither fix helps; hiding the regions barely hurts SFI
Moving bergs, median miss km (A n=413, B n=123), paired family CI vs base:
- base 38.3 / 26.1; + thin 47.2 (+9.0, CI +0.9..+18.5, worse) / 20.1 (-6.0, CI -10.1..+21.6); + drifter 38.1 (-0.2, CI -2.3..+1.7) / 25.9 (-0.3, CI -4.2..+4.2); + both 45.7 / 19.9.
- Pre-registered rule: no version helps (drifter: no effect; thin: opposite signs, significantly worse in A; its 90% areas balloon to 99.7% coverage).
- Same starts, SFI trained WITH the regions: 38.2 / 28.0; stays-put 37.5 / 18.9; keeps-speed 37.3 / 18.4. Hiding the regions costs ~0 km: in these sectors the drift map adds nothing over stays-put anyway, so the 1992-99 loss is not mainly missing training data.


## Pre-registration: past-heading input (written 2026-12-14 08:50, before any run)
- Change: best SFI (mtc10) + the berg's running-mean velocity with a 30-day e-folding time as its own input (2x2 matrix, fitted), updated along each simulated path. Flag head=30.
- Windows A (2014-17) and B (2010-13); horizons 7, 30, 90 days; one fit per window (30-day run), reused for 7 and 90.
- Primary: median miss on moving bergs at 30 days, cloud geometric median, paired family-block CI vs mtc10. Helps if better in BOTH windows and the CI excludes 0 in at least one. 7 and 90 days reported as secondary.


## Untried ideas round (written 2026-12-14 10:02, before the runs)
- Averaging SFI + trees 50/50 (done 10:00, pre-specified weights): A moving 7/30/90 d: 16.1 / 49.2 / 121.1 vs SFI 16.9 / 49.4 / 111.2 and trees 16.1 / 51.5 / 133.1; C 30 d 52.1 vs SFI 58.5, trees 52.2. Lands near the better model, never clearly beats it.
- size: drift map and friction scale with log(track median length). icefric: friction changes with the month's sea-ice cover (forecasts: start month's map). banded: SFI's joint fit with position error (Lambda=fit). Each on top of mtc10, A and B, 30 days (banded: A only).
- Same rule: helps if better on moving-berg median in BOTH windows and the paired family CI excludes 0 in at least one.


### Past-heading result (10:24): no gain
Moving bergs, median km, mtc10 vs + head=30 (family CI of the difference): A 7/30/90 d 16.9/49.4/111.2 vs 16.9/50.0/114.1 (CIs -0.4..+0.2, -1.0..+1.1, -2.4..+3.8); B 21.5/63.2/154.2 vs 21.4/63.7/156.9 (-0.4..+0.4, -1.9..+1.5, -4.9..+5.5). Fails the rule; slightly worse at 90 d in both.


## Pre-registration: lane gap (written 2026-12-14 10:55, before any run)
- Why: SFI main (commits c05c4cab6, d7f51c667, 2026-12-12) says each lane must hold one record; residual lags reach 7 frames. Our pack() leaves 1 masked frame between track pieces.
- Change: PACK_GAP=8 masked frames between pieces; refit stage 1 (ae_fine100 flags) and mtc10 on A and B.
- Rule: a real problem if the moving-berg 30-day median changes by more than 1 km in either window, or the family CI excludes 0. Otherwise packing is harmless as is.
