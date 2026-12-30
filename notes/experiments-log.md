# Experiment log (iceberg drift + SFI)

Updated 2026-12-23. One row per idea, failures included. Rules written before each run: `scripts/stopgo/PREREG.md`. Script and run-name index: end of the entry "Logbook audit (2026-12-23)". The outcome column is the verdict; numbers are moving-berg typical miss (median, km) unless noted.
Windows: A = test 2014–17, B = test 2010–13, F = 2018–26 (used up), C = 1992–99 (used up). "Stays put" = berg doesn't move.

## Where things are
| What | Where |
|---|---|
| Every run, one line (live from now on) | `out/forces/runs.tsv` |
| Past runs rebuilt from disk (276) | `out/forces/runs_backfill.tsv` (rebuild: `scripts/build_runlog.py ../out/forces runs`) |
| Run console output | `out/forces/xlogs/<run>.log` |
| Fitted model | `out/forces/exp_<win>_<run>.npz` |
| Forecasts + errors per start | `out/forces/detail_x_<win>_<run>.npz` (`_gm` = cloud-median point) |
| Launch scripts (command lines) | `scripts/runs/*.sh` |
| Pre-registrations, full numbers, reasoning | `notes/adversarial-review-2026-12-12.md` |

## Data used
| Data | File | Years |
|---|---|---|
| Iceberg fixes (BYU/NIC) | `out/forces/fixes.parquet` | 1976–2026 |
| Seafloor | `raw/bathy/depth_3031_10km.npz` (ETOPO), `_ibcso.npz` (IBCSO v2) | — |
| Wind | `raw/wind/` NCEP, ERA5 | 1978–2026 / 1978–2025 |
| Sea ice | `raw/seaice/` | per month |
| Ocean currents (model) | used by Wagner only | 2014–2025 |
| Drifters | `raw/drifters/` NOAA GDP, PANGAEA sea-ice buoys | 1985–2022 |

## SFI experiments
| Idea | Runs | Outcome | Verdict |
|---|---|---|---|
| Starts chosen without the future | `*_past` | Old rule dropped 54–62% of starts; 25% gain claim gone | **Fix kept** |
| Final test 2018–26 | `F_*_past` | Best mean 37.7; ties stays put on moving | Done, window used up |
| 64-bit fit, lane shuffle | `A_ae_fine100_x64_past`, `A_ae_fine100_shuf_past` | 54.3 / 54.4 vs 54.4 | No effect |
| Memory per satellite | `acf_sensor.py` | Real in ASCAT (2.6 d); ERS smoothed | Diagnosis |
| Free/stuck model v1 | `*_ae_fine100_two_past` | Energy 35.1 vs 33.9 | Worse |
| Free/stuck 2b (30-day outcomes) | `*_ae_fine100_two30_past` | Ties hard rule, no extra factor | **Kept** |
| Cloud median as point | `*_gm` | A all 12.4, B 11.9 | **Kept** |
| NCEP wind (7-day real) | `*_fix_wind_past_lead7` | −0.3 / −0.8 | No gain |
| ERA5 wind | `*_full_era5_past*` | Perfect wind −1.6 to −2.7, n.s. | No gain |
| Spread scale / per-satellite noise | scored in `eval_blocks.py` (no separate run) | Best scale 1.00 | No gain |
| Recent-speed stuck start (v4) | `*_v4_past` | A 7 d 18.1 → 17.6 | Small gain, kept |
| Slow memory | `*_mt10_v4_past` | 17.9 / 21.8 | No gain |
| **Slow memory + speed classes (mtc10)** | `*_mtc10_v4_past` | A 16.9 / 49.4, B 21.5 / 63.2 at 7 / 30 d | **Best SFI** |
| Seeds | `*_full_nowind_s1_past`, `_s2` | Spread 0.1–0.2 km | Noise negligible |
| Stuck-age break-free | `*_mtc10h_*` | Stuck misses at 1 y halved (A 72 → 34) | Helps long range |
| Horizons 1 d – 4 y | `*_d7` … `*_d1461` | SFI best 14 d – 6 mo; trees win at 2 y | Diagnosis |
| Region holdout + drifter current | `*_ho_drf` | 38.1 vs 38.3 | No gain |
| Region holdout + thin-data fallback | `*_ho_thin` | A +9.0 worse, clouds 99.7% | Worse |
| Past heading input | `*_mtc10hd_*` | A 50.0 vs 49.4; B 63.7 vs 63.2 | No gain |
| Berg size (in equation) | `*_mtc10sz_past` | Cancelled 10:38: size already tested (paper 5.1, 5.10; Dec 9) | Cancelled |
| Sea ice as friction | `*_mtc10ice_past` | Cancelled: sea ice tested 3× before (paper 5.10, 5.12; Dec 9) | Cancelled |
| Position-error fit (banded, on mtc10) | `A_mtc10band_past` | Cancelled: done in paper 5.3, 5.5; banded `infer()` runs out of memory | Cancelled |
| IBCSO seafloor | `*_ib_fine100`, `*_mtc10ib_past` | 49.1 vs 49.4, 64.3 vs 63.2 | No gain, ETOPO kept |
| Earlier, ruled out | deepslow, drag, shalfric variants, frloc, slope, seasons, polar, fine bumps, stride2, t4 noise | No gain | Closed |

## ML and other baselines
| Model | Runs | Outcome (30 d, all bergs, A) | Verdict |
|---|---|---|---|
| **Trees + history inputs** | `mc_treesplushist_past` | 13.0 (pick score) | **Best ML (pre-registered)** |
| LightGBM / XGBoost / CatBoost | `mc_lgbm*`, `mc_xgb*`, `mc_catboost*` | 13.4 / 14.0 / 15.2 | Not better |
| GRU (reads 30-day track) | `mc_gru*` | 13.5 | Ties trees |
| NGBoost, Gaussian process | `mc_ngboost*`, `mc_gp*` | Moving bergs 56.6 / 66.1 vs trees 51.5 | Worse |
| Neural net, forest, analogs | `mc_torch*`, `mc_forest*`, `mc_analogs*` | 14.2 / ~19 / 23.1 | Worse |
| Trees given SFI forecast | `mc_treesplushisthyb_past` | ≈ trees | No gain |
| Trees point + SFI area | `point_swap.py` | 55.7 vs 51.8 | Worse |
| SFI + trees 50/50 average | `avg_sfi_trees*` | Lands between, never clearly best | Not kept |
| Wagner physics | `wagner_*` | 78 vs stays put 50; land fill worse | Loses |

## Fair comparison (C, 1992–99, pre-registered)
Best SFI (mtc10) vs best ML (trees + history): **tie.** Trees slightly better on moving bergs (n.s.); SFI clearly better on stuck bergs and at 6 months.


## From the paper, earlier sessions (added 2026-12-14 after reading the paper)
These were run before the run log existed. Section numbers point to the paper (Claude Doc "Learning the stochastic drift of Antarctic icebergs"). Most used the old look-ahead start rule, so absolute numbers aren't comparable with the rows above.

| Idea | Paper § | Outcome | Verdict |
|---|---|---|---|
| Overdamped drift + spreading maps | 3.1, 4.1 | Recovers coastal current, Weddell outflow | Map kept |
| One drift field per season | 4.2, 5.6 | Winter 1.5× faster; as forecast +5.3 km | Overfits |
| Drift by period (4 eras) | 4.2 | 5.2 / 6.1 / 5.3 / 4.6 km/day | Diagnosis |
| Residual persistence by sea ice; size effect on variance | 4.3 | Size changes variance ≤ 12% | Diagnosis |
| Wind term in underdamped fit | 4.4 | 0.12%/day, ~0.3% steady, 28° | Diagnosis |
| Unseen icebergs (every 5th held out) | 5.1 | Momentum fixes coverage; + sea ice, size: 80 vs 79 | Size/ice no gain |
| Unseen years 2018–26 | 5.2 | 79.4 vs stays put 87.6 (look-ahead rule) | Superseded by 5.14 |
| **Position-error model** (Λ fitted) | 3.2, 5.3 | 79.4 → 76.9 km; Λ ≈ 7.5 km² (2.7 km) | **Kept: in the model-free preset** |
| Train on QuikSCAT + ASCAT only | 5.3 | +1.9 km worse | No gain |
| Remove repeated positions (3+ days) | 5.3 | +7.8 km worse | Worse |
| PASTIS term selection | 5.4 | 13 of 237 bumps, 72.3 vs 69.7 km; model-free + PASTIS 132.6 km | Not kept |
| Constant-noise vs model-free preset | 5.4 | 71.1 vs 69.7 km | Model-free kept |
| Known daily wind / monthly wind | 5.5 | −2.7 / −0.8 km | Hindcast only |
| GLORYS current anomaly / currents instead of drift map | 5.5 | +4.6 / −0.3 km | No gain |
| Extra 300 km coastal bumps | 5.5 | +9.1 km | Overfits |
| **Exact fit with errors-in-variables** (infer_force) | 5.5 | +0.2 km, same Λ | **Position error already handled** |
| Depth terms (along-contour, shallow friction) | 5.6 | −1.3 / −1.0 km; z = 13–21, 30 | Kept |
| Polar basis 4/8/16 modes; ring profile | 5.6 | +3.0 to +23.0; +18.1 | Worse |
| Quadratic drag | 5.6 | 0.0 | No gain |
| Keep slow positions in deep water | 5.6 | −0.1 | No gain |
| Named-term library + PASTIS | 5.6 | 84 km alone | Explains, doesn't forecast |
| Grounding chance by depth | 5.7 | −1.5 / −1.3 | Kept |
| Seasonal depth term + ridge | 5.7 | −2.4 / −5.4 | Kept |
| 200 km bumps + ridge λ = 1 | 5.7 | −3.4 / −6.1 | Kept |
| 150 km bumps | 5.7 | 61.4 vs 60.9 | No gain |
| Yearly cycle on depth terms (Fourier) | 5.7 | −0.1 | No gain |
| Trees on SFI's leftover error | 5.7 | −1.1 (n.s.) | No gain |
| Black boxes, look-ahead starts: trees, forest, analogs, PyTorch | 5.9 | Trees −1.6 to −5.0 vs SFI; net +3.9 to +7.0 | Superseded |
| Tree importance (shuffle inputs) | 5.9 | Position 14.3 km ≫ others | Diagnosis |
| Tree spread by quantile regression | 5.9 | 66–69% coverage, needs 1.8× | SFI spread better |
| 100 km / 60 km coastal bumps | 5.10 | −0.7 / −0.8 | 100 km kept |
| East Antarctic depth-contour term | 5.10 | ±0.1 | No gain |
| Grounding by depth and speed | 5.10 | ±0.3 | No gain |
| Mobility factor β = 0.25 | 5.10 | −3.0 km | Replaced by free/stuck (5.15) |
| **Size, sea ice, depth as mobility predictors** | 5.10 | Explain 0–0.9%; ±0.3 km | **No gain** |
| Quirk persistence East vs West; GLORYS seasonal swing | 5.11 | Direction quirks persist 2× in East | Diagnosis |
| **Daily sea ice (OSI SAF) / locked in ice ≥ 86%** | 5.12 | 0.0–0.1% explained | **No gain** |
| Eddy push (recent velocity quirk) | 5.12 | −1.7 alone, +0.3 on mobility | No gain |
| East-only seasonal maps | 5.12 | −0.6, hurt on 2018–26 | No gain |
| Friction that varies by place | 5.13 | +0.4 / −1.2 / −0.5 | No gain |
| Slope current | 5.13 | −2.2 / −2.4 / −0.6 | Not significant on final |

**Correction to "untried" list (2026-12-14):** position error was already modelled (5.3, 5.5), and size and sea ice were already tested as mobility predictors (5.10, 5.12). The new size/ice runs test a different form: terms inside the SFI equation.
**Paper out of date:** §7 calls heavy-tailed noise untested, but run `A_combo_t4` tried it (no gain).


## From the Dec 9–12 session, not in the paper (added 2026-12-14 after mining session d24cad73)
Found by searching that session's result messages. Test sets differ by row (noted), so compare within a row only.

| Idea | When | Test set | Outcome | Verdict |
|---|---|---|---|---|
| Widen overdamped cloud (factor 5.3×) | Dec 9 | 53 held-out bergs | 79 km, 83% in 90% area | Same as momentum; dropped |
| Sea ice in forecasts (overdamped) | Dec 9 | 53 held-out bergs | 87 vs 80 km | Worse |
| Berg size in forecasts (overdamped) | Dec 9 | 53 held-out bergs | 83 vs 80 km | Worse |
| All combined, starting from last velocity | Dec 9 | 53 held-out bergs | 103 km | Worse: carries position error |
| All combined, fresh start (+ ×1.1 spread) | Dec 9 | 53 held-out bergs | 76 km | Small gain, known wind inside |
| Sharper drift map (300 km bumps) | Dec 10 | 377 fc, 2014–17 | 67.1 vs 70.4; 70.1 vs 70.3 once spread scaled | Borderline, superseded by 200 km + ridge |
| Smoothed start speed | Dec 10 | 377 fc | 71.1 vs 70.4 | No gain |
| Heavy-tailed pushes (first try) | Dec 10 | 377 fc | 71.6 vs 70.4 | No gain |
| Seasonal drift (first try) | Dec 10 | 377 fc | 76.8, 34% coverage | Worse |
| Recent decade only | Dec 10 | 377 fc | 87.7 | Worse: too little data |
| Constant-noise + 200 km coastal bumps (966 terms) | Dec 10 | 377 fc | 132.6 km (+47) | Overfits |
| Fast PASTIS search + max_k = 60 | Dec 10 | — | Same 13 bumps, 56 s vs 59 min (63×) | Speed-up kept (local SFI) |
| PASTIS with errors=False | Dec 10 | — | PASTIS needs the error step | Doesn't work |
| Fit speed-ups (SFI internals) | Dec 10 | — | 950 s → 40 s, scores unchanged | Kept (local SFI) |
| Fourier cycle on depth term | Dec 11 | 2014–17 | −1.3 (−2.2 to −0.4), 19 min fit | Real, but seasonal depth does as well, faster |
| Ridge strong vs light (separately) | Dec 11 | A / B | strong: +1.3 / −2.9; open ocean 86 → 76, 158 → 107 | Ridge kept (λ = 1 with 200 km) |
| Wind × shallow water | Dec 11 | 2014–17 | 65.3 vs 65.2 | No gain |
| Stuck share by seabed × sea ice | Dec 11 | training | Depth decides (66–76% < 400 m, 2–6% > 2,000 m); ice barely | Diagnosis: grounding by depth only |
| **Banded fit (SFI `infer()`)** | Dec 11 | 2-year slice | Ran out of memory (0.9 GB free) within a minute | **Not runnable on this laptop** |
| Long runs (2–20 years) on dashboard | Dec 11 | — | 193 of 200 paths leave data area after 20 y | Limitation shown on page |
| Smooth memory term inside SFI | Dec 12 | — | ~70 min per fit (slow SFI path) | Too slow; replaced by classes |
| Mobility classes, own drift map each | Dec 12 | A / B | +2.9 (worse) / +1.0; clouds too narrow | No gain |
| Mobility classes, friction only | Dec 12 | A / B | −1.3 / +1.1 vs base | No gain |
| Planned but never run | Dec 11 | — | berg size × wind; scoring on modern satellites only; deep-water "grounded" check | Open |

Note: the cancelled `A_mtc10band_past` was this same `infer()`-style banded fit, which doesn't fit in this laptop's memory.


## Sources checked for this log (2026-12-14)
- Chats with iceberg work: d24cad73 (Dec 9–12) and 794a2a9c (Dec 12–14). October chats are deleted (Claude Code keeps about 30 days).
- Other chats and repos (thriftmix, pacers, chevra, bern-meteor, sdsc, turtle): only mention the iceberg project through the memory index. No experiments.
- Helper agents of d24cad73: paper reads (Wagner 2017, Budge & Long 2018, IDRIFTNET ×2), a status-line fix, and an SFI docs review. No experiments; the docs-review ideas (time_fourier, polar basis, quadratic drag, stride, holdout_score) were tried or are listed above.
- f456349f (Dec 9–10): SFI test-suite speed only (branch perf/test-speed on GitHub). No iceberg experiments.


## SFI-private updates checked (2026-12-14)
Main moved from 82485d1ce (Dec 5) to b728aa03d (Dec 13): 49 commits. We still run our own branch (combined/perf, based on early Dec), so none of these are in our results yet.
| Change upstream | Relevant to us? | Action |
|---|---|---|
| One lane = one record; warning for packed lanes (c05c4cab6, d7f51c667) | **Yes:** our pack() puts track pieces 1 masked frame apart; SFI lags reach 7 frames | Tested 2026-12-14 (PACK_GAP=8, `*_g8_fine100`, `*_mtc10g8_past`): no difference, see below |
| PASTIS beam search scored in float64 (052fc2746) | Yes: our float32 vs float64 selection mismatch (Dec 10) | Use if we rerun PASTIS |
| Banded fit: past window 3,257 → 174 frames; memory plan (f134dda24, 7769aebde) | Maybe: likely why banded `infer()` ran out of memory | Low priority: position error already modelled |
| Faster integrate contractions (aa29ead67, 103221ab2) | Speed only | Gain if we upgrade |
| Time extra read from a time origin, float64 (c376c0732) | Only for time-varying extras (seasonal terms) | None now |
| Data-input checks, dt handling, save/load fixes | No | — |

- 2026-12-14 IBCSO v2 seafloor (B_ib_fine100, A/B_mtc10ib_past): moving-berg 30-day median 49.1 vs 49.4 km (2014-17), 64.3 vs 63.2 km (2010-13). Verdict: no gain, keep ETOPO.

- 2026-12-14 Lane gap 8 days (PACK_GAP=8, A/B_mtc10g8_past): moving 49.4 vs 49.4 km, 63.2 vs 63.2 km, CI within ±0.2. Verdict: packing several tracks per lane does not leak; no change needed.
- 2026-12-14 New ML families, 30 days, moving bergs (2014-17 / 1992-99): trees+hist 51.5 / 52.2, LightGBM 53.5 / 52.5, XGBoost 51.8 / 52.1, CatBoost 52.4 / 50.4, GRU 56.1 / 58.3, NGBoost 56.6 / -, Gaussian process 66.1 / 64.9; SFI mtc10 49.4 / 58.5. Boosters tie the trees; GRU, NGBoost and GP are worse. 7- and 90-day runs of the new models failed on a network drop (uv could not reach PyPI); rerun of LightGBM/XGBoost/CatBoost queued (scripts/runs/run_moreml2.sh). Official pick unchanged so far: treesplushist.

- 2026-12-14 Pre-registered pick with the new ML families complete (7/30/90 d, all starts, 2014-17): trees+hist 12.97, LightGBM 14.0, XGBoost 14.13, CatBoost 15.36 (geo-mean km). GRU, NGBoost, GP only at 30 d and already worse. Verdict: treesplushist stays the official ML competitor.
- 2026-12-14 Best model on latest SFI-private main (b728aa0): first try crashed (upstream infer_force_linear has no errors= option, ours was a local addition); experiments.py now passes it only when supported. Rerun started 15:26 (scripts/runs/run_newsfi.sh).


## Latest SFI-private + our speed-ups (2026-12-14)
- Code: SFI-private main b728aa0 + our speed-ups (errors=False, host gathers, row skips, lag sums, save_force_selection), branch speedups-on-main in scratchpad clone sfi-new (local only, not pushed). Upstream already had our Gram-contraction and beam-schur work. Progress-logger commit not ported.
- Extra local fix: smoothing and gyroscopic checks skipped when errors=False (they need error bars).
- Runs: A/B_nw_fine100 then A/B_mtc10nw_past (scripts/runs/run_newsfi.sh). Drift-map fit 8-11 min (old copy 12-16 min).
- Result, best model, 30 d typical miss: moving 49.3 vs 49.4 km (2014-17), 63.0 vs 63.2 km (2010-13); stuck identical; family CIs straddle 0. Verdict: same results, slightly faster. Old numbers stand.


## Pre-registration: three berg-model fixes (written 2026-12-14 17:52, before the runs)
1. Honest 90% areas: one ellipse scale k per forecast length and state (moving / stuck), fitted on 2014-17, applied to 2010-13. Helps if 2010-13 coverage moves toward 90% in every cell. (Post-hoc on saved clouds; done before this note: 83-94% vs 63-97% now.)
2. hcure (never-leave share of bergs stuck at the start, by depth; rest free at a constant rate; S(t) fit to 30- and 365-day stuck shares, training years): helps if the 1-year stuck-berg miss drops in both windows, significant in at least one, the 1-year moving miss is not significantly worse, and the 30-day miss moves by < 0.5 km.
3. sam (monthly SAM index, last complete month held through the forecast, scales the drift map and friction; refit): helps if the 30-day moving-berg miss is better in both windows and significant in at least one (same rule as earlier ideas). 90-day reported too.
Runs: scripts/runs/run_three.sh, log out/forces/three_run.log, pairs out/forces/three_pairs.txt.


## Forecast speed (2026-12-14)
- `batch`: all starts of a chunk simulated as one array; same random streams per start, so paths equal the per-start loop exactly (batchcheck: 0.00 km). 30-day window A: 1172 s -> 215 s.
- `batch jax`: one JAX-compiled call per forecast day; numpy still draws the noise and the stuck/free dice. jaxcheck on 20 starts: 0.0 km difference; B 30-day forecasts 151 s -> 16 s (B_mtc10hcJ_past = B_mtc10hc_past exactly). Only the best-model terms are ported (assert otherwise).
- Use `batch jax` for all new runs.


## Results: three berg-model fixes (2026-12-14 18:47)
| Idea | Runs | Result (moving / stuck medians, cloud-median point) | Verdict |
|---|---|---|---|
| Honest 90% areas (scale per horizon x state, fit 2014-17) | calib.py on saved clouds | 2010-13 coverage moving 78/80/73/63% -> 86/87/83/87% (7 d/30 d/90 d/1 y); stuck 86-94% | Keep (post-hoc calibration) |
| sam (monthly SAM index x drift map + friction) | *_mtc10sam_past, *_mtc10sam_d90_past | 30 d moving A 49.4->49.6, B 63.2->63.0 (CIs cross 0); 90 d worse in both (+1.6, +1.3) | No gain |
| hcure (never-leave share of stuck bergs by depth) | *_mtc10hc_past, *_mtc10hc_d365_past | 1 y stuck A 33.9->31.1, B 21.3->18.0 (CIs -16.8..+2.8, -19.3..+6.7); 1 y all A -15.5, B -32.6 (n.s.); 30 d unchanged | Fails rule (not significant); keep as option. Still behind stays put at 1 y on stuck bergs (A 16.5, B 11.6 km) |


## Pre-registration: long-horizon tuning (written 2026-12-14 18:55, before the runs)
- Base: best model + stuck age (mtc10 + hdur), batch jax, reuse fitted coefficients (no refit). Starts every 30 days.
- Grid on 2014-17 (A): hzs (break-free chance x) {0.3, 0.6, 1.0} x fsc (drift map x) {0.85, 1.0, 1.15} x dscale (noise x) {0.6, 1.0} = 18 settings, each at 90 d and 1 y.
- Pick: lowest mean of log(median miss, all bergs, cloud-median point) over 90 d and 1 y on A.
- Check on 2010-13 (B), base vs picked, paired: helps if the 1-year all-berg miss is better with the family CI below 0, and the 90-day all-berg miss is not significantly worse. Also reported: stuck bergs vs stays put at 1 y.
- Then item 3: picked + hcure vs picked, same rule on B at 1 y.
- Item 2 (areas): scales per horizon x state fitted on A written to out/forces/area_scale.json by scripts/area_calibration.py; coverage on B reported.


## Results: long-horizon tuning (2026-12-14 19:40)
- Grid on A (tune_pick.py): pick hzs 0.3, fsc 0.85, dscale 0.6 (edge of the grid in all three). A 1 y all 141.4 -> 58.3, stuck 33.9 -> 16.6, moving 432.6 -> 517.2; 90 d all 32.2 -> 26.5. Every hzs 0.3 setting beats every hzs 1.0 setting.
- Check on B, pick vs base: 1 y all 208.3 -> 46.8 (diff -161.5, family CI -207.0 to +19.4: crosses 0, so the pre-registered rule FAILS as written); 1 y stuck 21.3 -> 12.2 (CI -102.4 to -1.5, significant); 1 y moving 645.1 -> 736.9 (n.s., worse); 90 d all 32.0 -> 22.6 (CI -27.1 to -0.8, better, significant).
- vs stays put at 1 y: stuck A 16.6 vs 16.5, B 12.2 vs 11.6 (tie / 0.6 km worse); moving A 517 vs 687 (SFI better, significant), B 737 vs 970 (n.s.).
- Item 3, pick + hcure: no gain in either window (A +1.7, B +1.8 km all; n.s.). Drop hcure.
- Not pre-registered, for the next round: hzs 0.3 alone (fsc 1, dscale 1) keeps moving bergs closer to base on A (1 y moving 458 vs 433) with the same stuck gain (16.6); grid edge -> try hzs 0.1, 0.2.


## Pre-registration: break-free rate alone, round 2 (written 2026-12-14 19:45, before the runs)
- Base mtc10 + hdur, batch jax, reuse fit, starts every 30 d, 300 paths, days=365 with 90 d scored from the same paths (hz=90). fsc 1, dscale 1.
- Grid on A: hzs {0.1, 0.2, 0.3} plus base 1.0. Pick: lowest mean of log(1-y median miss, stuck bergs) and log(1-y median miss, moving bergs) on A.
- Check on B, pick vs base, paired: helps if 1-y stuck miss is better with family CI below 0 AND 1-y moving miss is not significantly worse (CI upper end >= 0 is fine, lower end > 0 fails) AND neither group is significantly worse at 90 d.
- Reason for the change from round 1: the all-berg median sits between two groups (stuck ~12 km, moving ~700 km) and its CI is uninformative; stuck and moving are tested separately.


## Results: break-free rate alone, round 2 (2026-12-14 20:05)
- Grid on A (one process per 2 settings, 90 d from the 1-y paths): 5 min wall (round 1: 35 min). Medians (cloud median): hzs 1: 1 y moving 432.6 stuck 33.9, 90 d 96.8 / 9.1; hzs 0.3: 458.2 / 16.6, 96.3 / 8.7; 0.2: 476.6 / 16.6; 0.1: 519.1 / 16.6. PICK hzs 0.3.
- B check (B_t2_@_d365, hzsl=1.0,0.3): 1 y stuck 21.3 -> 12.3 (CI -102.1 to -1.5) PASS; 1 y moving 645.1 -> 696.4 (CI -56.1 to +183.0, not significantly worse) PASS; 90 d moving 133.9 -> 126.8 (CI -17.3 to +7.0), stuck 6.4 -> 5.7 (CI -1.3 to -0.0) PASS. Verdict: HELPS, adopt hzs=0.3.
- vs stays put at 1 y: stuck A 16.6 vs 16.5, B 12.3 vs 11.6 (0.7 km worse, CI +0.1 to +2.1); moving A 458 vs 687, B 696 vs 970 (both significant).
- The refit of area_scale.json planned here was not done; replaced by widen.py (2026-12-22).


## Trees on 2010-13 at 7/30/90 d (2026-12-14 20:11)
- Fast rerun: 4 horizons in parallel (OMP_NUM_THREADS=2 each), no `cloud` (cloud only adds areas; points identical). 3.5 min wall vs ~20 min. Check: A 7 d rerun = saved file (same starts, max point diff 0.0 km); original A file with clouds restored.
- B, best trees vs best SFI (mtc10), median km: 7 d moving 22.7 vs 21.5 (CI -3.3..+0.6), stuck 3.2 vs 3.0; 30 d moving 61.8 vs 63.2 (CI -4.8..+8.2), stuck 6.1 vs 4.5 (CI -4.0..-0.4, SFI better); 90 d moving 169.9 vs 154.2 (CI -30.7..+2.8), stuck 12.8 vs 7.0 (CI -25.3..-1.5, SFI better). B tree files have no clouds.


## Pre-registration: stop-and-go release and current map (written 2026-12-22, before any 2010-13 / 1992-99 run of these versions)
- sg = best SFI + hdur + relseason + reground + relslow=0.6 (0.6 = measured distance of just-released vs long-moving bergs in the same cell; scan on 2014-17 flat over 0.5-0.75).
- c1 = drift map refitted with the drifter current (ridge 1), best 30-day map variant on 2014-17; already worse there at 90 d.
- Helps if moving-berg energy is better at 30 AND 90 d in BOTH 2010-13 and 1992-99, family CI < 0 in at least one, stuck bergs not significantly worse. Then pool 50/50 with trees, no tuning.
- Code: options in scripts/experiments.py (drifter, dump, fitonly, relseason, reground, relslow), the rest in scripts/stopgo/, forecasts in out/forces/stopgo/.


## Results: ideas screened on saved forecasts (2026-12-22)
Energy score = quality of the whole cloud, lower is better. Windows A 2014-17, B 2010-13, C 1992-99. All three were used before.

| Idea | Script | Result | Verdict |
|---|---|---|---|
| **50/50 pool of SFI and trees paths** (moving; stuck keep SFI) | pool_check.py | Energy vs SFI A/B/C: 7 d -3.6/-5.3/-6.2%, 30 d -4.7/-6.6/-7.2%, 90 d -3.9/-5.0/-8.3%, all 9 CIs < 0. Better than trees in 9 of 9, significant in 5. Median 30 d 46.4 / 57.6 / 52.4 km. 90% area holds 88-94% | **Keep** as forecast; explains nothing |
| Nearby bergs' miss 30 d earlier | first screen, not kept | Correlation 0-0.1 | Dead end at 30 d |
| Same, 90 d | weak2.py | +0.19 (-0.00 to +0.31) | Open |
| Berg's own earlier miss | weak2.py | 0.16 at 30 d, 0.32 at 90 d; correction -6.9 km (-10.6 to -1.2) at 90 d | **Next** |
| Average of 4 boosters | first screen, not kept | No clear gain over trees | No gain |
| Adversary (classifier real vs simulated) reweights paths | screen1.py | AUC 0.58-0.74 moving, 0.75-0.998 stuck; no steady gain | No gain; showed stuck paths sit at exactly 0 km |
| 1-4 km endpoint noise, stuck | screen2.py | B better, C worse | No gain |
| Break-free chance x 0.5, stuck | screen3.py | 90 d better in B and C | Not adopted: hides the stop-and-go error below |


## Results: why bergs stop and go (2026-12-22, why.py, why2.py, creep.py)
- Stuck bergs that move > 15 km in 90 d really travel 35 / 28 / 26 km (A/B/C); SFI says 80 / 79 / 58.
- Same place and depth: just-released bergs stop again within 30 d in 30% of cases, long-moving bergs 21% (difference CI +4 to +14 points).
- Chance to move > 25 km in 30 d falls with time stuck: 18% (< 30 d) to 2% (> 1 y).
- Bergs stuck 90+ d leave 2-5x more often in Oct-Mar than Apr-Sep at the same ice cover; ice cover itself has no effect. Cause unknown.
- Grounded bergs hold firm: creep is 0-2% of the drift-map speed.


## Results: weak spots of SFI (2026-12-22, weak.py, weak2.py; many groups looked at)
- Shelf and slope < 1000 m: too slow (350-1000 m real/simulated 1.28 [0.99, 1.38] at 30 d); 26% of paths stay frozen vs 16% of bergs.
- Deep > 3000 m: real bergs end up further east in all 8 region/season groups (+11 to +48 km per 30 d, mostly n.s. one by one); 35% of the loss from 23% of forecasts.
- Trees help most in Sep-Nov > 3000 m (-18%), hurt in Mar-May at 1000-3000 m (+18%).


## Results: stop-and-go and current map (2026-12-22, final.py)
| Version | Moving 30 d A/B/C | Moving 90 d A/B/C | Stuck | Verdict |
|---|---|---|---|---|
| Stop-and-go (sg) | -0.27 / -0.41* / +0.14 | -2.30* / -2.02 / -1.69 | Better in 9 of 9, 8 significant | **Fails the rule** (C 30 d +0.3%); kept as physics option |
| Current in the map (c1) | -0.51 / -1.30 / -2.39* | **+3.06*** / -3.37 / -7.04 | B slightly worse* | Not adopted |
| sg + trees pool | -4.9 / -6.9 / -7.2% | -4.9 / -5.6 / -9.0% | as sg | Best until the no-refit current below |

(* family CI excludes 0; first two rows in km of energy score.)
- Season of release alone: no gain on A at 30 d (not tested elsewhere). Stronger ridge towards the current (3, 10, 30): worse on A.
- Freed bergs still go too far at 90 d: 71 / 78 / 49 km vs 35 / 28 / 26 real. Stuck 90% areas slightly small at 7-30 d (83-89% in A, B).
- 0.6 was measured on data that includes the test years.
- Deep-ocean explanation not confirmed: adding the current barely cuts the eastward miss on A (30 d +11.6 -> +7.8 km; 90 d +47 -> +45).


## Follow-up: how fast do bergs follow the current? (2026-12-22, curr_why.py)
- Inside the SFI fit: 1.01 / 1.05 / 0.86 x the drifter current (A/B/C), turned 2-9 deg. No error bars.
- Direct check, 10-day berg velocity against the drifter mean current (4,283 fixes, 57 families): **0.75 (0.70-0.81)**, turned +8 deg (+7 to +10), explains 32%. Same in 1978-2013 (0.76) and 2014-26 (0.72). By depth: 0.63 shelf, 0.65 slope, 0.79 deep.
- So "one to one" is too strong: 0.75 to 1.05 depending on the method. A noisy mean current biases the direct number low.
- Why the current map hurts A at 90 d: the harm comes from starts OUTSIDE the drifter coverage (+3.5, CI +0.7 to +5.3; 0-60E +14.3); inside it is -3.2 (n.s.). At 30 d starts inside gain -9.4 / -12.4 / -8.8 (only C significant).


## Pre-registration: current map only where it was measured (written 2026-12-22, before the runs)
- Post-hoc idea: the coverage split was seen on A, B and C.
- hy = base map everywhere, c1 map blended in within ~100 km of drifter coverage (19 / 15 / 31% of the grid). hyg = hy + stop-and-go, frozen settings. No tuning.
- Helps if moving-berg energy beats the base at 30 and 90 d in all three windows, family CI < 0 in at least two of the six, none significantly worse.


## Results: current map only where measured (2026-12-22, blend.py, final.py)
Energy change vs best SFI, moving bergs, A/B/C; * family CI excludes 0.

| Version | 30 d | 90 d | Verdict |
|---|---|---|---|
| hy: blended map, other terms refitted | -0.9 / -1.8 / -3.9*% | **+2.3*** / -1.4 / -4.6% | **Fails** (A 90 d worse) |
| hyg: hy + stop-and-go | -1.4 / -2.4 / -3.7*% | +0.2 / -2.5 / -6.3*% | Fails (A 90 d not better) |

- Why: at 90 d the loss sits on bergs that never come near drifter coverage (A +3.9, CI +0.9 to +5.9; B +2.8, CI +0.3 to +4.3). Starts inside coverage gain (A -8.3*, B -39 n.s., C -23*). The refit had changed the other terms by about 11%, and that acts everywhere.


## Pre-registration + results: same map, no refit (2026-12-22)
- hyk = blended map, all other terms kept from the base fit; hykg = hyk + stop-and-go (frozen). Post-hoc idea, seen on all windows. Rule as above: better at 30 and 90 d in all three windows, CI < 0 in at least two of six, none significantly worse.

| Version | 30 d | 90 d | Verdict |
|---|---|---|---|
| hyk | -0.8 / -2.6 / -1.8% | -0.5 / -4.2 / -2.5% | Better in 6 of 6, none significant: **fails** |
| **hykg** | -1.4 / -3.4 / -1.5% | -2.3* / -5.3* / -3.7*% | **Passes. Best physics-only model** |
| **hykg + trees pool** | -5.6* / -8.6* / -8.2*% | -5.2* / -7.8* / -10.3*% | **Best forecast so far** |

- hykg stuck bergs: -3.7 / -6.7 / -6.3% at 30 d, -2.3 (n.s.) / -7.3 / -12.2% at 90 d.
- hykg + trees medians, moving: 30 d 46.6 / 57.3 / 52.3 km, 90 d 105.5 / 146.4 / 112.6 km; 90% area holds 90-94%.
- Not run at 7 d. Needs fixes after 15 Oct 2026 for a clean test.


## Pre-registration + results: berg memory (2026-12-22, memory.py)
- Shift a moving berg's cloud by a x its own miss from the latest forecast that had already ended (at most 60 d old). a picked on A: 0.05 at 30 d, 0.10 at 90 d. Rule: 90-day energy better in both B and C, CI < 0 in at least one.
- Bergs with a usable past miss (54-80% of moving starts): 90 d B -4.57 (-7.53 to -2.20), C -4.64 (-9.25 to -0.57); 30 d B -0.73*, C -0.59*. **Passes.**
- Over all moving starts: 90 d -0.6* / -1.8* / -1.9*%.
- Why: the miss repeats along the forecast direction (+0.11 at 30 d, +0.16 at 90 d, both CI > 0), less clearly across it (+0.04, +0.11, CI touches 0). So a berg stays faster or slower than the model thinks for a while. **Cause: its surroundings, not the berg (see pace.py below).**
- Not yet combined with hykg.


## Code notes (2026-12-22)
- experiments.py: new options checked on B at 30 d: paths identical to the runs above with stop-and-go and without it (0.0 km). Data paths now come from the script's own folder, not OUT_DIR.
- Trees with clouds for B: out/forces/detail_x_B_mc_treesplushistcloud_past*.npz.


## Next
1. Berg memory + hykg + trees, frozen, on fixes after 15 Oct 2026.
2. ~~Learn the local fast/slow state from nearby bergs~~ Done 2026-12-22 (neighbours.py): adds nothing over the berg's own past miss.
3. Freed bergs still go too far at 90 d; shelf bergs still freeze too often.


## Results: whose pace is it, the berg's or the water's? (2026-12-22, pace.py, diagnosis written down before the run)
- Not rerun: size, depth, sea ice (monthly, daily, locked in ice) as causes of pace. Already tested (paper 5.10): 0-0.9% explained.
- pace = log(real / forecast 30-day travel), moving bergs, hykg model; 3,285 forecasts, 122 bergs, 79 families. Correlation of pairs:

| Pair | Correlation (95% CI) |
|---|---|
| Same berg, 30-60 d apart | +0.11 (+0.03 to +0.19) |
| Same berg, 60-120 d | +0.08 (+0.04 to +0.16) |
| Same berg, 120-240 d | +0.03 (-0.01 to +0.09) |
| Same berg, > 240 d | +0.01 to +0.02, n.s. |
| Same berg, 60-365 d, still within 200 km | +0.15 (+0.06 to +0.27) |
| Same berg, 60-365 d, moved > 500 km | -0.01 (-0.03 to +0.02) |
| **Other bergs within 200 km, same time** | **+0.19 (+0.11 to +0.45)** |
| Other bergs within 200 km, 30-120 d apart | +0.07 (+0.01 to +0.20) |
| Pieces of the same parent, elsewhere | -0.01 (-0.02 to +0.11) |

- Mean pace of a berg vs its length: rank correlation -0.06 (p 0.57, 97 bergs).
- **Verdict: the pace belongs to the surroundings, not the berg.** It fades in about 4 months, is lost once the berg moves 500 km, and neighbours share it. "Each berg keeps its own pace" was wrong. Currents are the first suspect; wind and ice are not ruled out by this test (monthly current anomalies from GLORYS, wind and sea ice gave no forecast gain before).


## Force map (2026-12-22, branch physics-map in iceberg-map, not committed)
- New: stop-and-go rules in "Drop an iceberg" (on/off), stuck start, ocean-current layer, "why" card. Rules from scripts/export_stopgo.py, all years.
- Check on 450 real stuck bergs, 90 d: moved > 15 km 26%, typical 30 km. Old map rules 77%, 76 km. Stop-and-go 18%, 43 km (414 starts inside the data area; rates use the same years, so in-sample).


## Force map accuracy card (2026-12-22, card.py, no new runs)
- Old card (60 vs 78 km, 87%) predated stop-and-go and used look-ahead starts. Replaced with hykg vs stays put, moving bergs, fair starts.
- Median miss, model vs stays put, 95% CI of the difference over families: 30 d A 49.3 vs 63.0 (-22.9 to +0.1), B 62.0 vs 89.7 (-40.5 to -4.6), C 58.0 vs 77.4 (-31.0 to -9.4); 90 d A 109.1 vs 171.6 (-95.8 to -12.2), B 149.0 vs 266.7 (-175.6 to -29.5), C 123.6 vs 192.6 (-126.1 to -37.8). Pooled 55.6 vs 73.4 and 123.9 vs 203.0.
- Stuck bergs: no gain over stays put. 90% area holds 76-87% of moving bergs.
- hykg was not run on 2018-26; an earlier SFI tied there (50.7 vs 50.2 km, 30 d).


## Results: do nearby bergs' recent misses help? (2026-12-22, neighbours.py, rule written before the run)
Finished 30-day misses from the last 120 days, moving bergs, hykg. Energy change, settings picked on A:

| Source (best form: shift) | 30 d A / B / C | 90 d A / B / C |
|---|---|---|
| Own past | -0.3 / -1.0 / -0.6% | -0.3 / -1.2 / -0.6% |
| Other bergs only | -0.1 / -0.3 / 0.0% | -0.4 / -0.2 / +0.2% |
| Own + nearby | -0.3 / -1.2 / -0.6% | -0.6 / -1.2 / -0.4% |

- Other bergs only: fails (C 90 d worse). Own + nearby passes the rule as written, but is no better than own alone, so the gain is the berg's own memory. **Do not add neighbours.** Only 32-60% of starts have another berg's finished miss within 200 km.
- Leftover error (mean miss, A/B/C): 30 d along the predicted direction 57/71/59 km, across it 33/39/35; 90 d 139/180/146 vs 70/92/66. The worst 10% of forecasts hold 32-35% of all miss. Bergs that stopped (< 15 km) hold only 2-7%.
- **Reading: how far a berg goes is harder to get right than which way.** Open lead: currents changing over days to weeks. Monthly GLORYS gave no gain; daily currents and satellite sea level have not been tried.


## Results: do currents that change day to day explain the misses? (2026-12-22, daily_currents.py, rule written before the download)
Data: GLORYS daily, 0.25 deg, 108 m, 2010-2017 (raw/currents_daily, scripts/get_currents_daily.py; time strips, ~50 min). hykg, moving bergs. Energy change when the forecast is shifted by b x the summed anomaly:

| Currents used | b | 30 d A / B | 90 d A / B |
|---|---|---|---|
| Real, whole window (best case) | 0.25 | +1.2 / +1.0% (worse) | +1.4 / +2.0% (worse) |
| Real, whole window | 0.5 | +4.6 / +4.8% | +5.8 / +7.3% |
| Wrong year (placebo) | 0.5 | +4.2 to +7.8% | +4.1 to +8.6% |

- **Fails at step 1:** best b is 0. Even the real currents help no more than a wrong year's. Miss vs anomaly correlation: +0.04 / +0.03 at 30 d, +0.02 / -0.01 at 90 d.
- Step 2 (start-day currents only) was not needed; it was run in the same script and also picks b = 0.
- Control (daily_check.py, added after the fail): the pipeline is right. Drifting buoys follow the same anomalies (slope 0.75, corr 0.45; gone at +-60 days).
- Bergs along their REAL path, 10-day moves: slope 0.31 (0.19 to 0.44), corr 0.14, so the anomalies explain about 2% of the leftover motion. Mean current: corr 0.57.
- Average current as a correction (daily_mean_look.py, exploratory): no steady gain (b 0.2: A +1.3 / +4.0%, B -0.5 / +1.2%). The drift map already holds it.
- **Reading: bergs feel the changing currents only weakly, and the forecast path is too uncertain to use them.** Not separated: bergs too big and deep to follow eddies, or the ocean model placing eddies wrongly (few observations under sea ice; buoy corr drops to 0.29 south of 65S).
- Limits: no 1992-99 check; one depth; 0.25 deg misses the smallest eddies; satellite sea level not tried.


## Literature round before the sea-ice motion test (2026-12-22)
See notes/literature-drift-physics-2026-12-22.md. Refined hypothesis: bergs move with the ice only in dense pack (>= 86%), April-October; diagnosis on real paths first. Data found: OSI-455 ice motion 1991-2020, open, ~1.3 GB. Not run yet.
Broad follow-up (OpenAlex, ~200 papers by abstract): ranking of 10 ideas and the dropped list in notes/idea-ranking-2026-12-22.md. New top idea: coastal fast ice holds stuck bergs until summer.


## One idea at a time: coastal ice, drifting ice, keel, jumps, tides, pressure (2026-12-22)
Rules written before each run in scripts/stopgo/PREREG.md. Forecast baseline = hykg (SFI + stop-and-go + mean current), moving bergs unless said.

| Idea | Script | Result | Verdict |
|---|---|---|---|
| 1 Coastal (fast) ice holds stuck bergs | fastice_grid.py, fastice.py | Held bergs leave 0.44x as often [0.27, 0.66], but ice from other years does the same (0.48x), breakup does not release them (1.17x [0.55, 2.28]) and bergs with no coastal ice nearby show the same summer effect (2.03x) | Not supported: it is the place. Summer release still unexplained |
| 3 Dense drifting ice carries bergs | icemotion_grid.py, icemotion.py | 10-day leftover motion vs ice 100-250 km away: corr +0.46 [0.42, 0.50] in dense ice Apr-Oct, +0.38 Nov-Mar dense, +0.23 loose, +0.15 open; wrong year +0.02. Satellite-only the same (+0.44) | **Supported** |
| 3 as best case forecast | ice_forecast.py | Real ice motion: 30 d -3.5 / -2.7 / -2.3%, 90 d -1.9 / -1.1 / -0.9% (2014-17 / 2010-13 / 1992-99); starts mostly in dense ice -8.1 / -6.1 / -4.8% at 30 d. Next year's ice: +4 to +6% worse at 30 d | **Passes** (CIs: 2010-13 touches 0, 1992-99 30 d clear) |
| 3 from ice seen before the start | ice_forecast.py | 0 at 30 d, -0.0 / +0.1 / +0.2% at 90 d | Fails: no memory to use |
| 3 with real ice for the first 10 days | ice_forecast.py | 30 d: -1.0% in all three, all CIs below 0 (dense -2.2 to -2.4%); 90 d about 0 | Upper limit of a weather forecast |
| 5 Wind acts through dense ice | icemotion.py | Leftover corr with wind +0.38 dense, +0.19 loose, +0.09 open. With ice motion in the same fit wind drops to slope 0.06, ice 0.41 | **Supported**: wind moves the ice, the ice moves the berg |
| 2 Keel depth from the berg's own past | keel.py | Deep vs shallow history, same cell: stop 1.21x [0.92, 1.96]; same depth band 1.00x | Not supported. Weak gauge, no thickness data. Unplanned: B bergs stop less (0.64x), C more (1.55x) |
| 4 Misses are tracking jumps or breakups | keel.py, stale.py | Suspicious cases hold 68 / 57 / 19% of the worst misses, rule needs > 25% in all. Many tracks freeze then leap (2001-06, 2015-19), but frozen positions are 4-6 km from the ice centre's own. Breakups about 1% | Fails: leaps catch up, end positions are fine |
| 6 Spring tides free bergs | keel.py | 655 releases, spring-neap p 0.085, moon tilt p 0.98 | Not supported |
| 8 Air pressure push | icemotion.py | Across-wind part in open water +0.10, corr 0.13 (rule 0.2); it points left, as ordinary turning does | Not supported. Wind used as stand-in, no pressure data |

Not run: 7 coastal current by year (daily currents already contained it and failed), 9 satellite sea level, 10 seamounts.
Data: NIC ice charts NSIDC G10013 2003-2023 (coastal-ice code only from 2005; 25 charts dropped), 1.7 GB raw/nic_charts; OSI-455 1991-2020, 2.1 GB raw/icemotion. The finer coastal-ice maps (Fraser 2020) need an email address, not requested.
Caution: all three windows were used before. Corr 0.46 means about a fifth of the leftover 10-day motion in dense ice. Berg and ice may partly share the same current. Length is missing for most moves (252 with 20-40 km: +0.51; 166 over 40 km: +0.33), so the giant-berg claim by size rests on few cases.

Written up 2026-12-22: paper sections 5.29 (wind -> pack ice -> iceberg) and 5.30 (seven explanations that failed, including daily currents and neighbours), plus abstract, data, limitations and references. Force map cards: https://github.com/michelkluger/antarctic-iceberg-drift/pull/26.
Next: feed a real weather forecast through the ice (upper limit about 1% of the 30-day score); summer release still unexplained.


## Why do long-stuck bergs leave in summer? Melting (2026-12-22)
Rules in scripts/stopgo/PREREG.md; code summer.py, heat.py, scripts/get_temp_monthly.py (GLORYS monthly temperature 1993-2025, raw/temp_monthly.npz).

| Check | Result | Verdict |
|---|---|---|
| Still > 15 km away 60 d later | Oct-Mar 86%, Apr-Sep 90% | Pass (rule 80%) |
| Ice centre (NIC) also moved > 15 km | Oct-Mar 47% of 87, Apr-Sep 33% of 24 | **Fail** (rule 70%). NIC often repeats an old position, so it cannot settle the rest |
| Season ratio using NIC positions only | 5.4x (76/1146 vs 15/1210); BYU on the same starts 3.8x | Summer effect is in both sources, but NIC may also update more in summer |
| Same-day jumps around Antarctica (post-hoc) | 12 dates in 2000-2018, up to 9 families in 5 days; 7% and 6% of leavers | Real artefact, too small: ratio 2.66 [1.81, 3.88] without them |
| Month of leaving | Peak December (6.7%), January 4.6%, October already 2.8% vs 0.4-1.3% Jul-Sep | Against melting, which predicts January-April: water at the bergs is warmest in February and still at freezing in October-November |
| Warm vs cold third, same place and month, 0-100 m | 1.56x [0.96, 2.48]; to 2008 2.23x, 2009+ 1.32x; heat two years LATER 2.29x [1.23, 6.18] | **Not supported** (rule > 1.5 with CI above 1; placebo does better) |
| Same at 200 m | 1.44x [0.78, 2.81]; 2009+ 0.95x | Not supported |

The heat test was exploratory because the ice-centre check missed its rule. Summer release stays unexplained. Consequence to check: if part of the releases are tracking errors, the stop-and-go release rates are too high.
Also: outdated "daily eddies, tides" sentence deleted from paper section 7 (and the note pointing to it). Force map forecast card redrawn as bars with boosted trees (card2.py): moving bergs, median km stays put / trees / equation / both: 30 d 73.4 / 53.9 / 55.6 / 51.1, 90 d 203.0 / 132.1 / 123.9 / 118.4. Equation minus trees not significant (30 d -1.9 to +4.4, 90 d -17.3 to +1.3); both together beat each. https://github.com/michelkluger/antarctic-iceberg-drift/pull/27
The bars were replaced by four targets of real forecasts (card2.py OUT.json writes docs/forces/misses.json): https://github.com/michelkluger/antarctic-iceberg-drift/pull/28
The targets were then replaced by three charts that enlarge on hover (same pull request): one real berg, share within a distance, progress by version (card_charts.py, card_progress.py).


## Old SFI vs new SFI vs trees, all scored the same way (2026-12-22, table.py)
Old = mtc10; new = stop-and-go + current (stop-and-go only at 7 d). Median miss km, cloud-median point for all (earlier tables scored trees with another point, so tree numbers differ).
Moving, old / new / trees: 2014-17 7 d 16.9/16.6/16.5, 30 d 49.4/49.3/51.6, 90 d 111.2/109.1/124.5; 2010-13 21.4/20.8/21.6, 63.3/62.0/61.7, 154.2/149.0/164.4; 1992-99 16.1/16.1/15.1, 58.5/58.0/53.4, 125.6/123.6/120.9.
Stuck: 2014-17 0.0/0.0/0.8, 4.1/4.1/5.2, 8.2/8.2/15.2; 2010-13 3.0/3.0/3.2, 4.5/4.5/6.2, 7.0/6.7/14.8; 1992-99 0.0/0.0/0.2, 0.0/0.0/1.3, 0.0/0.0/4.0.
New vs old median: 0 to -3% moving, never significant (family CIs cross 0). New vs trees: moving ties except 1992-99 7 d (trees better, CI just touches 0); stuck: new SFI better in 8 of 9, tie in 2010-13 7 d.
90% area coverage, old -> new: moving 73-89 -> 76-87%; stuck 91-98 -> 83-97% (7-30 d in 2010-13 / 2014-17 now 83-89%).
Not run with the new version: 1 year, 6 months.


## Are the releases of stuck bergs real? Radar images, judged blind (2026-12-22)
Rules in PREREG.md (written after counting coverage, before opening images). Code: radar_cases.py, radar_chips.py, radar_labels.json (saved before the key was read), radar_score.py, radar_jump.py. Sentinel-1 crops 120 km wide around the resting place, from Microsoft Planetary Computer (open, no login), in raw/radar_chips. 110 cases since Oct 2014: 52 leavers (stuck >= 90 d, then > 25 km in 30 d), 58 stayers. One judge (Claude), by eye.

| Check | Result |
|---|---|
| Control: clear stayers still there | 53 of 53 (rule >= 85%): the judging can be trusted |
| Clear leavers really gone | **21 of 41 = 51% [37%, 65%]**; rule < 60% = many releases are tracking errors |
| Leavers with no berg at the listed place even before | 7 of 52 (stayers 4 of 58; some positions lie on islands or fast ice) |
| Real share by season | Oct-Mar 64% [45, 81] (16/25), Apr-Sep 31% [12, 53] (5/16) |
| Season ratio since Oct 2014 | BYU 3.7x; corrected with the radar shares about 5.8x (wrong-place cases counted as false; small numbers) |
| Cluster | 7 false releases in Oct 2018 alone, the same-day batch seen before |

"Gone" includes 6 bergs that moved about 10-22 km and stayed inside the crop; without them 37%.
Exploratory: the share of the move made in one step separates false from real releases with AUC 0.96 (median 0.95 false, 0.14 gone); a plain jump size does worse (0.79). Threshold not yet chosen or tested on other data.
Meaning: summer release is real and stronger than thought. The stop-and-go release rates are about twice too high since 2014, and stuck-berg scores and the "26% of real stuck bergs moved > 15 km in 90 days" on the force map include false moves. Earlier tests of why bergs leave (coastal ice, tides, keel, melting) used these mixed releases and may have been blurred by them.
Followed up the same day, see "Four follow-ups after the radar check".
Force map layout (tabs, one screen): https://github.com/michelkluger/antarctic-iceberg-drift/pull/29


## Four follow-ups after the radar check (2026-12-22). Rules in PREREG.md, written before each run
**1. One-jump rule on fresh cases (radar_cases2.py, radar_labels2.json, radar_jump2.py): FAILED.** 81 new cases, bergs stuck < 90 d, judged blind. Caught 10 of 13 false releases (77%, needed 70%) but flagged 9 of 34 real ones (26% [12, 44], limit 20%). All 16 clear stayers still there. No event deleted from the record. Real share of recorded releases: stuck < 90 d 72% (34/47), >= 90 d 51% (21/41).

**2. Stop-and-go with corrected rates (experiments.py relreal=1; score_real.py): PASSED, adopted as hykg-r.** Release chances x radar share by stuck age, nothing tuned. Energy, stuck bergs vs hykg (* CI clear of 0):
| Window | 30 d recorded | 30 d cleaned | 90 d recorded | 90 d cleaned |
|---|---|---|---|---|
| 2014-17 | -0.6% | -3.7%* | -1.8% | -4.2%* |
| 2010-13 | -2.6% | -4.0%* | -10.1%* | -11.9%* |
| 1992-99 | -0.5% | -0.5% | -4.8% | -4.9% |
Moving bergs unchanged (-0.1 to +0.4%, none significant). Season-dependent rates (relreal=2): no better, dropped. Caveats: shares come from 2014-2026 (overlap 2014-17); "cleaned" uses the failed one-jump rule and favours staying; on recorded data only 1 of 6 cells is significant.

**3. Why summer, on cleaner releases (heat_clean.py, fastice_clean.py; exploratory, second look).** Season ratio 2.28 [1.32, 3.86]; to 2008 1.53 [0.67, 2.67], 2009+ 4.47 [2.07, 12.7]. The "about 6x" quoted earlier today was a rough figure from few radar cases; use these.
- Coastal ice: still no. Held bergs leave less (0.26), but other years' ice says the same (0.21); break-up in the last 30 d 1.02 [0.17, 3.36].
- Warm surface water (0-100 m): warm vs cold third 2.49 [1.13, 7.17] (97.5% CI), both halves > 1 (6.67, 1.42), placebo 2 years later 1.27 [0.73, 3.36]. Meets the original rule, which it failed on uncleaned releases. Against it: 200 m water shows nothing (1.38, n.s.), within Oct-Mar only 1.46 (n.s.), 2009+ alone n.s., and releases peak in December before the water is warmest. A lead, not proof.
- One-step moves among long-stuck leavers: 0% in 1992-99 (older tracks are smoothed, so the signature cannot show there), 51-67% since 2000.

**4. Final test on unscored positions (new2026_data.py, run.sh, score_real.py): primary CONFIRMED.** Ice-centre weekly positions May-Dec 2026; window C fits, trained 2000-2017, frozen.
| Bergs | Days | n (bergs) | Stays put | Old best SFI | hykg | hykg vs stays put, energy |
|---|---|---|---|---|---|---|
| Moving | 28 | 68 (18) | 146.8 | 85.5 | **82.7 km** | -49% [-56, -40]* ; median CI [-90, -20] km* |
| Moving | 91 | 46 (15) | 325.6 | 286.3 | 314.7 | -43% [-61, -13]* ; median n.s. |
| Stuck | 28 | 89 (21) | 0.4 | 0.4 | 0.4 | -5%, n.s. |
| Stuck | 91 | 72 (20) | 0.4 | 0.4 | 0.4 | +4%, n.s. |
hykg vs old best SFI, moving: +3.8% / +4.7% (n.s.): stop-and-go + current is NOT shown to be better on new data. Stuck 91 d: hykg -14%* vs old, hykg-r another -6%*. 90% areas hold moving 81% (28 d), 65% (91 d): too small. hykg-r stuck area at 28 d holds 64%. 45% of weekly positions repeat the previous one exactly.
These bergs moved far more than in the test windows (stays put misses by 147 km at 28 d), so do not compare km across periods. Trees were not run.

**Latest development version of SFI (18 Dec).** Our linear fit gives identical coefficients and medians (max difference 0.0). The joint fit infer() on window A (A_mtc10band_d5f) was started 12:03; result below.
Environment: the Temp venv and sfi-pastis copy have lost files (Temp cleanup). New environment: .venvs/iceberg-sfi; run.sh takes SFI= and PY=. It reproduces A_m_hykg (median path difference 0 km, 3% of paths off by > 1 km). Older .sh scripts still point to the broken one.


## Wider 90% areas for hykg-r (2026-12-22, widen.py, widen_stuck.py; rules in PREREG.md)
Learned on 2014-17, 2010-13, 1992-99 (equal weight). "Left out" = factor learned on the other two windows. 2026 not used for learning, but its unwidened coverage was already known.
| Bergs | Days | Rule for the area | Left-out coverage A / B / C, before -> after | 2026 before -> after | Typical radius 2026 |
|---|---|---|---|---|---|
| Moving | 30 | ellipse x 1.28 | 83/79/87 -> 91/85/94% | 81 -> 90% [81, 96] | 136 -> 174 km |
| Moving | 90 | ellipse x 1.43 | 84/74/85 -> 94/80/92% | 67 -> 89% [71, 100] | 374 -> 533 km |
| Stuck | 30 | circle at the start, max(90% of paths, 9 km) | 68/62/88 -> 84/93/91% | 72 -> 97% | 9 km |
| Stuck | 90 | same, 18 km | 72/71/86 -> 81/95/94% | 92 -> 96% | 19 km |
All four pass. Drawn area only: stretching the paths themselves costs energy (up to +2.7% at 30 d, +6.1% at 90 d), so paths, medians and energy scores are unchanged.
Stuck circle is a second try: the stretched ellipse failed at 30 d (needed x 14.9). The corrected release rates (hykg-r) had made the stuck areas narrower than hykg's.
Still low: moving 2010-13 at 90 d (80%), stuck 2014-17 at 90 d (81%). Factors in out/forces/stopgo/widen.json.
On the force map (text) and in the paper (Section 5.33) since 2026-12-22.


## Published (2026-12-22)

- Force map, pushed straight to main (752addf, no PR, as asked): 2026 test with the tie against the older SFI, wider 90% areas, radar-corrected break-free chances in "Drop an iceberg" (model.json ud.sg.pf, scripts/export_stopgo.py), season ratio 2.3 and the warm-water lead. PRs 28 (three charts) and 29 (tabs, less scrolling) were merged earlier.
- The old map line "26% of 450 real stuck bergs moved, stop-and-go gives 18%" was removed: the 26% contains false releases. The simulator with corrected chances has not been re-scored against real bergs.
- Paper: new Sections 5.31 (radar check, corrected rates, failed one-step rule), 5.32 (why summer), 5.33 (2026 test, wider areas); abstract, limitations, 5.25 and 5.30 amended.

infer() on window A: two attempts ran out of memory with our data layout; a third ran with a local change to SFI. Technical notes are kept privately with the SFI authors.

**infer() attempt 3, result (2026-12-22): fails, closed.** Ran 13:50-18:30 (4 h 40 min, under 6 GB) and was stopped at its limit, before SFI had confirmed the last refinement. The settled but unconfirmed estimate (joint_A_settled.npz) was scored on window A, 30 days, against the linear fit with the same terms (score_joint.py; 16 simulator steps per day, because its friction is unstable with 4):

| Bergs | Energy score | Median miss | Held in 90% area |
|---|---|---|---|
| Moving (1432) | 55.85 -> 59.72, +6.9% [+4.0, +8.5] | 50.2 -> 52.5 km (n.s.) | 84% -> 69% |
| Stuck (1543) | 11.07 -> 11.00, -0.6% [-2.1, +0.5] | 4.1 -> 4.1 km | 94% -> 87% |

With 4 steps per day: +6.2% [+3.4, +7.6], same verdict. B and C not run (rule: A first).
What it fitted: friction 1.5-1.7 per day (memory 0.6-0.7 days, against 3.2-3.5 in the linear fit), day-to-day kicks 15 times stronger in D (180 against 12), position error zero. Finer time steps kept changing it (friction 1.21 with two RK4 steps doubled once, 1.50 doubled twice; likelihood better by 365 and 697 nats), so daily fixes do not pin the friction down well. Reading: it describes one-day steps, and 30-day spread comes out too small, because slow wandering (weeks) is not in the model. Likely, not tested. The linear fit stays.

## Formula search for the drag (PySR, 2026-12-22)
Scripts: drag_free_fit.py, drag_table.py (scratch paths inside).
Step 1, drag left free at seven depths (window A training data, to 2013, per day): 350 m and shallower 0.52 +/- 0.11, 500 m 0.63 +/- 0.09, 800 m 0.60 +/- 0.07, 1300 m 0.46 +/- 0.03, 2200 m 0.43 +/- 0.04, 3500 m 0.27 +/- 0.03, 5000 m 0.22 +/- 0.04.
Step 2, search, 3 random starts: **drag = 0.67 exp(-h / 4.2 km)**, chi2 4.5 on 7 depths with 2 numbers. Our shape a + b exp(-h / 0.5 km): chi2 78. A tie: 1.124 / sqrt(h^2 + 3.44).
Step 3, forecast on window A, 30 days, refitted with shscale=4225 against 500 (same terms, 4 simulator steps): **fails**. Moving energy +1.3% [+0.1, +2.1], median miss 49.3 -> 51.6 km (n.s.); stuck +0.5% [-0.2, +1.1]. B and C not run (rule).
Catch: the drift map was held fixed, and it was fitted with the old drag shape. Mean drift is push / drag, so changing the drag alone shifts the drift speed. A fair test refits the map with the new shape. Not done.
Not shown: that depth itself causes it. Depth goes with distance to the coast and with sea ice.

**Fair test of the drag formula, drift map refitted too (2026-12-22): fails, closed for forecasting.** Map A_nw_fine100s and model A_shsmap, both shscale=4225, against A_mtc10d5f_past, window A, 30 days: moving energy +1.6% [+0.6, +2.2], median miss 49.3 -> 50.8 km (n.s.); stuck +0.7% [+0.2, +1.2]. So the old map was not the reason for the first failure. B and C not run (rule). The map barely changed (bump coefficients correlate 0.996).
By start depth, moving bergs (exploratory, after the result):
- 0-500 m n=340 fam=40 energy -0.2% [-0.9, +0.5] | typical distance real 20, old 0, new 0 km
- 500-1000 m n=345 fam=37 energy +2.5% [+0.2, +3.7] | typical distance real 35, old 11, new 11 km
- 1000-2000 m n=354 fam=23 energy +1.4% [+0.3, +2.1] | typical distance real 120, old 95, new 95 km
- 2000-3500 m n=225 fam=16 energy +0.7% [-1.0, +1.9] | typical distance real 131, old 107, new 125 km
- 3500-9999 m n=168 fam=14 energy +3.0% [+0.9, +5.4] | typical distance real 106, old 68, new 91 km
Method: SFI's error bars were switched off for the map refit (scripts/stopgo/noerr.py; 4 min instead of about 2 h). Control: the same shortcut with the old shape reproduces the saved map to 3e-4 of a largest coefficient of 5.

## Where is the leftover 30-day error? (2026-12-22, exploratory, no new model)
Scripts: where_wrong.py, fixable.py. Moving bergs, best model (hykg), windows A, B, C.
- **Freezing is not the main error.** Share of bergs moving under 10 km, 350-1000 m: paths 29 / 27 / 35%, real 28 / 28 / 35%. Only starts shallower than 350 m freeze too much, and only clearly in A (53 against 38%, [+3, +26]). The planned fix of the stopping rates is dropped.
- **Averages are about right** in A: distance of moving paths over real 0.80-1.07 by depth, no clear bias east or north. B and C differ more in places: too slow at 1000-3500 m in B (0.82-0.84, not clear), too fast at 2000-3500 m in C (1.17 [1.06, 1.43]).
- **The new drag formula overshoots below 3500 m**: paths go 1.21 times too far [1.06, 1.59]; current drag 0.96 [0.84, 1.27].
- **About a third of the squared miss is shared** by bergs within 200 km that start within a week of each other (A 0.33-0.37, B 0.18-0.45, C 0.15-0.30), and none beyond 1500 km. The rest is each berg's own. If the shared part were known, the rms miss would fall by roughly 10-20%.
- Same place (within 150 km), different bergs, by time apart:
  - 0-7 days: A +0.33 [+0.21,+0.48] n=433 | B +0.23 [+0.07,+0.40] n=131 | C +0.36 [-0.06,+0.56] n=124 | all +0.31 [+0.22,+0.43] n=688
  - 7-30 days: A +0.18 [+0.05,+0.26] n=1184 | B +0.08 [-0.06,+0.23] n=333 | C +0.20 [-0.12,+0.42] n=220 | all +0.15 [+0.06,+0.23] n=1737
  - 30-60 days: A +0.15 [+0.05,+0.27] n=1262 | B +0.21 [+0.09,+0.34] n=353 | C +0.13 [-0.00,+0.28] n=252 | all +0.16 [+0.10,+0.24] n=1867
  - 60-120 days: A +0.10 [+0.03,+0.18] n=1942 | B +0.07 [-0.05,+0.17] n=566 | C +0.13 [-0.08,+0.32] n=508 | all +0.10 [+0.04,+0.16] n=3016
  - 120-240 days: A +0.08 [+0.03,+0.13] n=2326 | B +0.06 [-0.02,+0.14] n=943 | C +0.07 [-0.03,+0.16] n=678 | all +0.07 [+0.03,+0.12] n=3947
  - 330-400 days: A -0.02 [-0.09,+0.10] n=959 | B +0.13 [-0.02,+0.30] n=506 | C -0.01 [-0.10,+0.13] n=295 | all +0.02 [-0.05,+0.12] n=1760
  - 400-1500 days: A +0.08 [+0.03,+0.15] n=6537 | B -0.01 [-0.09,+0.12] n=1018 | C +0.05 [-0.04,+0.14] n=3103 | all +0.07 [+0.03,+0.12] n=10658

## Fixing the shared part of the miss (2026-12-22, night): works, small, confirmed on 2018-2026
missmap.py, missmap90.py, missmap_confirm.py; rules in PREREG.md. Idea: predict a moving berg's miss from finished misses of all bergs (near in place and time) and shift its cloud. Kriging with a lasting place part, a fading place part and an own-berg part, fitted on the last 5 training years.
| Test | 2014-17 | 2010-13 | 1992-99 | 2018-26, frozen |
|---|---|---|---|---|
| 30 d energy | -1.0% [-1.8, +0.6] | -2.4% [-5.5, +0.6] | -0.8% [-1.9, +0.5] | **-1.2% [-2.1, -0.2]** |
| 90 d energy | **-2.3% [-2.9, -1.1]** | -3.0% [-6.6, +0.6] | **-1.4% [-2.2, -0.8]** | **-1.5% [-2.3, -0.8]** |
- 30 d failed its rule on A, B, C (no window clear; pooled -1.4% [-2.5, -0.2], post hoc). 90 d passed. Frozen confirmation passed at 90 d (primary) and 30 d (secondary).
- This was the second attempt: run 1 used misses of the older model without the ocean current and failed (A +4.0% [+1.1, +7.6]), because it corrected part of the error twice.
- Fitted fading part: reach 36-85 km, fading over 55-238 days. Size and time of slow ocean features such as eddies or shifts of the coastal current; not shown which. Earlier neighbours.py found no gain from neighbours over the own miss; it did not use the training years' misses.
- 90 d in A, B, C uses only starts with a finished 30-day forecast (1167 of 1352, 813 of 855, 786 of 796); 2018-2026 uses all starts.
- 2018-2026 output, parts are descriptive:
  past misses 5547 to day 15338.0 first test start 15341.0
  90 d F: n=1263 families 72 | correction: energy 116.72 -> 114.93, % -1.5 [-2.3, -0.8] | median miss 102 -> 102 km, -0.2 [-6.3, +2.4] | rms % -1.4 [-2.1, -0.8] | typical shift 12 km
          hykg vs stays put: energy % -47.6 [-51.7, -42.4] | median 134 -> 102 km | corrected vs stays put -48.4 [-52.5, -43.1]
          median miss hykg minus stays put km -32.3 [-63.0, -4.2]
          no own-berg part: energy % -1.6 [-2.3, -0.8]
          fading place only: energy % -0.6 [-1.1, +0.0]
          lasting place only: energy % -1.8 [-3.0, -0.7]
          own berg only: energy % -0.3 [-0.5, -0.0]
  30 d F: n=1546 families 76 | correction: energy 48.42 -> 47.81, % -1.2 [-2.1, -0.2] | median miss 41 -> 39 km, -2.0 [-3.7, +0.1] | rms % -1.8 [-2.9, -0.8] | typical shift 7 km
          hykg vs stays put: energy % -45.6 [-49.4, -40.7] | median 50 -> 41 km | corrected vs stays put -46.3 [-50.3, -41.2]
          median miss hykg minus stays put km -9.6 [-17.0, -3.0]
          no own-berg part: energy % -1.2 [-2.0, -0.1]
          fading place only: energy % -0.4 [-0.9, +0.1]
          lasting place only: energy % -0.7 [-1.8, +0.7]
          own berg only: energy % -0.4 [-0.8, -0.0]
- 2018-2026 had been used before for other models, so it is new for this idea, not unseen. experiments.py: trainpred now runs batched (2 min instead of about 70).


## Which known push explains the repeated misses? (2026-12-22, evening)
push_find.py; rules in PREREG.md. Six candidates, strength and turning angle fitted to hykg's 30-day misses of the training years, test clouds shifted, windows A, B, C, F, moving bergs.
- Screen 1 (least squares): none passes. GLORYS current +2.1%, wind +2.8%, slope +0.6 to +0.8%, forecast length +1.6% (all worse); ice motion x cover -0.7% [-1.4, +0.0].
- Screen 2 (robust fit, second attempt): **only mean ice motion x ice cover passes**, -0.8% [-1.3, -0.4] pooled, negative in all four windows. All six together -1.7% [-2.6, -0.6], but no other one helps alone.
- The same term as a force inside SFI (experiments.py iced): passes, energy -0.2% [-0.3, -0.1] at 30 d and -0.4% [-0.6, -0.1] at 90 d, no window worse than +0.0%. Kept.

## Velocity memory by depth: my slow-push explanation was wrong (2026-12-22, night)
slowpush.py (rule in PREREG.md), slowpush_shape.py (exploratory). Daily velocities of moving bergs to 2013, minus the mean of other families nearby.
- Slow part lasting weeks: 27% of the variance under 1000 m, 26% at 1000-3000 m, 2% over 3000 m (deep minus shallow -25 points [-29, -7]). The claim "low deep-water drag = a missing slow push" is not supported; the data show the reverse.
- Over 3000 m velocity is forgotten at about 0.5/day (0.50 [0.39, 0.63]), faster than the free drag fit says (0.22-0.27/day). So 0.67 exp(-h/4.2 km) does not describe how fast deep-water bergs forget their speed. Why the two estimates disagree is open.
- More than 3000 km from the pole, velocities also turn to the left (exploratory), and their variance is 165 (km/day)^2 against 24-47 elsewhere.
- The slow part near the coast could also be a leftover error of the local mean; not separated.

## Stronger random kicks far offshore: passes (2026-12-22, night)
spread_where.py, kick_fit.py, kick_score.py; experiments.py kick=. The model used one kick strength everywhere. In water over 3000 m and more than 3000 km from the pole, the real 30-day miss is 1.65 times [1.46, 1.93] the cloud width.
Factor on the kick variance there, from training-year velocities and the model's cloud width: A 1.94, B 2.14, C 2.14, F 2.01.
| Moving bergs, energy vs hykg | n | 30 d | 90 d |
|---|---|---|---|
| far starts | 264 / 163 | **-3.6% [-4.9, -2.6]** | -0.6% [-2.5, +2.7] |
| all moving | 4831 / 4266 | **-0.6% [-1.0, -0.4]** | -0.2% [-0.5, +0.1] |
- 30 d: all four windows negative (-2.6, -4.2, -3.4, -4.0%). In 90% area 59 -> 77% (30 d), 73 -> 79% (90 d): still too small. Medians do not change clearly.
- Caveat: the region was picked after seeing the test misses; the factor was not.

**What are the kicks?** kicks_why.py, match of daily velocity departures with same-day wind: under 1000 m 0.23, 1000-3000 m 0.22, over 3000 m near the pole 0.39 [0.34, 0.44], far offshore 0.08 [0.05, 0.10]; wrong year 0.00. Turned 26-51 degrees to the left of the wind. Daily ocean-model currents far offshore 0.23 [0.05, 0.41] against 0.08 [0.02, 0.19] for the wrong year: suggestive, not clear. So the source of the strong offshore kicks is open; wind is not it.

## Sea-ice drift as a force in SFI, and the combined model v5 (2026-12-22, night)
experiments.py iced (2x2 matrix x mean ice motion of the month x mean ice cover, training years only), onlynew=, vs.py. Moving bergs, energy vs hykg, windows A / B / C / F, pooled:
| Version | 30 d | 90 d |
|---|---|---|
| ic: only the ice matrix fitted (primary, passes) | -0.2 / -0.5 / -0.1 / +0.0, **-0.2% [-0.3, -0.1]** | -0.5 / -1.0 / +0.0 / -0.0, **-0.4% [-0.6, -0.1]** |
| ic_all: everything refitted (not adopted) | -0.7 / -0.4 / -3.1 / -0.8, -1.2% [-2.3, -0.3] | +1.5 / +0.8 / -3.5 / -1.5, -0.7% [-2.7, +1.0] |
| **v5 = hykg + ic + kick + relreal=1 (passes)** | -0.7 / -1.7 / -0.6 / -0.5, **-0.9% [-1.3, -0.6]** | -0.6 / -1.5 / -0.2 / -0.0, **-0.6% [-1.1, -0.2]** |
- v5 stuck bergs: 30 d -1.1% [-2.9, +0.2], 90 d **-6.3% [-11.1, -2.5]**. Median misses do not change clearly.
- The fitted ice coefficients are small and not significant in A (|z| 0.8), and one diagonal term changes sign in C. The ice gain is real but tiny; it is not evidence on its own. The physics evidence stays the 0.46 match on real paths.
- **v5 is the new best physics model.** All windows were used before; F guided the choice of the offshore region. Needs new tracks. Not run: 2026 weekly test, trees blend, miss correction on top.
- Bug during the run: an unfinished edit of experiments.py broke three runs; they were rerun after the fix.

**v5 on the 2026 ice-centre positions** (new2026_v5.py; used before for older models, not for choosing v5): moving, 28 d n=68: energy -2.1% [-4.0, -0.2] vs hykg with the same release rates, median 82.5 -> 84.3 km, in 90% area 81 -> 85%. 91 d n=46: -0.3% [-2.1, +1.8], median 315 -> 301 km, 67 -> 74%. Against the older SFI still a tie (+1.7% [-3.8, +7.8] and +3.8% [-9.0, +20.6]). Small test; direction only.

## Shallow water: why do fast bergs freeze in the model? (2026-12-22, late)
shallow_tails.py, experiments.py gv4 and gcls; rules in PREREG.md. Starts under 500 m, moving, v5: the worst 10% hold 69% of the squared miss. Bergs that moved over 60 km in the past month: 22% end within 10 km in the model, 8% in reality (30 d); in 90% area 66% (30 d), 56% (90 d).
- **Mismatch found.** The daily sticking chance is measured by the net 4-day speed but was looked up with the speed at that instant. Corrected in v6 (gv4). **It does not help**: 30 d -0.0% [-0.2, +0.1], 90 d +0.3% [-0.2, +0.6] vs v5, frozen share 24%. Not the cause.
- **Clearance, supported in the data:** under 600 m, at the same depth and 4-day speed, bergs that covered over 120 km in a month stick 0.6 times as often as those that covered 15-30 km. Fastest / slowest, 5-25 days later and 35-75 days later: A 0.61 [0.19, 0.99], 0.61 [0.32, 0.96]; B 0.51 [0.25, 0.77], 0.68 [0.51, 1.00]; C 0.62 [0.22, 1.06], 0.65 [0.40, 1.06]. The training years overlap, so these are not three independent tests. Reading: bergs differ in keel depth. Not proven, there are no keel data; a faster local current would also do it.
- **v7 = v6 + these ratios fails as a forecast**: 30 d -0.1% [-0.3, +0.0], 90 d -0.2% [-0.6, +0.1] vs v5. Frozen share still 22%.
- **Next suspect, not checked:** the chance that a moving berg already counts as stuck at the start (P0).

**Start state checked (exploratory, seen on the test windows A, B, C).** Moving bergs starting under 500 m, share the model starts as stuck against the share that really stays within 10 km for 30 days: moved over 60 km: A 14 / 10%, B 13 / 6%, C 16 / 6% (n = 68, 50, 36); 30-60 km: 26 / 29%, 19 / 7%, 29 / 14%; 15-30 km: 51 / 47%, 51 / 57%, 51 / 42%. So the start chance P0 looks too high for fast bergs and explains part of their excess freezing (22% in the model). Small groups, no intervals.

**v8 = v5 + p0cal: stops were counted twice (passes, new best physics model).** The start chance P0 was the share that moved under 15 km in 30 days, but paths that start free end there too (window A: 23% for bergs that moved 15-30 km before, 15% for 30-60 km). Taking that out: P0 0.42 -> 0.31 and 0.17 -> 0.09 there. Energy vs v5, moving: 30 d -0.1% [-0.3, +0.2]; 90 d **-0.4% [-0.7, -0.1]** (A -0.5, B -0.4, C -0.2, F -0.6 [-1.1, -0.2]); stuck unchanged. 90 d median change -1.3 km [-3.4, +0.6].
- Under 500 m, moved over 60 km: frozen after 30 d 22 -> 15% (real 8%). All moving starts there: 46 -> 37% (real 40%).
- **Still wrong there:** fast bergs do not go far enough. Over 150 km in 90 d: real 51%, model 21%; 90% area holds 56%.
- Caveats: third change tried on this problem on the same windows; idea came from outcomes in A, B, C (not F). A small gain. Not run on 2026.
- A first start of these runs had a script typo that refitted the model; stopped, output deleted, rerun with the saved fit.

**Layout for infer() (2026-12-22).** For infer(), independent tracks should be one dataset per track (N=1), not laid end to end in lanes. Our failed infer() fit used such lanes, so it is unsettled: whether that changed its numbers or only its cost is not known. To be redone.

**Full table with v8 (table_v8.py), median miss km.** 7 d, 1 y and 6 m run on 2026-12-23 without new tuning; 1 y "old" had slower releases (hzs 0.3), v8 has the radar-corrected ones.
```
2014-17  7d moving n=1514 old 16.9 new 16.9 trees 16.5 stay 19.2 | new-trees [-0.7,1.3] tie | new-old -1% [-0.5,0.6] tie | cov old/new/trees 84/81/85 | mean 26.3/26.7/26.8
2014-17  7d stuck  n=1647 old 0.0 new 0.0 trees 0.8 stay 0.0 | new-trees [-1.2,-0.3] better | new-old -2% [-0.5,-0.0] better | cov old/new/trees 94/83/84 | mean 4.0/4.0/4.1
2014-17 30d moving n=1432 old 49.4 new 48.9 trees 51.6 stay 63.0 | new-trees [-5.0,2.2] tie | new-old -1% [-2.4,1.8] tie | cov old/new/trees 84/84/86 | mean 74.5/73.2/74.9
2014-17 30d stuck  n=1543 old 4.1 new 4.1 trees 5.2 stay 4.0 | new-trees [-1.9,-0.7] better | new-old -1% [-0.1,0.0] tie | cov old/new/trees 94/85/83 | mean 12.0/11.5/13.0
2014-17 90d moving n=1352 old 111.2 new 108.3 trees 124.5 stay 171.6 | new-trees [-25.0,0.4] tie | new-old -3% [-8.9,3.3] tie | cov old/new/trees 81/85/87 | mean 173.6/168.0/179.6
2014-17 90d stuck  n=1463 old 8.2 new 8.0 trees 15.2 stay 8.0 | new-trees [-9.7,-4.1] better | new-old -3% [-0.6,-0.0] better | cov old/new/trees 93/86/82 | mean 33.7/33.8/39.7
2014-17 365d moving n=549 old 458.2 new 417.2 trees 417.7 stay 686.9 | new-trees [-145.4,123.6] tie | new-old -9% [-90.7,35.3] tie | cov old/new/trees 64/78/85 | mean 669.3/606.5/541.4
2014-17 365d stuck  n=660 old 16.6 new 17.3 trees 105.6 stay 16.5 | new-trees [-215.1,-36.2] better | new-old +4% [-0.2,2.6] tie | cov old/new/trees 83/85/79 | mean 179.0/179.1/281.2
2010-13  7d moving n=864 old 21.4 new 20.7 trees 21.6 stay 27.5 | new-trees [-3.1,0.6] tie | new-old -3% [-1.8,0.5] tie | cov old/new/trees 78/78/83 | mean 32.5/32.3/33.0
2010-13  7d stuck  n=917 old 3.0 new 3.0 trees 3.2 stay 3.0 | new-trees [-0.4,0.0] tie | new-old -0% [-0.0,0.0] tie | cov old/new/trees 91/74/72 | mean 4.1/4.1/4.3
2010-13 30d moving n=896 old 63.3 new 61.4 trees 61.7 stay 89.7 | new-trees [-6.0,7.5] tie | new-old -3% [-4.4,1.9] tie | cov old/new/trees 80/84/87 | mean 90.8/87.9/90.2
2010-13 30d stuck  n=923 old 4.5 new 4.5 trees 6.2 stay 4.5 | new-trees [-3.7,-0.6] better | new-old -0% [-0.1,0.0] tie | cov old/new/trees 96/83/79 | mean 8.9/8.8/11.3
2010-13 90d moving n=855 old 154.2 new 147.8 trees 164.4 stay 266.7 | new-trees [-32.4,-0.1] better | new-old -4% [-16.2,4.7] tie | cov old/new/trees 73/78/87 | mean 227.8/215.5/236.0
2010-13 90d stuck  n=881 old 7.0 new 6.2 trees 14.8 stay 6.1 | new-trees [-23.2,-3.1] better | new-old -12% [-2.0,-0.1] better | cov old/new/trees 97/89/85 | mean 24.7/21.0/38.1
2010-13 365d moving n=367 old 696.4 new 584.2 trees 613.0 stay 970.1 | new-trees [-272.3,218.4] tie | new-old -16% [-194.2,25.2] tie | cov old/new/trees 55/68/82 | mean 804.8/727.7/707.3
2010-13 365d stuck  n=431 old 12.3 new 13.1 trees 122.7 stay 11.6 | new-trees [-585.3,-30.9] better | new-old +7% [-0.0,3.2] tie | cov old/new/trees 84/84/70 | mean 161.3/161.9/416.7
1992-99  7d moving n=1020 old 16.1 new 15.7 trees 15.1 stay 20.7 | new-trees [-0.6,1.6] tie | new-old -2% [-1.0,0.3] tie | cov old/new/trees 89/88/91 | mean 22.5/22.1/21.5
1992-99  7d stuck  n=1417 old 0.0 new 0.0 trees 0.2 stay 0.0 | new-trees [-0.2,-0.1] better | new-old -0% [-0.0,0.0] tie | cov old/new/trees 98/96/97 | mean 0.9/0.9/1.1
1992-99 30d moving n=957 old 58.5 new 57.1 trees 53.4 stay 77.4 | new-trees [-2.9,10.5] tie | new-old -2% [-4.8,2.3] tie | cov old/new/trees 86/88/90 | mean 76.4/75.9/72.6
1992-99 30d stuck  n=1378 old 0.0 new 0.0 trees 1.3 stay 0.0 | new-trees [-2.1,-0.9] better | new-old +0% [-0.0,0.0] tie | cov old/new/trees 98/92/94 | mean 3.8/3.9/5.4
1992-99 90d moving n=796 old 125.6 new 120.5 trees 120.9 stay 192.6 | new-trees [-14.6,24.1] tie | new-old -4% [-11.5,7.8] tie | cov old/new/trees 80/85/89 | mean 177.3/173.0/169.2
1992-99 90d stuck  n=1269 old 0.0 new 0.0 trees 4.0 stay 0.0 | new-trees [-9.5,-2.2] better | new-old -0% [-0.0,0.0] tie | cov old/new/trees 98/93/93 | mean 12.6/12.5/16.9
1992-99 180d moving n=317 old 194.0 new 206.6 trees 172.6 stay 411.5 | new-trees [2.4,80.3] worse | new-old +7% [-24.1,37.3] tie | cov old/new/trees 76/83/90 | mean 325.3/319.8/251.0
1992-99 180d stuck  n=575 old 4.3 new 0.0 trees 30.2 stay 0.0 | new-trees [-54.2,-8.1] better | new-old -100% [-16.4,0.0] tie | cov old/new/trees 96/94/81 | mean 31.9/25.9/68.9
```

**Does our track layout affect older results? No (2026-12-23).** SFI's docs list the methods that mix tracks laid end to end: infer(), strided estimates, the constant-noise preset, classify_dynamics, residual autocorrelation tests. Our main fit uses the default model-free preset, which is not on the list, and was already unchanged with shuffled lanes and 8-day gaps. classify_dynamics was rerun with one lane per track piece (classify_own_lane.py): underdamped both ways, memory 2.99 days both ways. The autocorrelation flags in old fit reports were not rechecked.

## Does the coastal current explain why fast bergs near the coast go farther than the model? (2026-12-23, coastal.py, coastal_check.py)
Rule in PREREG.md before the run. One try, windows A, B, C, F (all used before). Fast = over 60 km in the past 30 days, start in water under 500 m, model v8. Values are [95% family intervals].
- **Fails its rule.** Shortfall on the GLORYS mean current x days (own past speed as rival), 30 d, n=219, 41 families: b +0.09 [-0.08, +0.29]; it beats only 49% of fits with currents from the wrong place. 90 d: +0.15 [-0.05, +0.35], beats 91%. Smallest effect the test could see: 0.20. The forecast step was not run.
- Window B alone looks good (b +0.55, beats 98.5%) but has 5 families; A, C and F show nothing. Not evidence.
- Leaving out stopped bergs and stopped paths changes nothing (b +0.10).
- **Exploratory, where the shortfall is:** along the coast. 30 d: real +44 km, model +24, short by +20 [+10, +30]; 90 d: +139 against +57, short by +81 [+48, +114]. Not in every window: A -9 [-15, -1] at 30 d. Bergs that moved 15-60 km: +4 [-1, +9] at 30 d.
- **Exploratory, can the test see the current?** Hardly. GLORYS against the real along-coast motion of the same fast bergs: match +0.06 (30 d), +0.13 (90 d). 13% of fast starts lie on its land. So this rules out the GLORYS mean current as an explanation or a fix, not the real coastal current.
- **Exploratory, current measured from other families' bergs** (within 60 km, training years, known for 74% of fast starts): predicts real motion (b +0.52 [+0.41, +0.71], beats 100% of wrong places), but not clearly the shortfall (30 d +0.12 [-0.00, +0.32], beats 79%; 90 d +0.16 [+0.02, +0.33], beats 94%). The drift map already holds most of it.
- Own past speed is the only term clear at both horizons in the main fit: +0.10 [+0.01, +0.23] at 30 d, +0.17 [+0.08, +0.29] at 90 d. Clear in C and F, not in A or B.
- **Reading: open.** The model is too slow along the coast for bergs that are already fast. The mean current of the ocean model does not say why.

## Does the model forget a berg's speed too quickly near the coast? (2026-12-23, memory_coast.py, stops_check.py)
Rule in PREREG.md before the runs. Model v8, runs *_m_v8hz (same paths at days 7, 14, 30, 60, 90; day 90 identical to the saved v8). All four windows used before. Kept speed = slope of an interval's mean velocity on the past 30-day velocity. [95% family intervals]
- **Fails its rule, and was too weak to settle it.** Fast bergs under 500 m, n=113, 22 families: fade (days 30-90 over days 0-7) real 0.70, model 0.51, difference +0.20 [-0.22, +0.60]; smallest visible effect 0.42.
- **The gap is there in the first week:** kept speed real 0.53, model 0.29, gap +0.23 [+0.12, +0.37]; not from stops (real 9%, model 7% stopped). Control, right place but wrong berg: other bergs' past speed there takes over (+0.37 [+0.06, +0.51]), the berg's own drops to +0.03 [-0.07, +0.16]. This points to the local drift map being too slow, not to memory. Over all moving coastal bergs the control says the opposite (own +0.17 [+0.02, +0.28], others +0.04 [-0.09, +0.23]), so the place reading is not settled.
- Reference group, not the primary: fast bergs over 500 m, n=1204, do fade less than the model (+0.12 [+0.06, +0.19]).
- **Exploratory, seen in the breakdown, then checked: simulated bergs stop far too often.** Share with mean speed under 0.5 km/day, real / model:

| Start | n (60-90) | Days 0-7 | 14-30 | 30-60 | 60-90 | Excess 60-90 |
|---|---|---|---|---|---|---|
| Fast, under 500 m | 160 | 12 / 11% | 15 / 32% | 14 / 47% | 16 / 61% | +46 [+35, +51] |
| Moved 15-60 km, under 500 m | 422 | 38 / 30% | 39 / 50% | 50 / 61% | 55 / 71% | +16 [+5, +26] |
| Fast, 500-2000 m | 792 | 6 / 5% | 8 / 13% | 9 / 20% | 11 / 29% | +17 [+14, +21] |
| Fast, over 2000 m | 753 | 3 / 1% | 3 / 3% | 4 / 5% | 5 / 8% | +3 [+0, +5] |

- Fast rows, days 60-90: same in all four windows and with limits 0.17 and 0.33 km/day. It builds up after the first week, which is why the 30-day checks (22 -> 15% frozen) looked nearly fixed.
- Cause open: sticking too often, freeing too rarely, or drifting into shallow water. The earlier sentence "freezing isn't the main error" was about 30 days at 350-1000 m and does not hold at 60-90 days.
- First try of window F used the wrong saved fit name and crashed; rerun with C_hy / C_m_ic as in v8.

**Average miss added to the table (table_v8.py now prints family intervals for it).** New against old SFI, moving bergs, average miss: 90 d -3% [-8.4, -0.7 km] in A, -5% [-17.7, -2.1] in B, -2% [-10.1, +1.5] in C; 30 d B -3% [-5.5, -0.4]; 1 year -9% [-97, -15] in A, -10% [-112, -13] in B; 6 months C -2% [-21, +11]. None of the moving medians changes clearly. So the gain sits mostly in the big misses. 24 rows, not corrected for multiple tests.

**Shape of the misses (2026-12-23, miss_shape.py, v8, moving bergs, windows A, B, C, F pooled).** Not Gaussian: sharper peak and longer tails. Within half a spread 56-60% (Gaussian 38%), beyond three spreads 1.8-1.9% (Gaussian 0.27%). Along the berg's own past direction the misses lean forward: mean +13 km at 30 d, +53 km at 90 d (median +5, +22), so the model is too slow on average; sideways mean -3 and -2 km. No family intervals.

## Too many simulated stops: v9 to v12 (2026-12-23, night)
Rules in PREREG.md. All against the best model before it; moving bergs, 90 days, pooled energy.
| Version | Change | 90 d energy | Stopped excess, fast bergs under 500 m | Verdict |
|---|---|---|---|---|
| v9 | stops end at rates measured on stops that began during a drift | -0.3% [-0.6, +0.1] | +46 -> +32 pts | fails |
| **v10** | stop and exit chances depend on the past 30-day move | **-0.5% [-0.8, -0.2]** | +46 -> +39 | **passes the score, fails the mechanism check** |
| v11 | no new stop within 15 km of the last one | +0.0% [-0.2, +0.3] (vs v10) | +39 -> +30 | fails |
| v12 | push along the past velocity in shallow water | not run | | fails at the fit: coefficient has the wrong sign, largest z 2.0 |

- why_stops.py: my first suspect (entries counted several times) was wrong; entries per free day agree. Stops that begin during a drift last longer than simulated.
- fast_entries.py, fast_exits.py (training years): stop chance per 1000 free days by past 30-day move (0-15, 15-30, 30-60, 60-120, 120+ km): 207, 39, 24, 10, 7. A berg that has moved fast stops rarely.
- first_week.py: fast bergs under 500 m lose their speed in the first week even with sticking off (kept share 0.31 against 0.53 real). At 500-2000 m the model without sticking keeps the right speed at every interval.
- lean_check.py: **the lean of the misses was overstated by a quarter.** Against the cloud mean the model falls 37 km short at 90 days [22, 48], not 49; the rest is the skew of the cloud. With sticking off: +8 km [-6, +19]. So the stop rules cause most of the shortfall, except for starts over 3500 m (+41 km [+5, +80] without sticking).
- stop_years.py: bergs stopped as often in 2000-09 as in the test years (10% at 500-2000 m); the model gives 23-28%. The rates are right, the simulation overuses them. Next: v13, calibrating the simulated share on training years.

## The stuck flag looked ahead: v13 and v14 (2026-12-23, night) - v14 is the new best physics model
**The mistake (ours).** `grounded` means "still within 15 km 30 days later". So about the last 30 days of every stop were labelled free, and we fitted the free drift on them (label_tail.py, years to 2013): 52% of the free days under 350 m, 36% at 350-600 m, 31% at 600-1000 m, 10% at 1-2 km, 3% deeper; 18-20% of all training days. Without them free bergs move 1.49, 1.26, 1.27, 1.08 and 1.02 times as fast. The forecast then added stops on top.
- **The slow month after a release is real** (CORRECTED later on 2026-12-23: largely made by the stop definition, see stop_artifact.py). Dated honestly (first day 15 km away) the 30-day distance is 0.40 [0.38, 0.42] (median ratio) or 0.52 [0.47, 0.58] (ratio of means) of the usual one; we had said 0.6.
- **v13 = v10 + stop chance calibrated by simulation** on 2000-2009 training starts: multipliers 0.34-0.42, so the measured rates were used about 2.6 times too strongly. Stops now right (500-2000 m 13% against 11% real; v10 24%), but moving 90 d energy -0.4% [-1.3, +0.9] and stuck +1.9% [+0.2, +4.1]: fails.
- **v14 = v13 + force fit on clean days** (cleanfree; relslow 0.5). Moving bergs, four windows:
| Against | 30 d energy | 90 d energy | 30 d average | 90 d average | medians |
|---|---|---|---|---|---|
| v10 | **-2.2% [-3.4, -1.3]** | **-3.4% [-5.2, -2.0]** | **-2.4% [-3.7, -1.5]** | **-3.5% [-5.4, -1.9]** | -1.6%, -0.6%, not clear |
| control v14c (same refit, stopped days kept) | **-1.0% [-1.6, -0.5]** | **-1.9% [-3.1, -0.8]** | **-0.9% [-1.7, -0.4]** | **-2.0% [-3.2, -0.8]** | not clear |
- Every window improves on v10 at 90 d (A -1.8, B -2.0, C -4.9, F -5.3%). Stuck: 30 d -0.5% [-0.9, -0.2], 90 d -0.1% [-1.5, +1.2]; B +3.7%.
- The control also beats v10 (-1.5% [-3.5, -0.0]): refitting all terms together helps too. A bit more than half of the gain is the clean days.
- **My mechanism check failed:** the model still falls 37 km short at 500-2000 m (v10 48, needed 16). So the clean days help, but not only through the speed I had in mind.
- 2026 positions, v14 frozen: 28 d moving (n=68, 13 families) energy **-5.3% [-8.0, -3.1]** vs v5, median 75.0 km (v5 84.3, older SFI 85.5, stays put 146.8). 91 d (n=46): +0.7% [-6.4, +9.0], no gain. The 90% area of stuck bergs holds only 53% at 28 d.
- deep_short.py: the shortfall over 3500 m is not in the training years; at 500-2000 m it is (34-42 km), so that one is the model's.
- Seven versions were tried on the same four windows this night (v9-v14 and the control). The 2026 result is the only test on positions not used for choosing.

**v15 = v14 + drift map refitted on clean days: fails.** Moving 90 d energy **+1.4% [+0.4, +2.7]** (A +2.8, B -0.5, C +1.8, F +1.3), 30 d +0.3% [-0.0, +0.8], average miss 90 d +1.8% [+0.6, +3.4], stuck 90 d **+1.7% [+0.8, +2.9]**. The shortfall at 500-2000 m barely moves (37.5 to 33.9 km). So cleaning helps the 35 physical terms but not the 1000-bump map. We do not know why; removing 18-20% of the days leaves the bumps less data near the coast, which is one untested guess. The map keeps all days.

**Full table, v14 against the SFI of the old table and the trees** (table_v8.py v14; moving and stuck, all horizons). Average miss of moving bergs at 30 and 90 days is clearly lower than the old SFI in all six rows (-4 to -8%); medians -0 to -6%, one clear (1992-99, 30 d). Against the trees' average: clearly better in three rows (2014-17 30 and 90 d, 2010-13 90 d), tied elsewhere at 7-90 d and 1 y. Still clearly worse than trees for moving bergs at 6 months in 1992-99 (average 300 against 251 km). 90% areas of moving bergs hold 79-90%.
```
2014-17  7d moving n=1514 old 16.9 new 16.7 trees 16.5 stay 19.2 | new-trees [-0.8,1.2] tie | new-old -1% [-0.8,0.5] tie | cov old/new/trees 84/82/85 | mean 26.3/26.3/26.8, new-old +0% [-0.4,0.4] tie, new-trees [-1.3,0.2] tie
2014-17  7d stuck  n=1647 old 0.0 new 0.0 trees 0.8 stay 0.0 | new-trees [-1.2,-0.3] better | new-old -2% [-0.5,-0.0] better | cov old/new/trees 94/81/84 | mean 4.0/4.0/4.1, new-old -1% [-0.1,-0.0] better, new-trees [-0.2,-0.1] better
2014-17 30d moving n=1432 old 49.4 new 49.2 trees 51.6 stay 63.0 | new-trees [-6.3,1.6] tie | new-old -0% [-3.8,1.4] tie | cov old/new/trees 84/87/86 | mean 74.5/71.1/74.9, new-old -5% [-5.4,-1.2] better, new-trees [-6.5,-1.5] better
2014-17 30d stuck  n=1543 old 4.1 new 4.1 trees 5.2 stay 4.0 | new-trees [-1.9,-0.7] better | new-old -1% [-0.0,0.0] tie | cov old/new/trees 94/84/83 | mean 12.0/11.5/13.0, new-old -4% [-1.0,0.1] tie, new-trees [-2.3,-0.7] better
2014-17 90d moving n=1352 old 111.2 new 107.6 trees 124.5 stay 171.6 | new-trees [-25.6,0.8] tie | new-old -3% [-14.3,5.2] tie | cov old/new/trees 81/89/87 | mean 173.6/162.2/179.6, new-old -7% [-15.9,-4.6] better, new-trees [-24.8,-8.9] better
2014-17 90d stuck  n=1463 old 8.2 new 8.0 trees 15.2 stay 8.0 | new-trees [-9.7,-4.1] better | new-old -3% [-0.6,-0.0] better | cov old/new/trees 93/88/82 | mean 33.7/33.8/39.7, new-old +0% [-0.3,0.7] tie, new-trees [-8.1,-3.4] better
2014-17 365d moving n=549 old 458.2 new 375.2 trees 417.7 stay 686.9 | new-trees [-116.8,37.1] tie | new-old -18% [-174.1,93.4] tie | cov old/new/trees 64/88/85 | mean 669.3/518.5/541.4, new-old -23% [-228.7,-30.8] better, new-trees [-97.3,44.6] tie
2014-17 365d stuck  n=660 old 16.6 new 17.1 trees 105.6 stay 16.5 | new-trees [-216.1,-36.1] better | new-old +3% [-0.0,1.5] tie | cov old/new/trees 83/89/79 | mean 179.0/178.8/281.2, new-old -0% [-1.4,0.8] tie, new-trees [-178.5,-35.6] better
2010-13  7d moving n=864 old 21.4 new 20.6 trees 21.6 stay 27.5 | new-trees [-3.2,0.4] tie | new-old -4% [-1.6,0.2] tie | cov old/new/trees 78/79/83 | mean 32.5/32.0/33.0, new-old -2% [-1.0,0.1] tie, new-trees [-2.4,0.4] tie
2010-13  7d stuck  n=917 old 3.0 new 3.0 trees 3.2 stay 3.0 | new-trees [-0.4,0.0] tie | new-old -0% [-0.0,0.0] tie | cov old/new/trees 91/70/72 | mean 4.1/4.1/4.3, new-old -0% [-0.0,0.0] tie, new-trees [-0.5,-0.1] better
2010-13 30d moving n=896 old 63.3 new 62.1 trees 61.7 stay 89.7 | new-trees [-5.6,8.0] tie | new-old -2% [-3.9,2.0] tie | cov old/new/trees 80/85/87 | mean 90.8/87.5/90.2, new-old -4% [-6.8,-0.3] better, new-trees [-6.4,3.5] tie
2010-13 30d stuck  n=923 old 4.5 new 4.5 trees 6.2 stay 4.5 | new-trees [-3.7,-0.5] better | new-old -0% [-0.1,0.0] tie | cov old/new/trees 96/80/79 | mean 8.9/8.8/11.3, new-old -1% [-0.2,-0.0] better, new-trees [-4.7,-0.9] better
2010-13 90d moving n=855 old 154.2 new 145.4 trees 164.4 stay 266.7 | new-trees [-32.4,2.2] tie | new-old -6% [-23.3,9.9] tie | cov old/new/trees 73/80/87 | mean 227.8/211.4/236.0, new-old -7% [-23.9,-3.4] better, new-trees [-35.6,-3.5] better
2010-13 90d stuck  n=881 old 7.0 new 6.2 trees 14.8 stay 6.1 | new-trees [-23.2,-3.2] better | new-old -12% [-2.0,-0.1] better | cov old/new/trees 97/88/85 | mean 24.7/21.1/38.1, new-old -15% [-8.7,-0.1] better, new-trees [-31.9,-5.5] better
2010-13 365d moving n=367 old 696.4 new 492.4 trees 613.0 stay 970.1 | new-trees [-277.8,64.3] tie | new-old -29% [-349.0,26.5] tie | cov old/new/trees 55/80/82 | mean 804.8/642.9/707.3, new-old -20% [-237.6,-29.5] better, new-trees [-228.5,71.7] tie
2010-13 365d stuck  n=431 old 12.3 new 13.1 trees 122.7 stay 11.6 | new-trees [-584.6,-30.9] better | new-old +7% [-0.1,4.4] tie | cov old/new/trees 84/84/70 | mean 161.3/162.9/416.7, new-old +1% [-7.7,8.9] tie, new-trees [-436.9,-70.6] better
1992-99  7d moving n=1020 old 16.1 new 15.8 trees 15.1 stay 20.7 | new-trees [-0.5,1.6] tie | new-old -2% [-1.1,0.4] tie | cov old/new/trees 89/89/91 | mean 22.5/21.8/21.5, new-old -3% [-1.2,-0.1] better, new-trees [-0.3,0.9] tie
1992-99  7d stuck  n=1417 old 0.0 new 0.0 trees 0.2 stay 0.0 | new-trees [-0.2,-0.1] better | new-old -0% [-0.0,0.0] tie | cov old/new/trees 98/95/97 | mean 0.9/0.9/1.1, new-old +1% [-0.0,0.1] tie, new-trees [-0.3,-0.2] better
1992-99 30d moving n=957 old 58.5 new 55.0 trees 53.4 stay 77.4 | new-trees [-4.1,7.1] tie | new-old -6% [-6.9,-0.1] better | cov old/new/trees 86/90/90 | mean 76.4/73.2/72.6, new-old -4% [-5.5,-1.0] better, new-trees [-4.7,6.1] tie
1992-99 30d stuck  n=1378 old 0.0 new 0.0 trees 1.3 stay 0.0 | new-trees [-2.1,-0.9] better | new-old -0% [-0.0,0.0] tie | cov old/new/trees 98/92/94 | mean 3.8/3.9/5.4, new-old +2% [-0.0,0.3] tie, new-trees [-2.1,-0.9] better
1992-99 90d moving n=796 old 125.6 new 118.9 trees 120.9 stay 192.6 | new-trees [-17.2,16.9] tie | new-old -5% [-17.6,13.2] tie | cov old/new/trees 80/90/89 | mean 177.3/163.1/169.2, new-old -8% [-27.2,-2.2] better, new-trees [-22.5,8.9] tie
1992-99 90d stuck  n=1269 old 0.0 new 0.0 trees 4.0 stay 0.0 | new-trees [-9.5,-2.2] better | new-old -0% [-0.0,0.0] tie | cov old/new/trees 98/96/93 | mean 12.6/12.4/16.9, new-old -1% [-1.3,0.7] tie, new-trees [-8.2,-1.5] better
1992-99 180d moving n=317 old 194.0 new 210.0 trees 172.6 stay 411.5 | new-trees [3.5,77.3] worse | new-old +8% [-44.4,57.7] tie | cov old/new/trees 76/90/90 | mean 325.3/300.5/251.0, new-old -8% [-61.3,15.5] tie, new-trees [24.6,77.8] worse
1992-99 180d stuck  n=575 old 4.3 new 0.0 trees 30.2 stay 0.0 | new-trees [-54.2,-8.3] better | new-old -100% [-16.5,-0.0] better | cov old/new/trees 96/97/81 | mean 31.9/25.9/68.9, new-old -19% [-18.6,0.4] tie, new-trees [-94.0,-8.1] better
```

Over the three old windows v14 beats the trees' median at 90 d (122 against 132 km, difference -18.4 to -1.0) and ties at 30 d (53.9 both). It beats stays put in all six window tests.
Open: why the map refit hurts; the 37 km shortfall at 500-2000 m; first-week slowness under 500 m; the 91-day 2026 result.

## Depth contours also steer the random motion (2026-12-23, morning): real, but no forecast gain
- **gap_where.py (exploratory, v14):** the 500-2000 m shortfall sits in fast bergs (over 150 km in the past month: 0.5 to 1.1 km/day at every age) and in the East (+71 km at 90 d [+17, +107]; x<0: -5 [-21, +11]). Simulated bergs cross depth contours too easily: after 30 d 75% are still in 500-2000 m, real 87%. But paths that stayed in the band carry the shortfall, not those that left.
- **slope_kicks.py (training starts, rule first): passes.** Real spread around the forecast at 500-2000 m needs variance factors of 0.60-0.64 across the slope and 1.09-1.16 along it: ratio **0.55-0.58** ([0.50, 0.69] to [0.52, 0.72]) in all three fits. Randomly turned frame: 0.97-1.04. Weaker at 350-500 m (0.83-0.86).
- **v16 = v14 + pushes scaled this way: fails the score.** Moving 90 d +0.0% [-0.2, +0.3], 30 d -0.0% [-0.1, +0.0]; against the control without direction (v16c) -0.1% [-0.3, +0.1]. The mechanism works: 81% stay on the slope (half the gap closed). Shortfall 38 to 37 km. v14 stays the best model.
- **place_or_berg.py (exploratory):** the leftover at 500-2000 m follows the place (how fast other families moved there: +0.06 [+0.01, +0.16], +0.07 [+0.02, +0.17]) and not the berg's own past speed (+0.02, +0.03, not clear). Small, and not clear in the East alone.
- Next: does the map smooth out the narrow East Antarctic slope current? Bumps are 100 km wide there.
- The force map now has the full before/after table (median and average, all tests).

## Reviewer check of v14: where the loss sits, and one failed fix (2026-12-23, morning)
headroom.py (exploratory, saved clouds, no new model), speed_shift.py (rule in PREREG.md first). Moving bergs, windows A, B, C, F; trees only A, B, C.
- **Distance matters more than direction.** Average miss 71.8 km at 30 d, 168 km at 90 d. With the true distance but the forecast direction: 43.8 and 89. With the true direction but the forecast distance: 56.9 and 137.
- **Few families carry the loss.** 7 of 118 families hold half of the squared miss at 30 d (B15 17%, B09 11%), 6 of 112 at 90 d. The worst 10% of forecasts hold 65%.
- **v14 against trees, energy:** trees worse by 4.8% [+0.6, +8.1] at 30 d and 11.9% [+5.6, +16.7] at 90 d. v14 was developed on these windows.
- **50/50 pool of v14 and trees against v14:** 30 d **-3.2% [-5.6, -1.3]** (A -2.1, B -3.3, C -4.6; medians 45.7 / 57.6 / 50.3 km), 90 d -1.5% [-5.0, +0.9], not clear. The pool still helps at 30 d; at 90 d v14 has caught up with most of it.
- **speed_shift.py fails its rule.** The leftover follows the berg's own past move against the cloud's median point (30-60 km class +0.31 [+0.23, +0.40]), but shifting clouds with strengths learned on other windows and families costs energy: 30 d +0.3% [-0.3, +1.0], 90 d +0.5% [-0.1, +1.5]; F +1.3 and +2.1%. Do not add a past-speed push. One try, windows used before.
- The distances "real / forecast" printed by headroom.py use the cloud's median point, which is shorter than a typical path. They do not measure a bias.

**Who are the heavy families (heavy_families.py, exploratory, v14, moving, 2026-12-23).** Follow-up to "7 of 118 families hold half of the squared miss at 30 d" (52%; they also hold 36% of the forecasts; 13 families hold half of the forecasts).
- **Two kinds.** Many forecasts, ordinary misses: B15 (12.5% of forecasts, 17% of squared miss), B09 (10.5 / 11), B10, B16, C28 (1.1-1.4 times their share). Few forecasts, very large misses: C19 (one berg, C19c, 2012: 0.7 / 4.8%, 90 d 0.8 / 6.4%), D21 (D21a, 2017: 2.3 / 6.8%), B27 (one berg, 2013, Ross side, 3800 m deep, 90 d: 0.9 / 5.5%, forecast 114 km, real 504).
- **Pattern: fast bergs.** Across families with 15+ forecasts, log mean miss follows log past speed (corr 0.90 at 30 d, 0.84 at 90 d). Miss relative to the forecast's own spread is ordinary for B15, B09, B10 (1.0-1.1) and high for C19 (1.8-1.9) and B27 (2.5).
- **Place:** north of about 60S the bergs are about 6% of the 30-day forecasts and about 23% of the squared miss (C19c: 95% of its squared miss there).
- **Is v14's gain over v10 carried by them? No:** 90 d -3.4% [-5.2, -2.0] for all, -4.2% without B15 and B09, -4.6% without the top 6; 30 d -2.2, -2.8, -3.1%.
- **But not every family gains.** Counting every family equally (mean log ratio) v14 is 0.7% better at 30 d and **3.3% worse at 90 d**, although better in 61% of the families: some slow families with small misses got worse in relative terms. No interval computed.

**North of 60S (north60.py, exploratory, 2026-12-23, idea from the raw tracks; windows A, B, C, moving bergs).**
- **Less certain there: yes.** 30 d median miss of v14 142 km (20 families, 223 forecasts) against 38 km within 300 km of the coast; at the same past speed (60-250 km a month) 155 against 65 km. 90 d: 266 against 95 km; same speed 254 against 160. The bergs also move farther: average miss / real move 0.78 against 0.62 at 30 d, but 0.63 against 0.61 at 90 d.
- **Still useful:** energy 42% (30 d) and 53% (90 d) better than stays put north of 60S; coastal belt 54 and 56%.
- **v14 is overconfident there:** its 90% area holds 78% (30 d) and 82% (90 d); trees 94%.
- **Trees alone:** tie with v14 north of 60S at 30 d (+0.2% [-10.4, +9.4]) and 90 d (+16.3% [-3.9, +38.4]); clearly worse near the coast (+8.9% [+5.8, +13.1], +13.8% [+8.8, +20.7]).
- **50/50 pool against v14:** 30 d north of 60S **-6.4% [-12.6, -1.7]**, open water south of it -3.1% [-5.8, -0.4], coastal belt -2.0% [-3.9, -0.3], all -3.2% [-5.5, -1.2]. Differences between regions not tested. 90 d no clear gain anywhere (all -1.5% [-4.9, +1.0]). Part of the gain may simply be the wider cloud; not separated yet.

**Why the trees help, and how much of them to use (wide_or_know.py, mix_weight.py, rules first, 2026-12-23; saved clouds, windows A, B, C, moving).**
- **My guess was wrong: it is position, not spread.** North of 60S at 30 d: v14 with only the trees' position -5.1% [-10.2, -1.0]; v14 only stretched (1.1-1.2 times) -0.6% [-1.0, +0.1]; full pool -6.4%, clearly better than the stretched v14 (-5.9% [-11.6, -1.5]). All regions: position -2.2% [-4.4, -0.3], stretch -0.3% [-0.5, -0.1]. So v14 misses something there that the trees can read from their inputs. At 90 d nothing is clear.
- **Share of trees:** learned on other windows and families. One share: 40-50% at 30 d, 30-45% at 90 d; against 50/50 -0.1% [-0.4, +0.3] and -0.8% [-1.5, +0.3], not clear. Flat optimum: 30-50% all score within 0.2 points at 30 d. Redrawn families put the best share at 30-50% (30 d) and 25-40% (90 d).
- **With the learned share the mix beats v14 clearly at 90 d too:** -2.7% [-4.8, -0.9] (50/50: -1.9% [-5.1, +0.5]); 30 d -3.4% [-5.3, -1.8]. Exact mixture here, so slightly different from the sampled pool.
- **Near the coast fewer trees (25-35%) are clearly better than 50/50:** -0.7% [-1.4, -0.1] and -1.4% [-2.8, -0.2]. Two of eight regional and overall comparisons per horizon pair; small.
- Prediction only (goal 2). The physics question it opens: which tree input carries the position knowledge north of 60S.

## Is the East Antarctic slope current too narrow for our map? (slope_jet.py, 2026-12-23): real in the training tracks, forecast test fails
Rule first. Training years to 2013, x > 0, within 600 km of the coast, 28 families, whole families held out; error of 10-day mean velocity at 500-2000 m.
| Added to the present map recipe | Held-out error | Same with the seabed shifted 150 km (control) | Verdict |
|---|---|---|---|
| Along-slope current, 8 sectors x 5 depths | **-6.2% [-8.2, -4.8]** | -0.5%, -0.8% | **Passes** |
| 50 km bumps on the slope | -3.8% [-5.2, -2.3] | -3.4%, -3.1% | Fails: not about the slope |
- Along-slope speed peaks at 1000-2000 m: bergs +6.9 km/day, map +6.3. At 500-1000 m the map is too fast (+3.3 against +2.3).
- **v17 = v14 with this current in the drift map (map_jet.py, map name hyj, fit cf3): fails its rule, v14 stays.** Against v14, moving bergs, four windows:
| Energy | All (the rule) | Without B15, B09 | Families equal |
|---|---|---|---|
| 30 d | -0.3% [-0.6, -0.1] | -0.4% [-0.7, -0.1] | -1.3% [-2.0, -0.7] |
| 90 d | **-0.3% [-1.0, +0.6], not clear** | -0.7% [-1.2, -0.2] | -2.2% [-3.2, -1.3] |
- By window at 90 d: A -0.4, B +0.7, C -0.8, F -0.6%. Median 114.5 -> 114.0 km, average 168.1 -> 167.8, neither clear. Stuck 90 d -0.8% [-1.2, -0.4].
- **The mechanism fails:** the shortfall of East starts at 500-2000 m grew from +71 to +83 km at 90 d. So a blurred slope current is not why they fall short.
- The equal-family gain is clear but was looked at after the rule was set, so it does not rescue v17. It says the typical family gains a little and the few heavy ones do not (three_ways.py).
- **Open technical point:** a refit of the present map on identical data gives friction moments up to 2% different (cross terms; all other terms agree to 1e-6). Cause not found. v17 uses the original moments, so it differs from v14 only by the current. The v15 map did not, so v15's failure could include a small part of this; not tested.

## Logbook audit (2026-12-23)
Checked by script: every script name, saved run name, and each result line written in PREREG.md (are its numbers here?). Text was not re-read line by line, and results written only in chat cannot be found this way. Rows that still said "running" or "queued" were updated. Missing until now:

**Details that were only in PREREG.md** (copied as written there).
- Diagnosis result: my suspect was wrong. Entries per free day are the same counted per stop (350-500 m: 34.8 against 32.9 per 1000). (2) is the mismatch: 1130 real stops, still going after 30 / 60 / 90 days: 62 / 31 / 26%. The model frees new stops at the rate of bergs already still for 30 days (about 1.1% a day), which leaves about half after 60 days. (3) depth: 73% of model paths in water under 500 m at day 90, real 63%: smaller.
- v12 result: FAILS at the fit (training years to 2013): coefficients [-0.046, 0.102, -0.085, -0.058] per day, largest |z| 2.0. The diagonal is negative: past velocity does not push coastal bergs on, once their present velocity is known. Runs stopped, no forecasts scored.
- lean_check.py result: the metric was partly wrong. Against the cloud MEAN the shortfall is +9.5 km [+5.6, +13.4] at 30 days and +36.7 km [+22.1, +47.9] at 90 days (v8: +40.4); 12 of the 49 km are the skew of the cloud. With sticking off it is +7.9 [-6.0, +19.2]: the stop rules cause most of the 90-day shortfall. Exception: starts over 3500 m stay short (+40.9 [+5.0, +79.9]) without any sticking.
- v13 result: FAILS the score rule (moving 90 d energy -0.4% [-1.3, +0.9]; stuck +1.9% [+0.2, +4.1], clearly worse). Multipliers A 0.379,0.418 B 0.379,0.368 C 0.344,0.354. Mechanism: stopped excess of fast bergs +39 -> +17 (under 500 m, passes), +13 -> +1 (500-2000 m); shortfall against the cloud mean +36.7 -> +24.4 km (does not halve). The stop counts are now right and the forecast is not better. v10 stays. The stop rules are closed: five versions on the same windows.
- v14 on 2026: 28 d moving (n=68, 13 families) energy -5.3% [-8.0, -3.1] vs v5, -3.8% [-9.5, +1.3] vs the older SFI; median 75.0 km (v5 84.3, older 85.5, stays put 146.8), average 94.9 (102.5, 100.4, 144.6). 91 d moving (n=46): +0.7% [-6.4, +9.0] vs v5, median 324 (301, 286, 326): no gain. Stuck unchanged; their 90% area holds 53% at 28 d (v5 64%), too small.

**Map strength and slow-month scans, window A only (2026-12-22, 01:07-01:42).** Median miss of moving bergs, 30 / 90 d, km, by the cloud-mean point as printed by the runs (not the cloud-median point used in most tables).
| Run | What | 30 d | 90 d |
|---|---|---|---|
| b1 / b3 / b10 | Map without current, ridge 1 / 3 / 10 | 52.0 / 52.4 / 53.0 | 120.2 / 119.9 / 119.7 |
| c0.3 / c1 / c3 / c10 / c30 | Map with drifter current, ridge 0.3 / 1 / 3 / 10 / 30 | 53.3 / 52.6 / 53.5 / 53.9 / 55.4 | 124.3 / 124.1 / 123.1 / 128.0 / 137.8 |
| h0 | b1 + break-free by stuck age | 52.8 | 123.6 |
| s75 / sg / s5 / s3 | Stop-and-go, slow month x 0.75 / 0.6 / 0.5 / 0.3 | 51.0 / 50.6 / 50.4 / 49.7 | 119.8 / 118.7 / 117.8 / 116.4 |
| o5 | Slow month x 0.5 alone | 50.3 | 120.3 |
Why not the lowest: s3 scored the best medians but its 90% area held only 79% at 30 d (s5 84%, sg 86%, b1 89%); 0.6 was measured, not tuned (later corrected to 0.5, see v14).

**Run names that only serve another run.** p0r, p0s, p0t, p0u, p0w, *p0x (0 and 1): start-state calibration (all start free / all start stuck) for v8, v9, v10, v11, v13 and later. *cal1, cal0.5, cal0.2: stop-rate calibration on 2000-2009 (cal = v13, cf_ = v14, ca_ = v14c, c2_ = v15, c3_ = v17). cf, ic_all, cf2, cf3: force fits. rr1, rr2 = relreal 1 and 2. sk0: training starts for slope_kicks.py. hykg_tp: past forecasts for the miss correction. fw, fwn: first_week.py with and without sticking. joint*, shs4225: infer() and drag-formula tests. tn_*, dev*, t2sp: long-range grid of 14 December and its trials. prof*, kk: stronger pushes far offshore (kick=, passed). zz*, *chk, icetest: speed and same-result checks, no findings. mc_*plushist: boosters with history inputs, 14 December.

**Ideas closed, and what would reopen them.** Only where the reason matters for later work.
| Idea | Why closed | Reopen if |
|---|---|---|
| Daily currents, all regions together and north of 60S | Bergs follow the changes weakly (0.28-0.31), but shifting the forecast by them does not lower the miss, even with the real future currents | A better current product, or a forecast path accurate enough to know which eddy the berg is in |
| Mean coastal current as the missing push | Fits no better than currents from wrong places; the ocean model barely matches bergs there | Measured currents near the coast |
| Berg size, ice cover as speed factors | Explain 0-0.9% and 0.0-0.1% | Thickness or keel data |
| Coastal ice holds stuck bergs | Ice from other years predicts as well | The finer 1 km coastal-ice maps |
| Spring tides, air pressure, keel by own past | No clear signal | Real pressure data; thickness data |
| Deleting one-jump releases | Flags 26% of real releases | A better signature |
| Drag formula 0.67 exp(-h / 4.2 km) | 1.6% worse even with the map refitted; too far below 3500 m | The two memory estimates are reconciled |
| infer() joint fit | 6.9% worse, but with a data layout SFI does not support | Redone with one dataset per track |
| Stop rates with right counts (v13), other exit rules (v9, v11) | Right stops, no better forecast | The three-state model passes its training screen |
| Push from past speed (v12, speed_shift.py) | Wrong sign in the fit; costs energy as a shift | New evidence on unused years |
| Along-slope current in the East (v17) | Real in held-out tracks (-6.2%), but the 90 d forecast gain is not clear and the East shortfall grew | Combined with another map change; it helps the typical family slightly |
| Pushes weaker across the slope (v16) | Real, but 0.0% on the forecast | Combined with a better map |
| Stronger or wider spread north of 60S | Stretching gains 0.6%, not clear | - |
| Drift map on clean days (v15) | 1.4% worse, cause unknown | The friction-moment point above is settled |

**Scripts not named elsewhere in this logbook** (first line of each file).
| Script | What it does |
|---|---|
| `stopgo/cal_stops.py` | Multipliers on the daily stop chance (under / over 600 m) that make simulated training bergs stop as often as recorded ... |
| `stopgo/drag_where.py` | Joint fit infer() or another run against the linear fit with the same terms, window A, by start depth |
| `stopgo/map_clean.py` | Drift map on clean days: ridge solve of the saved Gram matrix without and with the drifter current, then blend ... |
| `stopgo/new2026_v14.py` | v14 (frozen) on the 2026 ice-centre positions. See PREREG.md, 2026-12-23.""" |
| `stopgo/score_v9.py` | New against old version, moving and stuck bergs, all four windows: energy, median, average, lean along the path, huge ... |
| `stopgo/shape_card.py` | Adds the shape of the along-path misses (moving bergs, all four windows) to the force map's misses.json.  python ... |
| `anomshift.py` | Persistent current anomaly: push each forecast cloud by the berg's recent velocity anomaly, fading with time scale tau. |
| `bathy_ibcso.py` | IBCSO v2 ice-surface (WGS84, 500 m class) -> RAW/bathy/depth_3031_10km_ibcso.npz, same keys and smoothing as bathy.py ... |
| `build_coast.py` | Clip Natural Earth 50m land + Antarctic ice shelves to the far south, simplify lightly, write compact GeoJSON ... |
| `build_dataset.py` | Build one normalized iceberg-track CSV from the BYU consolidated database and the USNIC weekly archive. |
| `build_html.py` | Inject packed data + coastline into template.html. |
| `currents_east.py` | What is peculiar about East Antarctic currents? GLORYS monthly currents (0-250 m, 2014-2025) along the berg routes, by ... |
| `drift_grid.py` | The drift map (a sum of Gaussian bumps) precomputed on a fine grid and read back by bilinear lookup. |
| `east_diag.py` | Why does SFI do worse in East Antarctica, and how long does a berg's odd speed or direction last? |
| `encode.py` | Encode exported frames into a portrait MP4 and a GIF (method from sao-paulo-em-movimento/scripts/encode.py). |
| `eval_runs.py` | Compare forecast runs on the same 2014-2017 test (detail_*.npz from underdamped.py). |
| `export_forces.py` | Turn the SFI fit into the page's data: gridded drift, error, spreading, coast, tracks, validation. |
| `export_mapmodel.py` | Map model: momentum parameters by sea-ice class and berg size, plus monthly sea-ice climatology on the page grid. |
| `export_splits.py` | Grids for the season and period fits, on the same grid as forces.json. |
| `export_tracks.py` | Every daily position the fit used, for the map's "Raw tracks" layer (loaded on demand), with each piece's |
| `export_udmodel.py` | Forecast model for the map: underdamped SFI pruned with PASTIS (scripts/underdamped.py ... pastis). |
| `fetch_covariates.py` | Download sea-ice concentration (NSIDC CDR v4, monthly, 50 km) and NCEP/NCAR daily 10 m wind south of 40S. |
| `fetch_drifters.py` | Public drifter tracks for the SFI dark-spot check -> raw/drifters/ |
| `fetch_era5.py` | ERA5 10 m wind (Copernicus CDS), daily mean of 00/06/12/18 UTC on a 1 deg grid south of 44 S -> raw/wind/era5_YEAR.npz. |
| `fetch_era5_arco.py` | ERA5 10 m wind 2023+ from Google's ARCO copy (0.25 deg, hourly; ERA5T for the last months), averaged onto the |
| `fetch_era5_wb2.py` | ERA5 10 m wind from Google's public WeatherBench2 copy (no key, no queue): daily mean of 00/06/12/18 UTC on its |
| `fetch_gdp_zarr.py` | NOAA Global Drifter Program hourly (AWS public zarr) -> raw/drifters/gdp_daily_s50.parquet: |
| `fetch_usnic.py` | Download the U.S. National Ice Center weekly Antarctic iceberg CSVs for a range of years. |
| `fit_forces.py` | Fit an iceberg drift field F(x) and a spreading field D(x) with SFI. |
| `gap_map.py` | Where do boosted trees beat SFI? Paired 30-day error difference (trees - SFI, km; negative = trees better) |
| `grounding_rates.py` | Daily chances to ground and to break free, by smoothed seabed depth (hs, 50 km), from consecutive daily positions |
| `hybrid.py` | SFI + trees: gradient-boosted trees learn SFI's leftover 30-day error (real end minus SFI's mean forecast). |
| `ice_daily.py` | Daily sea-ice concentration (EUMETSAT OSI SAF OSI-450-a to 2020, OSI-430-a after; 25 km EASE2) at every test forecast ... |
| `mine_sessions.py` | Mine Claude Code transcripts for experiment runs: every experiments.py / models_compare.py command line, and every ... |
| `ml_baseline.py` | Black-box baseline: predict where a berg is 30 days later, directly, with no equation of motion. |
| `models_compare.py` | Which black box forecasts the 30-day position best? Each model is tuned on the last 4 training years |
| `noise_by_sensor.py` | Position noise per satellite, from daily drift residuals. |
| `pack_data.py` | Pack iceberg_tracks.csv + sources into a compact JSON blob for the HTML page. |
| `pair_ci.py` | Paired difference of two runs' misses (B minus A, km) with a family-block bootstrap CI, all / moving / stuck starts. |
| `physmob.py` | Can measured quantities (berg size, sea-ice cover, water depth) explain why some bergs drift slower or faster than SFI ... |
| `prob_score.py` | Probabilistic comparison at 30 days: SFI's forecast cloud vs boosted trees given a spread by quantile regression. |
| `score_currents.py` | Does knowing the ocean currents improve the underdamped wind model's 30-day forecasts? (2014-2017, no refit) |
| `score_pastis.py` | Score a PASTIS selection saved by a search on the saved inputs (no refit), exactly like underdamped.py. |
| `select_best.py` | Pre-registered pick: for each side, the candidate with the lowest geometric mean of the median miss (all starts) at 7, ... |
| `spread_experiments.py` | Experiments on the forecast spread: which model or covariate makes the 30-day cloud honest? |
| `story_data.py` | Data for docs/story.html: everything projected to world pixels (EPSG:3031 km -> px). Writes docs/story-data.js. |
| `stuck_split.py` | Seabed or sea ice? Share of "stuck" positions (moved < 15 km in 30 days) by smoothed seabed depth x monthly |
| `summarize_experiments.py` | Summary of every forecast experiment for the knowledge dashboard. |
| `tree_compare.py` | SFI vs boosted trees, per test window and region, on the same 30-day forecasts. |
| `usnic_extract.py` | Parse all USNIC weekly Antarctic iceberg CSVs into one long table (berg rows only, no filling).""" |
| `wagner_eval.py` | Wagner, Dell & Eisenman (2017) physics baseline on the experiments.py start set of any window and horizon |
| `wagner_final.py` | Physics baseline on the final test: Wagner, Dell & Eisenman (2017) iceberg drift (GLORYS monthly currents 0-250 m |
Two scripts stay off GitHub because they hold details of the private SFI code: the formula search and the SFI knowledge graph.

## Do day-to-day currents matter north of 60S? (daily_north.py, 2026-12-23): real push, no forecast gain
Rule first. GLORYS daily, 108 m, 2010-2017, so windows A and B only. North = start over 3340 km from the pole. Region known in advance to be one where trees help v14; daily currents had already failed for all regions together.

**1. Physics: passes.** 10-day moves of free bergs against the current anomaly summed along their REAL path.
| Region | Real year | Year after | Year before |
|---|---|---|---|
| North of 60S (2948 moves, 12 families) | **+0.28 [+0.09, +0.63]**, corr 0.17 | -0.05 [-0.24, +0.05] | -0.02 [-0.08, +0.11] |
| South of 60S (31224, 57) | +0.32 [+0.13, +0.43], corr 0.10 | +0.47 [+0.12, +0.62] | -0.08 [-0.30, +0.14] |
- North: real minus wrong year +0.35 [+0.18, +0.74] and +0.29 [+0.12, +0.56]. The currents explain about 3% of the motion (corr squared).
- **South the control fails:** the year after does as well as the real year (difference -0.08 [-0.27, +0.18]). So the southern slope, and the 0.31 for all regions logged on 2026-12-22, which had no wrong-year control, is not proof of day-to-day currents there.

**2. Forecast, best case with the real future currents: fails.** v14 shifted by b x the anomaly along its own line.
| | Learned b (A / B) | Energy change | Without B15, B09 | Families equal |
|---|---|---|---|---|
| 30 d (181 forecasts) | 1 / 0 | **+6.5% [+1.4, +12.1], worse** | +5.9% [-0.5, +13.9] | +7.3% [-0.8, +15.5] |
| 90 d (126) | 0.25 / 0 | -0.1% [-1.7, +1.6] | +0.3% [-1.4, +3.0] | +0.4% [-5.2, +5.6] |
- In hindsight b = 0 is best at 30 d in both windows (b 0.25: +1.5 / +0.5%); at 90 d b 0.25 gives -0.5 / -0.3%. The real year beats the wrong years on average, mostly not clearly.
- Miss against the anomaly on the forecast line: +0.05 per km [-0.07, +0.12] at 30 d.
- Reading (not tested): the push is weak and v14's path is too uncertain there (median miss 142 km at 30 d) to know which eddy the berg is in.
- Limits: b was learned on only 3 and 6 families (40 forecasts each), so the learned b is noisy; intervals are about +-5%, so a gain of 1-2% could not be seen. One depth; no 1992-99 or 2018-26.
- **So daily currents are unlikely to be what the trees know there:** no gain even with the future currents, and the trees have no current input. No change to the model.

## Where and when is v14 weakest? (weak_map.py, 2026-12-23, exploratory)
Moving bergs, windows A, B, C, F, saved clouds; 4831 forecasts at 30 d, 4266 at 90 d. "Gain" = energy score better than stays put. Two measures give two answers.
| 30 d (90 d) | Median miss, km | Gain, % | Gain against everywhere else, points |
|---|---|---|---|
| All | 49 (114) | 49 (54) | - |
| Weddell | 52 (118) | 51 (58) | +3 [-1, +8] (+6 [+2, +13]) |
| East Antarctica | 33 (105) | 56 (58) | +11 [+6, +13] (+6 [-0, +11]) |
| Ross | 68 (151) | 41 (45) | -9 [-14, -2] (-10 [-19, -1]) |
| **Amundsen-Bellingshausen** | 32 (65) | **30 (29)** | **-21 [-33, -14] (-27 [-38, -20])**, below the rest in all four windows |
| **North of 60S** | **133 (275)** | 43 (51) | -8 [-14, -0] (-4 [-17, +9]) |
- North of 60S: median +88 km [+77, +106] at 30 d against elsewhere; bergs also move twice as far (212 against 105 km).
- **Season:** December-February starts gain least, -15 points [-18, -12] at 30 d in all four windows, also with only starts south of 60S (-17 [-20, -14]); -6 [-11, -3] at 90 d. March-August starts miss by more km (+11 to +12 km, clear) because bergs move farther then.
- One 400 km square is worse than stays put at both lengths: x -1400, y -600 km (Amundsen coast; 56 forecasts, 8 families; -15 and -9%). Many squares were looked at.
- Not explained. Next question it raises: why does the equation add so little in the Amundsen-Bellingshausen sector and in summer?

## Which input gives the trees their edge? (tree_inputs.py, 2026-12-23): place, probably with recent motion; not ice, season or depth
Rule first. Trees retrained with one group of inputs left out (same settings; the full version reproduces the saved forecasts exactly). Score: v14's cloud moved half-way to the trees' point, 30 d, moving bergs, windows A, B, C. Loss in points of the v14 score.
| Left out | North of 60S: loss, share of the gain | All regions: loss |
|---|---|---|
| **Place** | **+3.4 [+0.9, +5.7], 83%: passes** | **+3.3 [+2.4, +4.0]** |
| Motion (4-day speed, moves over 2-30 d) | +3.2 [-0.6, +6.5], 78%, not clear | **+4.9 [+2.1, +7.7]** |
| Depth | +0.8 [-0.5, +1.5], 19% | +0.6 [+0.2, +1.0] |
| Ice (last month) | +0.2 [-0.4, +0.5], 5% | -0.0 [-0.2, +0.1] |
| Month | -0.1 [-0.8, +0.4], -2% | +0.1 [-0.1, +0.3] |
- Full gain of the trees' position north of 60S: -4.1% [-9.1, -0.0] (-5.1% in wide_or_know.py, which used the mean of the trees' cloud).
- **Informative part: ice cover, season and depth are not what the trees know there.** That place and motion matter is partly built in: without place the trees have no map at all, without motion no heading.
- New weak spots (clues only): Amundsen-Bellingshausen, trees' position -8.0% [-12.3, +1.4], place +2.7 [+1.3, +4.5] and motion +2.7 [-1.0, +5.0]; December-February -1.9% [-4.9, +0.8], place +3.0 [+1.3, +4.1]. Neither gain is clear.
- Limits: inputs overlap, so leaving one out understates it. The random-number control was never used by the trees, so it says little about smooth inputs. No 2018-26 (no saved trees). Without B15 and B09 the place loss north of 60S is +3.7 [-0.0, +6.3].
- Reading (screened the same day in local_map.py: NOT supported): our drift map has lasting local errors there. Direct test: correct v14 by its own past misses in the same place (as missmap.py did for hykg) and see whether the trees' edge disappears.

## Can the force equation be shorter? (knobs.py, knobs_reduce.py, 2026-12-23): no: 20 of 35 numbers fit almost as well but forecast worse, 7 much worse
Do our fitted numbers overlap so much that some can go? Rule first, then two versions (two tries). Terms of the equation, not physical factors: a dropped term may only be copied by others.
- No two single terms correlate above 0.7 in all three fits. The overlap is between groups: downslope and along-isobath 86% (share the other terms can copy), season changes 57-64%, drift map 54-56%.
- One at a time, 8 of the 13 groups cost under 1% of the fit; together they cost 5.7-6.9%. They stand in for each other.
- **ks (20 numbers): dropped downslope, sea-ice drift, winter (JJA) and spring (SON) depth-contour changes; slow and fast friction corrections one number each. Fit cost 0.70%.** Forecast against v14, moving: 30 d energy +1.3% [+0.9, +1.8], 90 d +2.4% [+1.3, +3.4], worse in all four windows; median +3.3% [+0.2, +4.4] and +2.1% [-0.8, +4.1]. Shortfall along the path at 90 d grew from 38 to 47 km. Stuck bergs unchanged. **Fails, v14 stays.**
- **k7 (7 numbers: drift map factor, one friction number for all bergs, one for shallow water, drift and friction of fast bergs).** Fit cost 6.7-8.3%. Forecast, moving: 30 d +8.6% [+5.5, +11.7], 90 d +13.7% [+8.3, +19.5]; shortfall along the path at 90 d 38 -> 88 km. Stuck unchanged. **Fails.**
- Lesson: a 0.7% loss of fit cost 2.4% of forecast score, so fit cost is no guide to what may be dropped. Which removal did the harm is not tested.
- Limits: stop multipliers and random pushes kept from v14, not recalibrated for ks. The four windows had been used before.

## Cheaper screening of new ideas (small_sample.py, 2026-12-23): a quarter of the starts and 100 paths are enough for a first look
11 finished comparisons replayed on parts of their saved forecasts, moving bergs, energy at 30 and 90 d. They share models and windows, so this is less than 11 independent checks.
| Cut | Effect at 90 d |
|---|---|
| 100 paths instead of 300 | same estimate within 0.1 points, same verdicts |
| Every 2nd start per family | intervals 1.0-1.1 times as wide |
| **Every 4th start** | **intervals 1.1-1.4 times as wide; big changes (v14, v15, ks: 1.4% and more) keep their sign in every quarter and are clear in 19 of 20** |
| Every 8th start | 1.2-1.7 times as wide, clear big changes missed in 8 of 40 |
| One window only | misleading: v17 -0.8 to +0.7, v15 -0.5 to +2.8 between windows |
- **Sampling by year instead (every 2nd or 4th calendar year, spread over all windows; small_sample.py years): worse.** Same number of forecasts, 90 d:
| Kept | Families (of 112) | Interval width | Big clear changes found |
|---|---|---|---|
| 1/2 of the starts | 110 | x1.06 | 10/10 |
| 1/2 of the years | 100 | x1.25 | 10/10 |
| **1/4 of the starts** | 106 | x1.20 | **19/20** |
| 1/4 of the years | 83 | x1.68 | 13/20 |
  No wrong signs in either. Not tested: fitting on fewer training years.
- **Years picked smartly (small_sample.py smart: most new families per forecast, scores never used): also worse.** 90 d, a quarter of the forecasts: smart years 98 of 112 families, interval x1.37, 0.80 points from the full estimate, 3/5 big clear changes, and two false alarms (v16 +0.5 [+0.2, +0.9], v17 -1.2 [-2.1, -0.5]). 20 random year sets: 73 families, x1.60, 0.52 points, 64/100, wrong sign twice. Every 4th start: 106, x1.18, 0.27 points, 19/20. Covering families is not enough: the chosen years are the thin ones, and each year has its own conditions (reading, not tested). One smart set only, so 3/5 is a rough number.
- Why it works: the families, not the starts, limit the precision. Never drop families to save time.
- Limit: changes under about 0.5% (v8 against v5: -0.4%, clear in full) are clear in only 2 of 4 quarters.
- Time of a full version (v17): maps about 16 min, force fits 14, stop calibration 17, forecasts 16. A screen can skip the calibration (keep v14's multipliers) and most forecast time, not the fits. Skipping the calibration is NOT covered by this replay.
- Use: a screen only decides whether to spend the full run. A pass is never a result; the full run with its own rule decides.

## Lasting local errors in the drift map? (local_map.py, missmap.py tp=v14 frozen, 2026-12-23): quick screen, a weak clue overall, and not what the trees know
Rule first, changed to a quick screen before any result. v14 run on its own training years; its misses there kriged with the settings of missmap run 2; moving bergs, 30 d, windows A, B, C, change of energy against v14.
| Correction | All | North of 60S | Without B15, B09 |
|---|---|---|---|
| Place only (lasting errors) | -1.0% [-1.9, +0.3] | +0.2% [-2.5, +3.8] | -0.3% [-1.4, +0.8] |
| Place + fading place + own berg | -1.6% [-2.7, -0.1] | -0.9% [-3.3, +1.6] | -0.6% [-1.6, +0.5] |
| Control: misses turned 180 deg about the pole | +8.7% [+2.8, +15.3] | +5.1% [+0.1, +16.3] | +7.6% [+2.5, +14.0] |
- **Every family counted equally, the place correction makes v14 worse: +9.9% [+5.3, +15.4].** Likely slow families with small misses that get shifted by several km (not checked).
- Passes the screen's threshold (0.3%), but most of the gain comes from two families, and the lasting part is not clear above chance.
- **The trees' edge north of 60S stays: -4.1% before, -4.6% after the place correction.** My reading in the tree_inputs.py section ("our drift map has lasting local errors there") is not supported. Same in Amundsen-Bellingshausen (-8.0% before, -7.6% after; not clear).
- Limits: the misses are in-sample for the map, so its errors are understated; only 20 families north of 60S; the turned control is easy to beat, because any wrong shift does harm.
- Open: the same with misses from maps that have not seen the bergs (cross-fitting by family).

## Where the run time goes, and what could be cut (2026-12-23; run names tim*, timing only)
Window A, one run each, on the laptop.
| Step | Before | Now | How |
|---|---|---|---|
| **Force fit (35 numbers)** | 198 s fit | **52 s fit (71 s whole run)** | 12 data groups padded to one shape; same numbers to 2e-12. Default now (samesize in experiments.py, pad= in fit_forces.py) |
| Map fit (2152 numbers) | 260 s | 280 s, no gain | computing, not compiling; numbers agree to 8e-6 |
| 90 d forecast, 300 paths | 103 s | - | |
| 90 d forecast, 100 paths | - | 50 s | np=100 |
| 90 d forecast, 100 paths, a quarter of the starts | - | 25 s | np=100 step=60 (731 of 2815 starts) |
- Why the force fit was slow: about 185 of its 198 s went into building the program (XLA 117 s, tracing 55 s, lowering 13 s), once per data shape. So cutting data does not help: 2007-2013 only (26,620 of 73,642 positions) took 202 s and moved a coefficient by up to 0.51. Leaving out SFI's error bars does not help either (198 s).
- Two quarter runs side by side: 38 s instead of about 50.
- step= is in days (default 15): step=60 is the quarter, step=16 is not.
- Not cut: days per step, training years, families, windows. Moving bergs only (about half of the starts) would halve the forecasts again; not built.

## Does the same recent motion lead to different drift in different regions? (regional_motion.py, 2026-12-23): barely; not what the trees know
Flash test on saved v14 misses (48 s, no simulation), rule first. The 30-day miss regressed on the past 30-day and 5-day moves, along and at right angles; fitted on training misses, applied to the test clouds, 30 d, moving, windows A, B, C, F.
| Version | Energy against v14 |
|---|---|
| Same numbers everywhere | -0.07% [-0.71, +0.60] |
| **Own numbers per region (5)** | -0.47% [-1.15, +0.31] |
| Numbers varying smoothly with place (400 km) | -0.24% [-1.42, +0.90] |
| Control: numbers of another region | +1.21% [+0.31, +2.01] |
- Regional is clearly better than swapped regions (-1.68 points [-2.32, -0.80]), so regions do differ a little, but it is not clearly better than v14, and with families counted equally +0.64% [-0.33, +1.53].
- **Trees' edge north of 60S: -4.1% before, -3.9% after. Unchanged.** Neither a place correction (local_map.py) nor a regional motion rule explains it.
- Measured on the test misses, all regions: bergs go on in the direction of their past month by 0.11 [+0.08, +0.14] of that move more than v14 says; similar in every region (0.08-0.17). Real, but correcting for it does not improve the score (same as speed_shift.py).
- Clue only: north of 60S bergs end to the right of v14's forecast by 0.12 [-0.22, -0.02] of the past month's move. One of 20 numbers looked at, and hardly there in the training misses (0.01-0.05), so it may be chance.
- Limits: training misses are in-sample; 26 families north of 60S (25 in the slope estimate); linear in the past move, while trees can use thresholds.

## Is "slow" a state, a place, or the weather around a berg? (slow_state.py, 2026-12-23): no lasting state shown; the slow weeks after a stop are largely made by our stop definition (see the next section)
Flash version of screen S1, tracks only, to 2013, 10-day moves of free bergs against the usual speed at the same place from other families. Rule first.
**Part 1, a lasting slow state? Fails.** A model in which bergs stay slow or normal against one in which the kind is drawn anew for each move; held-out families; gain in log-likelihood per 1000 moves:
| Tracks | Gain |
|---|---|
| Real (4835 moves, 53 families) | +2.6 [-4.0, +7.3]; without B15, B09 -0.6 [-7.0, +5.9] |
| Simulated without a state (3 runs) | -0.5 to 0.0 |
| Simulated with the fitted state (4 runs) | +7.6 to +13.0, all clear above 0, clearly above real in 1 of 4 |
- The test can see such a state, and does not find it. Strictly not resolved: a weaker one is not excluded. **Three-state model on hold;** reopen only with a new reason.
**Part 2, whose slowness is it? CORRECTED the same day: most of the first 20 days is an artefact of the stop definition (next section).** Neighbours do not share it. Typical speed against the place's usual; neighbours = other families within 200 km and 15 days:
| When | Berg | Neighbours |
|---|---|---|
| 0-10 d after a release | 0.49 [0.45, 0.57] | 0.95 [0.82, 1.05] |
| 10-20 d after | 0.51 [0.47, 0.57] | 0.97 [0.90, 1.06] |
| 20-30 d after | 0.72 [0.65, 0.80] | 0.86 [0.77, 0.98] |
| 30-60 d after | 0.80 [0.74, 0.86] | 1.00 [0.89, 1.14] |
| 60-120 d after | 0.96 [0.84, 1.04] | 1.07 [0.92, 1.18] |
| 10-30 d before a stop | 0.81 [0.72, 0.88] | 1.01 [0.78, 1.18] |
| 0-10 d before a stop | 0.72 [0.65, 0.86] | 1.04 [0.83, 1.22] |
- Bergs slow down for about a month before a stop and need about two months to reach the usual speed after it. That is far longer than the 3-day speed memory, and also holds for bergs that do not stop again within 60 days (0.61 [0.56, 0.68] in days 10-30).
- Reading (tested the same day, NOT supported, next section): the keel still touches or nearly touches the bottom, or small-scale ground shape. Neighbours rule out ice or currents on the 200 km scale, not very local ones.
- Fits with pace.py: pace over months belongs to the surroundings; the weeks around a stop are the exception.
- v14 uses 0.5 for 30 days, then full speed. Measured: 0.5 for 20 days, 0.7-0.8 to day 60; nothing slows v14's bergs before a stop.
- Limits: part of the slowing before a stop may come from how stops are defined (under 15 km in the next 30 days). Neighbour numbers rest on 63-148 moves after a release and 38-83 before a stop.

## Why do bergs crawl after a stop? (keel_drag.py, deep_stops.py, stop_artifact.py, 2026-12-23): not the keel; much of it is our own definition of a stop
Rules first; the second and third tests were decided after seeing the one before.
1. **Keel dragging: fails.** More than 100 m of extra depth under the berg, days 0-60 after a release: with time held equal +0.09 [-0.03, +0.26] in log speed; with distance and depth held equal too -0.07 [-0.17, +0.08]; no better than another stop's depth swapped in. Depth on a 10 km grid is coarse, so this alone would not close it.
2. **Bergs crawl equally after stops too deep to touch.** 189 of 1130 stops (17%, 30 families, 5% of stopped days) have no water under 600 m within 20 km in either seafloor map; median length 11 days (shallow stops 45). Speed after them, days 0-10 / 10-20 / 20-30 / 30-60: 0.53 / 0.51 / 0.71 / 0.89; after shallow stops 0.48 / 0.48 / 0.75 / 0.76.
3. **Simulated bergs without any slow phase crawl too.** Stops cut out with the same code (label: under 15 km in the next 30 days; end: first day 15 km away):
| Tracks | 0-10 d | 10-20 d | 20-30 d | 30-60 d | Last 10 d before |
|---|---|---|---|---|---|
| Real | 0.49 | 0.51 | 0.72 | 0.80 | 0.72 |
| Simulated, never stop (7 settings) | 0.44-0.74 | 0.53-0.76 | 0.68-1.04 | 1.00-1.03 | 0.96-1.01 |
| Simulated, real stops ending at full speed (7 settings) | 0.78-0.91 | 0.81-0.93 | 0.95-1.03 | 0.99-1.04 | 0.96-1.03 |
- **Reading:** a drifting berg that loops back is labelled "stopped", and is slow around it by construction. So the slow month was overstated. What the simple simulation does not give: 0.80 [0.74, 0.86] in days 30-60 and the slowing before a stop (0.72-0.81). These may be real or come from pace that varies over months, which the simulation lacks.
- **Consequence to test:** loops of free bergs are counted as stops when the stop rates are measured, and the forecast's free paths loop as well. Stops would then be counted twice, which could be why the measured rates had to be multiplied by about 0.4. A drift of 2 km/day with v14's pushes gives 926 false stops in 175,000 berg-days, about 5 per 1000 days; recorded entries are 7 to 39 per 1000 free days for bergs that moved 15 km or more in the past month.
- v14's half speed for 30 days after a release stays for now: it was kept because it scored better, but its physical reason is weaker than we said.
- Limits: steady drift, one memory time, no map and no shelf; 1 km position error assumed.

## Are stops counted twice in v14? (false_stops.py, 2026-12-23): yes, the short ones; the long stops are real
v14 with sticking off, starts 2000-2009 (872 starts, 20 paths each, 120 days), stops cut out as in recorded tracks. Rule first; the duration check was added after the first result.
- **Bergs that never stop look stopped on 5-6% of days.** Their loops are also imposed again as stops in v14, because the stop chance is measured on tracks that contain loops.
- By the rule: A cause of the 0.4 cut, not THE cause. Subtracting loops from recorded stops predicts multipliers of 0.26-0.29 under 600 m (calibrated 0.38-0.40) and 0.14-0.16 deeper (0.40-0.46): too much is taken away. **Do not use these multipliers**, see next point.
- **Loops are short.** Per 1000 free days:
| Stops | Begun | Over 10 days | Over 20 days | Under 10 days |
|---|---|---|---|---|
| Recorded, under 600 m (n=208) | 19.0 | 14.4 | 11.3 | 4.7 |
| Loops, under 600 m (3 fits) | 12.5-13.0 | 2.2-2.9 | 0.4-0.5 | 10.0-10.5 |
| Recorded, over 600 m (n=193) | 5.6 | 3.5 | 2.8 | 2.1 |
| Loops, over 600 m | 4.4-4.7 | 0.3-0.4 | 0.0-0.1 | 4.0-4.2 |
- **Stops of 20 days or more are hardly ever loops.** They are about half of all recorded stops.
- **New clue:** v14's free bergs make about twice as many short loops as the recorded tracks contain in all. The free paths turn back too easily, or recorded stops hide them. Not matched for depth beyond the two groups, nor for past speed, in this second table.
- How much of the 0.4 cut the double counting explains is not settled: loops fill few days. Direct test: measure entry AND exit only on stops of 10 days or more, no multiplier, and see whether simulated bergs stop as often as recorded ones.
- Limits: fits A, B, C share most training years, so they are not three independent checks; simulated positions carry no position error.

## Stop rules on long stops only, and a random search over stop patterns (2026-12-23): no better stop rule found; v14 is near the best
**1. Rules measured on stops of 10+ days, no multiplier (minstop=10): fails its check, no test window opened.** Share of moving bergs that cover under 15 km over days 60-90, starts 2000-2009, fits A/B/C:
| Start depth | Recorded | Rates uncut | Only 10+ day stops |
|---|---|---|---|
| Under 500 m | 37.1% | 59.4 / 60.2 / 60.1% | 53.1 / 53.9 / 51.8% |
| 500-2000 m | 20.4% | 32.7 / 34.7 / 33.7% | 28.5 / 30.3 / 29.4% |
- So counting loops as stops is a minor cause of the 0.4 cut (about a third of the excess).

**2. Random search (stop_search.py; experiments.py search=):** 120 stop patterns, 9 knobs, fit A, starts 2000-2009 (training years), 808 moving starts, 36 families, 40 paths. Setting 0 reproduces v14 exactly.
- **Held-out gain at 90 d -0.6% [-1.4, +0.0]: not clear by the rule, so no screen.** Without B15 and B09 -1.0% [-1.5, -0.3]. At 30 d +0.5% [-0.7, +1.3]. Only 9 of 119 settings beat v14; uncut rates are +1.7% [+0.3, +2.7] worse.
- Best setting (19): stop chance x0.36 / x0.15 (under / over 600 m), end of new stops x0.42, past-move power 1.2, shortest stop 16 d, 0.60 speed for 59 d after a release, no new stop for 43 d, winter/summer 0.41.
- Clear overall at 90 d: the past-move effect (stronger is better, best at power 1.5: bergs on the move stop even less often than v14 says) and winter/summer stop chance (fewer stops in winter is better).
- By place, clues: fewer stops over 600 m help at 500-2000 m (5.4 pts over the range) and in East Antarctica (4.9). No clear effect in the Weddell sector. North of 60S and over 2000 m the stop chance does not matter clearly.
- Knobs that hardly matter: shortest stop, quiet time after a release, end of new stops.
- **Meaning: retuning the stops is worth about 0.6% at most of this kind. The stop part is not where the remaining forecast error sits.**
**3. Do real bergs stop less in winter? (stop_season.py) Not supported.** Stops of 20+ days: winter/summer 0.82 [0.64, 1.28]. All stops 0.67 [0.56, 0.85], but that comes from stops under 10 days (0.54 [0.35, 0.75]), which are mostly loops of drifting bergs. Reading, not tested: bergs loop more in summer. The shifted-season control was not clean for all stops (0.79 [0.65, 0.96]).
- Limits: one fit, in-sample years, 36 families; many cells looked at, so single clear ones are clues. Amundsen-Bellingshausen had 15 starts, too few.
- Code: experiments.py options minstop=, search=FILE (off by default); scores kept in out/forces/stopgo/search_scores_{90,30}.npz, settings in search_all.json.

## Do v14's free bergs move like real ones? (free_motion.py, 2026-12-23): no, they zigzag too much near the coast; part of the gap is our data
Rule first. v14 with sticking off, fit A, 2000-2009; same start and same days (5 to 35) for the recorded berg and its simulated paths; six 5-day moves; no stop of 10+ days on either side. 1415 starts, 31 families. Straightness = net distance / sum of the moves.
| Group | Straightness, model / real | Turns over 90 degrees, model / real | Sum of moves, km |
|---|---|---|---|
| **All** | 0.674 / 0.793 (-0.119 [-0.144, -0.078]) | 0.228 / 0.139 (+0.089 [+0.063, +0.106]) | 238 / 227 |
| Control: a simulated path as the real one | +0.003 [-0.010, +0.012] | +0.001 [-0.010, +0.018] | |
| Under 500 m | 0.590 / 0.815 (-0.225 [-0.260, -0.189]) | 0.331 / 0.109 | 140 / 112 |
| 500-2000 m | 0.694 / 0.852 (-0.158 [-0.173, -0.124]) | 0.218 / 0.099 | 223 / 208 |
| Over 2000 m | 0.667 / 0.715 (-0.047 [-0.098, +0.013]) | 0.218 / 0.195 | 277 / 277 |
| East Antarctica | 0.690 / 0.854 (-0.164 [-0.175, -0.146]) | 0.221 / 0.101 | net 169 / 192 (-23 [-53, -12]) |
| Weddell | 0.650 / 0.777 (-0.127 [-0.155, -0.076]) | 0.250 / 0.152 | net 145 / 128 (+16 [+5, +26]) |
| North of 60S | 0.689 / 0.644 (+0.044 [-0.009, +0.093]) | 0.189 / 0.228 | 346 / 399 (-53 [-108, -20]) |
| December-February | 0.653 / 0.750 (-0.098 [-0.142, -0.042]) | 0.242 / 0.163 | 240 / 228 |
| June-August | 0.669 / 0.816 (-0.147 [-0.171, -0.098]) | 0.236 / 0.129 | 230 / 220 |
- **Supported: near the coast the model turns too easily,** by the reading fixed beforehand too strong random pushes or too weak steady drift.
- **Not a summer problem:** present in every season, largest in winter. So it does not explain the weak summer forecasts.
- **North of 60S it is different:** no excess turning, but simulated bergs cover 13% less ground.
- **Part of it is our data.** On 33% of the days in these "free" pieces the recorded position does not change at all (under 0.2 km). In pieces with few repeated moves the gap halves (-0.062 [-0.095, -0.012]); in the 78 pieces without any such day it is -0.057 [-0.123, +0.022], not clear. Known before: tracks that freeze and then leap (keel.py, stale.py), end positions fine.
- Lead, not tested: SFI reads freeze-and-leap as real motion, which could inflate the random pushes and distort friction. An early test that removed repeated positions of 3+ days forecast worse (5.3, +7.8 km), with a much older model. Direct test: add the same freezes to simulated tracks with known pushes, refit, and see whether SFI gives the true numbers back.
- Side finding: on 30% of moving days in 1992-1999 (ERS 35%) the daily move repeats the one before exactly, which looks like positions filled in by straight lines. Since 2000: 0-1%. This touches test window C.
- Limits: training years; single groups are clues. Amundsen-Bellingshausen had 3 starts.

## Do frozen positions mislead the fit? (fake_freeze.py, 2026-12-23): yes; pushes come out 25-29% too strong and memory 12-13% too short
Rule first. Fake bergs simulated with v14's own numbers (known truth), 950 tracks of 120 days, 2000-2013. The same tracks were refitted exact, and with the freezes of the recorded tracks added (14% of days: no move that day although the berg covers over 20 km in the 10 days around). Two independent sets, linear SFI fit as in v14.
| | Truth | Exact tracks (set 0 / 1) | With freezes (0 / 1) | v14's fit on real tracks |
|---|---|---|---|---|
| Push strength D | 14.4 | 12.8 / 12.6 | **16.0 / 16.2** | 14.4 |
| Friction memory, days | 3.01 | 2.87 / 2.86 | **2.53 / 2.48** | 3.01 |
| Drift map factor | 0.94 | 0.93 / 0.95 | 1.02 / 1.05 | 0.94 |
| Position error (Lambda) | 0 | 0.7 / 0.7 | 5.5-6.3 | 6.4-7.0 |
- **Freezes alone reproduce most of the "position error" SFI finds in the real tracks** (about 6 against 7), so real tracks behave like tracks with freezes.
- **The fit is biased even without freezes:** D comes out 12-13% low, and the corrections for slow and fast bergs are not recovered (friction corrections about half, drift correction of fast bergs with the wrong sign: 0.81 true, -0.39 and -0.38 fitted). Cause not found; same in both sets, so not chance.
- **Net effect for v14, estimate only (WITHDRAWN the same day, see fix_numbers.py below):** what goes in comes out with D x1.11, memory x0.83, map factor x1.10. Turned round, real bergs would have D about 13, memory about 3.6 days and a map factor about 0.85, so a steady drift about 9% faster than v14 has. Direction fits both open errors (zigzag, falling short). Not tested.
- **Freezes do not make tracks look straighter** (0.634 to 0.637, 0.636 to 0.640), so the zigzag gap in free_motion.py is not a measuring artefact of freezes.
- Next: put corrected numbers into the simulator, check that fake bergs made with them, frozen and refitted, give back what we measure on real tracks, then a quick screen.
- Limits: only freezes added; some may be real short halts; one push strength everywhere; fit A.

## Correcting v14's numbers for the fitting errors (fix_numbers.py, 2026-12-23): fails its own check, not screened
Rule first. Correction = v14's number + (truth - frozen refit) from fake_freeze.py. cc corrects all 35 numbers, cs only push strength, friction and map factor. Corrected fit A: D 12.9, memory 3.79 days, map factor 0.843. Fake bergs made with them, frozen and refitted, should give back what v14 measured on real tracks within 5%.
| | Push strength D | Memory, days | Map factor |
|---|---|---|---|
| Measured on real tracks | 14.4 | 3.01 | 0.939 |
| v14 | 16.0 (+11%) | 2.50 (-17%) | 1.035 (+10%) |
| cc | 16.1 (+12%) | 2.66 (-11%) | 1.143 (+22%) |
| cs | 16.4 (+13%) | 2.67 (-11%) | 1.096 (+17%) |
- **Only memory got closer; the map factor got worse and D did not move.** The error is not a fixed amount that can be subtracted: it changes with the numbers themselves. Likely, not tested: corrected bergs drift faster, so each freeze ends in a bigger leap, which the fit reads as a stronger push.
- **This withdraws the "net effect for v14" estimate in the entry above** (D about 13, memory about 3.6 days, drift about 9% faster). Freezes do mislead the fit; how far v14's own numbers are off is open.
- Forecast effect: not tested, because neither version passed. Straightness of the simulated tracks rose only a little (v14 0.637 / 0.640, cc 0.644 / 0.645, cs 0.658 / 0.660), so this would not have closed the zigzag gap.
- Better route: clean the tracks before the fit, not the numbers after it. Test on the fake tracks first: drop the frozen days and see whether the refit returns the values of the exact tracks. Known before: dropping repeated positions of 3+ days made an old model worse.

## Where do positions freeze, and can we clean them? (freeze_where.py, clean_freeze.py, 2026-12-23)
A frozen day = position moved under 0.2 km since the day before, while the track covers over 20 km from 5 days before to 5 days after. 99.6% are exact repeats of the last position. First counted by a Sonnet subagent, main numbers recomputed here and equal.
| Period | Frozen, share of travelling days | Summer / rest | Summer minus rest, same speed, region and sensor (points) |
|---|---|---|---|
| 1992-99 | 18.6% | 28.1 / 17.0% | +7.3 [+4.0, +9.7] |
| 2000-09 | 31.8% | 37.8 / 30.4% | +3.9 [+0.8, +6.3] |
| **2010-13** | **1.2%** | 4.0 / 0.4% | +3.4 [+1.7, +5.9] |
| 2014-17 | 29.7% | 37.1 / 27.3% | +6.2 [+2.6, +10.7] |
| 2018-26 | 32.8% | 38.8 / 31.1% | +3.6 [-0.7, +7.2] |
- **Freezes are more common in summer, but do not explain the weak summer forecasts:** those are weak in all four windows (weak_map.py), also in 2010-13, where hardly any position freezes.
- **2011-2013 is nearly free of freezes** (0.5-1.5% a year; 2010 has no travelling days that could be judged): real tracks to check the zigzag and the fitted numbers without this fault. Not done yet.
- By depth 2000-26 (subagent's count, not recomputed): under 500 m 43%, 500-2000 m 30%, over 2000 m 21%.
- **Cleaning fails its rule narrowly.** On the fake tracks, leaving frozen days out brings push strength (-1% / -1%) and memory (+2% / +3%) back to the values of the exact tracks, but the map factor ends -9% / -4% (limit 5%, both sets). Filling the gaps with straight lines is worse (D -12% / -14%). Not applied to real tracks. The cleaning rule finds 77-78% of the frozen days, 0.2% of its flags are wrong.
- Settles an apparent contradiction in the two entries above: freezes do not make tracks look straighter in the simulation, so the smaller zigzag gap in pieces without freezes needs another reason (those pieces may differ in place and speed). Open.

**Old verdicts that used day-to-day movement or short stops** (listed by a Sonnet subagent that read the whole log: 126 conclusions, 102 judged safe, 14 to recheck, 10 unclear; its judgement, NOT verified one by one here). Line numbers of this file on 2026-12-23. Freezes: memory of about 3 days (33, 702), position error handled (92, 119, 169), no missing slow push (627), wind not the source of the far-offshore kicks (641), warm surface water (507), tides (436), no push from past velocity near the coast (744), drag shape by depth (559), release rates hykg-r (497), size and angle of the wind term (81). Short stops: fast bergs rarely stop (747), fast bergs stick 0.6x (660), just-released bergs stop again more (271). Stop definition: keel and the slow month (1108; the later stop_artifact.py entry already corrects it).

## Clean years 2010-2013: the zigzag is a model fault (free_motion.py B:fmc, clean_years.py, 2026-12-23)
Rule first. 1.2% of travelling days have a frozen position in 2010-2013, against 32% in 2000-09. v14 fit B, trained to 2009, so these years are unseen by the fit; sticking off; starts every 5 days; 1377 starts, 11 families; days 5 to 35.
| Group | Straightness, model / real | Turns over 90 degrees | Net distance in 30 days, km |
|---|---|---|---|
| **Under 2000 m (main)** | 0.678 / 0.809 (**-0.131 [-0.160, -0.104]**) | 0.239 / 0.163 | 148 / 175 (-28 [-40, -11]) |
| All | 0.657 / 0.756 (-0.099 [-0.139, -0.064]) | 0.244 / 0.181 | 153 / 179 (-26 [-51, -9]) |
| All, without B15 and B09 | 0.633 / 0.730 (-0.097 [-0.156, -0.040]) | 0.255 / 0.171 | 147 / 181 (-34 [-70, -1]) |
| Over 2000 m | 0.635 / 0.704 (-0.068 [-0.132, -0.017]) | 0.249 / 0.199 | 159 / 183 (-25 [-81, +6]) |
| Control | +0.001 [-0.007, +0.009] | | |
- **Confirmed: the model turns too easily also where positions do not freeze, on years the fit never saw.** The sum of the 5-day moves is about right (216 against 231 km, -15 [-42, +2]); the net distance falls 26 km (15%) short. So a good part of the shortfall is steering, not daily speed.
- Physics reading: near the coast something keeps real bergs on course for longer than the model's steady drift, 3-day memory and day-to-day random pushes do. What it is: open.
- **Refit on these years only:** push strength 23.1, memory 2.55 days (3.0 and 2.1 by direction), map factor 1.37, against 14.4, 3.01 and 0.94 in v14. Stronger pushes, not weaker, so "v14's pushes are too strong because of freezes" is not supported. No error bars: 13,337 days, few families, other places and years; clue only.
- Adding 30-31% frozen days to these real tracks raises push strength by 18% and 30%, and changes memory by -7% and -15%: same direction as on fake tracks.
- year_noise.py: day-to-day velocity changes are as large in clean as in other years (8.5 km/day against 8.5-9.8), and successive changes cancel each other (match -0.37; pure position error would give -0.5). So daily positions carry much error even without freezes.
- Limits: 9 to 11 families, two of them 53% of the starts; East Antarctica, Ross and water under 500 m had too few families to test alone.
- Next: recheck the "no missing slow push" verdict (slowpush.py, line 627), which used day-to-day moves, with 5- or 10-day moves: do departures from the model's drift keep their direction for weeks near the coast?

## Do real bergs keep departing to the same side for weeks? (steady_side.py, 2026-12-23): no; near the coast the miss belongs to the place
Rule first. Departure = recorded 10-day move minus the mean of v14's 10-day forecast from the same start. Free bergs, sticking off. Replaces the day-to-day test in slowpush.py (freezes).
| Match of departures | 2010-13 (main, clean, unseen) | 2014-17 (unseen) | 2000-09 (seen) |
|---|---|---|---|
| **Under 2000 m: same berg, 20-30 days apart** | +0.02 [-0.04, +0.09] | +0.08 [-0.03, +0.22] | +0.00 [-0.04, +0.04] |
| Under 2000 m: place (mean of other families within 100 km, over 60 days apart) | **+0.19 [+0.14, +0.27]** | **+0.22 [+0.12, +0.25]** | **+0.14 [+0.10, +0.18]** |
| Under 2000 m: another berg within 200 km, same days | too few | **+0.35 [+0.22, +0.44]** | **+0.32 [+0.20, +0.51]** |
| Over 2000 m: same berg, 20-30 days | +0.10 [-0.04, +0.28] | +0.05 [-0.06, +0.19] | +0.02 [-0.02, +0.05] |
| Over 2000 m: place | -0.00 [-0.07, +0.09] | +0.05 [-0.03, +0.14] | +0.02 [-0.03, +0.06] |
- Control, fake bergs with known pushes: +0.01 [-0.01, +0.03].
- **Not supported: no push that stays with a berg for weeks.** The old "no missing slow push" verdict (line 627) now rests on moves that freezes barely touch.
- **Clue 1, new: near the coast v14 misses the same way at the same place,** for other bergs at other times, in all three periods; not in deep water. Size about 6 to 12 km per 10 days (match x departure rms of 43-53 km). So the drift map has local errors near the coast. Compare local_map.py: a place correction from 30-day misses, everywhere, did not hold up; that used misses on bergs the map had seen and was not split by depth.
- **Clue 2: bergs near each other miss the same way on the same days** (0.26-0.36), so part of the "random" push is shared ice or weather. Includes the place effect and siblings from one parent.
- Limits: 7-8 families in the main pairs; the place means pool all three periods, so they are not a forecast test.

**Check of the subagent's 14 "recheck" items (against log lines and scripts, by the main agent):** worth rechecking 7: memory of 3 days (33, 702), position error handled (92), slow push (627, now rechecked above), wind far offshore (641), warm water (507), fast bergs stick 0.6x (660), just-released bergs stop again (271). Plausible, code not traced 3: past push near the coast (744), friction by depth (559), wind term (81). Overstated 3: tides (436), fast bergs rarely stop (747: 207 against 7 per 1000 days, too large for loops), release rates hykg-r (497). Already corrected 1: keel (1108). Its 102 "safe" and 10 "unclear" were not checked.

## What do the lasting coastal errors look like? (coast_errors.py, east_check.py, east_who.py, 2026-12-23): too slow along the slope in East Antarctica since 2000, not in 1992-99
Free bergs, under 2000 m, v14's 10-day forecasts. Along slope, positive = westward, coast on the left; recorded minus forecast, km per 10 days.
| Period | East Antarctica | Weddell |
|---|---|---|
| 1992-99 (new; 5 families) | -3.5 [-7.2, +0.6] | +2.9 [-1.3, +5.2] |
| 2000-09 (training) | **+6.7 [+4.4, +13.4]** on 53 | +1.6 [-1.8, +7.5] |
| 2010-13 | **+10.2 [+9.0, +14.8]** on 54 | +0.6 [-11.1, +2.7] |
| 2014-17 | **+12.8 [+7.2, +16.9]** on 65 | -1.4 [-5.4, +1.7] |
| 2018-26 (new) | **+9.3 [+2.1, +19.4]** on 50 | +4.5 [+0.8, +8.6] |
- Control, fake bergs with known pushes: -0.9 [-2.0, +0.1]. Down the slope: no steady error.
- **Rule for all coasts together (coast_errors.py part 1): passes, but only because of the East.** The East was picked after looking, so it was checked on two new periods: confirmed in 2018-26, **not in 1992-99**, so by the rule NOT confirmed. 1992-99 has only 5 families and many filled-in positions; which of these, or a real change since the 1990s, is behind it is open.
- **Fixes fail.** Place map from 2000-09 (10-day energy): +1.4% [-1.8, +4.4] and +2.2% [+0.4, +3.8], worse; two numbers per depth -0.8% / +0.2%; 11% longer moves in the East, new periods together +1.9% [-0.9, +4.1].
- **Who (exploratory):** since 2000, at every past speed, mostly over 1000-2000 m (+7 to +15) and in March-August: March-May +12.3, +13.8, +19.6, +14.6 (first three clear), June-August +4.6, +8.9, +8.5, +15.2 (all clear); December-February small except 2014-17 (+18.2).
- Reading, not tested: the westward flow along the East Antarctic slope is stronger in autumn and winter than our seasonal terms allow; those are shared by all coasts, so the Weddell may hold them down. v17 added a steady slope current without seasons and failed.
- Next: give East Antarctica its own seasonal strength along the depth contours in the fit, then a quick screen (longer than 10 minutes).

## East Antarctica with its own seasons (eastseas=east, version es, 2026-12-23): real in the fit, no forecast gain; literature agrees with the season
Rule first. v14 plus 8 numbers: own seasonal strength of the two depth-contour terms at 0-180E, refitted for fits A, B, C. Quick screen, four windows, against v14 run the same way (v14q).
| Along-slope strength (fits A / B / C) | East | Rest of the coast |
|---|---|---|
| December-February | 2.5 / 2.6 / 3.3 | 2.6 / 2.5 / 3.2 |
| **March-May** | **6.6 / 6.0 / 7.9** | 4.3 / 4.0 / 5.2 |
| June-August | 4.5 / 4.4 / 5.4 | 3.5 / 3.2 / 4.9 |
| September-November | 3.2 / 2.9 / 3.9 | 2.4 / 2.1 / 3.3 |
- **Physics check passes in all three fits:** in March-May the push along the slope is about 50% stronger in the East than elsewhere; in summer there is no difference. A control split turned by 90 degrees shows only +7 to +12%. The fits share most training years.
- **Forecast: no clue.** Moving bergs 90 d +0.61% [-0.16, +1.50] (worse; windows A +2.2, B -0.9, C +0.9, F +0.2), 30 d +0.01% [-0.50, +0.70], 30 d families equal +1.00% [+0.03, +1.94] (worse). East under 2000 m, 90 d: +0.48% [-0.85, +2.77]; it goes from 8 km short along the slope to 10 km too far. v14 stays.
- A first control ("the other half") was dropped before scoring: it is the same model written differently.
- **Literature (abstracts only, quick search, OpenAlex and web):** the Antarctic Slope Current is strongest in autumn/winter off Dronning Maud Land (doi 10.1029/2023jc020540), stronger in autumn in the Cosmonauts Sea (10.1029/2023jc019636) and weaker in spring there with less wind-driven flow toward the coast (10.1029/2025gl116792); seasonal winds change the upper-slope flow at 113E (10.1002/2015jc011594); in an ocean model, removing the seasonal wind cuts the seasonal swing by over half (10.5194/os-7-455-2011). The Weddell boundary current also peaks in autumn (10.1029/2020jc016316, 10.1029/2023jc020666), so the season is not special to the East, only stronger there in our fit. No study found on giant bergs following this season in East Antarctica; not an exhaustive search.
- Next: does the coastal wind of the weeks before explain the East's departures better than fixed seasons?

## Does the coastal wind drive the East's departures? (coast_wind.py, 2026-12-23): the wind at the berg does, the wind along the whole slope does not
Rule first. v14's saved 10-day forecasts, free bergs, 0-160E, under 2000 m, 2861 starts, 45 families, 1992-2025. ERA5 wind along the depth contours, westward positive, normal value of the month taken out. Fitted together; km per 10 days for each m/s.
| Input | Right year | Wrong years, mean (highest) |
|---|---|---|
| Whole slope, 30 days before the start | -2.46 [-4.30, -0.07], wrong sign | -0.18 (+1.03) |
| Whole slope, the same 10 days | -0.25 [-1.23, +0.80] | +0.17 (+0.97) |
| **At the berg, the same 10 days** | **+4.56 [+3.80, +5.70]** | -0.32 (+0.05) |
- **Wind on the spot is clear in all five periods** (+2.7 to +8.0) and in both halves of the year; together the three explain 7.3% of the departures, the local wind alone 7.1%. Without B15 and B09 +4.88 [+3.37, +6.43].
- **The slope-current route from the literature (easterlies speed up the current, the current carries bergs) finds no support from year-to-year wind changes.** It could still work through the normal season, which was taken out here, or with other delays than 30 days.
- The wind does not explain why 1992-99 differs: easterlies 0.10 m/s below normal then, 0.02 below in 2014-17, 0.23 below in 2018-25. Nor does it explain the steady shortfall, because only departures from normal were tested.
- Forecast use: small, the wind must be known during the forecast; weather forecasts reach about 10 days.
- Memory of about 3 days (recheck list): the refit on the nearly freeze-free years gave 2.55 days (3.0 and 2.1 by direction, clean_years.py), so 2-3 days stands, without error bars.

## The East Antarctic shortfall: real, there from the first days, and still no forecast gain (2026-12-23)
Rules first. v14, water under 2000 m, bergs that moved over 15 km in the past 30 days, all outcomes kept, simulated stops allowed.
- **Not made by the selection (east_fair.py).** Earlier checks kept only real bergs that did not stop afterwards. Without that: +6.1 [+4.9, +9.4] (2000-09), +8.9 [+4.0, +13.0] (2010-13), +6.6 [+1.4, +9.9] (2014-17), +5.0 [+1.7, +8.9] km per 10 days (2018-26); 4 of 4 clear. 1992-99 +1.1 [-0.7, +3.9]. The Weddell is a little short too: +3.1, +2.0, +1.2 (n.s.), +0.4 (n.s.), +5.1.
- **The push is too weak from the start (east_when.py).** Gap in km per day, all since 2000: 0.47 (days 0-2), 0.69 (2-5), 0.69 (5-10), 0.62 (10-20), 0.56 (20-30); days 2-5 over days 20-30 = 1.24 [+0.89, +2.01]. So bergs slipping out of the fast band is not the cause.
- **Simulated bergs wander across depths too much:** rms change of log depth after 30 days 0.50, real 0.34 (squared difference [+0.12, +0.16]); not yet visible at day 2. Agrees with gap_where.py and slope_kicks.py.
- **Both faults repaired together (ea = own East seasons + v16's weaker pushes across the slope): no clue.** Moving energy 90 d +0.49% [-0.43, +1.48], 30 d -0.18% [-0.71, +0.52]; East under 2000 m -0.82% [-2.06, +1.13] and -1.07% [-2.12, +1.00]. Screen only (100 paths, every 60 days).
- Reading: the average error is small against the spread of single bergs, so repairing it hardly moves the score. The physics finding stands, v14 stays.
- Files: runs ed, edt (east_when.py), ff, fft (east_fair.py). They were first named fw and overwrote part of first_week.py's v10 runs (15 forecast and 3 fit files; results of that check are above, files can be made again).

## One track is stored under two names: A43 is a copy of A34 (twins.py, 2026-12-23)
- A43a/qscat (2000-05-15 to 2005-01-30, 1556 days) repeats A34a/qscat's positions exactly. It is the only such pair among 348 tracks (same day, under 1 km apart, 20 days or more). 0.49% of all positions, 1.29% of 2000-09, none in the test windows 1992-99 and 2010 onward.
- Force refit without it (map kept): pushes +1.0 / +2.1 / +2.5%, main terms about 1%. Forecast screen: moving 90 d -0.06% [-0.21, +0.08], 30 d -0.04% [-0.13, +0.06]. **v14 stands. Leave A43 out at the next full refit, map included.**
- It did distort one earlier number: the shared misses of nearby bergs in 2000-09 (steady_side.py, 0.32) include this pair. See the next section.

## What do nearby bergs share when both miss the same way? (neigh_why.py, neigh_who.py, 2026-12-23): mostly not wind or ice
Rule first; rerun without A43. Saved 10-day departures of v14, other family, same days, 919 pairs, 36 families, 1992-2017.
| Distance | Match as it is | After place, ice motion and wind |
|---|---|---|
| 0-100 km | +0.39 [+0.09, +0.57] | +0.33 [+0.01, +0.54] |
| 100-200 km | +0.22 [-0.13, +0.43] | +0.16 [-0.13, +0.45] |
| 200-400 km | +0.19 [+0.01, +0.36] | +0.11 [-0.08, +0.29] |
| 400-800 km | +0.18 [+0.06, +0.27] | +0.08 [-0.02, +0.18] |
- Under 200 km it falls from 0.30 to 0.24, less than a quarter: by the rule the shared cause is something else. Far apart about half is wind and ice: the same weather. Wind and ice of the year before change nothing.
- Under 100 km something small and local remains. Currents or eddies fit, but this was not tested; few family pairs carry it.
- Place, ice and wind together explain 8% of the departures.

## Is summer a fault of the model? (ceiling.py, 2026-12-23): about 60% is simply harder to predict
Rule first. Skill = energy score against "stays put", moving bergs, v14, four windows. "If v14 were right" = one of v14's own paths plays the real berg.
| 30 days | Real skill | If v14 were right | Missing |
|---|---|---|---|
| All | 49 | 51 | +2 [+1, +4] |
| Dec-Feb | 37 | 44 | **+7 [+5, +10]** |
| Mar-May | 54 | 57 | +3 [+0, +6] |
| Jun-Aug | 53 | 54 | +1 [-1, +3] |
| Sep-Nov | 46 | 46 | +0 [-2, +3] |
| North of 60S | 43 | 55 | **+12 [+9, +18]** |
| Amundsen-Bellingshausen | 28 | 36 | **+8 [+3, +17]** |
| Summer, over 2000 m, south of 60S | 30 | 44 | **+14 [+5, +24]** |
- **v14 is close to the best score its own physics allows** (90 d: 54 against 56). Winter to summer the ceiling drops 10 of the 16 points at 30 d and 4 of 7 at 90 d.
- North of 60S is a model fault: the ceiling is higher there than in the south.
- Limit: the ceiling holds for v14's inputs and spread. New information (ice, currents) could raise the ceiling itself.

## Seasons in the drift map (deepseas, 2026-12-23): deep water no; the shallow control improved and gets a full run
Rule first. v14 plus 4 numbers: extra strength of the drift map per season over 2000 m south of 60S (ds). Fails: Jun-Aug not above Dec-Feb in the fits; moving 90 d -0.18% [-0.49, +0.08], 30 d -0.07%.
- The control, the same 4 numbers under 2000 m (dc): **90 d -1.60% [-2.46, -0.69]**, A -2.6, B -0.2, C -2.0, F -1.7; East under 2000 m -3.54% [-5.73, -0.96]; 30 d -0.02% [-0.64, +0.71]. Quick screen only, not predicted. Full run = v18, own rule in PREREG.md.

## Paper v2: every number rebuilt from raw (paper/v2, 2026-12-23)
New code, nothing imported from scripts/. v14 was not refitted: its saved forecasts were rescored. Rule in PREREG.md before the forecast run; the boosted-tree rival was added after seeing the look-alike result.
| Result | Rebuilt |
|---|---|
| Contour score, 1000-2000 m | 0.60 [0.54, 0.62], turned seabed 0.13 |
| Dense winter ice, unusual motion | 0.43 [0.38, 0.49], wrong years 0.01-0.05 |
| Wind once ice is known | slope 0.03 [0.01, 0.05] |
| Mean drifter current | 0.59 [0.55, 0.61], bergs 11 deg left; the old 0.75 / 8 deg was not reproduced |
| Summer/winter departures | 2.31 [1.70, 3.29]; other definition 1.32; without jumps 2.69 [0.95, 10.0] and 1.00 |
| v14 - look-alikes, moving | 30 d -4.6 [-6.2, -2.6], 90 d -13.3 [-18.0, -7.2]: rule passes |
| v14 - boosted trees, moving | 30 d -0.3 [-1.8, 1.2], 90 d -7.5 [-13.6, +0.15]: **no clear win** |
| Half v14, half trees - v14 | 30 d -2.5 [-3.4, -1.7], 90 d -3.2 [-7.0, -0.5] |
- **Fault found:** the saved run calls starts without 30-day history "moving" (522 of the 30-day starts in F). Old "moving" scores include them.
- 1992-99: trees clearly better at 30 d. 2018-26 at 90 d: no clear lead over look-alikes. Stuck bergs: tie with stays put; 90% area holds only 65% at 30 d.
- 467 of 532 departures contain a one-step jump over 10 km. **Corrected 2026-12-23: this shows nothing by itself**, ordinary moving bergs do the same (see the revision below). Taking out satellite gaps changes nothing.
- Not rebuilt: the v14 fit, Wagner, the 2026 weekly test, speed after a departure.

## Review of paper v2 (jump_control.py, no_history.py, 2026-12-23): the jump argument has no control and fails it
Exploratory reviewer checks, no rule beforehand.
- **"467 of 532 departures contain a recorded step over 10 km" (88%) does not show that departures are errors.** Ordinary moving bergs with a 30-day move of 25-60 km show such a step in 84% [75, 89] of cases (112 families; 78% counting one-day steps only); all moving bergs over 25 km: 93%. The 10 km flag is no test for a tracking error. The radar result (21 of 41) and the stuck-berg jumps do not rest on it.
- So "without jumps" selects unusually smooth departures; the ratios 2.69 and 1.00 for them should not be read as cleaned results.
- Abstract and Data say 314,814 positions were analysed; the per-satellite table adds up to 313,258 = 314,814 - 1,556, the count after dropping the A43A copy.
- Starts without 30-day history, called "moving" in our own scores: 21% of 30-day starts (A 11, B 15, C 17, F 36%). v14 against stays put without them: 30 d -50.6% (was -49.3), 90 d -55.6% (was -54.3); summer 30 d -38.4%. Main reading unchanged, but model comparisons should be rescored without them.
- 11 of 12 references match Crossref; Marsh et al. (2015) could not be looked up. The 2026 comment (arXiv 2604.06037) concerns the underdamped method with measurement noise; abstract read only.

## v18: the drift map gets its own seasonal strength near the coast (full run, 2026-12-23): passes, small gain
v18 = v14 + 4 numbers: strength of the fixed drift map per season in water under 2000 m, south of 60S (deepseas=shal). Rule in PREREG.md before the run. The idea came from a control in an earlier screen, so it was not predicted, and the four windows had been seen.
| v18 against v14 | 30 d | 90 d |
|---|---|---|
| Moving, energy | **-0.9% [-1.4, -0.5]** | **-1.7% [-2.7, -0.8]** |
| Moving, average miss | -1.0% [-1.6, -0.5] | -1.7% [-2.7, -0.7] |
| Moving, median miss | -0.9% [-2.8, +0.7] | +0.1% [-3.8, +2.3] |
| Stuck, energy | +0.1% [-0.2, +0.5] | -0.1% [-0.9, +0.8] |
- Windows at 90 d: A -2.5, B +0.2, C -3.0, F -1.9. 90% areas unchanged (87.6 and 86.9%).
- **2026 positions, model frozen (new2026_v18.py):** moving 28 d 0.0% [-2.0, +3.1] (68 starts, 13 families), 91 d -1.9% [-7.0, +3.5] (46 starts, 11 families). Holds by the rule (not worse), but too few bergs to confirm the gain.
- Physics: the coastal map is strongest in March-May and weakest in December-February in all three fits, the season reported for the slope current.
- Open: is it the season, or just a stronger coastal map all year? Control with one all-year number to follow.

## Paper v2, checks after the review (paper/v2/s10-s14, jk.sh, 2026-12-23)
Rules in PREREG.md before the runs, except the jump control (exploratory, repeats the reviewer's).
- **Jump argument withdrawn.** Recorded step over 10 km, 30-day move 25-60 km: departures 85% [79, 91], ordinary moving bergs 82% [76, 87] (4,180 moves, 113 families). Resting bergs that stayed: 7%.
- **Ice error is not why bergs lag the ice.** 117 buoys on the same ice-motion ring: slope 1.12 [1.08, 1.17] (rule: 0.9 or more = not the reason). Bergs, same regression: 0.52 [0.49, 0.56]; ratio 0.47 [0.43, 0.51]; over 3000 m 0.57 [0.52, 0.63]. Buoys end in 2008 and are mostly in the Weddell Sea.
- **v14 coefficients with errors (12 refits, a twelfth of the families out each time):** 15 of the 35 coefficients, and both D, over 2 errors from zero (no correction for number). Clear: drift map 0.96 +- 0.12, push along the contours 3.3 +- 0.6 with extra in Mar-May 3.7 +- 0.5 and Jun-Aug 1.9 +- 0.4, friction, more friction in shallow water. **Not clear: all four sea-ice terms, every push down the slope.**
- **Refit does not fully reproduce:** same data and settings, D identical, but f8 0.25 -> 0.46, f9 -0.46 -> -0.70 (shallow cross friction), f25 0.42 -> 0.79 (fast, down slope). Cause not found; SFI copy used is sfi-pastis (2.1.0, local changes), as the original temp copy has lost files. All within 1.6 jackknife errors.
- **Position error condition (comment arXiv 2604.06037): 0.24 of the whole velocity variance, 0.31 after removing the local mean.** By the rule: marginal, at the edge of not met. The comment itself says its corrections are to the derivation, not the published code.
- **Limit on clean starts:** skill against stays put 30 d, real 51.2 / best the model could do 52.2, gap +1.0 [-0.4, 2.8]; Dec-Feb +6.6 [3.9, 10.0]; north of 60S +13.1 [7.6, 18.6]; 90 d +1.7 [-0.6, 4.8].
- **Too slow along the slope, clean starts, 2010-26:** East 0-160E +5.0 [0.7, 7.4] km per 10 d (real 34.9), Weddell 60W-0 +2.2 [0.9, 4.5] (real 19.8). So the shortfall is **not only in the East**; per period it is clear only in 1992-99 and 2010-13 (East) and 2018-26 (Weddell).
- Radar relabelling kit for two people: paper/v2/s14_radar_kit.py (191 pairs, both sets mixed, key kept outside the folder).

## Paper v2, journal-style revision (2026-12-23)
- Text rewritten as a normal article: related work, one definitions table, full model equation with symbols and units, neutral captions. No result changed.
- New figures from `paper/v2/s15_fig_*.py`: three tracks (C16, D28, B30, picked because clear) plus one D28 forecast (2 Aug 2020, 90 days, miss 90 km, median 109 km); direction roses (within about 30 degrees of west along the contour at 1,000-2,000 m: 76%, control 38%); ice anomalies (correlation 0.43, one year later 0.02).
- **Model flaw** (`paper/v2/s16_land.py`, the paper's scored starts): 3.4% of simulated positions at 30 days and 5.1% at 90 days end on land or ice shelf. Observed positions on the same 10 km grid: 1.7% and 2.0%. Part of it is the grid.

## Midpoint check of the drift results (2026-12-23)
- Rule in PREREG.md, one try, all years seen before. Script `paper/v2/s17_midpoint.py`, results `paper/v2/out/mid0_|mid50_|mid100_*.csv`.
- Reason: averaging moves by their starting point can create a false drift where random motion varies in space (Ronceray, arXiv 2611.14089).
- **Verdict by the rule: CHANGED.** At 1,000-2,000 m the direction score is 0.63 (0.58-0.65) by midpoint, outside the start-point interval 0.60 (0.54-0.62). Largest control 0.25, so the contour result stands. The paper takes the midpoint numbers.
- Along-contour speed at 1,000-2,000 m: 5.81 (5.25-6.23) km/day by midpoint, 5.66 (5.04-6.10) by start, 5.86 by end.
- Motion across the contours, midpoint, km/day towards shallow water: <500 m -0.20 (-0.27, -0.14), 500-1,000 -0.32 (-0.41, -0.24), 1,000-2,000 -0.06 (-0.15, -0.01), 2,000-3,500 -0.32 (-0.48, -0.19), >3,500 -0.25 (-0.78, 0.10). So a small mean drift towards deeper water.
- Over 3,500 m the random spread across/along is 0.75 (0.58-0.94) by midpoint, so the earlier sentence "not clearly different from 1" no longer holds.
- Not checked at the midpoint: the pack-ice test still takes its 200 km cells and ice cover at the start of the move.

## Error in supplement S4 of paper v2, corrected (2026-12-23)
- S4 blamed the fitting method for random pushes 25-29% too strong. That excess comes from adding frozen positions, measured against the clean refit. On exact simulated tracks the pushes come out 11-13% too weak. The shallow-water and speed corrections and the wrong-signed slope term for fast icebergs were missing from S4. New figure: `paper/v2/s18_fig_known.py`.

## First human check of the radar labels (2026-12-23)
The human judge labelled all 191 pairs of the kit (radar_judge.csv; 116 still there, 44 moved a little, 13 gone, 3 no iceberg before, 15 cannot tell). Scored with paper/v2/s14_radar_kit.py against the AI labels; "moved a little" and "gone" both count as moved, as before.
- Clear to both: 153. Same answer on 150 (98%), Cohen's kappa 0.96. Different: pairs 25 and 116 (stays, human says moved a little), 135 (B41 departure, AI says moved a little).
- Real departures, human: rested >= 90 d 20 of 47 (43%, 30-57), rested less 35 of 51 (69%, 52-84). AI: 21 of 41 (51%, 37-65) and 34 of 47 (72%, 56-89).
- Recorded stays the human saw stay: 73 of 75. AI: 69 of 69.
- Long rests by season, human: Oct-Mar 15 of 31, Apr-Sep 5 of 16.
- Why the human share is lower: more cases called clear, mostly "still there" where the AI said "no iceberg before" or "cannot tell".
- Weak point: "moved a little" has no distance. Counting only "gone" as real, the human long-rest share is 6 of 47. The distance moved in these cases is not measured.
- Not yet independent: the judge is an author. A second person is still needed.
- Paper v2 now claims close agreement between the two judges (150 of 153) and gives both sets of counts. The unmeasured distances are in its Limitations.
- The human judge confirmed that the first pass, the one scored here, was done without seeing the AI labels. A later re-check, after seeing them, is not used.

## Is v18's gain the season? (v18c, full run, 2026-12-23): partly; most comes from a stronger coastal map all year
Rule first. v18c = v14 + ONE all-year number for the drift map under 2000 m, refitted and recalibrated like v18.
- **v18 beats v18c: moving 90 d -0.6% [-1.2, -0.2], 30 d -0.4% [-0.6, -0.1].** The season counts by the rule, in 3 of 4 windows; 2010-13 shows nothing.
- v18c against v14: 30 d -0.6% [-0.9, -0.2]; 90 d 123.7 -> 122.3, -1.1% [-1.9, -0.2]. So the larger part of the gain is a stronger map near the coast in every season, the smaller part is the season.
- Limits: windows seen before, small effects; median misses do not change. v18 stays the best model.

## v18 scored the paper's way, and frozen (paper/v2/s19_v18.py, 2026-12-23)
Same starts as paper v2 (30-day history known), paired with v14 and the same trees. No new rule; the windows had been seen.
| Moving bergs | v14 | v18 | v18 - v14, km | v18 - trees, km |
|---|---|---|---|---|
| 30 d (3503, 103 families) | 52.8 | 52.1 | -0.64 [-0.90, -0.39] | -1.0 [-2.3, +0.5] |
| 90 d (2904, 98 families) | 120.7 | 118.9 | -1.80 [-3.27, -0.38] | **-9.3 [-15.3, -2.0]** |
- The 90-day lead over the trees becomes clear with v18, but v18 was chosen on these same periods, so this is not independent evidence. By period, 90 d gain over v14: 1992-99 -4.2 [-6.6, -2.2]; the other three not clear alone (-0.5, -0.8, -2.3).
- Half v18, half trees against v18: 30 d -2.1 [-2.9, -1.3]; 90 d -1.8 [-5.3, +0.8], no longer clear.
- Slope shortfall 2010-26: East 5.0 -> 4.1 km per 10 d [0.0, 6.5], Weddell 2.2 -> 2.0 [0.7, 4.4]: mostly still there.
- Frozen with v14 in raw/frozen-2026-12-23 (rule in PREREG.md). Kit for a second radar judge, without the key: paper/v2/out/radar_kit_second_judge.zip.

## Paper v2 figures redrawn in one style (2026-12-23)
All nine figures now come from paper/v2/s19_fig_style.py: observed blue #1f77b4, control grey #7f7f7f, model orange #ff7f0e (matplotlib colours). No number or data changed: the drift map matches the old chart on all 289 cells. The five live charts became images. PDF and SVG copies are in paper/v2/out/style.

## Blind rebuild: terms and numbers chosen by script on data to 2019, scored once on 2020 - April 2026 (scripts/blind, 2026-12-23): FAILS its rule
Rule first (PREREG.md). One amendment after the first selection result (stuck limit in km, not %), before anything after 2019 was scored. The list of candidates came from people who had seen later scores; the choice among them was blind. Trees chosen on the same folds (300 rounds, 31 leaves, 20 per leaf, with ice).
**Kept:** depth contours (-7.0 / -12.5% moving energy at 30 / 90 d on the folds), their seasons (-2.1 / -2.3), shallow friction (-1.1 / -1.2), sea-ice drift (-1.2 / -1.8), seasonal strength of the coastal map as in v18 (-0.6 / -0.7), stop rules (-0.5 / -2.0), slow month (-0.4 / -1.0), stronger pushes offshore (-0.6 / -0.6), weaker across the slope (-0.4 / -0.7).
**Rejected:** speed classes (90 d +2.7), quadratic drag, clean days, drifter current in the map (one fold worse), coastal map with one all-year number, East seasons. v14 uses the first, third and fourth of these.
| Moving, energy km | n (families) | Blind | Analogues | Trees | Half/half | v14 |
|---|---|---|---|---|---|---|
| 30 d | 638 (50) | 54.1 | 55.7 | 54.4 | **51.7** | 54.3 |
| 90 d | 517 (48) | 124.0 | 127.8 | 123.6 | **117.4** | 125.7 |
| 30 d, families new since 2020 | 312 (26) | 47.1 | 50.8 | 48.4 | 45.6 | 49.7 |
| 90 d, families new since 2020 | 260 (23) | 98.1 | 111.5 | 110.0 | 98.3 | 112.5 |
- **Rule (analogues, both horizons): FAIL.** -1.6 [-4.8, +1.3] and -3.8 [-19.1, +12.3] km. Trees: tie (-0.3 [-3.2, +3.1], +0.4 [-11.5, +13.7]). v14: tie. Stays put: far better, -51 and -142 km.
- Half/half beats the blind model: 30 d by 2.4 [0.9, 4.4], 90 d by 6.6 [0.1, 13.6].
- New families (planned, secondary, several comparisons, so a clue only): 90 d against trees -12.0 [-23.3, -2.0], v14 -14.4 [-24.1, -5.9], analogues -13.4 [-26.9, +0.7]; 30 d against analogues -3.8 [-7.2, -0.5]. Known families: no better than anything (90 d 150.2 against trees 137.4, v14 139.1, analogues 144.2, none clear).
- After looking: A23a alone (69 of 517 starts) adds +6.6 km to the 90 d difference from the analogues. Not a reason to drop it.
- Leaks closed (ice climatology over all years, radar share from images to 2026): v14, which has both, does not score clearly better, so no sign that they flattered it much.
- May-Dec 2026, description: 28 d (68 starts, 13 families) blind 65.1, trees 69.6, v14 68.1, half/half 64.0, none clearly different; 91 d (46, 11) blind 254.4, trees 249.2, v14 249.4, v18 244.9, none clear.
- 2020-2026 is now used up for this question.

## Paper v3 (2026-12-23): minimal text, blind-selected model as the only headline model
- Figures: paper/v3/figs.py (five new multi-panel figures in paper/v3/out, png/pdf/svg). Tables: paper/v3/tables.py prints them from the result files.
- v14 is called the "development version" and moved to Supplement S8, v18 to one sentence there. The failed criterion of the blind test is in the abstract, 3.5 and 4.3.
- Not carried over from v2: the stopping-rate tables of v14, its coefficient tables, the share of simulated positions on land, and two references on observed drift and neural-network forecasts (Barbat & Mata 2022, Putatunda et al. 2025).
- The blind-selected model is frozen for the 2026-27 test: raw/frozen-2026-12-23-blind.
- Later edit (24 Dec): abstract, 3.5, 4.2 and 4.4 now lead with "an equation learned from tracks up to 2019 forecasts 2020-2026 about as well as trees"; the unclear lead over analogues stays in the abstract and 3.5. Analogue method described in 2.4 and credited to Lorenz 1969 (found in Crossref; paper itself not read). Citations are linked.
- Later edit (24 Dec, 2): introduction asks "what steers giant icebergs" and names what was tested, kept and left out. Fig 1 = all tracks + three; drift map moved to Fig 2a; Fig 5 has the error scores (c, d); new Table 6 lists every influence, its direct test and whether the equation kept it. "No gain" is the selection rule, not a significance test (drifter current: about 0.25% better, under the 0.3% limit).
- 2026-12-24: paper v3 section 2.3 now says the chances of stopping and leaving are measured from tracks up to 2019 and only the day is drawn at random; the old sentence lumped both rates together. Supplement S10 (Tables S16-S18) gives the rates, taken from the log of G_m_final_d90, and says the 0.45 / 0.65 factors are tuned, not physics.
- 2026-12-24: 2.3 shortened; new main Table 5 (days moving, stops, daily chances by depth; paper/v3/stop_counts.py reproduces the model's chances exactly: 1,541 stops, 205 icebergs, to 2019). Old Tables 5 and 6 are now 6 and 7.

## Blind model without the seabed push (paper/v3/seabed_off.py, 2026-12-24)
- Question: does the equation need the push along the depth contours to reproduce the routes? Rule in PREREG, passed, one try. The refit solves the same linear system without the 8 depth-contour numbers (first attempt by flags failed: the code needs the seasonal seabed terms to sort by season).
- 90 days, 260 moving starts from 41 families, start depth 500-3,500 m. Mean miss of the median end: 202 km with the push, 231 refitted without it, 262 switched off. Differences -29.3 km [-52.2, -12.5] and -59.5 [-90.8, -33.7]. Median progress along the real move 82% / 60% / 32%.
- What it means: the push mainly gives the SPEED along the edge. On the D28 map the medians without it mostly still head the same way, only less far, so the mockup idea (icebergs leave the edge without the push) was wrong. The drift map replaces part of the push after refitting, not all.
- Limits: 2020-2026 was already scored; shallow friction and stop rules still use depth; the median path hides the spread.

## Where icebergs get stuck, and does depth predict it later? (2026-12-24, paper v3 Figure 4)
- **Monthly chance of getting stuck, counted directly** (paper/v3/month_fate.py, month_bands.py; tracks to 2019): 45% [38, 55] under 400 m, 31% [28, 36] at 400-1,000 m, 13% [11, 16] at 1,000-2,000 m, 9% [8, 11] deeper. Compounding the daily chances gives far too much (95% instead of 71% under 200 m), so never quote monthly chances computed that way. Why they differ is open.
- **Test on 2020-2026** (risk_map.py, rule in PREREG first; PASS): 10,494 drifting days, 60 families. Expected 24.7% stuck within a month, observed 23.5%. AUC 0.668 [0.584, 0.727]; rotated seabed maps 0.44-0.58. Depth gives the right overall rate but only part of the place.
- **Deep-water stops** (exploratory, no rule): A82, stuck 384 days in "3,500 m", sat at Peter I Island, which the 50 km depth average hides. This does not explain most of them: 4 of 28 stops in >2,000 m have ground shallower than 600 m within about 20 km (4% of all positions there do), 6 of 28 shallower than 1,000 m (7%). Not tested for significance.

## The fit tested on its own simulated tracks, final blind model (scripts/blind/fake.py, 2026-12-24)
Retest or remove what rests on the development version (v14). 950 tracks of 120 days, starts 2000-2013, two sets.
| | Exact tracks | With frozen positions |
|---|---|---|
| Random pushes D | -9 / -11% | +16 / +17% |
| Drift map | -2 / -3% | +15 / +16% |
| Memory | +15 / +18% | -2 / -1% |
| Shallow friction | about half | about half or less |
- No number above 0.3 returns with the wrong sign in both sets (v14 had one). Some seasonal changes are badly recovered (one at 2.2 times its value). Shallow friction still returns at half its size: cause unknown.
- **Paper v3:** v14 removed (old S8, S9, its rows in S11, old Tables S12-S15); those numbers stay in this log only. 4.3 still says that later years had been seen, and now also that failed ideas were left out of the list. Table 6 removed; Figure 6a now groups kept and rejected. New Supplement S8 with direct tests (coastal ice, keel, tides, daily currents), old S16-S19 are now S13-S16. Air pressure dropped: tested only with wind as a stand-in.

## Why do icebergs lag the pack ice? (paper/v2/s4_lag.py, 2026-12-24)
| Cause | Result | Verdict |
|---|---|---|
| Seabed contact | Slope on ice 0.31 under 1000 m, 0.49 over 1000, 0.65 over 2000, 0.72 [0.64, 0.77] over 3000 | At most part of it; depth also goes with place and ice, not separated |
| Keel drag, GLORYS 108 m, 2010-2017 | 0.04 [-0.08, 0.36]; wrong years 0.23 and 0.26 | Not supported; wrong years do better, so the current data cannot test it under ice |
- The 0.57 over 3000 m of 2026-12-23 is the ratio to the buoys in another regression, not this slope.
- Open: real currents at keel depth under ice (moorings) or iceberg thickness. Larger icebergs lag more (Table S4), not yet separated from depth.

## The lag behind the pack ice shrinks with depth, at any iceberg size (paper/v2/s4_size_depth.py, 2026-12-24)
- Slope on ice 0.31 under 1000 m, 0.43 at 1000-3000 m, 0.72 over 3000 m. Holds for short and long icebergs, Weddell and elsewhere, ice cover 0.95+. In a joint fit depth raises the slope and length lowers it, both clear. **Rule passed.**
- In the Weddell Sea the rise is only beyond 3000 m (0.46, 0.44, 0.67). Not separated: distance from the coast. Cause unknown.

## What limits the final model's precision (paper/v3/limit.py, 2026-12-24)
| Moving starts 2020-26 | Skill 30 d, real / limit | Skill 90 d, real / limit |
|---|---|---|
| All | 48.6 / 54.1% | 53.4 / 62.2% |
| South of 60S | 51.7 / 52.9% | 58.5 / 60.6% |
| North of 60S (4 families) | 15.6 / 62.1% | -16.3 / 71.7% |
- Rule: not near the limit overall. South it is (split was descriptive); north the model fails, worse than no motion at 90 d. A23 alone holds 37% of the 90 d gap.
- 4.3 shortened to two paragraphs and now names the trials north of 60S (wide_or_know, local_map, regional_motion, daily_north; numbers in Supplement S8) as a question for future studies.

## Do simulated icebergs leave the slope too easily? (2026-12-24, paper/v3/leave_slope.py)
Final blind model, moving starts over 1,000-2,000 m, 2020-2026. The rule (more simulated icebergs end deeper than 2,000 m, both horizons) FAILS at 90 d. The wider pattern, not in the rule, is clear: they leave to both sides.
```
== 30 d: 156 starts, 34 families; no depth: obs 0, sim 0.000
deeper than 2,000 m      observed 0.15 simulated 0.26 diff +0.10 [+0.01, +0.16]
stays 1,000-2,000 m      observed 0.73 simulated 0.51 diff -0.22 [-0.30, -0.10]
shallower than 1,000 m   observed 0.12 simulated 0.23 diff +0.11 [+0.05, +0.17]
== 90 d: 125 starts, 27 families; no depth: obs 0, sim 0.000
deeper than 2,000 m      observed 0.27 simulated 0.36 diff +0.09 [-0.05, +0.19]
stays 1,000-2,000 m      observed 0.60 simulated 0.34 diff -0.26 [-0.37, -0.11]
shallower than 1,000 m   observed 0.13 simulated 0.30 diff +0.17 [+0.08, +0.24]
D28 step 9: simulated deeper/on slope/shallower [(0.49, 0.3466666666666667, 0.16333333333333333)] observed [1177.97202238]
```
The final model already has weaker random pushes across the slope (chosen on earlier years), and still leaves too easily. Repairing this before changed forecasts little (v16 0.0%; ea no clue). Any new fix needs new data: these years have been seen. No model was changed.

## Wall on the slope: FAILS (2026-12-24, paper/v3/wall.py)
Reweighting simulated end points so that the right share stays over 1,000-2,000 m does not improve the forecasts. Limit of the test: only end points were changed, not the paths, so a wall that also changes speed along the way was not tested.
```
30 d A: 274 of 1069 moving starts, 18 families; shares under/on/over: real here [0.15 0.68 0.16] learned [0.1  0.77 0.13] simulated [0.29 0.46 0.25]
   energy: wall +0.2% [-1.5, +2.4] | control -0.1% [-0.5, +0.1] | median miss 64 -> 66 km, mean 88 -> 88
30 d B: 186 of 727 moving starts, 12 families; shares under/on/over: real here [0.17 0.73 0.1 ] learned [0.11 0.74 0.16] simulated [0.29 0.45 0.26]
   energy: wall -0.2% [-2.8, +0.8] | control +0.3% [-0.2, +1.0] | median miss 80 -> 79 km, mean 93 -> 92
30 d C: 216 of 775 moving starts, 13 families; shares under/on/over: real here [0.05 0.81 0.15] learned [0.16 0.7  0.14] simulated [0.23 0.51 0.26]
   energy: wall +0.8% [+0.3, +2.0] | control -0.3% [-0.7, +0.2] | median miss 61 -> 60 km, mean 78 -> 79
30 d G: 156 of 638 moving starts, 34 families; shares under/on/over: real here [0.12 0.73 0.15] learned [0.12 0.74 0.14] simulated [0.23 0.51 0.26]
   energy: wall -1.1% [-2.8, +0.8] | control -0.7% [-2.4, +0.7] | median miss 63 -> 57 km, mean 81 -> 80
30 d POOLED ABC: wall +0.3% [-0.8, +1.4] | control -0.1% [-0.3, +0.1] | wall minus control +0.3% [-0.7, +1.4] | mean miss 86 -> 86
90 d A: 217 of 916 moving starts, 17 families; shares under/on/over: real here [0.16 0.58 0.27] learned [0.16 0.62 0.22] simulated [0.38 0.32 0.29]
   energy: wall +0.2% [-0.6, +1.2] | control -0.0% [-0.8, +1.1] | median miss 146 -> 146 km, mean 189 -> 189
90 d B: 179 of 669 moving starts, 11 families; shares under/on/over: real here [0.26 0.54 0.2 ] learned [0.12 0.63 0.25] simulated [0.36 0.3  0.34]
   energy: wall -1.5% [-3.9, +0.1] | control -0.2% [-0.6, +0.1] | median miss 175 -> 172 km, mean 219 -> 216
90 d C: 179 of 603 moving starts, 10 families; shares under/on/over: real here [0.07 0.7  0.23] learned [0.2  0.56 0.24] simulated [0.31 0.37 0.31]
   energy: wall -0.2% [-0.8, +0.3] | control -0.5% [-2.0, +1.4] | median miss 164 -> 170 km, mean 196 -> 197
90 d G: 125 of 517 moving starts, 27 families; shares under/on/over: real here [0.13 0.6  0.27] learned [0.16 0.6  0.24] simulated [0.3  0.34 0.36]
   energy: wall -1.6% [-4.9, +2.1] | control -1.2% [-4.2, +1.1] | median miss 136 -> 140 km, mean 177 -> 175
90 d POOLED ABC: wall -0.5% [-1.2, +0.4] | control -0.2% [-0.9, +0.5] | wall minus control -0.3% [-1.4, +0.9] | mean miss 201 -> 200
```
Exploratory, direction of the contour taken at the real end point: the miss lies mostly as below.
```
30 d ABC: n 676, median miss along 54 km, across 20 km; share of squared miss along 0.84
30 d G: n 156, median miss along 46 km, across 20 km; share of squared miss along 0.80
90 d ABC: n 575, median miss along 144 km, across 44 km; share of squared miss along 0.86
90 d G: n 125, median miss along 96 km, across 44 km; share of squared miss along 0.77
```

## Wall without the areas where icebergs leave the coast: FAILS (2026-12-24, paper/v3/wall_exits.py)
Exits: 150-90 W and the western Weddell Sea, 60-30 W (chosen from windows A+B+C). The exits do not hide a gain. Along the open coast 86-89% of the squared 90-day miss lies along the slope, in the exits 61-64%.
```
lon  -180..-150: ABC n   2 fam  2 end over 2,000 m real 1.00 sim 0.64 | 2020-26 n   4 real 0.75 
lon  -150..-120: ABC n  25 fam  6 end over 2,000 m real 0.64 sim 0.51 | 2020-26 n   6 real 0.83 EXIT
lon  -120.. -90: ABC n  31 fam  4 end over 2,000 m real 0.42 sim 0.41 | 2020-26 n   2 real 0.00 EXIT
lon   -90.. -60: ABC n   0 fam  0 end over 2,000 m real nan sim nan | 2020-26 n   3 real 1.00 
lon   -60.. -30: ABC n  72 fam 12 end over 2,000 m real 0.58 sim 0.50 | 2020-26 n  51 real 0.27 EXIT
lon   -30..   0: ABC n  65 fam  9 end over 2,000 m real 0.28 sim 0.30 | 2020-26 n  23 real 0.26 
lon     0..  30: ABC n  25 fam  7 end over 2,000 m real 0.04 sim 0.20 | 2020-26 n   8 real 0.12 
lon    30..  60: ABC n 131 fam  8 end over 2,000 m real 0.07 sim 0.20 | 2020-26 n  11 real 0.18 
lon    60..  90: ABC n 114 fam  9 end over 2,000 m real 0.27 sim 0.37 | 2020-26 n   8 real 0.00 
lon    90.. 120: ABC n  70 fam  5 end over 2,000 m real 0.03 sim 0.24 | 2020-26 n   2 real 0.00 
lon   120.. 150: ABC n  40 fam  5 end over 2,000 m real 0.05 sim 0.18 | 2020-26 n   7 real 0.00 
30 d coast ABC: n 510, median miss along 60, across 19 km; squared miss along 0.89
30 d coast G: n 80, median miss along 67, across 15 km; squared miss along 0.88
30 d exit ABC: n 166, median miss along 44, across 26 km; squared miss along 0.61
30 d exit G: n 76, median miss along 31, across 26 km; squared miss along 0.67
30 d wall, no exits, A: +0.6% [-0.5, +2.6] learned [0.13 0.78 0.09] real [0.16 0.72 0.12] sim [0.31 0.46 0.22]
30 d wall, no exits, B: +0.0% [-3.4, +1.4] learned [0.11 0.77 0.12] real [0.21 0.73 0.06] sim [0.33 0.44 0.23]
30 d wall, no exits, C: +1.3% [+0.6, +2.0] learned [0.18 0.72 0.1 ] real [0.06 0.83 0.12] sim [0.26 0.5  0.24]
30 d wall, no exits, G: -0.2% [-2.4, +2.7] learned [0.14 0.76 0.1 ] real [0.09 0.75 0.16] sim [0.25 0.52 0.22]
30 d wall, no exits, POOLED ABC: +0.6% [-0.3, +1.8]
90 d coast ABC: n 447, median miss along 162, across 44 km; squared miss along 0.89
90 d coast G: n 66, median miss along 104, across 35 km; squared miss along 0.86
90 d exit ABC: n 128, median miss along 90, across 43 km; squared miss along 0.61
90 d exit G: n 59, median miss along 93, across 53 km; squared miss along 0.64
90 d wall, no exits, A: -0.3% [-1.4, +1.1] learned [0.2  0.66 0.14] real [0.16 0.68 0.16] sim [0.42 0.34 0.24]
90 d wall, no exits, B: -1.9% [-5.0, +0.0] learned [0.12 0.71 0.17] real [0.32 0.58 0.1 ] sim [0.41 0.31 0.29]
90 d wall, no exits, C: +1.5% [+0.4, +2.1] learned [0.23 0.64 0.13] real [0.09 0.74 0.18] sim [0.35 0.38 0.27]
90 d wall, no exits, G: -0.0% [-3.7, +5.2] learned [0.19 0.67 0.15] real [0.14 0.64 0.23] sim [0.34 0.36 0.3 ]
90 d wall, no exits, POOLED ABC: -0.3% [-1.2, +1.0]
```

## Does the model know who leaves the slope? Mostly only where (2026-12-24, paper/v3/who_leaves.py)
```
A+B+C | all slope starts: n 575, left 136 (0.24), model says 0.31 | AUC model 0.80 [+0.73, +0.86] table 0.76 [+0.66, +0.83] | Brier model 0.147 table 0.147 constant 0.182; model-table +0.000 [-0.33, +0.16]/10
    chance given by the model: 0.0-0.2: n 165 left 0.04, 0.2-0.4: n 243 left 0.21, 0.4-0.6: n 138 left 0.38, 0.6-1.0: n 29 left 0.93
    AUC of start features: depth_at_start 0.58 [+0.55, +0.64], speed_30d 0.38 [+0.34, +0.47], towards_deep_30d 0.48 [+0.43, +0.52], depth_gain_30d 0.49 [+0.43, +0.54], autumn_winter 0.41 [+0.35, +0.48]
A+B+C | exit sectors: n 128, left 71 (0.55), model says 0.48 | AUC model 0.76 [+0.63, +0.85] table 0.43 [+0.28, +0.58] | Brier model 0.207 table 0.266 constant 0.351; model-table -0.059 [-0.91, -0.28]/10
    chance given by the model: 0.0-0.2: n 2 left 0.00, 0.2-0.4: n 36 left 0.33, 0.4-0.6: n 63 left 0.54, 0.6-1.0: n 27 left 0.93
    AUC of start features: depth_at_start 0.64 [+0.54, +0.76], speed_30d 0.57 [+0.46, +0.68], towards_deep_30d 0.50 [+0.41, +0.59], depth_gain_30d 0.47 [+0.36, +0.60], autumn_winter 0.50 [+0.41, +0.61]
A+B+C | other sectors: n 447, left 65 (0.15), model says 0.27 | AUC model 0.71 [+0.63, +0.83] table 0.69 [+0.55, +0.80] | Brier model 0.130 table 0.113 constant 0.133; model-table +0.017 [-0.05, +0.28]/10
    chance given by the model: 0.0-0.2: n 163 left 0.04, 0.2-0.4: n 207 left 0.19, 0.4-0.6: n 75 left 0.24, 0.6-1.0: n 2 left 1.00
    AUC of start features: depth_at_start 0.55 [+0.50, +0.65], speed_30d 0.40 [+0.35, +0.46], towards_deep_30d 0.47 [+0.38, +0.53], depth_gain_30d 0.51 [+0.39, +0.57], autumn_winter 0.34 [+0.28, +0.43]
2020-26 | all slope starts: n 125, left 34 (0.27), model says 0.36 | AUC model 0.68 [+0.56, +0.81] table 0.64 [+0.50, +0.79] | Brier model 0.192 table 0.212 constant 0.199; model-table -0.020 [-0.73, +0.33]/10
    chance given by the model: 0.0-0.2: n 22 left 0.09, 0.2-0.4: n 52 left 0.23, 0.4-0.6: n 42 left 0.38, 0.6-1.0: n 9 left 0.44
    AUC of start features: depth_at_start 0.58 [+0.45, +0.71], speed_30d 0.44 [+0.29, +0.58], towards_deep_30d 0.46 [+0.35, +0.57], depth_gain_30d 0.46 [+0.32, +0.63], autumn_winter 0.60 [+0.50, +0.69]
2020-26 | exit sectors: n 59, left 19 (0.32), model says 0.44 | AUC model 0.69 [+0.43, +0.90] table 0.64 [+0.50, +0.81] | Brier model 0.213 table 0.269 constant 0.226; model-table -0.056 [-1.31, +0.54]/10
    chance given by the model: 0.0-0.2: n 8 left 0.00, 0.2-0.4: n 17 left 0.35, 0.4-0.6: n 26 left 0.35, 0.6-1.0: n 8 left 0.50
    AUC of start features: depth_at_start 0.59 [+0.43, +0.73], speed_30d 0.62 [+0.44, +0.74], towards_deep_30d 0.49 [+0.28, +0.69], depth_gain_30d 0.41 [+0.24, +0.67], autumn_winter 0.63 [+0.46, +0.78]
2020-26 | other sectors: n 66, left 15 (0.23), model says 0.30 | AUC model 0.67 [+0.45, +0.83] table 0.69 [+0.47, +0.90] | Brier model 0.173 table 0.160 constant 0.176; model-table +0.013 [-0.24, +0.38]/10
    chance given by the model: 0.0-0.2: n 14 left 0.14, 0.2-0.4: n 35 left 0.17, 0.4-0.6: n 16 left 0.44, 0.6-1.0: n 1 left 0.00
    AUC of start features: depth_at_start 0.58 [+0.40, +0.78], speed_30d 0.28 [+0.11, +0.47], towards_deep_30d 0.41 [+0.29, +0.57], depth_gain_30d 0.50 [+0.31, +0.71], autumn_winter 0.56 [+0.38, +0.71]
```

## How far ahead does the final model work? D32 for years, all icebergs to 1 year (2026-12-24, paper/v3/long_run.py, oracle_leave.py)
D32 is a hand-picked good case; the ALL lines are the result. The model was tuned for 90 days. The median line in out/d32_long_mockup.png crosses land (point-by-point median of a curved band): not for the paper.
```
90 d, 90% of simulations within 261.0 km of their median | miss 50 km, from start 253 km, inside
180 d, 90% of simulations within 519.0 km of their median | miss 60 km, from start 730 km, inside
270 d, 90% of simulations within 774.0 km of their median | no position
360 d, 90% of simulations within 1106.0 km of their median | miss 848 km, from start 732 km, inside
450 d, 90% of simulations within 1353.0 km of their median | miss 1016 km, from start 874 km, inside
540 d, 90% of simulations within 1586.0 km of their median | miss 1193 km, from start 1094 km, inside
630 d, 90% of simulations within 2307.0 km of their median | no position
730 d, 90% of simulations within 2644.0 km of their median | miss 1114 km, from start 2461 km, inside
810 d, 90% of simulations within 2632.0 km of their median | miss 747 km, from start 2894 km, inside
910 d, 90% of simulations within 2659.0 km of their median | miss 39 km, from start 3172 km, inside
1000 d, 90% of simulations within 2593.0 km of their median | miss 210 km, from start 3472 km, inside
1100 d, 90% of simulations within 2593.0 km of their median | miss 554 km, from start 3872 km, inside
1200 d, 90% of simulations within 2586.0 km of their median | miss 945 km, from start 4259 km, inside
1250 d, 90% of simulations within 2526.0 km of their median | miss 1014 km, from start 4346 km, inside
ALL 90 d: n 311 families 52 | median miss 81 [50, 105], no motion 125 km | mean 137 vs 220 | ratio of medians 0.65 [0.49, 1.08] | inside 90% area 86% | direction within 45 deg 81% of 199
ALL 180 d: n 321 families 53 | median miss 166 [126, 200], no motion 239 km | mean 239 vs 370 | ratio of medians 0.69 [0.45, 1.13] | inside 90% area 82% | direction within 45 deg 86% of 228
ALL 270 d: n 306 families 51 | median miss 254 [201, 322], no motion 451 km | mean 381 vs 557 | ratio of medians 0.56 [0.41, 0.98] | inside 90% area 78% | direction within 45 deg 87% of 231
ALL 365 d: n 576 families 58 | median miss 365 [304, 409], no motion 673 km | mean 493 vs 753 | ratio of medians 0.54 [0.42, 0.91] | inside 90% area 79% | direction within 45 deg 90% of 451
```
Ceiling if the depth class at the end (under 1,000 / 1,000-2,000 / over 2,000 m) were known (not a forecast):
```
30 d A+B+C: n 676, energy if the depth class were known -4.4% [-6.1, -2.1] | median miss 67 -> 61 km, mean 86 -> 83
30 d 2020-26: n 156, energy if the depth class were known -9.3% [-13.6, -5.5] | median miss 63 -> 55 km, mean 81 -> 74
90 d A+B+C: n 575, energy if the depth class were known -2.7% [-6.3, -0.1] | median miss 160 -> 154 km, mean 201 -> 198
90 d 2020-26: n 125, energy if the depth class were known -14.2% [-22.7, -7.1] | median miss 136 -> 107 km, mean 177 -> 148
```
The 90, 180 and 270 day lines cover only starts that also have a position 365 days later, so 81 km at 90 days is not comparable with the 128 km of the full blind test (517 starts).

**CORRECTION (same day): the ALL lines above are wrong for "moving" icebergs.** The flag gpast is False when no position exists 30 days earlier, so stuck icebergs at the start of a track were counted as moving. With the strict filter (a known move of 15 km or more in the past 30 days):
```
ALL 90 d: n 196 families 34 | median miss 107 [88, 125], no motion 191 km | mean 170 vs 258 | ratio of medians 0.56 [0.4, 0.7] | inside 90% area 80% | direction within 45 deg 82% of 160
ALL 180 d: n 205 families 32 | median miss 191 [157, 249], no motion 354 km | mean 280 vs 443 | ratio of medians 0.54 [0.32, 0.72] | inside 90% area 77% | direction within 45 deg 86% of 181
ALL 270 d: n 192 families 33 | median miss 322 [247, 449], no motion 582 km | mean 452 vs 643 | ratio of medians 0.55 [0.38, 0.77] | inside 90% area 72% | direction within 45 deg 88% of 176
ALL 365 d: n 358 families 38 | median miss 383 [320, 432], no motion 813 km | mean 526 vs 880 | ratio of medians 0.47 [0.37, 0.59] | inside 90% area 75% | direction within 45 deg 92% of 336
one forecast a year per iceberg (fig_all_year.py, out/all_icebergs_1year.pdf): forecasts 81 icebergs 48 median miss 412.0 median moved 760.0
pages 7 inside 62 of 81
```

**Up to 3 years without correction (2026-12-24, fig_all_year.py, fig_all_3years.py, fig_long_journeys.py).** One start a year per iceberg, moving starts only. Figures: out/all_icebergs_1year.pdf (81 maps), all_icebergs_3years.pdf (36), long_journeys.pdf (18). The middle track is the simulated track with the smallest mean distance to the others.
WARNING on long_journeys.pdf: it keeps only journeys where the iceberg AND the middle track went 1,000 km or more. 20 of 42 real long journeys are left out because the middle track stayed near the start, so this set shows routes, not skill. Skill = the 365 / 730 / 1095 d lines.
```
forecasts 81 icebergs 48 median miss 412.0 median moved 760.0
365 d: n 81 families 38 | median miss 416 [301.0, 461.0] no motion 760 | ratio 0.55 [0.37, 0.65] | mean 508 vs 869 | inside 75%
730 d: n 33 families 21 | median miss 750 [563.0, 965.0] no motion 1239 | ratio 0.61 [0.32, 0.98] | mean 782 vs 1541 | inside 79%
1095 d: n 16 families 12 | median miss 1289 [1027.0, 1779.0] no motion 1650 | ratio 0.78 [0.5, 1.1] | mean 1380 vs 1867 | inside 81%
journeys of 1,000 km or more: 42 | middle track stayed within 1,000 km: 20 ['A23A Aug 2020', 'A74A Apr 2022', 'A76C Dec 2022', 'A23A Aug 2021', 'A63 Sep 2020', 'B46 Jun 2020', 'A81 May 2023', 'D28 Mar 2022', 'D30A Nov 2021', 'B50 May 2020', 'A74A Apr 2021', 'A78 Sep 2021', 'A74A May 2024', 'B22G Oct 2024', 'D33B Jan 2025', 'B47 May 2024', 'A76A Aug 2021', 'B22F Sep 2024', 'B50 Aug 2021', 'D27 Nov 2020']
maps 18 | all journeys: median miss 1017.0 moved 1653.0 | drawn: miss 825.0 moved 2259.0
B15AB Mar 2023 1095 d moved 4423.0 miss 1507.0 depth at the end 3005.0
D28 Jan 2020 1095 d moved 4202.0 miss 945.0 depth at the end 1335.0
D32 Apr 2024 730 d moved 3908.0 miss 1151.0 depth at the end 3919.0
B39 Jun 2020 1095 d moved 3665.0 miss 674.0 depth at the end 477.0
D29B Aug 2021 730 d moved 2978.0 miss 1336.0 depth at the end 1034.0
D33A Dec 2023 730 d moved 2597.0 miss 992.0 depth at the end 571.0
D30B Aug 2021 1095 d moved 2448.0 miss 1731.0 depth at the end 1260.0
A23A Sep 2022 1095 d moved 2398.0 miss 2042.0 depth at the end 2304.0
D20A Dec 2021 365 d moved 2280.0 miss 516.0 depth at the end 1580.0
D33B Nov 2023 730 d moved 2238.0 miss 606.0 depth at the end 3358.0
D29A Jul 2021 730 d moved 2176.0 miss 638.0 depth at the end 4524.0
B09I Jul 2020 730 d moved 2048.0 miss 861.0 depth at the end 4560.0
D31 Mar 2022 365 d moved 1819.0 miss 488.0 depth at the end 2426.0
D27 Jan 2022 365 d moved 1746.0 miss 259.0 depth at the end 1497.0
A77 Sep 2021 1095 d moved 1541.0 miss 2685.0 depth at the end 379.0
A68A Apr 2020 365 d moved 1427.0 miss 788.0 depth at the end 2884.0
A76C Dec 2023 730 d moved 1239.0 miss 578.0 depth at the end 2513.0
D29C Nov 2021 365 d moved 1156.0 miss 248.0 depth at the end 3471.0
pages 3 inside 17 of 18
```

**From release to the end of the data, one release per iceberg, never corrected (2026-12-24, fig_to_the_end.py, out/to_the_end.pdf, 43 maps).** In half of the real long journeys (22 of 43) the middle track stayed within 1,000 km of the release; those maps come last in the PDF. The 90% areas hold only 54% at the end.
```
ALL releases 59, families 47, median length 2.4 yr (max 6.2) | at the last position: median miss 1027 [845.0, 1240.0], no motion 1734 | ratio 0.59 [0.44, 0.85] | mean 1144 vs 1769 | inside 54%
real journeys of 1,000 km or more: 43 | model also left: 21 | model kept it near the release: 22
ok D28/ascat Jan 2020-Aug 2023 3.6 yr reach 4995 end 4995 miss middle 2039 inside depth at the end 1438
ok B15ab/ascat Sep 2021-Mar 2026 4.5 yr reach 4852 end 4825 miss middle 2583 OUTSIDE depth at the end 2602
ok D32/ascat Nov 2022-Apr 2026 3.4 yr reach 4363 end 4347 miss middle 1110 inside depth at the end 3919
ok B39/ascat Apr 2020-Aug 2023 3.4 yr reach 3828 end 3806 miss middle 441 inside depth at the end 423
ok D20a/ascat Sep 2021-Aug 2023 1.9 yr reach 3441 end 3419 miss middle 1271 inside depth at the end 2917
ok D29b/ascat Jul 2021-Aug 2023 2.1 yr reach 3154 end 3154 miss middle 1044 inside depth at the end 1140
ok D30b/ascat Jul 2021-Apr 2026 4.8 yr reach 2932 end 2833 miss middle 2841 OUTSIDE depth at the end 1308
ok D30a/ascat Jul 2021-Aug 2023 2.1 yr reach 2793 end 2734 miss middle 1105 inside depth at the end 874
ok D33a/ascat Nov 2023-Apr 2026 2.5 yr reach 2770 end 2766 miss middle 1102 inside depth at the end 479
ok D35/ascat Feb 2024-Apr 2026 2.2 yr reach 2704 end 2704 miss middle 1278 inside depth at the end 3787
ok D29a/ascat Jul 2021-Aug 2023 2.1 yr reach 2702 end 2277 miss middle 1219 inside depth at the end 3660
ok D29c/ascat Jul 2021-Aug 2023 2.1 yr reach 2639 end 2510 miss middle 605 OUTSIDE depth at the end 1942
ok D33b/ascat Nov 2023-Apr 2026 2.5 yr reach 2581 end 2581 miss middle 1323 inside depth at the end 2326
ok C18b/ascat Nov 2020-Apr 2026 5.5 yr reach 2389 end 2389 miss middle 490 inside depth at the end 670
ok D31/ascat Feb 2022-Aug 2023 1.4 yr reach 2185 end 2173 miss middle 647 inside depth at the end 3172
ok A77/ascat Sep 2021-Oct 2025 4.1 yr reach 2177 end 2092 miss middle 2130 OUTSIDE depth at the end 3428
ok B09i/ascat Jun 2020-Aug 2022 2.2 yr reach 2052 end 1826 miss middle 1930 inside depth at the end 4596
ok A78/ascat Sep 2021-Aug 2023 1.9 yr reach 1878 end 1734 miss middle 356 inside depth at the end 4461
ok A68a/ascat Jan 2020-Apr 2021 1.3 yr reach 1854 end 1827 miss middle 393 inside depth at the end 2723
ok B47/ascat Jan 2020-Nov 2025 5.9 yr reach 1781 end 1727 miss middle 1295 OUTSIDE depth at the end 3503
ok A63/ascat Aug 2020-Dec 2021 1.3 yr reach 1325 end 1243 miss middle 311 inside depth at the end 2422
MODEL STAYED D27/ascat Jun 2020-Aug 2023 3.2 yr reach 3816 end 3795 miss middle 3791 inside depth at the end 1466
MODEL STAYED A23a/ascat Aug 2020-Mar 2026 5.6 yr reach 3252 end 3197 miss middle 2954 OUTSIDE depth at the end 4393
MODEL STAYED A76a/ascat Jun 2021-Aug 2023 2.1 yr reach 2852 end 2852 miss middle 2647 OUTSIDE depth at the end 4055
MODEL STAYED A74a/ascat Apr 2021-Apr 2026 5.0 yr reach 2509 end 1965 miss middle 2004 OUTSIDE depth at the end 4418
MODEL STAYED B22a/ascat Jan 2020-Apr 2026 6.2 yr reach 2228 end 2228 miss middle 2107 OUTSIDE depth at the end 2669
MODEL STAYED D21b/ascat Jan 2020-May 2021 1.3 yr reach 2175 end 2175 miss middle 2115 OUTSIDE depth at the end 3759
MODEL STAYED B50/ascat May 2020-Sep 2022 2.3 yr reach 2060 end 2045 miss middle 2017 OUTSIDE depth at the end 2842
MODEL STAYED B22f/ascat Sep 2024-Apr 2026 1.6 yr reach 2007 end 1997 miss middle 1938 OUTSIDE depth at the end 3373
MODEL STAYED A76c/ascat Jun 2021-Apr 2026 4.8 yr reach 1995 end 1995 miss middle 1737 OUTSIDE depth at the end 2434
MODEL STAYED B46/ascat Jun 2020-Aug 2023 3.2 yr reach 1974 end 1907 miss middle 1802 OUTSIDE depth at the end 4060
MODEL STAYED C33/ascat Feb 2020-Apr 2026 6.2 yr reach 1960 end 1945 miss middle 973 inside depth at the end 315
MODEL STAYED A81/ascat Feb 2023-Apr 2026 3.2 yr reach 1631 end 1592 miss middle 1326 inside depth at the end 382
MODEL STAYED A70/ascat Feb 2021-Jul 2023 2.4 yr reach 1475 end 1423 miss middle 1317 OUTSIDE depth at the end 2404
MODEL STAYED B42/ascat Feb 2020-Nov 2022 2.7 yr reach 1401 end 1361 miss middle 1666 OUTSIDE depth at the end 4446
MODEL STAYED B22g/ascat Sep 2024-Apr 2026 1.6 yr reach 1355 end 1354 miss middle 1319 OUTSIDE depth at the end 3906
MODEL STAYED A83/ascat Aug 2024-Apr 2026 1.7 yr reach 1325 end 1325 miss middle 1315 OUTSIDE depth at the end 2669
MODEL STAYED A64/ascat Jan 2020-Dec 2022 2.9 yr reach 1289 end 1289 miss middle 1287 OUTSIDE depth at the end 3236
MODEL STAYED A80a/ascat Jan 2023-Sep 2025 2.7 yr reach 1232 end 1215 miss middle 1200 OUTSIDE depth at the end 989
MODEL STAYED A69a/ascat Aug 2020-Jan 2023 2.4 yr reach 1169 end 1169 miss middle 1163 OUTSIDE depth at the end 3103
MODEL STAYED A69b/ascat Aug 2020-Sep 2022 2.1 yr reach 1167 end 1164 miss middle 1142 OUTSIDE depth at the end 3700
MODEL STAYED C39/ascat Jan 2023-Apr 2026 3.3 yr reach 1128 end 1128 miss middle 534 inside depth at the end 418
MODEL STAYED A85/ascat Mar 2025-Apr 2026 1.1 yr reach 1010 end 988 miss middle 948 inside depth at the end 556
pages 8 inside 21 of 43
```

## Why do icebergs leave the slope, and do trees know better? (2026-12-24, paper/v3/why_leave.py)
```
ALL YEARS to 2019: n 1339 families 51 left 0.20 | constant 0.1601 | place alone Brier 0.1411 AUC 0.72
  + shape            Brier +0.0011 [-0.0029, +0.0066] - AUC 0.72
  + motion           Brier -0.0037 [-0.0081, +0.0017] - AUC 0.75
  + season           Brier -0.0009 [-0.0051, +0.0039] - AUC 0.75
  + ice_cover        Brier +0.0016 [-0.0010, +0.0057] - AUC 0.72
  + length           Brier +0.0033 [-0.0006, +0.0091] - AUC 0.71
  + all start variables Brier +0.0006 [-0.0057, +0.0087] AUC 0.73
      steepness                          left in lowest / middle / highest third: 0.24 / 0.18 / 0.18  (cuts [15.61, 18.65])
      bend: coast turns away ahead       left in lowest / middle / highest third: 0.18 / 0.16 / 0.26  (cuts [-3.36, 13.26])
      past 30 d speed towards deep       left in lowest / middle / highest third: 0.20 / 0.17 / 0.23  (cuts [-0.27, 0.76])
      past 30 d speed along, west        left in lowest / middle / highest third: 0.27 / 0.22 / 0.12  (cuts [2.61, 6.2])
      next 90 d ice drift towards deep   left in lowest / middle / highest third: 0.13 / 0.20 / 0.27  (cuts [0.06, 1.16])
      same, wrong year                   left in lowest / middle / highest third: 0.24 / 0.15 / 0.19  (cuts [-0.02, 1.14])
      next 90 d wind towards deep        left in lowest / middle / highest third: 0.17 / 0.23 / 0.20  (cuts [0.96, 2.2])
      same, wrong year                   left in lowest / middle / highest third: 0.24 / 0.20 / 0.16  (cuts [0.84, 2.2])

YEARS WITH ICE AND WIND DATA: n 891 families 42 left 0.19 | constant 0.1530 | place alone Brier 0.1468 AUC 0.65
  + shape            Brier -0.0020 [-0.0104, +0.0088] - AUC 0.68
  + motion           Brier -0.0066 [-0.0124, +0.0017] - AUC 0.70
  + season           Brier -0.0037 [-0.0088, +0.0034] - AUC 0.69
  + ice_cover        Brier -0.0036 [-0.0076, +0.0017] - AUC 0.67
  + length           Brier +0.0061 [+0.0007, +0.0154] worse AUC 0.61
  + ice_drift_past   Brier -0.0079 [-0.0177, -0.0001] MATTERS AUC 0.70
  + wind_past        Brier -0.0050 [-0.0112, +0.0023] - AUC 0.68
  + ice_drift_next   Brier -0.0152 [-0.0252, -0.0037] MATTERS AUC 0.72
  + ice_drift_wrong  Brier -0.0027 [-0.0085, +0.0038] - AUC 0.68
  + wind_next        Brier -0.0102 [-0.0200, +0.0058] - AUC 0.71
  + wind_wrong       Brier -0.0004 [-0.0064, +0.0036] - AUC 0.66
  + all start variables Brier -0.0014 [-0.0103, +0.0144] AUC 0.68
      steepness                          left in lowest / middle / highest third: 0.19 / 0.18 / 0.20  (cuts [15.37, 18.57])
      bend: coast turns away ahead       left in lowest / middle / highest third: 0.18 / 0.16 / 0.23  (cuts [-7.01, 10.27])
      past 30 d speed towards deep       left in lowest / middle / highest third: 0.17 / 0.19 / 0.21  (cuts [-0.3, 0.82])
      past 30 d speed along, west        left in lowest / middle / highest third: 0.28 / 0.17 / 0.12  (cuts [2.95, 6.72])
      next 90 d ice drift towards deep   left in lowest / middle / highest third: 0.09 / 0.20 / 0.28  (cuts [0.02, 1.06])
      same, wrong year                   left in lowest / middle / highest third: 0.23 / 0.15 / 0.19  (cuts [-0.07, 1.01])
      next 90 d wind towards deep        left in lowest / middle / highest third: 0.16 / 0.22 / 0.19  (cuts [0.93, 2.06])
      same, wrong year                   left in lowest / middle / highest third: 0.22 / 0.19 / 0.16  (cuts [0.8, 2.04])

QUESTION 2: who leaves, 2020 - April 2026
n 125 families 27 left 0.27
  equation                           says 0.36 Brier 0.192 minus equation +0.000 [+0.000, +0.000] AUC 0.68
  classifier, all start variables    says 0.30 Brier 0.176 minus equation -0.016 [-0.050, +0.013] AUC 0.70
  classifier, place only             says 0.32 Brier 0.186 minus equation -0.006 [-0.040, +0.026] AUC 0.67
  boosted-tree forecasts             says 0.45 Brier 0.210 minus equation +0.018 [-0.025, +0.051] AUC 0.71
  mean of equation and classifier    says 0.33 Brier 0.179 minus equation -0.013 [-0.031, +0.001] AUC 0.71

QUESTION 3: forecasts by where they start, 2020 - April 2026 (negative = trees better)
30 d coast, under 1,000 m                       n 300 fam 47 | energy trees vs equation -4.1% [-11.3, +1.6] | median miss equation 38 trees 40 no motion 50 km | mean 51 vs 49
30 d slope, 1,000-2,000 m                       n 156 fam 34 | energy trees vs equation +5.8% [-8.5, +20.8] | median miss equation 63 trees 60 no motion 123 km | mean 81 vs 84
30 d open water south of 60 S                   n 140 fam 23 | energy trees vs equation -0.9% [-12.4, +7.7] | median miss equation 82 trees 78 no motion 124 km | mean 93 vs 91
30 d open water north of 60 S                   n  42 fam  4 | energy trees vs equation +4.3% [-34.9, +11.4] | median miss equation 148 trees 160 no motion 87 km | mean 160 vs 163
30 d open water, all                            n 182 fam 24 | energy trees vs equation +0.8% [-9.6, +8.3] | median miss equation 91 trees 89 no motion 121 km | mean 109 vs 108
30 d (by outcome) slope or coast -> open water  n  29 fam 18 | energy trees vs equation +3.0% [-19.6, +22.3] | median miss equation 121 trees 113 no motion 182 km | mean 137 vs 137
90 d coast, under 1,000 m                       n 244 fam 42 | energy trees vs equation +4.4% [-3.6, +14.7] | median miss equation 90 trees 96 no motion 136 km | mean 124 vs 127
90 d slope, 1,000-2,000 m                       n 125 fam 27 | energy trees vs equation +6.1% [-10.8, +22.0] | median miss equation 138 trees 165 no motion 347 km | mean 177 vs 185
90 d open water south of 60 S                   n 118 fam 23 | energy trees vs equation +2.2% [-8.4, +14.0] | median miss equation 166 trees 175 no motion 322 km | mean 192 vs 198
90 d open water north of 60 S                   n  30 fam  4 | energy trees vs equation -23.7% [-33.6, +40.7] | median miss equation 535 trees 350 no motion 244 km | mean 477 vs 367
90 d open water, all                            n 148 fam 24 | energy trees vs equation -7.8% [-25.3, +9.9] | median miss equation 194 trees 201 no motion 307 km | mean 250 vs 233
90 d (by outcome) slope or coast -> open water  n  50 fam 22 | energy trees vs equation +10.0% [-9.6, +32.5] | median miss equation 242 trees 213 no motion 392 km | mean 236 vs 252
```
Repeat with the ice 100-250 km away from the start only (the cells at the iceberg can carry its own motion):
```
YEARS WITH ICE AND WIND DATA: n 1011 families 49 left 0.21 | constant 0.1663 | place alone Brier 0.1531 AUC 0.69
  + shape            Brier -0.0018 [-0.0115, +0.0080] - AUC 0.71
  + motion           Brier -0.0033 [-0.0069, +0.0041] - AUC 0.71
  + season           Brier -0.0038 [-0.0076, +0.0019] - AUC 0.72
  + ice_cover        Brier +0.0011 [-0.0032, +0.0092] - AUC 0.69
  + length           Brier +0.0047 [+0.0010, +0.0100] worse AUC 0.66
  + ice_drift_past   Brier -0.0010 [-0.0061, +0.0064] - AUC 0.71
  + wind_past        Brier +0.0016 [-0.0041, +0.0072] - AUC 0.69
  + ice_drift_next   Brier -0.0199 [-0.0272, -0.0093] MATTERS AUC 0.76
  + ice_drift_wrong  Brier -0.0022 [-0.0075, +0.0031] - AUC 0.70
  + wind_next        Brier -0.0106 [-0.0183, +0.0007] - AUC 0.74
  + wind_wrong       Brier -0.0014 [-0.0063, +0.0027] - AUC 0.70
  + all start variables Brier +0.0008 [-0.0076, +0.0137] AUC 0.71
      steepness                          left in lowest / middle / highest third: 0.22 / 0.20 / 0.21  (cuts [15.37, 18.64])
      bend: coast turns away ahead       left in lowest / middle / highest third: 0.18 / 0.18 / 0.28  (cuts [-5.93, 11.43])
      past 30 d speed towards deep       left in lowest / middle / highest third: 0.21 / 0.19 / 0.24  (cuts [-0.29, 0.83])
      past 30 d speed along, west        left in lowest / middle / highest third: 0.30 / 0.21 / 0.12  (cuts [2.87, 6.57])
      next 90 d ice drift towards deep   left in lowest / middle / highest third: 0.14 / 0.21 / 0.28  (cuts [0.24, 1.46])
      same, wrong year                   left in lowest / middle / highest third: 0.25 / 0.17 / 0.21  (cuts [0.15, 1.42])
      next 90 d wind towards deep        left in lowest / middle / highest third: 0.19 / 0.24 / 0.20  (cuts [0.95, 2.12])
      same, wrong year                   left in lowest / middle / highest third: 0.25 / 0.22 / 0.17  (cuts [0.81, 2.09])
```

**By region, 2020 - April 2026, left the slope in 90 days (fig_leave_where.py, out/leave_where_mockup.png; descriptive, small groups):** real / SFI / classifier / tree forecasts, %. Weddell west (51 starts, 11 families) 27 / 42 / 39 / 51; Weddell east (23, 11) 26 / 36 / 31 / 49; East Antarctica 0-60 E (19, 7) 16 / 23 / 14 / 34; 60-180 E (17, 7) 0 / 23 / 10 / 37; Ross and Amundsen (15, 5) 73 / 49 / 40 / 43. The trees drawn are the classifier trained for this question, not the paper's tree forecasts.

## Real tracks of icebergs from the Filchner-Ronne Ice Shelf (2026-12-24, paper/v3/fig_ronne.py, out/ronne_tracks.png; descriptive)
Selection: first recorded position at 62-34 W, south of 74.5 S, under 1,000 m, and moved 100 km or more. Leaving = over 2,000 m and still there at 80% of the positions of the next 60 days. 21 icebergs: 12 left at the tip of the Peninsula (60.5-63.6 S, 51-54 W), 2 early in front of the shelf (A22B, A23B), B15Y first counted at 55.6 S after a gap, 6 not while tracked. A23 to A76 include pieces of the same parent, so fewer than 21 independent cases. Idea, not tested: icebergs from Ronne hold the slope to the tip, those arriving from the east leave earlier.
```
21 icebergs; left the slope: 15
A22A 1994 2007 3473 52W 60.6S Jul 2006
A22B 1994 2000 2764 43W 72.7S Apr 1998
A23A 1992 2026 3380 53W 62.1S Dec 2023
A23B 1992 1999 1827 39W 73.4S Oct 1997
A27 1996 2009 241 never
A34A 2000 2005 3609 52W 60.5S May 2004
A35A 1998 2000 1254 never
A38A 1998 2004 3146 52W 60.5S Apr 2003
A38B 1998 2004 2792 52W 60.6S May 2003
A43A 2000 2005 3088 52W 60.5S May 2004
A43B 2000 2004 2800 52W 60.6S Aug 2002
A43C 2000 2004 2891 52W 62.5S Dec 2001
A56 2008 2016 3317 54W 60.5S Aug 2015
A57 2008 2015 733 never
A63 2012 2021 1753 51W 63.6S Oct 2021
A74B 2022 2023 741 never
A76A 2021 2023 2875 52W 60.6S Sep 2022
A76B 2021 2023 1067 never
A76C 2021 2026 2094 51W 63.0S Apr 2025
A85 2025 2026 1123 never
B15Y 2013 2016 2531 44W 55.6S Jul 2016
```

## Where do Weddell Sea icebergs leave the slope? By origin (2026-12-24, paper/v3/fig_weddell.py train|test, origin.py)
Maps out/weddell_train.png (77 icebergs, to 2019) and out/weddell_test.png (42, 2020-26). Leavers south of 66 S / at the tip: test, from the east 14 / 1, first seen in the Weddell Sea (Larsen, Ronne, Filchner, Brunt) 1 / 10; training 21 / 5 and 4 / 25 (families once 10 / 3 and 3 / 13, Fisher p 0.0025): the rule written before looking at the training years HOLDS. Partly geometry: those from the east ride the slope itself, those from the shelf the shallow coast. Leaving can be temporary.
Does origin help beyond place?
```
columns ['berg', 'family', 'sensor', 'day', 'lat', 'lon', 'length', 'x', 'y', 'seg', 'fresh', 'past30']
starts without a match: 0
to 2019, 68W-0: n 307 families 25 left 0.41 | place Brier 0.2285 AUC 0.65 | + origin +0.0034 [+0.0008, +0.0065] AUC 0.64 | NO CLEAR HELP
to 2019  south of 66 S, 62-20 W   from the east              n 119 fam 12 left 0.34 | mean depth 1486 m
to 2019  south of 66 S, 62-20 W   first seen in the Weddell  n  38 fam  4 left 0.16 | mean depth 1352 m
to 2019  east part, 20 W-0        from the east              n  31 fam 12 left 0.29 | mean depth 1368 m
to 2019  tip, north of 66 S       from the east              n  42 fam  9 left 0.67 | mean depth 1460 m
to 2019  tip, north of 66 S       first seen in the Weddell  n  77 fam 13 left 0.57 | mean depth 1546 m
2020-26  south of 66 S, 62-20 W   from the east              n  26 fam  9 left 0.35 | mean depth 1384 m | equation says 0.36
2020-26  south of 66 S, 62-20 W   first seen in the Weddell  n  20 fam  5 left 0.05 | mean depth 1305 m | equation says 0.33
2020-26  east part, 20 W-0        from the east              n  17 fam 10 left 0.29 | mean depth 1383 m | equation says 0.41
2020-26  tip, north of 66 S       from the east              n   4 fam  1 left 0.00 | mean depth 1446 m | equation says 0.67
2020-26  tip, north of 66 S       first seen in the Weddell  n   7 fam  2 left 0.71 | mean depth 1579 m | equation says 0.65
```

**Training set by period (fig_weddell_periods.py, out/weddell_train_periods.png; periods picked by hand, descriptive).** Leavers south of 66 S / at the tip: 1978-1999 east 1 / 0, Weddell 4 / 2; 2000-2006 east 1 / 0, Weddell 0 / 16; 2007-2012 east 7 / 4, Weddell 0 / 4; 2013-2019 east 12 / 1, Weddell 0 / 3. All four Weddell-born icebergs that left early to 2019 did so between Oct 1997 and Oct 1999 (A23B, A22B, A22C, A35B). Idea, not tested: unusual offshore ice drift or wind in those years.

## Six of our "sea-ice" buoys stood on icebergs (2026-12-24, found while checking Schodlok et al. 2006)
PANGAEA lists them as sea-ice drifters, but four (131986, 131987, 131988, 131992) start at the place and date of icebergs 40, 33, 38 and 10 of Schodlok et al. 2006, Table 1 (within 2 km), and two more (131991, 131993) are likely (same Argos number and year). Others from 1999-2002 cannot be excluded. The control "ice error is not why icebergs lag the ice" was redone without them and STANDS; use 112 buoys, slope 1.13 (1.08-1.17). To correct in the paper: 117 -> 112 in Table S/main count, 1.12 -> 1.13. These six give daily tracks of small icebergs, for 1 to 9 months each.
```
WITHOUT THE SIX
buoys 220 10-day moves 9477
{'case': 'all', 'buoy': 1.127, 'blo': 1.082, 'bhi': 1.169, 'berg': 0.523, 'glo': 0.489, 'ghi': 0.563, 'ratio': 0.464, 'lo': 0.428, 'hi': 0.504, 'n_buoy': 2367, 'buoys': 112, 'n_berg': 6676, 'fam': 78} mean-ring slope 0.08 0.26
{'case': '1991-2005', 'buoy': 1.131, 'blo': 1.085, 'bhi': 1.175, 'berg': 0.48, 'glo': 0.411, 'ghi': 0.549, 'ratio': 0.424, 'lo': 0.362, 'hi': 0.49, 'n_buoy': 2314, 'buoys': 109, 'n_berg': 2817, 'fam': 38} mean-ring slope 0.08 0.29
{'case': 'depth over 3000 m', 'buoy': 1.148, 'blo': 1.12, 'bhi': 1.178, 'berg': 0.657, 'glo': 0.599, 'ghi': 0.713, 'ratio': 0.572, 'lo': 0.52, 'hi': 0.625, 'n_buoy': 1519, 'buoys': 81, 'n_berg': 1171, 'fam': 35} mean-ring slope 0.04 0.18
{'case': 'depth under 3000 m', 'buoy': 1.048, 'blo': 0.911, 'bhi': 1.183, 'berg': 0.477, 'glo': 0.438, 'ghi': 0.518, 'ratio': 0.455, 'lo': 0.391, 'hi': 0.534, 'n_buoy': 848, 'buoys': 68, 'n_berg': 5505, 'fam': 75} mean-ring slope 0.2 0.3
{'case': 'Weddell, 60W-20E', 'buoy': 1.14, 'blo': 1.114, 'bhi': 1.168, 'berg': 0.568, 'glo': 0.483, 'ghi': 0.636, 'ratio': 0.498, 'lo': 0.424, 'hi': 0.558, 'n_buoy': 1612, 'buoys': 55, 'n_berg': 2888, 'fam': 35} mean-ring slope 0.04 0.25
WITHOUT ALL BUOYS FROM 1999 ON
buoys 165 10-day moves 7568
{'case': 'all', 'buoy': 1.13, 'blo': 1.074, 'bhi': 1.183, 'berg': 0.523, 'glo': 0.489, 'ghi': 0.563, 'ratio': 0.463, 'lo': 0.426, 'hi': 0.504, 'n_buoy': 1497, 'buoys': 72, 'n_berg': 6676, 'fam': 78} mean-ring slope 0.01 0.26
{'case': '1991-2005', 'buoy': 1.13, 'blo': 1.074, 'bhi': 1.183, 'berg': 0.48, 'glo': 0.411, 'ghi': 0.549, 'ratio': 0.425, 'lo': 0.362, 'hi': 0.491, 'n_buoy': 1497, 'buoys': 72, 'n_berg': 2817, 'fam': 38} mean-ring slope 0.01 0.29
{'case': 'depth over 3000 m', 'buoy': 1.151, 'blo': 1.119, 'bhi': 1.193, 'berg': 0.657, 'glo': 0.599, 'ghi': 0.713, 'ratio': 0.571, 'lo': 0.518, 'hi': 0.623, 'n_buoy': 950, 'buoys': 55, 'n_berg': 1171, 'fam': 35} mean-ring slope -0.02 0.18
{'case': 'depth under 3000 m', 'buoy': 1.036, 'blo': 0.825, 'bhi': 1.213, 'berg': 0.477, 'glo': 0.438, 'ghi': 0.518, 'ratio': 0.46, 'lo': 0.383, 'hi': 0.588, 'n_buoy': 547, 'buoys': 39, 'n_berg': 5505, 'fam': 75} mean-ring slope 0.13 0.3
{'case': 'Weddell, 60W-20E', 'buoy': 1.125, 'blo': 1.091, 'bhi': 1.164, 'berg': 0.568, 'glo': 0.483, 'ghi': 0.636, 'ratio': 0.505, 'lo': 0.428, 'hi': 0.567, 'n_buoy': 1122, 'buoys': 40, 'n_berg': 2888, 'fam': 35} mean-ring slope -0.02 0.25
```

## Small icebergs keep pace with the pack ice: a hint from 4 (2026-12-24, from rereading Schodlok et al. 2006)
Same regression as the ice control, dense ice, April-October: small icebergs 0.99 (0.98-1.03 leaving one out), ice buoys 1.13, giants 0.52. Certain icebergs: 131987 (550 m) 0.97 with 29 moves, 131992 (1,200 x 280 m, in about 450 m of water) 0.94 with 16. 131991 and 131993 are only likely icebergs, 131986 has 2 moves. Fits our finding that larger icebergs lag more, and the paper: r2 above 0.94 between a small iceberg and an ice buoy about 34 km away, April-June 2002. Caveats: 4 icebergs; if a buoy had come off onto the ice it would also give 1.
Also from the paper (accepted-stage draft of Nov 2005, some numbers still blank): iceberg 38 is A43b, so 131988 is a GPS track of one of our giants; mean draft 330 m; northward turn out of the coastal current mostly March-May, and icebergs arriving from about 20E reach the turning area later in the season and go farther south-west (compare our origin pattern); the reason for turning and for the exit at the Peninsula tip is left open.
**Buoys float** (Martin, Long & Schodlok 2022): built to survive the iceberg melting, so late positions, and the end points in Table 1, may be of a free buoy. The planned start-to-end test must limit itself to short records or say so.

## Why do the period and origin panels look so different? (2026-12-24, paper/v3/why_periods.py; exploratory, periods picked by hand)
**Origin (rows): the road travelled.** South of 66 S, 62-20 W, icebergs from the east ride over a median 2,181 m with 24% of positions in under 1,000 m; Weddell-born 409 m and 88%.
**Weddell-born, 2000-2006:** 10 of the 16 leavers are pieces of two parents, A38 and A43.
**Period (columns), from the east:** arrivals at 20 W: 4 (2000-06), 10 (2007-12), 12 (2013-19); left south 1, 8, 11. By family, shuffle p 0.21: compatible with few families. Yearly offshore ice drift ranks the periods the wrong way: NOT a reason.
**2016:** 7 of 8 icebergs on the southern slope in March were off it by the end of July; other years 3 of 20. Offshore ice drift March-June 2016 was +1.78 km/day, high, but 2017 (+1.91) and 1998 (+2.18) had one iceberg each and it stayed. As a trigger over all years NOT supported (+0.43 [-0.31, +0.85]; without 2016 -0.07).
**Map fault:** B15B, B15F and C16 (orange dots, 30 Aug 2011) reappeared after the 645-day satellite gap, so their dots show where tracking resumed, not where they left. A43I (Jan 2003) follows a gap of 387 days. To be marked or dropped before any use of the figure.

## Leaving the slope by season, size and speed (2026-12-24, paper/v3/fig_leave_by.py; plots out/leave_by_season|size|speed.png)
Chance of being over 2,000 m 30 days after a start at 1,000-2,000 m, all years to April 2026. Weddell: 974 starts, 46 families, 21% leave. Season: highest April 36%, lowest December 9%; March-August minus September-February +8 points [-0, +19], +7 [+1, +15] at the same place: a hint. All Antarctica: no season (+0 [-2, +4]). Size: largest minus smallest third -2 [-17, +8]: no clear effect, giants only (13-152 km). Speed: +15 [+0, +28], at the same place +5 [-10, +18], so partly where fast icebergs are; all Antarctica +12 [+9, +19], same place +8 [+3, +14], mostly because the slowest third (many aground) hardly leaves (2%).
```
starts Weddell 974 families 46 left 0.214 | all Antarctica 4515 0.101

WEDDELL
month  1:18% [7,28] n67 fam20  2:21% [10,30] n78 fam23  3:23% [10,37] n111 fam29  4:36% [16,55] n86 fam26  5:21% [9,33] n78 fam25  6:27% [16,44] n82 fam24  7:19% [9,33] n89 fam20  8:24% [12,39] n86 fam20  9:22% [12,30] n77 fam25  10:19% [10,29] n78 fam29  11:12% [1,25] n73 fam27  12:9% [4,14] n69 fam21
  March-August 25% against 17%, difference +8 [-0, +19] | same place +7 [+1, +15]
size km: cuts [29.63 40.74] range 13.0-151.9 | 22% [14,37] n279 fam25 / 19% [15,25] n318 fam18 / 21% [15,25] n343 fam18 | high minus low -2 [-17, +8] | same place -9 [-24, +3]
speed km/day: cuts [1.98 4.69] range 0.0-33.7 | 15% [7,25] n295 fam30 / 20% [16,26] n295 fam34 / 30% [24,37] n296 fam38 | high minus low +15 [+0, +28] | same place +5 [-10, +18]

ALL ANTARCTICA
month  1:14% [9,19] n299 fam51  2:11% [7,15] n313 fam50  3:13% [9,19] n381 fam54  4:13% [7,21] n373 fam51  5:8% [4,12] n389 fam54  6:10% [6,16] n385 fam53  7:8% [5,12] n402 fam47  8:10% [6,15] n415 fam51  9:10% [7,14] n396 fam53  10:9% [6,13] n430 fam53  11:10% [7,15] n410 fam53  12:8% [5,12] n322 fam45
  March-August 10% against 10%, difference +0 [-2, +4] | same place +1 [-1, +3]
size km: cuts [29.63 44.45] range 11.1-163.0 | 10% [7,15] n1418 fam57 / 11% [9,13] n1353 fam28 / 9% [7,15] n1527 fam30 | high minus low -0 [-5, +7] | same place -3 [-11, +3]
speed km/day: cuts [0.46 4.53] range 0.0-33.7 | 2% [1,3] n1380 fam48 / 16% [14,18] n1380 fam76 / 13% [10,21] n1380 fam63 | high minus low +12 [+9, +19] | same place +8 [+3, +14]
```

## Does leaving by season, speed or size reduce the model's error? No (2026-12-24, paper/v3/leave_calib.py)
The model already has place, season and speed; size is not in it. Reweighting saved forecasts so that they leave as often as real icebergs of the same season, speed, size, region or all together (learned on other windows) FAILS: 30 d +0.8 to +1.0% in A+B+C (worse), -0.1 to -0.7% in 2020-26 (not clear); 90 d worse or not clear, never better. Even with leaving known: 30 d -1.1% [-3.2, +0.7] and -6.2% [-10.1, -3.0], 90 d +1.1% [-2.0, +3.5] and -8.5% [-17.6, -2.0].
**Clue:** simulated icebergs leave too often: 30 d 25% against 14% (A+B+C), 26% against 15% (2020-26). Largest for fast ones in A+B+C: 25% against 7%; 2020-26 27% against 22%, so not settled. Fixing the end points does not help, so any cure has to be in the motion itself.
```
==== 30 DAYS, real / simulated share over deep water (speed cuts [2.6 6.4], length cuts [33. 41.])
A+B+C n 676 families 34 all 0.14/0.25
    Sep-Feb n345 0.14/0.26 | Mar-Aug n331 0.14/0.25
    slow n225 0.16/0.23 | middle n225 0.19/0.29 | fast n226 0.07/0.25
    short n201 0.15/0.25 | middle n175 0.13/0.26 | long n233 0.13/0.26 | no size n67 0.18/0.25
    elsewhere n496 0.10/0.24 | Weddell n180 0.24/0.30
2020-26 n 156 families 34 all 0.15/0.26
    Sep-Feb n74 0.15/0.28 | Mar-Aug n82 0.16/0.23
    slow n50 0.10/0.21 | middle n65 0.15/0.28 | fast n41 0.22/0.27
    short n87 0.21/0.26 | middle n5 0.00/0.18 | long n64 0.09/0.26
    elsewhere n64 0.19/0.22 | Weddell n92 0.13/0.28
A+B+C energy 62.1 median miss 67 km mean 86
    one factor (control)       energy +0.9% [+0.2, +1.6] median miss 68 mean 87
    season                     energy +0.9% [+0.2, +1.6] median miss 68 mean 87
    speed                      energy +1.0% [+0.2, +1.7] median miss 67 mean 88
    size                       energy +0.8% [+0.2, +1.4] median miss 68 mean 87
    region                     energy +1.0% [+0.3, +1.7] median miss 68 mean 87
    season x speed x region    energy +1.0% [+0.2, +1.8] median miss 68 mean 88
    leaving known (ceiling)    energy -1.1% [-3.2, +0.7] median miss 64 mean 86
2020-26 energy 60.2 median miss 63 km mean 81
    one factor (control)       energy -0.6% [-2.1, +1.0] median miss 62 mean 80
    season                     energy -0.6% [-2.2, +1.0] median miss 62 mean 80
    speed                      energy -0.5% [-2.1, +1.3] median miss 63 mean 81
    size                       energy -0.7% [-2.1, +0.8] median miss 61 mean 80
    region                     energy -0.1% [-1.1, +1.2] median miss 63 mean 81
    season x speed x region    energy -0.2% [-1.7, +1.3] median miss 66 mean 81
    leaving known (ceiling)    energy -6.2% [-10.1, -3.0] median miss 63 mean 77

==== 90 DAYS, real / simulated share over deep water (speed cuts [2.4 6.2], length cuts [35. 43.])
A+B+C n 575 families 29 all 0.24/0.31
    Sep-Feb n313 0.30/0.33 | Mar-Aug n262 0.16/0.29
    slow n192 0.32/0.31 | middle n191 0.27/0.34 | fast n192 0.12/0.29
    short n168 0.27/0.32 | middle n173 0.21/0.31 | long n174 0.20/0.31 | no size n60 0.33/0.32
    elsewhere n438 0.17/0.28 | Weddell n137 0.44/0.41
2020-26 n 125 families 27 all 0.27/0.36
    Sep-Feb n59 0.19/0.39 | Mar-Aug n66 0.35/0.34
    slow n39 0.28/0.36 | middle n49 0.33/0.38 | fast n37 0.19/0.35
    short n68 0.35/0.36 | middle n6 0.33/0.35 | long n51 0.16/0.37
    elsewhere n51 0.27/0.30 | Weddell n74 0.27/0.41
A+B+C energy 142.1 median miss 160 km mean 201
    one factor (control)       energy +0.5% [-0.0, +1.0] median miss 162 mean 203
    season                     energy +0.7% [+0.1, +1.1] median miss 162 mean 203
    speed                      energy +0.9% [+0.5, +1.8] median miss 161 mean 204
    size                       energy +0.8% [+0.3, +1.4] median miss 164 mean 204
    region                     energy +0.7% [+0.3, +1.3] median miss 164 mean 203
    season x speed x region    energy +1.3% [+0.7, +2.0] median miss 164 mean 204
    leaving known (ceiling)    energy +1.1% [-2.0, +3.5] median miss 162 mean 205
2020-26 energy 126.0 median miss 136 km mean 177
    one factor (control)       energy +0.3% [-1.2, +2.0] median miss 136 mean 179
    season                     energy +1.6% [-0.3, +4.0] median miss 144 mean 181
    speed                      energy +0.3% [-1.1, +1.9] median miss 135 mean 178
    size                       energy +0.1% [-1.3, +1.5] median miss 141 mean 178
    region                     energy +1.4% [+0.2, +2.8] median miss 143 mean 181
    season x speed x region    energy +1.5% [-0.4, +4.0] median miss 143 mean 181
    leaving known (ceiling)    energy -8.5% [-17.6, -2.0] median miss 117 mean 162
```

## Does the real ice drift decide who leaves the slope? In the Weddell Sea yes, elsewhere no (2026-12-24, paper/v3/ice_leave.py, ice_leave_check.py)
Simulated icebergs (v14 clouds, 1992-99, 2010-17) shifted by half of the leftover REAL ice drift of the forecast period. Uses the future: an explanation, not a forecast. 2020-26 not testable (daily ice ends in 2020).
- **Rule (all Antarctica, 90 d): FAILS narrowly.** Brier -89 [-207, +12] e-4; better than all six wrong years; not better in 1992-99.
- **Weddell Sea, 90 d (listed as an extra before the run, so weaker evidence than a passed rule): clear.** 137 starts, 14 families: Brier 0.198 to 0.152 (-457 [-653, -196] e-4), AUC 0.75 to 0.87; wrong years 0.62-0.79. Robust without 2016 (-329 [-539, -106]), in all three windows, and without any one family. 30 d: -159 [-324, -53], but not clear without 2016.
- **2016:** 77% left within 90 days, model 37%, with real ice 49%: the ice explains part of that year.
- **Outside the Weddell Sea: nothing** (+26 [-89, +133]), 17% leave against 28% simulated.
- **The excess of leaving is NOT repaired** (30 d 0.25 to 0.26, real 0.14), so it is a separate fault of the motion model, mostly outside the Weddell Sea.
- Distance error changes little: energy 90 d Weddell -3.5% [-7.7, +1.9], all -0.6% [-2.9, +2.0].
- Limit: shift added at the end of the path, no reaction to the seabed on the way.
```
A 30 n 274 families 18 dense-ice days 45%, ice seen on them {0: 0.99, -3: 0.98, -2: 0.97, -1: 0.97, 1: 0.95, 2: 0.97, 3: 0.96} median shift at 0.5: 10 km
A 90 n 217 families 17 dense-ice days 52%, ice seen on them {0: 0.99, -3: 0.98, -2: 0.97, -1: 0.98, 1: 0.95, 2: 0.97, 3: 0.96} median shift at 0.5: 27 km
B 30 n 186 families 12 dense-ice days 54%, ice seen on them {0: 0.96, -3: 0.92, -2: 0.88, -1: 0.87, 1: 0.92, 2: 0.93, 3: 0.89} median shift at 0.5: 16 km
B 90 n 179 families 11 dense-ice days 55%, ice seen on them {0: 0.96, -3: 0.93, -2: 0.89, -1: 0.89, 1: 0.93, 2: 0.93, 3: 0.9} median shift at 0.5: 26 km
C 30 n 216 families 13 dense-ice days 45%, ice seen on them {0: 0.99, -3: 0.88, -2: 0.9, -1: 0.97, 1: 0.98, 2: 0.98, 3: 0.98} median shift at 0.5: 12 km
C 90 n 179 families 10 dense-ice days 42%, ice seen on them {0: 0.99, -3: 0.85, -2: 0.87, -1: 0.97, 1: 0.97, 2: 0.97, 3: 0.98} median shift at 0.5: 27 km

30 d ALL: n 676 left 96 (0.14), model 0.25 | AUC 0.73 Brier 0.1221 energy 62.1 median miss 67
   REAL ice 0.5   leaves 0.26 AUC 0.75 Brier   -19 [-95, +33] e-4 | energy -2.5% [-5.2, -0.4] median miss 66
   real ice 0.25  leaves 0.26 AUC 0.75 Brier   -20 [-49, -2] e-4 | energy -2.1% [-3.6, -1.0] median miss 66
   real ice 1.0   leaves 0.28 AUC 0.73 Brier  +106 [-22, +224] e-4 | energy +1.7% [-2.3, +5.6] median miss 71
   control -3 y   leaves 0.27 AUC 0.72 Brier   +95 [+22, +141] e-4 | energy +3.5% [+1.5, +5.5] median miss 70
   control -2 y   leaves 0.28 AUC 0.71 Brier  +133 [+11, +226] e-4 | energy +4.7% [+1.9, +7.1] median miss 70
   control -1 y   leaves 0.26 AUC 0.68 Brier  +138 [+57, +281] e-4 | energy +5.0% [+2.8, +7.5] median miss 71
   control +1 y   leaves 0.27 AUC 0.68 Brier  +148 [+89, +256] e-4 | energy +3.5% [+1.5, +5.6] median miss 70
   control +2 y   leaves 0.26 AUC 0.68 Brier  +122 [+52, +186] e-4 | energy +3.7% [+1.7, +6.3] median miss 70
   control +3 y   leaves 0.26 AUC 0.70 Brier  +106 [+54, +159] e-4 | energy +2.9% [+1.7, +4.3] median miss 70

30 d A 2014-17: n 274 left 45 (0.16), model 0.25 | AUC 0.67 Brier 0.1380 energy 64.3 median miss 64
   REAL ice 0.5   leaves 0.25 AUC 0.72 Brier   -83 [-158, -16] e-4 | energy -4.6% [-8.2, -2.3] median miss 61
   control -3 y   leaves 0.26 AUC 0.66 Brier   +56 [-59, +111] e-4 | energy +3.1% [+0.1, +5.8] median miss 71
   control -2 y   leaves 0.26 AUC 0.68 Brier   +24 [-132, +140] e-4 | energy +3.4% [-0.0, +7.9] median miss 68
   control -1 y   leaves 0.24 AUC 0.66 Brier   +39 [-75, +106] e-4 | energy +3.8% [-0.0, +5.5] median miss 69
   control +1 y   leaves 0.26 AUC 0.63 Brier  +132 [+50, +291] e-4 | energy +4.3% [+1.8, +6.9] median miss 68
   control +2 y   leaves 0.25 AUC 0.61 Brier   +75 [+6, +141] e-4 | energy +3.4% [+1.3, +6.6] median miss 69
   control +3 y   leaves 0.25 AUC 0.64 Brier   +78 [-7, +180] e-4 | energy +2.5% [+0.4, +4.5] median miss 69

30 d B 2010-13: n 186 left 19 (0.10), model 0.26 | AUC 0.88 Brier 0.0926 energy 66.2 median miss 80
   REAL ice 0.5   leaves 0.25 AUC 0.81 Brier   +29 [-55, +78] e-4 | energy -3.0% [-6.9, -0.4] median miss 79
   control -3 y   leaves 0.26 AUC 0.83 Brier   +90 [+17, +189] e-4 | energy +2.9% [+0.9, +8.7] median miss 78
   control -2 y   leaves 0.28 AUC 0.84 Brier  +121 [+28, +195] e-4 | energy +4.6% [+0.7, +8.3] median miss 83
   control -1 y   leaves 0.26 AUC 0.82 Brier   +96 [-71, +298] e-4 | energy +6.5% [+1.3, +16.6] median miss 82
   control +1 y   leaves 0.27 AUC 0.84 Brier  +127 [+69, +294] e-4 | energy +1.2% [-1.9, +6.0] median miss 81
   control +2 y   leaves 0.26 AUC 0.82 Brier  +102 [+23, +159] e-4 | energy +4.0% [-0.7, +9.5] median miss 83
   control +3 y   leaves 0.27 AUC 0.83 Brier   +92 [+18, +119] e-4 | energy +3.7% [+1.8, +8.8] median miss 87

30 d C 1992-99: n 216 left 32 (0.15), model 0.26 | AUC 0.71 Brier 0.1274 energy 55.9 median miss 61
   REAL ice 0.5   leaves 0.28 AUC 0.76 Brier   +20 [-141, +117] e-4 | energy +1.1% [-2.7, +5.0] median miss 62
   control -3 y   leaves 0.30 AUC 0.73 Brier  +147 [-13, +275] e-4 | energy +4.7% [+0.1, +8.0] median miss 62
   control -2 y   leaves 0.31 AUC 0.68 Brier  +282 [+41, +463] e-4 | energy +6.8% [+1.1, +11.2] median miss 66
   control -1 y   leaves 0.28 AUC 0.63 Brier  +300 [+115, +506] e-4 | energy +5.1% [+0.7, +9.6] median miss 66
   control +1 y   leaves 0.28 AUC 0.66 Brier  +187 [+86, +296] e-4 | energy +4.6% [-0.1, +8.9] median miss 64
   control +2 y   leaves 0.28 AUC 0.67 Brier  +198 [+41, +324] e-4 | energy +3.8% [+0.7, +8.7] median miss 62
   control +3 y   leaves 0.27 AUC 0.69 Brier  +153 [+76, +223] e-4 | energy +2.5% [+1.0, +4.0] median miss 63

30 d WEDDELL: n 180 left 44 (0.24), model 0.30 | AUC 0.66 Brier 0.1765 energy 61.0 median miss 66
   REAL ice 0.5   leaves 0.30 AUC 0.72 Brier  -159 [-325, -48] e-4 | energy -2.5% [-4.5, +0.2] median miss 63
   real ice 0.25  leaves 0.30 AUC 0.69 Brier   -84 [-136, -43] e-4 | energy -2.2% [-3.3, -0.6] median miss 64
   real ice 1.0   leaves 0.31 AUC 0.71 Brier  -118 [-344, +44] e-4 | energy +2.6% [-1.4, +7.6] median miss 69
   control -3 y   leaves 0.31 AUC 0.64 Brier  +101 [-12, +245] e-4 | energy +5.2% [+1.5, +10.9] median miss 72
   control -2 y   leaves 0.32 AUC 0.66 Brier  +113 [-82, +410] e-4 | energy +2.9% [-0.6, +8.3] median miss 70
   control -1 y   leaves 0.30 AUC 0.63 Brier  +211 [+19, +472] e-4 | energy +6.7% [+3.9, +10.1] median miss 70
   control +1 y   leaves 0.31 AUC 0.61 Brier  +197 [+111, +306] e-4 | energy +2.1% [-0.7, +4.5] median miss 69
   control +2 y   leaves 0.28 AUC 0.61 Brier  +123 [+25, +247] e-4 | energy +4.7% [+2.0, +8.1] median miss 71
   control +3 y   leaves 0.30 AUC 0.64 Brier  +136 [-44, +346] e-4 | energy +4.8% [+2.3, +7.7] median miss 71

90 d ALL: n 575 left 136 (0.24), model 0.31 | AUC 0.80 Brier 0.1471 energy 142.1 median miss 160
   REAL ice 0.5   leaves 0.32 AUC 0.83 Brier   -89 [-207, +12] e-4 | energy -0.6% [-2.9, +2.0] median miss 155
   real ice 0.25  leaves 0.32 AUC 0.83 Brier   -78 [-146, -27] e-4 | energy -0.9% [-2.2, +0.3] median miss 157
   real ice 1.0   leaves 0.34 AUC 0.81 Brier   +16 [-180, +228] e-4 | energy +3.7% [-0.4, +8.6] median miss 168
   control -3 y   leaves 0.34 AUC 0.70 Brier  +295 [+158, +454] e-4 | energy +5.2% [+3.4, +6.9] median miss 170
   control -2 y   leaves 0.34 AUC 0.76 Brier  +164 [-49, +286] e-4 | energy +2.9% [-0.2, +4.8] median miss 166
   control -1 y   leaves 0.32 AUC 0.71 Brier  +258 [+140, +392] e-4 | energy +4.4% [+0.6, +7.7] median miss 164
   control +1 y   leaves 0.33 AUC 0.72 Brier  +211 [+121, +323] e-4 | energy +0.2% [-1.0, +2.5] median miss 165
   control +2 y   leaves 0.31 AUC 0.75 Brier  +114 [-16, +209] e-4 | energy +2.0% [-0.9, +5.1] median miss 161
   control +3 y   leaves 0.33 AUC 0.72 Brier  +196 [+64, +299] e-4 | energy +2.4% [+0.6, +4.1] median miss 163

90 d A 2014-17: n 217 left 58 (0.27), model 0.29 | AUC 0.79 Brier 0.1574 energy 135.8 median miss 146
   REAL ice 0.5   leaves 0.31 AUC 0.87 Brier  -221 [-339, -104] e-4 | energy -2.1% [-6.2, +0.6] median miss 144
   control -3 y   leaves 0.31 AUC 0.60 Brier  +446 [+253, +756] e-4 | energy +7.2% [+4.8, +11.5] median miss 166
   control -2 y   leaves 0.31 AUC 0.75 Brier   +22 [-258, +215] e-4 | energy +2.6% [-2.9, +5.7] median miss 155
   control -1 y   leaves 0.28 AUC 0.67 Brier  +239 [+33, +348] e-4 | energy +4.9% [-1.3, +7.1] median miss 164
   control +1 y   leaves 0.31 AUC 0.69 Brier  +240 [+64, +438] e-4 | energy +4.0% [+1.3, +7.6] median miss 157
   control +2 y   leaves 0.28 AUC 0.70 Brier  +151 [-57, +283] e-4 | energy +5.6% [+1.7, +9.9] median miss 159
   control +3 y   leaves 0.31 AUC 0.64 Brier  +278 [+92, +439] e-4 | energy +2.7% [+1.2, +4.2] median miss 153

90 d B 2010-13: n 179 left 36 (0.20), model 0.34 | AUC 0.87 Brier 0.1287 energy 153.9 median miss 175
   REAL ice 0.5   leaves 0.33 AUC 0.85 Brier   -28 [-152, +215] e-4 | energy -2.5% [-6.5, +1.0] median miss 162
   control -3 y   leaves 0.33 AUC 0.85 Brier   +31 [-202, +200] e-4 | energy +3.1% [+0.0, +6.7] median miss 184
   control -2 y   leaves 0.37 AUC 0.84 Brier  +198 [-92, +368] e-4 | energy +5.7% [+0.6, +7.9] median miss 189
   control -1 y   leaves 0.35 AUC 0.82 Brier  +159 [-64, +325] e-4 | energy +7.8% [-0.6, +20.8] median miss 173
   control +1 y   leaves 0.35 AUC 0.83 Brier  +187 [+51, +336] e-4 | energy -4.0% [-6.4, +0.8] median miss 182
   control +2 y   leaves 0.31 AUC 0.89 Brier   -92 [-211, -17] e-4 | energy -0.1% [-6.4, +7.6] median miss 161
   control +3 y   leaves 0.36 AUC 0.83 Brier  +152 [+3, +241] e-4 | energy +4.2% [+0.7, +7.4] median miss 182

90 d C 1992-99: n 179 left 42 (0.23), model 0.31 | AUC 0.77 Brier 0.1530 energy 137.9 median miss 164
   REAL ice 0.5   leaves 0.34 AUC 0.77 Brier   +10 [-244, +210] e-4 | energy +3.3% [+0.5, +6.4] median miss 171
   control -3 y   leaves 0.37 AUC 0.69 Brier  +376 [+33, +569] e-4 | energy +5.1% [+1.8, +8.7] median miss 169
   control -2 y   leaves 0.36 AUC 0.70 Brier  +301 [-61, +624] e-4 | energy +0.3% [-1.9, +2.3] median miss 166
   control -1 y   leaves 0.36 AUC 0.68 Brier  +380 [+91, +645] e-4 | energy +0.0% [-4.7, +4.3] median miss 162
   control +1 y   leaves 0.34 AUC 0.70 Brier  +200 [+137, +282] e-4 | energy +0.3% [-2.8, +4.1] median miss 165
   control +2 y   leaves 0.35 AUC 0.70 Brier  +275 [+60, +449] e-4 | energy +0.1% [-2.7, +4.1] median miss 162
   control +3 y   leaves 0.33 AUC 0.74 Brier  +141 [-11, +404] e-4 | energy +0.1% [-2.5, +3.4] median miss 171

90 d WEDDELL: n 137 left 60 (0.44), model 0.41 | AUC 0.75 Brier 0.1975 energy 114.2 median miss 130
   REAL ice 0.5   leaves 0.42 AUC 0.87 Brier  -457 [-653, -196] e-4 | energy -3.5% [-7.7, +1.9] median miss 119
   real ice 0.25  leaves 0.41 AUC 0.83 Brier  -278 [-404, -139] e-4 | energy -2.8% [-5.1, +0.1] median miss 122
   real ice 1.0   leaves 0.44 AUC 0.89 Brier  -593 [-845, -252] e-4 | energy +1.2% [-5.5, +11.3] median miss 127
   control -3 y   leaves 0.41 AUC 0.64 Brier  +391 [+11, +779] e-4 | energy +7.1% [+1.7, +13.9] median miss 133
   control -2 y   leaves 0.41 AUC 0.79 Brier   -85 [-328, +285] e-4 | energy +6.2% [+1.4, +12.5] median miss 145
   control -1 y   leaves 0.40 AUC 0.62 Brier  +530 [+248, +790] e-4 | energy +6.4% [+2.2, +11.5] median miss 150
   control +1 y   leaves 0.40 AUC 0.68 Brier  +230 [-98, +457] e-4 | energy +3.1% [-1.5, +6.7] median miss 131
   control +2 y   leaves 0.37 AUC 0.72 Brier  +119 [-71, +426] e-4 | energy +3.3% [-1.5, +9.7] median miss 138
   control +3 y   leaves 0.41 AUC 0.65 Brier  +354 [+185, +553] e-4 | energy +7.3% [+3.8, +10.1] median miss 143
```
```
A 30 n 274 families 18 dense-ice days 45%, ice seen on them {0: 0.99, -3: 0.98, -2: 0.97, -1: 0.97, 1: 0.95, 2: 0.97, 3: 0.96} median shift at 0.5: 10 km
A 90 n 217 families 17 dense-ice days 52%, ice seen on them {0: 0.99, -3: 0.98, -2: 0.97, -1: 0.98, 1: 0.95, 2: 0.97, 3: 0.96} median shift at 0.5: 27 km
B 30 n 186 families 12 dense-ice days 54%, ice seen on them {0: 0.96, -3: 0.92, -2: 0.88, -1: 0.87, 1: 0.92, 2: 0.93, 3: 0.89} median shift at 0.5: 16 km
B 90 n 179 families 11 dense-ice days 55%, ice seen on them {0: 0.96, -3: 0.93, -2: 0.89, -1: 0.89, 1: 0.93, 2: 0.93, 3: 0.9} median shift at 0.5: 26 km
C 30 n 216 families 13 dense-ice days 45%, ice seen on them {0: 0.99, -3: 0.88, -2: 0.9, -1: 0.97, 1: 0.98, 2: 0.98, 3: 0.98} median shift at 0.5: 12 km
C 90 n 179 families 10 dense-ice days 42%, ice seen on them {0: 0.99, -3: 0.85, -2: 0.87, -1: 0.97, 1: 0.97, 2: 0.97, 3: 0.98} median shift at 0.5: 27 km
30 days
   Weddell                    n 180 families 16 left 0.24 model 0.30->0.30 AUC 0.66->0.72 Brier -159 [-324, -53]
      leaving one family out: -184 to -119
   Weddell without 2016       n 148 families 15 left 0.22 model 0.31->0.30 AUC 0.73->0.75 Brier -100 [-274, +5]
   Weddell 2016 only          n 32 families 5 left 0.38 model 0.25->0.29 AUC 0.52->0.66 Brier -433 [-1076, -87]
   Weddell A                  n 93 families 7 left 0.25 model 0.27->0.27 AUC 0.58->0.68 Brier -250 [-325, -130]
   Weddell B                  n 47 families 5 left 0.23 model 0.34->0.34 AUC 0.80->0.75 Brier +84 [-43, +165]
   Weddell C                  n 40 families 7 left 0.25 model 0.33->0.32 AUC 0.69->0.77 Brier -232 [-925, +12]
   outside Weddell            n 496 families 26 left 0.10 model 0.24->0.25 AUC 0.77->0.78 Brier +32 [-50, +89]
90 days
   Weddell                    n 137 families 14 left 0.44 model 0.41->0.42 AUC 0.75->0.87 Brier -457 [-653, -206]
      leaving one family out: -519 to -368
   Weddell without 2016       n 115 families 13 left 0.37 model 0.41->0.41 AUC 0.80->0.88 Brier -329 [-539, -106]
   Weddell 2016 only          n 22 families 5 left 0.77 model 0.37->0.49 AUC 0.70->0.85 Brier -1126 [-1567, -431]
   Weddell A                  n 67 families 7 left 0.39 model 0.32->0.35 AUC 0.68->0.86 Brier -598 [-793, -298]
   Weddell B                  n 43 families 5 left 0.49 model 0.51->0.49 AUC 0.84->0.89 Brier -250 [-575, -20]
   Weddell C                  n 27 families 5 left 0.48 model 0.46->0.48 AUC 0.78->0.89 Brier -438 [-1001, -6]
   outside Weddell            n 438 families 23 left 0.17 model 0.28->0.29 AUC 0.80->0.79 Brier +26 [-89, +133]
   no 2016, control -3 y      n 115 families 13 left 0.37 model 0.41->0.45 AUC 0.80->0.81 Brier +33 [-307, +472]
   no 2016, control -2 y      n 115 families 13 left 0.37 model 0.41->0.41 AUC 0.80->0.82 Brier -64 [-350, +394]
   no 2016, control -1 y      n 115 families 13 left 0.37 model 0.41->0.43 AUC 0.80->0.73 Brier +321 [+93, +618]
   no 2016, control +1 y      n 115 families 13 left 0.37 model 0.41->0.41 AUC 0.80->0.74 Brier +185 [+100, +262]
   no 2016, control +2 y      n 115 families 13 left 0.37 model 0.41->0.39 AUC 0.80->0.81 Brier -32 [-192, +173]
   no 2016, control +3 y      n 115 families 13 left 0.37 model 0.41->0.43 AUC 0.80->0.72 Brier +300 [+93, +454]
```

## How different is the Weddell pack-ice drift from year to year? (2026-12-24, paper/v3/fig_ice_years.py, out/ice_years.png)
A marker on the southern slope (35 W, 74.2 S, 1,500 m) carried by the daily ice for 90 days from 1 April, 1991-2020 (30 years): 218 to 508 km, median 343; rms spread around the mean end point 145 km against a mean path of 327 km. Over 2,000 m in 25 of 30 years; not in 1999, 2010, 2013, 2015, 2018. Other start months: spread 106-141 km; western slope (54 W) 85-112 km. Ice motion smoothed over 100-250 km; the marker is ice, not an iceberg (giants follow about half).
2021-2026 added from the operational product OSI-405 merged (raw/icemotion_nrt, thredds.met.no). Overlap 2016-2020 passes: end points 12 km apart (median, 5-24), same side of 2,000 m in 5 of 5. Distances 2021-2026: 305, 279, 336, 411, 477, 323 km; 2022 and 2023 stayed over the slope or shelf. All 36 years: 29 over deep water, 218-508 km.

## Confirmed on 2020-26: the real ice drift tells who leaves the Weddell slope (2026-12-24, paper/v3/ice_leave_new.py, one try)
Same method as ice_leave.py, final blind model, ice from OSI-405 (raw/icemotion_nrt, 3,596 daily files, Apr 2016 - 5 Aug 2026), years not used to find the effect.
- **Weddell, 90 d: passes.** 74 starts, 17 families, 20 left: Brier 0.216 to 0.168 (-482 [-970, -145] e-4), AUC 0.59 to 0.76, wrong years 0.52-0.69 and never better on Brier. Any family left out: -543 to -299. Distance error -10.3% [-16.1, -5.4], median miss 107 to 97 km. 30 d: Brier -201 [-385, -70], energy -7.9% [-13.9, -1.6], median 54 to 43 km.
- All Antarctica 90 d also better here (-435 [-793, -143], AUC 0.68 to 0.81; energy -5.7% [-11.9, -0.6]), unlike 1992-2017 (-89 [-207, +12]).
- Excess leaving not repaired: 0.41 to 0.40, real 0.27.
- Not a forecast: it uses ice seen afterwards. Control years +2 and +3 lack part of the ice (76% and 62% seen).
- Literature: Lichey & Hellmer 2001 (one iceberg, C-7) already say timing and sea ice decide the route; Rackow 2017: giants leave the coast with the coastal current or when trapped in pack ice pushed offshore. No published test over many icebergs or a method to predict leaving found in this search.
```
files 3596 bad 0
days of new ice 3596 DatetimeIndex(['2016-04-01', '2026-08-05'], dtype='datetime64[us]', freq=None)
30 n 156 Weddell 92 cover known 100%, dense 57%, ice seen {0: 1.0, -3: 1.0, -2: 0.99, -1: 0.99, 1: 0.93, 2: 0.81, 3: 0.66} median shift 18 km
90 n 125 Weddell 74 cover known 100%, dense 57%, ice seen {0: 1.0, -3: 1.0, -2: 0.99, -1: 1.0, 1: 0.92, 2: 0.76, 3: 0.62} median shift 40 km

90 d WEDDELL 2020-26: n 74 families 17 left 20 (0.27), model 0.41 | AUC 0.59 Brier 0.2158 energy 105.9 median miss 107
   REAL ice 0.5   leaves 0.40 AUC 0.76 Brier  -482 [-970, -145] e-4 | energy -10.3% [-16.1, -5.4] median miss 97
   real ice 0.25  leaves 0.40 AUC 0.74 Brier  -321 [-675, -109] e-4 | energy -6.7% [-10.7, -3.9] median miss 103
   real ice 1.0   leaves 0.38 AUC 0.77 Brier  -572 [-1116, -79] e-4 | energy -7.5% [-15.1, +1.3] median miss 93
   control -3 y   leaves 0.41 AUC 0.64 Brier   +12 [-351, +251] e-4 | energy +0.5% [-4.8, +4.0] median miss 107
   control -2 y   leaves 0.42 AUC 0.61 Brier  +109 [-249, +419] e-4 | energy +5.0% [+0.8, +9.4] median miss 130
   control -1 y   leaves 0.39 AUC 0.52 Brier  +186 [+31, +404] e-4 | energy +4.7% [+0.1, +9.1] median miss 116
   control +1 y   leaves 0.46 AUC 0.69 Brier   +72 [-464, +673] e-4 | energy -0.7% [-13.4, +12.1] median miss 129
   control +2 y   leaves 0.42 AUC 0.56 Brier  +273 [-86, +662] e-4 | energy +4.5% [-2.6, +10.5] median miss 112
   control +3 y   leaves 0.42 AUC 0.63 Brier   +90 [-89, +328] e-4 | energy +1.9% [-1.3, +6.3] median miss 123
   leaving one family out -543 to -299

90 d ALL 2020-26: n 125 families 27 left 34 (0.27), model 0.36 | AUC 0.68 Brier 0.1921 energy 126.0 median miss 136
   REAL ice 0.5   leaves 0.38 AUC 0.81 Brier  -435 [-793, -143] e-4 | energy -5.7% [-11.9, -0.6] median miss 119
   real ice 0.25  leaves 0.38 AUC 0.80 Brier  -313 [-585, -123] e-4 | energy -4.1% [-7.6, -1.4] median miss 130
   real ice 1.0   leaves 0.39 AUC 0.81 Brier  -374 [-879, +93] e-4 | energy -0.7% [-8.9, +7.9] median miss 145
   control -3 y   leaves 0.37 AUC 0.70 Brier   -22 [-289, +183] e-4 | energy +4.0% [-1.2, +10.3] median miss 132
   control -2 y   leaves 0.41 AUC 0.61 Brier  +361 [-65, +843] e-4 | energy +6.2% [+1.6, +11.5] median miss 161
   control -1 y   leaves 0.36 AUC 0.64 Brier   +70 [-82, +212] e-4 | energy +3.8% [-0.1, +7.1] median miss 148
   control +1 y   leaves 0.41 AUC 0.70 Brier   +73 [-278, +436] e-4 | energy +2.6% [-5.2, +9.8] median miss 155
   control +2 y   leaves 0.38 AUC 0.64 Brier  +189 [-57, +466] e-4 | energy +2.7% [-1.4, +7.0] median miss 156
   control +3 y   leaves 0.40 AUC 0.71 Brier   +41 [-184, +245] e-4 | energy +4.1% [-0.2, +9.8] median miss 143

30 d WEDDELL 2020-26: n 92 families 20 left 12 (0.13), model 0.28 | AUC 0.73 Brier 0.1251 energy 52.2 median miss 54
   REAL ice 0.5   leaves 0.25 AUC 0.78 Brier  -201 [-385, -70] e-4 | energy -7.9% [-13.9, -1.6] median miss 43
   real ice 0.25  leaves 0.26 AUC 0.76 Brier  -131 [-246, -49] e-4 | energy -5.1% [-8.4, -1.8] median miss 46
   real ice 1.0   leaves 0.24 AUC 0.79 Brier  -233 [-478, -10] e-4 | energy -6.2% [-17.7, +4.6] median miss 41
   control -3 y   leaves 0.29 AUC 0.72 Brier   +79 [-58, +251] e-4 | energy +4.3% [-0.7, +10.2] median miss 64
   control -2 y   leaves 0.31 AUC 0.71 Brier  +194 [+69, +384] e-4 | energy +9.2% [+6.1, +12.7] median miss 67
   control -1 y   leaves 0.28 AUC 0.64 Brier  +141 [-13, +311] e-4 | energy +1.7% [-3.9, +6.7] median miss 62
   control +1 y   leaves 0.32 AUC 0.67 Brier  +443 [-8, +1009] e-4 | energy +7.5% [+0.4, +18.6] median miss 65
   control +2 y   leaves 0.29 AUC 0.70 Brier   +91 [-63, +284] e-4 | energy +4.6% [+1.4, +8.1] median miss 60
   control +3 y   leaves 0.30 AUC 0.71 Brier  +176 [+0, +404] e-4 | energy +3.6% [-0.1, +8.6] median miss 58
   leaving one family out -232 to -148

30 d ALL 2020-26: n 156 families 34 left 24 (0.15), model 0.26 | AUC 0.69 Brier 0.1331 energy 60.2 median miss 63
   REAL ice 0.5   leaves 0.26 AUC 0.79 Brier  -209 [-457, -24] e-4 | energy -6.0% [-13.8, +0.5] median miss 53
   real ice 0.25  leaves 0.25 AUC 0.77 Brier  -134 [-256, -47] e-4 | energy -4.2% [-8.4, -1.0] median miss 58
   real ice 1.0   leaves 0.27 AUC 0.79 Brier  -104 [-491, +251] e-4 | energy -2.0% [-14.7, +8.8] median miss 55
   control -3 y   leaves 0.26 AUC 0.67 Brier   +58 [-100, +202] e-4 | energy +6.0% [+1.5, +12.2] median miss 71
   control -2 y   leaves 0.30 AUC 0.62 Brier  +302 [+96, +530] e-4 | energy +8.3% [+4.7, +12.2] median miss 69
   control -1 y   leaves 0.27 AUC 0.70 Brier   +25 [-158, +168] e-4 | energy +4.4% [+0.5, +8.9] median miss 69
   control +1 y   leaves 0.28 AUC 0.66 Brier  +264 [-28, +600] e-4 | energy +7.0% [+2.0, +13.1] median miss 71
   control +2 y   leaves 0.26 AUC 0.67 Brier   +80 [-29, +218] e-4 | energy +4.0% [+1.7, +6.9] median miss 62
   control +3 y   leaves 0.29 AUC 0.71 Brier   +92 [-118, +233] e-4 | energy +4.5% [+2.0, +7.9] median miss 67
```

## Starting the forecast once the iceberg has left the slope: not better (2026-12-24, paper/v3/after_leaving.py)
First saved start within 30 days after a real exit, against moving starts on the slope. Final blind model 2020-26 and earlier windows (v14 clouds).
- Weddell 90 d: error removed against no motion 65% [51, 75] (n 11) after leaving, 71% [59, 79] on the slope; earlier windows 66% (n 23) against 66%. Median miss 147 against 105 km, and 154 against 129 km.
- All Antarctica 90 d: 40% [-12, 68] (n 21) against 65%, and 55% [42, 64] (n 47) against 65%: difference -10 [-23, -1] in the earlier windows, so worse there.
- 1 year, 2020-26, Weddell: 78% [73, 86] against 70%, but only 8 starts, 5 families, and only icebergs still tracked a year later.
- Same answer without looking ahead (just crossed 2,000 m). Icebergs deep for over 30 days: 61% (2020-26) and 61% (earlier) in the Weddell Sea.
- Meaning: not knowing WHEN they leave is not the main error; the deep-water path is as uncertain. Agrees with the ceiling found before (leaving known: 90 d -8.5% in 2020-26, about 0 earlier).
```
2020-26 (blind) | 30 d | Weddell
   on the slope             n   90 fam 20 travelled  124 km, miss median   54 mean   69, miss/travelled 0.43, error removed 63% [57, 68], against slope +0 [+0, +0], inside 90% area 91%
   LEFT (known)             n   10 fam  8 travelled  177 km, miss median   96 mean  112, miss/travelled 0.54, error removed 55% [25, 73], against slope -8 [-38, +10], inside 90% area 90%
   crossed, no look ahead   n   14 fam 11 travelled  155 km, miss median   86 mean  102, miss/travelled 0.56, error removed 57% [33, 71], against slope -6 [-28, +8], inside 90% area 93%
   deep for >30 d           n   52 fam 14 travelled  105 km, miss median   73 mean   80, miss/travelled 0.69, error removed 53% [47, 58], against slope -10 [-17, -2], inside 90% area 94%

2020-26 (blind) | 30 d | all
   on the slope             n  156 fam 34 travelled  123 km, miss median   63 mean   81, miss/travelled 0.51, error removed 59% [50, 65], against slope +0 [+0, +0], inside 90% area 86%
   LEFT (known)             n   19 fam 10 travelled  161 km, miss median   98 mean  115, miss/travelled 0.61, error removed 45% [17, 64], against slope -14 [-41, +7], inside 90% area 84%
   crossed, no look ahead   n   26 fam 14 travelled  137 km, miss median   96 mean  111, miss/travelled 0.71, error removed 43% [17, 61], against slope -16 [-41, +3], inside 90% area 88%
   deep for >30 d           n  148 fam 23 travelled  114 km, miss median   92 mean  108, miss/travelled 0.81, error removed 43% [29, 55], against slope -16 [-32, +1], inside 90% area 88%

2020-26 (blind) | 90 d | Weddell
   on the slope             n   72 fam 17 travelled  347 km, miss median  105 mean  141, miss/travelled 0.30, error removed 71% [59, 79], against slope +0 [+0, +0], inside 90% area 93%
   LEFT (known)             n   11 fam  9 travelled  317 km, miss median  147 mean  163, miss/travelled 0.46, error removed 65% [51, 75], against slope -6 [-24, +12], inside 90% area 100%
   crossed, no look ahead   n   12 fam 10 travelled  326 km, miss median  159 mean  164, miss/travelled 0.49, error removed 66% [54, 75], against slope -5 [-21, +12], inside 90% area 100%
   deep for >30 d           n   37 fam 14 travelled  256 km, miss median  158 mean  158, miss/travelled 0.62, error removed 61% [47, 73], against slope -11 [-27, +7], inside 90% area 97%

2020-26 (blind) | 90 d | all
   on the slope             n  125 fam 27 travelled  347 km, miss median  136 mean  177, miss/travelled 0.39, error removed 65% [52, 73], against slope +0 [+0, +0], inside 90% area 86%
   LEFT (known)             n   21 fam 15 travelled  335 km, miss median  217 mean  262, miss/travelled 0.65, error removed 40% [-12, 68], against slope -25 [-78, +7], inside 90% area 76%
   crossed, no look ahead   n   26 fam 17 travelled  309 km, miss median  173 mean  256, miss/travelled 0.56, error removed 39% [-7, 67], against slope -26 [-72, +6], inside 90% area 81%
   deep for >30 d           n  115 fam 24 travelled  328 km, miss median  197 mean  249, miss/travelled 0.60, error removed 46% [20, 67], against slope -19 [-47, +10], inside 90% area 77%

2020-26 (blind) | 365 d | Weddell
   on the slope             n   47 fam 11 travelled 1170 km, miss median  306 mean  442, miss/travelled 0.26, error removed 70% [60, 78], against slope +0 [+0, +0], inside 90% area 89%
   LEFT (known)             n    8 fam  5 travelled 1046 km, miss median  282 mean  294, miss/travelled 0.27, error removed 78% [73, 86], against slope +8 [+1, +17], inside 90% area 100%
   crossed, no look ahead   n   10 fam  6 travelled 1046 km, miss median  282 mean  286, miss/travelled 0.27, error removed 77% [73, 82], against slope +8 [-0, +16], inside 90% area 100%
   deep for >30 d           n   22 fam  7 travelled  896 km, miss median  473 mean  561, miss/travelled 0.53, error removed 55% [36, 72], against slope -15 [-32, -1], inside 90% area 91%

2020-26 (blind) | 365 d | all
   on the slope             n   78 fam 17 travelled 1240 km, miss median  339 mean  481, miss/travelled 0.27, error removed 73% [65, 79], against slope +0 [+0, +0], inside 90% area 83%
   LEFT (known)             n   11 fam  7 travelled 1078 km, miss median  290 mean  337, miss/travelled 0.27, error removed 77% [70, 85], against slope +3 [-5, +13], inside 90% area 100%
   crossed, no look ahead   n   15 fam  9 travelled 1078 km, miss median  290 mean  329, miss/travelled 0.27, error removed 77% [69, 84], against slope +4 [-6, +12], inside 90% area 93%
   deep for >30 d           n   25 fam  9 travelled  916 km, miss median  511 mean  629, miss/travelled 0.56, error removed 51% [35, 67], against slope -22 [-37, -8], inside 90% area 80%

1992-99, 2010-17 | 30 d | Weddell
   on the slope             n  172 fam 15 travelled  111 km, miss median   65 mean   82, miss/travelled 0.59, error removed 58% [50, 64], against slope +0 [+0, +0], inside 90% area 92%
   LEFT (known)             n   26 fam 14 travelled  152 km, miss median   73 mean   89, miss/travelled 0.48, error removed 62% [53, 68], against slope +5 [-7, +13], inside 90% area 92%
   crossed, no look ahead   n   32 fam 14 travelled  142 km, miss median   72 mean   84, miss/travelled 0.51, error removed 63% [55, 71], against slope +5 [-5, +14], inside 90% area 94%
   deep for >30 d           n  369 fam 16 travelled  117 km, miss median   69 mean   78, miss/travelled 0.59, error removed 54% [49, 57], against slope -4 [-12, +4], inside 90% area 94%

1992-99, 2010-17 | 30 d | all
   on the slope             n  676 fam 34 travelled  126 km, miss median   67 mean   86, miss/travelled 0.53, error removed 61% [54, 64], against slope +0 [+0, +0], inside 90% area 91%
   LEFT (known)             n   55 fam 25 travelled  131 km, miss median   73 mean   88, miss/travelled 0.56, error removed 52% [40, 60], against slope -9 [-21, +2], inside 90% area 91%
   crossed, no look ahead   n   74 fam 25 travelled  129 km, miss median   73 mean   85, miss/travelled 0.57, error removed 55% [45, 62], against slope -6 [-15, +5], inside 90% area 92%
   deep for >30 d           n  780 fam 30 travelled  116 km, miss median   76 mean   96, miss/travelled 0.66, error removed 48% [43, 52], against slope -13 [-18, -7], inside 90% area 87%

1992-99, 2010-17 | 90 d | Weddell
   on the slope             n  135 fam 13 travelled  293 km, miss median  129 mean  156, miss/travelled 0.44, error removed 66% [61, 71], against slope +0 [+0, +0], inside 90% area 94%
   LEFT (known)             n   23 fam 12 travelled  398 km, miss median  154 mean  203, miss/travelled 0.39, error removed 66% [52, 75], against slope +0 [-18, +12], inside 90% area 87%
   crossed, no look ahead   n   28 fam 12 travelled  363 km, miss median  146 mean  193, miss/travelled 0.40, error removed 66% [54, 73], against slope -0 [-16, +10], inside 90% area 89%
   deep for >30 d           n  326 fam 15 travelled  309 km, miss median  140 mean  169, miss/travelled 0.45, error removed 61% [54, 66], against slope -4 [-14, +2], inside 90% area 93%

1992-99, 2010-17 | 90 d | all
   on the slope             n  575 fam 29 travelled  356 km, miss median  160 mean  201, miss/travelled 0.45, error removed 65% [61, 67], against slope +0 [+0, +0], inside 90% area 91%
   LEFT (known)             n   47 fam 23 travelled  352 km, miss median  182 mean  243, miss/travelled 0.52, error removed 55% [42, 64], against slope -10 [-23, -1], inside 90% area 81%
   crossed, no look ahead   n   63 fam 23 travelled  342 km, miss median  182 mean  240, miss/travelled 0.53, error removed 55% [44, 64], against slope -10 [-20, -1], inside 90% area 83%
   deep for >30 d           n  624 fam 27 travelled  307 km, miss median  157 mean  208, miss/travelled 0.51, error removed 54% [47, 61], against slope -11 [-17, -4], inside 90% area 86%
```

## How many days of known ice does a better forecast need? (2026-12-24, paper/v3/ice_lead.py)
Upper limit: a perfect ice forecast for the first N days, all moving icebergs, 0.5 x leftover ice drift, not tuned.
- 30 d energy, all: 10 known days -2.4% [-3.8, -1.2] / -1.5% [-2.2, -0.7] (2020-26 / 1992-2017); all 30 days -6.2% [-9.6, -3.2] / -4.2% [-6.3, -2.0].
- 90 d, all: 10 days -0.7 / -0.4%; 30 days -2.2 / -1.3%; all 90 days -6.1% [-8.9, -3.8] / -2.2% [-4.1, -0.0].
- **Deep water south of 60 S gains most, in both sets:** 30 d with 10 days -4.7% [-6.4, -3.0] / -3.2% [-4.5, -2.2], with all 30 days -14.0% [-18.8, -9.8] / -9.0% [-12.8, -6.1]. Weddell slope: -8.2% / -2.7% (second not clear).
- North of 60 S: nothing (no dense ice). Ice of one or two years earlier: worse or nothing.
- The gain grows roughly with the share of days known, so there is no shortcut: a short ice forecast gives a short gain. Past ice alone gave nothing (earlier test).
```
30 d | 2020-26 | all: n 638 fam 50 energy 54.3 median miss 58 mean 75
   ice known  5 d: REAL  -1.0% [-1.7, -0.3] miss 55/74 | -1 y  +0.6% [-0.2, +1.3] -2 y  +1.2% [+0.8, +1.7]
   ice known 10 d: REAL  -2.4% [-3.8, -1.2] miss 55/73 | -1 y  +1.5% [+0.5, +2.5] -2 y  +2.4% [+1.6, +3.4]
   ice known 20 d: REAL  -4.3% [-6.9, -2.0] miss 53/71 | -1 y  +3.8% [+2.2, +5.7] -2 y  +4.6% [+3.2, +6.1]
   ice known 30 d: REAL  -6.2% [-9.6, -3.2] miss 51/69 | -1 y  +5.6% [+3.3, +7.9] -2 y  +6.7% [+4.9, +8.8]

30 d | 2020-26 | Weddell slope: n 90 fam 20 energy 51.7 median miss 54 mean 69
   ice known  5 d: REAL  -2.5% [-5.1, -0.2] miss 53/67 | -1 y  +0.5% [-2.3, +2.6] -2 y  +2.3% [+1.2, +3.5]
   ice known 10 d: REAL  -4.0% [-7.4, -1.1] miss 49/65 | -1 y  -0.4% [-4.2, +2.2] -2 y  +2.9% [+0.6, +6.3]
   ice known 20 d: REAL  -8.0% [-12.6, -3.8] miss 45/61 | -1 y  +1.6% [-2.0, +4.7] -2 y  +5.1% [+1.8, +8.4]
   ice known 30 d: REAL  -8.2% [-14.4, -1.8] miss 43/60 | -1 y  +1.7% [-3.9, +7.1] -2 y  +9.5% [+5.9, +12.9]

30 d | 2020-26 | deep south of 60S: n 140 fam 23 energy 67.0 median miss 81 mean 93
   ice known  5 d: REAL  -2.1% [-3.1, -0.9] miss 82/91 | -1 y  +0.1% [-1.6, +1.4] -2 y  +0.2% [-0.9, +1.3]
   ice known 10 d: REAL  -4.7% [-6.4, -3.0] miss 78/88 | -1 y  +3.0% [+1.6, +4.2] -2 y  +1.4% [-0.8, +4.0]
   ice known 20 d: REAL  -9.3% [-12.9, -5.9] miss 73/83 | -1 y  +6.0% [+3.6, +8.4] -2 y  +4.1% [+0.4, +8.1]
   ice known 30 d: REAL -14.0% [-18.8, -9.8] miss 71/78 | -1 y  +7.2% [+2.9, +10.5] -2 y  +7.2% [+3.5, +11.4]

30 d | 2020-26 | north of 60S: n 44 fam 4 energy 109.9 median miss 143 mean 158
   ice known  5 d: REAL  +0.0% [+0.0, +0.0] miss 143/158 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 10 d: REAL  +0.0% [+0.0, +0.0] miss 143/158 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 20 d: REAL  +0.0% [+0.0, +0.0] miss 143/158 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 30 d: REAL  +0.0% [+0.0, +0.0] miss 143/158 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]

30 d | 1992-2017 | all: n 2571 fam 71 energy 53.9 median miss 55 mean 74
   ice known  5 d: REAL  -0.7% [-1.1, -0.3] miss 54/73 | -1 y  +0.9% [+0.5, +1.3] -2 y  +0.8% [+0.3, +1.3]
   ice known 10 d: REAL  -1.5% [-2.2, -0.7] miss 54/72 | -1 y  +2.0% [+1.4, +2.8] -2 y  +1.7% [+1.2, +2.4]
   ice known 20 d: REAL  -3.0% [-4.7, -1.5] miss 54/71 | -1 y  +4.4% [+3.4, +5.7] -2 y  +3.7% [+2.6, +4.8]
   ice known 30 d: REAL  -4.2% [-6.3, -2.0] miss 53/71 | -1 y  +6.4% [+5.1, +7.9] -2 y  +5.8% [+4.2, +7.3]

30 d | 1992-2017 | Weddell slope: n 172 fam 15 energy 59.4 median miss 65 mean 82
   ice known  5 d: REAL  +0.3% [-0.4, +1.7] miss 64/82 | -1 y  +1.1% [+0.1, +2.6] -2 y  -0.3% [-1.5, +1.4]
   ice known 10 d: REAL  +0.0% [-1.3, +1.9] miss 63/82 | -1 y  +2.2% [+0.9, +3.8] -2 y  -0.5% [-2.5, +1.8]
   ice known 20 d: REAL  -1.1% [-2.9, +1.7] miss 64/81 | -1 y  +3.6% [+1.7, +6.5] -2 y  +1.3% [-2.1, +5.9]
   ice known 30 d: REAL  -2.7% [-4.8, +0.2] miss 62/79 | -1 y  +7.2% [+4.2, +10.7] -2 y  +3.1% [-0.5, +8.9]

30 d | 1992-2017 | deep south of 60S: n 801 fam 29 energy 64.2 median miss 73 mean 87
   ice known  5 d: REAL  -1.3% [-2.2, -0.6] miss 72/86 | -1 y  +0.5% [-0.2, +1.2] -2 y  +0.1% [-0.7, +0.7]
   ice known 10 d: REAL  -3.2% [-4.5, -2.2] miss 70/84 | -1 y  +1.5% [+0.7, +2.4] -2 y  +1.1% [-0.0, +2.2]
   ice known 20 d: REAL  -6.4% [-9.3, -4.4] miss 66/81 | -1 y  +3.1% [+1.8, +4.7] -2 y  +2.8% [+0.9, +4.4]
   ice known 30 d: REAL  -9.0% [-12.8, -6.1] miss 65/78 | -1 y  +5.0% [+3.1, +7.1] -2 y  +5.3% [+2.7, +7.9]

30 d | 1992-2017 | north of 60S: n 118 fam 15 energy 107.5 median miss 125 mean 149
   ice known  5 d: REAL  +0.1% [+0.0, +0.3] miss 125/149 | -1 y  +0.1% [+0.0, +0.3] -2 y  -0.0% [-0.0, +0.0]
   ice known 10 d: REAL  -0.1% [-0.3, +0.0] miss 125/148 | -1 y  +0.3% [+0.0, +0.6] -2 y  -0.0% [-0.0, +0.0]
   ice known 20 d: REAL  -0.0% [-0.1, +0.0] miss 125/148 | -1 y  +0.3% [+0.0, +0.7] -2 y  +0.1% [+0.0, +0.1]
   ice known 30 d: REAL  -0.4% [-0.9, +0.0] miss 125/148 | -1 y  +0.1% [+0.0, +0.3] -2 y  +0.1% [+0.0, +0.2]

90 d | 2020-26 | all: n 517 fam 48 energy 124.3 median miss 128 mean 173
   ice known  5 d: REAL  -0.4% [-0.7, -0.1] miss 128/172 | -1 y  +0.1% [-0.4, +0.5] -2 y  +0.3% [+0.0, +0.6]
   ice known 10 d: REAL  -0.7% [-1.2, -0.2] miss 124/172 | -1 y  -0.1% [-0.7, +0.5] -2 y  +0.4% [-0.0, +0.9]
   ice known 20 d: REAL  -1.5% [-2.3, -0.7] miss 123/170 | -1 y  +0.2% [-0.9, +1.2] -2 y  +0.9% [+0.2, +1.7]
   ice known 30 d: REAL  -2.2% [-3.5, -1.3] miss 122/169 | -1 y  -0.1% [-1.4, +1.3] -2 y  +1.5% [+0.5, +2.7]
   ice known 60 d: REAL  -4.2% [-6.5, -2.3] miss 116/165 | -1 y  +1.0% [-1.1, +3.0] -2 y  +2.2% [+0.7, +4.0]
   ice known 90 d: REAL  -6.1% [-8.9, -3.8] miss 115/162 | -1 y  +1.7% [-1.0, +4.1] -2 y  +3.7% [+1.2, +6.4]

90 d | 2020-26 | Weddell slope: n 72 fam 17 energy 101.8 median miss 105 mean 141
   ice known  5 d: REAL  -0.4% [-1.1, +0.4] miss 105/140 | -1 y  -0.2% [-1.6, +0.8] -2 y  -0.0% [-1.0, +1.0]
   ice known 10 d: REAL  -1.3% [-3.0, +0.1] miss 101/138 | -1 y  -1.0% [-2.7, +0.2] -2 y  +0.9% [-0.7, +2.9]
   ice known 20 d: REAL  -1.5% [-4.0, +1.7] miss 102/138 | -1 y  -0.3% [-1.7, +0.7] -2 y  +0.6% [-2.4, +3.8]
   ice known 30 d: REAL  -2.4% [-5.7, +1.6] miss 99/136 | -1 y  -0.6% [-3.8, +1.7] -2 y  +2.5% [-1.9, +7.1]
   ice known 60 d: REAL  -6.6% [-12.1, -2.2] miss 98/130 | -1 y  +1.3% [-3.0, +4.9] -2 y  +3.2% [-0.2, +7.1]
   ice known 90 d: REAL -11.0% [-17.6, -5.4] miss 96/122 | -1 y  +5.0% [+0.2, +9.5] -2 y  +5.4% [+1.0, +9.8]

90 d | 2020-26 | deep south of 60S: n 118 fam 23 energy 140.6 median miss 165 mean 193
   ice known  5 d: REAL  -0.4% [-1.0, +0.2] miss 161/192 | -1 y  -0.1% [-1.1, +0.9] -2 y  +0.4% [-0.3, +1.2]
   ice known 10 d: REAL  -1.0% [-1.8, -0.1] miss 158/191 | -1 y  -0.1% [-1.4, +1.3] -2 y  -0.2% [-1.2, +1.0]
   ice known 20 d: REAL  -3.0% [-4.3, -1.7] miss 156/187 | -1 y  +0.2% [-2.1, +2.4] -2 y  +0.4% [-1.2, +2.4]
   ice known 30 d: REAL  -3.4% [-5.5, -1.5] miss 162/186 | -1 y  +0.1% [-2.9, +3.1] -2 y  +1.8% [-0.3, +4.4]
   ice known 60 d: REAL  -7.5% [-11.9, -3.5] miss 135/176 | -1 y  +2.5% [-2.2, +6.6] -2 y  +4.3% [+1.3, +7.7]
   ice known 90 d: REAL -10.1% [-15.8, -5.2] miss 128/171 | -1 y  +3.5% [-1.3, +7.4] -2 y  +8.4% [+4.1, +12.5]

90 d | 2020-26 | north of 60S: n 32 fam 4 energy 341.8 median miss 540 mean 475
   ice known  5 d: REAL  +0.0% [+0.0, +0.0] miss 540/475 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 10 d: REAL  +0.0% [+0.0, +0.0] miss 540/475 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 20 d: REAL  +0.0% [+0.0, +0.0] miss 540/475 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 30 d: REAL  +0.0% [+0.0, +0.0] miss 540/475 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 60 d: REAL  +0.0% [+0.0, +0.0] miss 540/475 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 90 d: REAL  +0.0% [+0.0, +0.0] miss 540/475 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]

90 d | 1992-2017 | all: n 2188 fam 69 energy 121.8 median miss 120 mean 167
   ice known  5 d: REAL  -0.1% [-0.3, +0.1] miss 122/167 | -1 y  +0.2% [-0.0, +0.3] -2 y  +0.2% [-0.1, +0.4]
   ice known 10 d: REAL  -0.4% [-0.7, -0.0] miss 122/167 | -1 y  +0.4% [+0.2, +0.7] -2 y  +0.3% [-0.0, +0.6]
   ice known 20 d: REAL  -0.8% [-1.3, -0.2] miss 121/166 | -1 y  +0.9% [+0.4, +1.3] -2 y  +0.8% [+0.2, +1.2]
   ice known 30 d: REAL  -1.3% [-2.1, -0.4] miss 120/165 | -1 y  +1.4% [+0.8, +1.9] -2 y  +1.2% [+0.4, +1.8]
   ice known 60 d: REAL  -1.9% [-3.5, -0.3] miss 117/164 | -1 y  +3.5% [+2.0, +4.7] -2 y  +2.4% [+0.9, +3.7]
   ice known 90 d: REAL  -2.2% [-4.1, -0.0] miss 117/163 | -1 y  +5.0% [+2.7, +6.6] -2 y  +3.9% [+1.7, +5.8]

90 d | 1992-2017 | Weddell slope: n 135 fam 13 energy 112.7 median miss 129 mean 156
   ice known  5 d: REAL  +0.1% [-0.6, +0.9] miss 130/156 | -1 y  -0.1% [-0.7, +0.5] -2 y  +0.3% [-0.6, +1.1]
   ice known 10 d: REAL  -0.4% [-1.2, +0.5] miss 128/156 | -1 y  -0.3% [-1.5, +0.5] -2 y  +0.3% [-1.1, +1.5]
   ice known 20 d: REAL  -0.4% [-1.7, +1.4] miss 129/155 | -1 y  -0.5% [-2.6, +1.1] -2 y  +1.0% [-0.8, +3.1]
   ice known 30 d: REAL  -1.1% [-2.7, +1.2] miss 127/154 | -1 y  +0.6% [-1.6, +2.3] -2 y  +2.3% [-0.0, +4.5]
   ice known 60 d: REAL  -1.8% [-4.8, +2.2] miss 126/151 | -1 y  +5.1% [+1.6, +9.2] -2 y  +3.8% [+0.4, +8.1]
   ice known 90 d: REAL  -3.6% [-8.0, +1.7] miss 118/146 | -1 y  +6.6% [+2.6, +11.6] -2 y  +6.4% [+1.6, +13.1]

90 d | 1992-2017 | deep south of 60S: n 684 fam 28 energy 155.2 median miss 155 mean 209
   ice known  5 d: REAL  -0.2% [-0.5, +0.2] miss 153/209 | -1 y  +0.2% [-0.2, +0.6] -2 y  -0.2% [-0.6, +0.1]
   ice known 10 d: REAL  -0.7% [-1.3, -0.1] miss 155/208 | -1 y  +0.3% [-0.1, +0.7] -2 y  -0.0% [-0.6, +0.5]
   ice known 20 d: REAL  -1.6% [-2.7, -0.7] miss 153/206 | -1 y  +0.4% [-0.1, +0.9] -2 y  +0.2% [-1.1, +1.2]
   ice known 30 d: REAL  -2.9% [-4.6, -1.4] miss 150/203 | -1 y  +0.6% [-0.3, +1.6] -2 y  +0.4% [-1.3, +1.8]
   ice known 60 d: REAL  -4.8% [-7.4, -2.2] miss 147/198 | -1 y  +1.5% [-0.5, +3.3] -2 y  +1.3% [-1.8, +3.9]
   ice known 90 d: REAL  -5.4% [-9.0, -2.2] miss 145/197 | -1 y  +1.8% [-1.0, +4.4] -2 y  +2.6% [-1.6, +6.3]

90 d | 1992-2017 | north of 60S: n 59 fam 12 energy 179.1 median miss 238 mean 244
   ice known  5 d: REAL  +0.0% [+0.0, +0.0] miss 238/244 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 10 d: REAL  +0.0% [+0.0, +0.0] miss 238/244 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 20 d: REAL  +0.0% [+0.0, +0.0] miss 238/244 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 30 d: REAL  +0.0% [+0.0, +0.0] miss 238/244 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 60 d: REAL  +0.0% [+0.0, +0.0] miss 238/244 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
   ice known 90 d: REAL  +0.0% [+0.0, +0.0] miss 238/244 | -1 y  +0.0% [+0.0, +0.0] -2 y  +0.0% [+0.0, +0.0]
```


## Were the six windows of Figure 1 cherry-picked? (2026-12-24, paper/v3/d32_windows.py)
Picked by rule (first usable start, then the next at least 90 days later), never by score, but the rule left out the worst one. All 8 usable D32 forecasts (moving start, end known): median miss 70 km, 7 of 8 real positions inside the 90% area; the six drawn: 61 km, 6 of 6. Skipped: 2024-11-24 (74 km, inside) and 2025-04-24 (320 km, OUTSIDE). Three sets of six are possible, medians 61-78 km; ours is the best of the three. Three starts not moving but end known: 122, 400, 226 km, all inside. Gaps: 103 days without data from 2023-07-18, unknown ends for the early 2024 starts. Mockup with all eight: fig_open_all8.py.
D32 released once in Nov 2022 (paper/v3/fig_d32_once.py, saved paths): the middle simulation follows the same route along the slope but is off in time: 666, 781, 593 km after 1, 2, 3 years and 1,109 km at the end (3.4 years, real displacement 4,346 km). Always inside the 90% area, which by then spans most of the Weddell Sea. The real iceberg leaves the slope; the middle simulation stays on it. One iceberg; for all 59 releases see the entry on to_the_end (median 1,027 against 1,734 km, 54% inside).
Same run every 3 months (d32_once.png redrawn): miss 161, 75, no data, 666, 878, 1182, no data, 781, 384, 290, 136, 593, 989 km at months 3-39, 1,109 km at the end. The miss comes from stops at different times: the real iceberg barely moved between months 6 and 12 (730 to 737 km from the start) while the simulated one went on; the simulated one barely moved between months 24 and 30 while the real one caught up. One iceberg, one simulation of 300: an illustration, not a test.

## Radar tracks shared privately by other authors (2026-12-26/27)
Three checks were made on tracks that are not public. Results and scripts are kept off GitHub until the authors agree. No result elsewhere in this log uses these tracks.

## Small icebergs: pace against the pack ice, two sources of tracks (2026-12-26)
- **Own tracks from Sentinel-1, pilot: works on the third try.** 80 images, March to May 2019, 410 x 410 km off the Larsen C Ice Shelf, 100 m pixels. First try failed (30 of 40 links right, neighbours 0.47). Second try, tracks of 6+ links, failed one of three tests (34 of 40; the rest mostly edges of land or of A68a). Third try, edges and possible floes removed by eye: 28 of 29 right with 10 of 10 decoys caught, neighbours 0.92, A68b within 5.0 km (median) of our ASCAT track.
- **Yield:** 42 tracks, 0.8 to 12 km2, 6 to 46 days, 29 of them moving; some are the same iceberg picked up again. The cleaning by eye is not automatic yet.
- **Pace: undecided by the rule.** Iceberg against ice motion in the same images: slope 0.89 [0.76, 0.94] (needed: all above 0.8). Wrong-date control 0.00. Points to small icebergs moving nearly with the pack ice, unlike giants (0.52, other method and years), but only 11 independent groups, one region, one season. A dropped floe or a kept one would shift this.
- **Side finding:** our ASCAT positions of A68b are about 30 km off in the first 5 weeks of March-April 2019; radar and NIC agree within 1.4 km.
- Scripts: paper/v3/s1_get.py, s1_common.py, s1_track.py, s1_check.py, s1_check2.py, s1_check3.py, s1_pace.py.

## Small icebergs keep pace with the ice around them; the distant ice we used for giants overstates the lag (2026-12-26)
- **More tracks:** Sentinel-1, March to May, two boxes of 410 km. South-western Weddell Sea 2018, 2019, 2020, 2021, 2025, 2026; off Larsen C 2018, 2020, 2021. Automatic filter frozen on the pilot. Left out by the rule: sw2018 (neighbours 0.44, although 21 of 22 pairs right by eye), sw2021 (8 of 9), lc2020 (land, floes), lc2021 (about half look like ice floes), lc2018 and sw2026 (nothing moving).
- **Small icebergs (1 to 10 km2) keep pace: 1.01 [0.99, 1.03]**, 31 tracks, 24 groups, seasons 2019, 2020, 2025, ice about 9 km away in the same images. Control 0.00 [-0.16, 0.16]. All south-western seasons 0.97 [0.93, 1.00]. They move with the ice (slope near 1) or sit still (near 0, five or six groups in 2018), rarely in between.
- **With the giants' ice data the same small icebergs give 0.57 [0.41, 0.72]** (ice-motion product averaged 100 to 250 km away). So the comparison "small 1, giants about half" is NOT shown, and part of the giants' lag may come from ice far from the coast moving faster than the ice next to the iceberg. Buoys (1.11 to 1.13) did not reveal this. Not checked why; buoys may sit further from the coast.
- **A68b, one giant:** 0.56 [0.40, 0.89] against ice 12 to 24 km away, 0.03 against the distant ice. Leaves the giants' lag open.
- **Open, matters for the paper:** section 3.2 says giants lag the pack ice, least in deep water. Test needed: several giants against nearby ice in radar images, in shallow and deep water.
- **Other satellites:** optical (Landsat, Sentinel-2) 11 to 36 days per summer, too few; ALOS radar at most 28 days a year; RADARSAT-1 none listed here; NISAR from June 2026 (free NASA login); Envisat 2002-2012 (free ESA login), coverage not checked.
- Scripts: paper/v3/s1_filter.py, s1_season.py, s1_pace_all.py, s1_ring.py, s1_a68b.py.

## Giants do lag the ice next to them, but the depth pattern is not confirmed (2026-12-26)
- **Test:** 473 Sentinel-1 image pairs, 0.9 to 4 days apart, April to October 2015-2020, chosen from the moves behind paper section 3.2. Giant and ice measured in the same two images. 339 usable, 280 with enough ice 20 to 45 km from the edge, 27 families. Not usable: giant not found 68, not matched 59, failed the return check 7. Eye check 37 of 40 right, decoys 10 of 10.
- **LAG STANDS (rule: interval below 0.8): 0.58 [0.46, 0.71].** Ice 5-20 km away 0.67 [0.55, 0.77], 45-90 km 0.53 [0.42, 0.67]. Control with ice of another pair 0.04 [-0.05, 0.13]. Only moving giants 0.65 [0.54, 0.77]; strictest ice quality 0.69 [0.53, 0.84] (interval passes 0.8, not the primary test).
- **Distant ice overstates the lag a little:** same pairs, ring 0.48, near ice 0.58, difference 0.10 [0.01, 0.23].
- **DEPTH NOT CONFIRMED.** Near ice: under 1000 m 0.66 [0.34, 0.85], 1000-3000 m 0.53 [0.33, 0.72], over 3000 m 0.58 [0.45, 0.77]; deep minus shallow -0.08 [-0.33, 0.31]. The ring on the same pairs gives 0.38, 0.43, 0.66, the pattern of the paper. In shallow water the distant ice moves 4.2 km/day and the near ice 1.8, so the paper's depth pattern probably comes largely from the distant ice. The interval is wide: a real depth effect is not excluded.
- **Lag means weaker response, not lower speed:** median speed of giants 3.0 km/day, near ice 3.1. Over 1000-3000 m giants move faster than the ice (3.4 against 2.2).
- **Small against giant:** small icebergs 1.01 [0.99, 1.03] with ice 9 km away, giants 0.67 with ice 5-20 km away. Different areas, months and years, so size is likely but not isolated.
- Differs from the paper: raw motion over 1 to 4 days, not 10-day departures from the average.
- Scripts: paper/v3/s1_giants.py, s1_giants_eye.py, s1_giants_pace.py. Data: raw/s1/giants/.

## Runs of optical photos: one iceberg that does not lag (2026-12-26)
- **Archive:** 2698 clear Landsat 8/9 and Sentinel-2 photos of 142 giants in ice (September to March, cloud under 30%), 129 runs of 3 or more photos with gaps up to 4 days, some with 5 to 7 photos in a week. List: raw/s1/giants/photos.parquet. In many runs the iceberg does not move.
- **A74b, southern Weddell Sea, water 330 to 340 m:** November 2022, dense ice, 4 days: iceberg 14.2 km, ice 20-45 km away 13.5 km. February 2023, looser ice, 4 days: iceberg 25.5 km, ice 5-20 km away 17.7, 20-45 km away 15.8 km; the iceberg went north, the ice north-west.
- **Meaning:** one iceberg, two calm clear periods chosen for photo quality, so not a test of the average (0.58). It shows that a giant can keep pace with the ice or outrun it. Clear days may favour calm weather, when wind pushes the ice less. Idea, untested: the lag appears mainly when wind drives the ice.
- Scripts: paper/v3/photo_runs.py, photo_get.py, photo_lag.py, fig_photo_run.py, fig_radar_photo.py (radar beside photo, B46).

## Wind is not the main cause of the giants' lag, and 0.58 probably overstates that lag (2026-12-26)
- **Rule result: wind contributes, no more.** The gap between nearby ice and giant points downwind, 0.18 [0.07, 0.32] km/day per m/s of wind (control 0.08 upwind, interval includes 0), but wind explains only 4% of the gap. Adding wind lowers the ice slope from 0.58 to 0.49 instead of raising it to 1. Calm half 0.52, windy half 0.60, difference +0.07 [-0.11, 0.20]. The idea "the lag appears mainly on windy days" is rejected.
- **Wind moves giants too:** nearby ice 0.64 km/day per m/s, giants 0.51, about 0.7% and 0.6% of wind speed.
- **CORRECTION, exploratory:** scatter in the ice motion (ice 20-45 km away is not exactly the ice at the iceberg) pulls a plain slope below its true value. Using only the ice motion shared with an independent record: with wind 0.77 [0.60, 0.94], with ice-motion maps 0.83 [0.66, 0.99]; ice 5-20 km away 0.80 [0.62, 1.00] and 0.88 [0.70, 1.08]. So giants probably follow about 0.8 of the ice motion, and the lag is small. These values may be a little high, because wind and large-scale currents also push the giant directly.
- **Consequence:** "LAG STANDS 0.58" above passed its rule, but the rule did not allow for this scatter. The paper's 0.31 to 0.72 from distant ice have the same weakness. Do not quote 0.58 as the share of ice motion that giants follow.
- Scripts: paper/v3/s1_giants_wind.py, s1_giants_iv.py.

## New years 2021-2025: giants move almost fully with the ice beside them; no lag confirmed (2026-12-26)
- **NUMBERS REPLACED the same day:** part of the "nearby ice" was ice fixed to the coast. See "The denser the ice".
- **Corrected share of nearby ice motion:** 0.93 [0.80, 1.10] with ice maps, 0.91 [0.77, 1.03] with wind; plain 0.76 [0.64, 0.85]. 172 pairs, 31 families. New families only: 0.94 and 0.90.
- **By the rule:** "about 0.8" passes only at the edge; the lag itself is NOT confirmed, both intervals include 1. The scatter effect is confirmed (+0.18 [0.07, 0.36]).
- **The correction works:** with ice 5-20 km away in place of the giant it returns 1.03 and 1.02, while the plain slope gives 0.93.
- **All years, 452 pairs:** 0.88 [0.77, 1.00] and 0.83 [0.72, 0.96]. Best statement: 0.8 to 0.95, a small lag at most. Over 3000 m 0.75 [0.65, 0.86] and 0.76 [0.64, 0.87] (69 pairs, exploratory): if a lag exists it is in deep water, the opposite of paper section 3.2.
- Scripts: paper/v3/s1_giants.py (GNEW=1), s1_giants_new.py. Ice cover 2024-2025: NSIDC CDR v6, raw/seaice_v6.

## Where giants break, how they spin, how their shape changes (2026-12-26)
- **Breaks (78 events, 31 families, 9 per 100 berg-years; only pieces big enough to be named):** moving giants 13.5 per 100 berg-years, stuck 3.0, ratio 4.6 [2.7, 9.9] (a look, not a pre-set test; recent motion unknown for 20 breaks). First year of life 19.9, later 7.3. No preferred places once time spent is counted; no simple latitude pattern. North of 60 S 27.7 [2.7, 66.9], few families. Season flat.
- **Spin (527 radar pairs, 54 families, April-October):** anticlockwise seen from above the South Pole, mean 1.8 [1.4, 2.2] degrees a day; 69% of clear turns [64, 73]; 39 of 54 families; both periods and all three sectors. Still giants 0.4 [-0.1, 1.0]. Direction checked by eye on 4 pairs. Typical turn 1.8 degrees a day, 10% over 8. The sense persists weakly after 5-20 days (0.19 [0.07, 0.32]). Cause unknown.
- **Orientation:** the long axis follows neither the motion nor the depth contours.
- **Shape:** B39 kept its area for 5 years (about 88 km2, 2018-2023); B41 went from about 83 to 53 km2 between June 2018 and April 2019; C34 from about 100 to 62 km2, 2018-2020; A23a stable at about 4000 km2, 2016-2023. B43 not usable, the outline catches neighbours.
- Scripts: paper/v3/breaks.py, spin.py, spin_check.py, fig_shapes.py.

## Against Lichey & Hellmer (2001), who lock giants to dense ice (2026-12-26)
- **NUMBERS REPLACED the same day:** part of the "nearby ice" was ice fixed to the coast. See "The denser the ice".
- Their model sets iceberg velocity = ice velocity at 90% cover or more when ice strength passes a threshold (best 13,000 N/m). It is an assumption tuned on one iceberg (C-7, 1989-1992), with modelled ice; no lag was measured. With their formula and ice 0.8-1 m thick, that threshold needs about 98-99% cover (own calculation).
- Radar pairs by cover (s1_lock.py, rule first): 86-95% 0.87 [0.56, 1.40], 95-98% 0.82 [0.69, 1.02], 98% or more 0.95 [0.84, 1.13] with ice maps and 0.86 [0.69, 1.00] with wind. UNDECIDED: compatible with full locking in the densest ice, no proof of it, and no shown change with cover.
- Paper section 4.1 says that models that lock giants "would overstate its pull": no longer supported.

## Tracks missing from our set, and the Brunt season claim of Lichey & Hellmer (2001) (2026-12-26)
- **Our track set keeps scatterometer positions only.** The same database has 27,410 more positions known only from the US National Ice Center (or left out), 242 icebergs, 86 in the Weddell Sea, mostly 1983-1991: C-7's Weddell crossing, B-4, A20, A23, A24, A25 (paper/v3/nic_tracks.py -> out/nic_extra.parquet). About weekly, coarse: for maps and routes, not for the fit.
- **Origin decides where they leave the slope, now with 17 more icebergs (to 2019):** from the east 23 south of 66 S and 8 at the Peninsula tip; from the Weddell Sea 6 and 32. First leaver per family 11/6 against 4/15, Fisher p 0.01. (fig_weddell_origin_all.py)
- **Counts corrected (same day):** pieces of B, C and D icebergs now count as from the east even when first seen in the Weddell Sea (D33C, B15Y), and departures during gaps over 45 days are dropped. To 2019: east 22 / 6, Weddell 6 / 28, families 11/4 against 4/13, p 0.006. 2020-2026: 14 / 1 and 1 / 10. All years, 138 icebergs: 36 / 7 and 7 / 38. Map: fig_weddell_all.py all -> out/weddell_all_all.png.
- **Season of arrival off the Brunt Ice Shelf does not decide the route:** their model sends early-winter arrivals onto the southern shelf. Real tracks, April-July 2 of 12 onto the shelf, rest of the year 9 of 31, difference -0.12 [-0.37, 0.13]. Few cases: a moderate effect cannot be excluded. (brunt_season.py, rule first)

## The denser the ice, the more giants move with it (2026-12-26, replaces today's earlier numbers)
- **Fault found by plotting:** in 54 of 452 radar pairs the ice 20-45 km away was ice fixed to the coast, not drifting pack ice. Zeros in the ice motion push the scatter-corrected slope up. Patches that moved under 0.35 km are now dropped (s1_drifting.py); 427 pairs, 50 families remain. The 2015-2020 numbers logged earlier (0.83, 0.77) had the same fault.
- **All years:** 0.77 [0.68, 0.87] with ice maps, 0.71 [0.61, 0.80] with wind: giants lag by 20-30% on average. New years alone 0.86 [0.74, 1.03] and 0.82 [0.69, 0.92].
- **By ice cover:** 86-95% 0.58 [0.44, 0.80] / 0.46 [0.31, 0.65]; 95-98% 0.76 [0.64, 0.91] / 0.74 [0.63, 0.88]; 98% or more 0.94 [0.82, 1.09] / 0.85 [0.69, 0.99]. Densest minus loosest 0.34 [0.10, 0.56] / 0.39 [0.16, 0.59], rule written before the first run; same with a 1 km filter.
- **Meaning:** supports the idea of Lichey & Hellmer (2001) that dense ice captures giants, as a gradual change with cover rather than a switch at 90%. Full locking at 98% or more is possible, not proven.
- **Depth (exploratory):** under 1000 m 0.90 / 0.87, 1000-3000 m 0.66 / 0.54, over 3000 m 0.75 / 0.76. The claim that the lag is largest in shallow water is not supported.
- Limits: repaired after seeing results; cover is a monthly mean; ice thickness unknown; dense ice also lies in particular places, so cover and place are not separated.
- Figures: fig_with_ice.py, fig_spin.py.

## Off the Brunt Ice Shelf, the direction the wind and ice move decides the route, not how much ice there is (2026-12-26)
Fairer test of Lichey & Hellmer (2001): the ice itself instead of the month. 43 giants arriving from the east, 11 went onto the southern shelf. Two predictors named before the run (brunt_ice.py), then five attempts to break the one that passed, rules first (brunt_break.py).
- **Ice cover: NO.** AUC 0.38 [0.17, 0.57]. Shelf route 4 of 22 at 90% cover or more, 7 of 21 below. Thickening to the next month: 0.42 [0.17, 0.59].
- **Ice motion towards the shelf (mean of the 30 days from arrival, 100-250 km away): YES.** AUC 0.80 [0.56, 0.92]; same dates in wrong years 0.52. Shelf route by speed of the ice towards the shelf: 1 of 13 under 1.3 km/day, 2 of 14 at 1.3-3.0, 7 of 14 over 3.0 (exact thirds: 1 of 14, 2 of 13, 7 of 14).
- **Holds** by season instead of family 0.80 [0.55, 0.94], without B15 0.75, without Feb-Mar 2022 0.77, 0 of 15 common year shifts as high, and with the ERA5 wind 0.82 [0.70, 0.95].
- **Weak points:** wind and ice push correlate at 0.91, so they cannot be told apart. Without B15 or without Feb-Mar 2022 the interval touches 0.49. With latitude taken out 0.76 [0.46, 0.91]. First 10 days 0.70 [0.45, 0.85] and the 30 days BEFORE arrival 0.66 [0.49, 0.96] are not clear: this explains the route afterwards, it does not yet forecast it.
- **Shelf definition** (brunt_defs.py): five versions give 0.70 to 0.81, but the interval includes 0.5 in three (74.5 S, 75 S, 30 days under 600 m). Map: fig_brunt.py.
- **Meaning:** supports their mechanism (wind-driven ice carries giants onto the shelf), not their cue (dense winter ice, season).
- **Main version from now on: 46 icebergs** (48 for cover and wind). Five filed as "unknown" (A61, B15AA, B15B, B15L, C16) were followed about 700 days or more and never went onto the shelf, so they count as NOT. Ice motion 0.81 [0.58, 0.93]; 1 of 15, 2 of 17, 7 of 14 by speed (under 1.3, 1.3-3.0, over 3.0 km/day). Cover 0.39 [0.17, 0.56]. Season 2 of 13 against 9 of 35. Without B15 0.76 [0.50, 0.95]. Shelf definitions 0.72 to 0.82, interval includes 0.5 in two. The numbers above are for the first 41/43.
- **Chance against ice speed** (fig_brunt_prob.py, logistic fit, not a preregistered test): 4% [0, 13] at 0 km/day, 15% [3, 26] at 2, 42% [17, 61] at 4, 75% [30, 94] at 6. Slope 0.71 [0.24, 1.38] per km/day.
- **Two layers, ice across the slope against transport along it** (brunt_layers.py): only the first shows. Ice motion across the local depth contours towards shallow water 0.83 [0.69, 0.94], wrong years 0.53. Speed along the slope before arrival, ice removed: 0.45 [0.15, 0.63]; adding it, or the ice motion along the slope, does not improve the fit (left-out families). Weak test: 10 shelf cases and no measured current. Seen afterwards, not tested: 0 of 18 went onto the shelf when the ice moved off the slope faster than 1.5 km/day, 10 of 28 otherwise.
- **Is the ice's push weaker across the depth contours than along them?** (paper/v3/slope_response.py) **No.** At 500-2,000 m, response across 0.48 [0.38, 0.55], along 0.47 [0.42, 0.54] with the wind as instrument; difference -0.02 [-0.09, 0.11]. A hint at 1,000-2,000 m (0.41 against 0.54) does not clearly beat contours of a wrong place.
- No later paper retesting the claim was found (103 citing papers, mostly by title and abstract).

## What keeps icebergs on the slope? Five tests (2026-12-26, paper/v3/slope_*.py)
Free starts at 500-2,000 m of water. Rules in PREREG. Tests 2-5 were each suggested by the one before.

| Idea | Result |
|---|---|
| Ice pushes less across the contours than along them (slope_response.py) | No: 0.48 against 0.47 |
| Icebergs pushed across come back (slope_return.py) | No: but the push is forgotten, 0.01 [-0.03, 0.06] across, 0.39 [0.33, 0.45] along |
| The model remembers pushes across for too long (slope_memory_model.py) | No: -0.06 [-0.12, -0.01] |
| Wandering across levels off (slope_confined.py) | No: 90-day ratio 1.43 [1.31, 1.58], 1 = free wandering |
| Most stay, few go far; the model spreads everyone (slope_shape.py) | Yes in 3 of 4 windows |

- **Forgotten across, kept along:** real minus wrong-place contours -0.25 [-0.32, -0.19]. The lasting part of the motion runs along the slope.
- **Within 20 km of the start across the slope after 90 days:** real 0.45 / 0.40 / 0.42 / 0.46, simulated 0.36 / 0.31 / 0.29 / 0.33 (2020-2026, 2014-2017, 2011-2013, 1992-1999); every interval above 0.
- **More than 100 km offshore after 90 days:** real 0.12 / 0.13 / 0.10 / 0.10, simulated 0.16 / 0.15 / 0.14 / 0.14; clearly lower only in 2011-2013.
- **Without icebergs that get stuck** (slope_shape_free.py) the difference stays in all four windows: +0.08 to +0.14, every interval above 0.
- Reading: leaving the slope looks like a rare event, not a slow spread. No model was changed.

### What goes with a departure? (slope_trigger.py, slope_steep.py)
4,762 starts, March 1992 - 2020; 525 departures (50 km or more further offshore in 30 days) from 52 families. Eight candidates, 99.4% intervals.

| Candidate | AUC | Verdict |
|---|---|---|
| Ice moving offshore, same 30 days | 0.66 [0.62, 0.73], wrong years 0.56 | Yes |
| Steepness of the slope | 0.35 [0.30, 0.43] | Yes, but 0.48 [0.41, 0.57] within 30-degree sectors: regional |
| Ice moving along the slope | 0.37 [0.33, 0.45], wrong years 0.40 | No: place and season |
| Bend, speed before, length, ice cover, winter | 0.45-0.54 | No |

- Share leaving: steep slope (over 13.7 m/km) with little offshore ice motion (under 1.2 km/day) 25 of 1,058; gentle slope with over 2.4 km/day 126 of 400.
- By sector, seen afterwards: steepness separates between 30 and 150 E (0.16-0.36), not in the Weddell Sea (0.54).
- **Model fault:** on steep slopes the model sends 13-15% offshore in 30 days, real 5-9%, in all four windows (every interval above 0). On gentle slopes no clear difference.
- **Checked on new years, Dec 2020 - Apr 2026, other ice map (slope_trigger_new.py):** ice offshore **confirmed**, 0.73 [0.63, 0.82], wrong years 0.55, difference +0.18 [+0.12, +0.25]. Steepness **not confirmed**, 0.49 [0.38, 0.58]; do not call it a cause.
- All years 1992-2026 pooled, share leaving in 30 days by ice motion offshore: under 1.2 km/day 177 of 2,581 (7%), 1.2-2.4 107 of 902 (12%), over 2.4 215 of 854 (25%).
- Figure of the result: paper/v3/fig_leave_ice.py. Share leaving by offshore ice motion in steps from under -1 to over 4 km/day: 8, 5, 7, 11, 15, 21, 37%; ice of other years 11, 9, 8, 9, 12, 16, 24%. Seven starts of late November 2020 are in both the older and the newer set.
- **Ice BEFORE the start does not forecast a departure** (slope_ice_before.py): 10 or 30 days before, 0.53-0.56, no better than other years; adds nothing to the model (gain -0.0003 and -0.0001). Ice of the same 30 days lifts the model's score for who leaves from 0.71 to 0.79, in all four windows: that is what a perfect ice forecast would give.
- **The iceberg's own speed before** (slope_speed.py): no predictor in the plain score (total 0.52 / 0.61, offshore 0.58 / 0.50, along 0.45 / 0.54; 1992-2020 / 2020-2026). Lead: compared only within 30-degree sectors, faster icebergs leave more often in both periods, 0.61 [0.54, 0.68] / 0.65 [0.52, 0.77].
- Idea set aside after the check on new years: weaker pushes offshore on steep slopes. Earlier repairs of the same kind (v16, ea) weakened all pushes across the slope and did not improve the forecast.

## Correction: "leaving the slope" had counted icebergs on the deep shelf (2026-12-26, paper/v3/slope_strict.py, slope_strict_table.py)
- **Fault:** starts over 500-2,000 m of water included the deep continental shelf (Ross, Amundsen, southern Weddell Sea), where moving 50 km offshore never crosses the slope. Found by drawing the departures on a map, not by any statistic. It affects every slope_*.py result above that counts departures.
- **Strict definition:** start within 50 km of the 1,000 m contour; end 50 km further offshore and over more than 2,000 m. Starts 5,263 -> 3,702 without duplicates, departures 591 -> 177.
- **Ice moving offshore, same 30 days:** 0.80 against 0.62 for other years (1992-2020), 0.81 against 0.61 (2020-2026). Stronger than before (0.66, 0.73). Share leaving 1.3% below 1.2 km/day, 4.5% at 1.2-2.4, 14% above.
- **Ice before the start:** still no help. **Ice during:** the model's score rises 0.67 -> 0.84, all four windows, but on only 50 departures.
- **Steepness:** 0.52 and 0.62, no effect in either period. The earlier "gentle slopes" signal (0.35) disappears with the strict definition.
- **Model fault stands:** within 20 km after 90 days 46-57% real, 30-39% simulated.
- **Not redone with the strict definition:** the steep-slope comparison (slope_steep.py) and slope_response/return/memory/confined. Do not quote their departure numbers.

## Icebergs also go onto the shelf when the ice moves towards the coast (2026-12-26, paper/v3/slope_both_ways.py, fig_both_ways.py)
- Mirror of leaving: 50 km further towards the coast in 30 days, ending over less than 1,000 m. 135 cases from 31 families, 3,022 starts, all around Antarctica.
- **To 2020 it holds:** score 0.68 [0.62, 0.73], other years 0.58. Weaker than leaving for the open sea (0.80).
- **2020-2026 is not confirmed on its own** with 50 km: 10 cases, 0.69 [0.39, 0.96]. With a 25 km limit it holds in both periods (0.66; 0.76 [0.61, 0.87]).
- Cases are concentrated: B15 38, B09 23, C19 18 of 135.

## No separate Coriolis term is needed (2026-12-26, paper/v3/coriolis.py)
- **Why it cannot be seen directly:** at 70 S an iceberg left alone would turn a full circle in 12.8 hours. Positions are daily, so only the steady result (drift at an angle to the push) can show.
- **Leftover turning of real 30-day moves against the forecasts:** +0.1, -0.8, +0.3 and -1.8 degrees in four windows, all intervals include 0. Turning the forecasts by the angle found in the other windows gains nothing (+0.02% [-0.01, +0.06]).
- **What already covers it:** the drift map is learned from real drift; the 2x2 friction and ice matrices allow sideways motion. The fitted turning in the friction is small (0.02-0.03 per day against 0.4 along).
- **Limit:** this says a Coriolis term would not improve these forecasts, not that the force is unimportant. SFI warns that such a rotation rate is under-estimated without its gyroscopic step.

## Where is the error of the final blind model? (2026-12-26, paper/v3/error_where.py, descriptive, moving starts 2020-2026)
- **Most of the score is the spread the model itself expects:** 91% at 30 days, 88% at 90. The excess (score minus what it would be if icebergs moved exactly as the model says) is 9% [2, 16] and 12% [2, 20]. The expected part is not a physical limit: new information, such as the ice of the forecast days, can lower it.
- **The excess sits in two places.** North of 60S: 7% of starts, 52% of the excess at 30 d (score/expected 1.43 [1.28, 1.55]), 53% at 90 d. Autumn (Mar-May) south of 60S: 27% / 26% of starts, 44% / 63% of the excess; clear at 90 d (+33 km per start [8, 63]), not at 30 d. All other starts together: about none (score/expected 1.01 and 0.96).
- **The north is only 5 families,** and at 90 d A23 holds most of it. There real icebergs cover 0.57 of the simulated distance (0.81 at 30 d).
- **Autumn south:** real icebergs go 1.12 times as far as simulated at 90 d, 29 km further along the forecast; B15, D27, A82 and B09 lead.
- **How far, not which way:** 66% of the squared miss lies along the forecast at 30 d, 78% at 90 d. The worst 10% of starts hold 62-65% of the squared miss; 8 of 70 families hold half of it at 30 d, 6 of 66 at 90 d.

## Is the autumn setting too weak? Not shown, no refit (2026-12-26, paper/v3/autumn_check.py)
Real over simulated distance, moving starts south of 60 S, 90 days. Rule in PREREG: autumn minus other seasons above 0 in all three earlier windows and pooled interval above 0.

| Window (model) | Autumn | Other seasons | Difference | Without B15, D27, A82, B09 |
|---|---|---|---|---|
| 2020-26 (blind) | 1.12 | 0.99 | +0.13 [-0.04, +0.34] | +0.04 |
| 2014-17 (v14) | 1.16 | 0.98 | +0.18 [+0.03, +0.34] | +0.20 |
| 2011-13 (v14) | 1.14 | 1.28 | -0.15 [-0.40, +0.05] | -0.12 |
| 1992-99 (v14) | 1.07 | 0.91 | +0.16 [+0.00, +0.29] | +0.16 |
| Three earlier, pooled | | | +0.06 [-0.05, +0.16] | |

- **Fails:** 2011-13 has the other sign and the pooled interval includes 0. At 30 days pooled +0.05 [-0.03, +0.13].
- **2020-26 rests on four families:** without them the difference falls from +0.13 to +0.04. The four were picked because they lead there, so this lowers it by construction.
- **Single autumns differ widely:** 0.78 (2024) to 1.61 (2023) in 2020-26, 0.96 to 1.47 in 2014-17. Few families each (15-24), so chance is not separated from real year-to-year change.
- **Against the verdict:** autumn itself is above 1 in all four windows (1.07-1.16), and two of three earlier windows show the gap. A small steady shortfall is not ruled out.
- Limit: v14 is not the blind model.

## Speed by distance from the shelf edge (2026-12-26)
Mean speed along the contours by distance from the 1,000 m line (50 km bins, 95% family intervals): 1.5 [1.2, 1.7] km/day at 50 km inside, 5.5 [4.8, 6.0] at the line, 5.4 [5.0, 5.8] at 50 km offshore, 3.5 [2.6, 4.2] at 100 km, 1.8 [1.0, 2.6] at 250 km. Net speed across is 0.1 at the line, but its mean size there is 1.4 km/day: icebergs move in and out, and the two cancel. The rule (peak within 50 km of the line) holds. The control test with the seabed from elsewhere was not repeated by distance. Script: paper/v3/fig_straight.py.

## Direction of drift around the shelf edge (2026-12-26, descriptive, paper/v3/fig_mock23.py)
- 170 pieces of 100 km along the 1,000 m line, moves within 50 km of it, same moves as the speed by distance. No pass rule was written before the run, no control was run.
- **141 pieces have 3 or more iceberg families; 140 of them have a mean westward drift.** That is 82% of the whole line. 78% of the 141 exceed 3 km/day. Averaging takes moves up to 100 km either side of a piece's centre, so neighbouring pieces overlap.
- **Limit found:** the line comes from the smoothed 10 km seabed. On the 2.5 km seabed the median depth at the line is about 500 m, and 1,000 m is reached about 20 km further offshore. "Distance from the 1,000 m line" is therefore approximate by about 20 km.

## Icebergs follow the pack ice of the same days, not of the days before or after (2026-12-26, paper/v3/fig_mock_ice.py)
Same moves, anomalies and ice product as s4_ice.py (dense ice, April-October, ice 100 to 250 km away).
- **Time shift (rule first, one try): PASS.** Correlation 0.44 [0.39, 0.50] for the same days; 0.11 and 0.08 for ice 10 days earlier and later; 0.03 to 0.07 at 20 and 30 days. Same days minus neighbours 0.33 [0.30, 0.37] and 0.36 [0.33, 0.42]. 5443 moves, 74 families. A common cause acting on the same days (wind) would give the same peak, so this shows timing, not cause.
- **Direction (descriptive):** when the ice departs by 10 km or more, 54% of iceberg departures lie within 45 degrees of it; ice one year later 30%, chance 25%.
- **By 30-degree sector (descriptive, no rule):** 0.11 [-0.05, 0.20] at 30 W-0 up to 0.81 [0.70, 0.89] at 180-150 W; 0.66 at 60-30 W; 0.24 to 0.43 from 30 E to 180 E; three sectors have under 100 moves. Not separated from depth or distance of the ice. Control 0.19 at 180-150 W, elsewhere -0.09 to 0.07.
- **Example picked by length only:** A56, 220 days from 1 April 2014, net 469 km, ice of the same days 507 km, ice one year later 646 km. One case.
- Limit: all of this uses distant ice, so it says nothing about how much of the nearby ice motion icebergs follow (see "The denser the ice").

2026-12-26, sliding window over ice cover (paper/v3/fig_mock_cover.py, mockup D). Exploratory: no pass rule written, one try, same 427 radar pairs as s1_lock.py, 120 pairs per window, windows overlap. The share of nearby ice motion that icebergs follow stays about 0.5 to 0.6 (ice maps) up to about 94% cover, then rises to about 0.95 at 99%. The wind estimate has the same shape, 0.45 to 0.55 then 0.88. Ranges are wide, so a bend near 94% is a lead, not a result.

2026-12-26, force basis from covariates, no explicit x (scripts/covbasis/). Exploratory: no pass rule written, in-sample 1992-2013 only (89,725 moving positions), no forecast scored. Linear model-free fit. "Info" = SFI's information gain of the full fit, before selection (higher is better, not corrected for the number of terms).
- First basis (hand-rotated vectors), 32 terms: 3680. Ice shifted by one year (control): 3173 and 3263. Yearly cycle on the slope and coast pushes, 64 terms: 3887.
- Symmetric basis (rotation-invariant; 90-degree turns only through the Coriolis sign), 31 terms: 3790. Ice shifted by one year: 3245 and 3267. PASTIS keeps 16.
- Position only (linear friction + global Fourier modes in x, 52 terms): 1110. Symmetric basis + the same modes, 81 terms: 3979.
- State-dependent diffusion, 7 terms: info 780 constant only, 912 full. PASTIS keeps 1, near coast, ice cover, v⊗v. The fitted tensor can turn negative near the coast in ice, so it is not usable for simulation yet.
- Bad news: SFI warns that the velocity-smoothing correction is not small (84% on shallow friction, 218% on the quadratic ice drag, 85% on |v|v), so these coefficients are not reliable. With ice x (u - v) in the basis, a separate ice x v term is still kept, so ice drag is not purely relative here.
- Failed runs: first Fourier attempt used unit_axes (a tuple) as a basis; stopped and rerun with .vectorize(). The rerun uses fewer modes (shortest wavelength about 3,200 km).

## Covariate-only force, first forecast test: FAIL (2026-12-26, covbasis/fit_val.py, score_val.py)
Trained 1992-2014, scored 2015-2019, rule in PREREG first, one try. PASTIS kept 16 of 31 terms.

| Moving icebergs, energy km | Current model | New, typical ice | New, real ice | Wrong year -1 / -2 |
|---|---|---|---|---|
| 30 d (485, 45 families) | 54.4 | 61.6 (+13%) | 58.3 (+7%) | 66.3 / 64.5 |
| 90 d (594, 46 families) | 122.5 | 154.3 (+26%) | 146.9 (+20%) | 164.5 / 158.7 |

- **It forecasts clearly worse**, although it needs 16 numbers instead of a map. Even perfect knowledge of the ice does not close the gap.
- **The ice of the year matters in forecasts too:** real ice beats both wrong years at both horizons, every interval below 0.
- Median misses are close (51 against 49 km, 120 against 118 km), so the loss sits in a part of the icebergs.
- SFI warns again: smoothing correction 85-161% on five friction and drag terms; gyroscopic step off.
- Check: the same code and environment reproduce the current model's saved scores exactly.

### Where the covariate model loses its forecasts (2015-2019, looked at after the result)
- 0-60 E holds 77% of the loss at 30 days and 62% at 90 (7 families; error 83 to 117 km and 202 to 337 km). Along their true direction those bergs went 247 / 641 km, the current model goes 181 / 505, the covariate model 122 / 294. North of 60 S holds 16% / 15% (5 families), also too slow. 60-160 E and Ross/Amundsen: about equal or better.
- So it is too slow where currents are strong. Check on 1992-2009 only: on the continental slope (400-2500 m), the mean iceberg speed along the depth contours per 30-degree sector follows the GLORYS 0-250 m monthly-climatology current with correlation 0.97 (12 sectors, few families in some), at mostly 1.3-1.9 times its speed. This is a correlation of sector means, not a forecast; day-by-day vector match is 0.66.
- GLORYS monthly 1993-2013 downloaded to raw/currents_early (same product and depth as raw/currents).

## The missing driver is the ocean current (development, 2010-2014; rule in stopgo/PREREG.md, 2026-12-27)
Moving icebergs, change of the energy score against the current model, 30 / 90 days. Seven versions, typical (climatological) covariates only, stop settings not re-tuned.
| Version | 30 d | 90 d |
|---|---|---|
| base covariates | +8.3% | +15.3% |
| + gyroscopic step | +8.3% | +15.6% |
| + ERA5 wind | +5.0% | +7.8% |
| + longitude waves | +5.3% | +10.1% |
| + GLORYS current | -1.7% | -4.1% |
| + wind + current | -3.5% | -6.1% |
| all | -4.3% | -7.4% |
| control: current turned 60 deg | +7.9% | +14.4% |
| control: current turned 180 deg | +8.6% | +15.5% |

- Current against base: -9.3% [-14.3, -4.5] and -16.9% [-24.2, -8.1]. The turned fields give nothing. HOLDS.
- No version beats the current model beyond the family intervals on this fold (about +-12 points).
- Wind: 90-day loss halved, but the interval against base includes 0. Fitted push 0.160 in open water and -0.155 x ice cover: it cancels under full ice. Not shown for forecasts.
- The gyroscopic step doubles the turning coefficients in shallow water and near the coast and leaves the forecasts unchanged.

## Covariate model with current and wind, 2015-2019: PASS; pooled with the current model: clearly better (2026-12-27)
Primary version wcl (chosen on 2010-2014 by the written rule), climatological covariates, own start states and stop multipliers. Second try of this model family on these years; the first failed at +13.2% / +26.0%.
| Forecast, moving icebergs | 30 d | 90 d |
|---|---|---|
| wcl alone | -4.6% [-9.5, +1.6] | -3.4% [-9.7, +3.8] |
| half wcl, half current model | -4.6% [-7.6, -1.3] | -4.9% [-8.8, -1.5] |

- Stop multipliers are now 0.961 and 1.000 (0.537 and 0.803 without the currents): the simulated icebergs stop almost as often as recorded ones without a correction.
- 0-60 E, the worst place before (77% of the loss), is now +3% at both horizons. Best places: 120-60 W -16% / -18%.
- wcl contains 24 longitude terms, so it is not free of position; wc, without them, follows.
- Not blind: 2015-2019 had been used to choose earlier models, and the current was added after seeing where the first version failed on these years.

### Which factors the forecast needs (2010-2014, wc refitted without one factor, change of the error)
| Removed | 30 d | 90 d | Rule |
|---|---|---|---|
| Current | +8.8% [+3.7, +15.3] | +14.8% [+4.7, +23.6] | needed |
| Sea ice | +2.5% [-0.0, +7.2] | +5.7% [+1.8, +13.6] | needed |
| Push along slope and coast | +1.4% [+0.4, +2.7] | +2.9% [+0.8, +5.0] | needed |
| All depth and coast terms | +2.2% [+0.7, +4.5] | +2.6% [-0.3, +6.8] | unclear |
| Wind | +1.8% [+0.6, +2.6] | +2.1% [-1.1, +3.8] | unclear |
| Coriolis (turning) terms | +2.8% [+1.1, +4.9] | +5.5% [+0.5, +10.3] | needed |

### The weather of the actual year matters (2010-2014, wc, rule in PREREG): HOLDS
Same fitted force, current always the climatology. Not a forecast: it uses ice and wind that would not be known.
| Ice and wind | 30 d against current model | 90 d |
|---|---|---|
| Actual days | -13.9% [-25.9, -4.2] | -14.0% [-31.1, -1.1] |
| Typical | -3.5% [-13.5, +5.3] | -6.1% [-21.9, +5.3] |
| 1 year earlier | +2.1% | -0.8% |
| 2 years earlier | +2.5% | -2.8% |

- Wrong years against the actual days: +18.6 / +19.1% at 30 d, +15.3 / +13.1% at 90 d, all intervals above 0. Ice and wind were shifted together, so this does not separate them.

### Simulate and refit, wc force (trained to 2009, 2 simulated copies): MIXED
Tracks simulated from the 18 kept terms, restarted from the recorded position every 100 days, 2.6 km position noise, then refitted with all 43 terms. Rule in PREREG. An earlier version without restarts ran off the grid and was thrown away; a second stopped on a check. Neither gave a result.
- Mean of the 2 copies, all-terms fit: 4 of 18 recovered (0.8-1.2 of truth): both ice-drag terms, the shallow depth-slope push and wind. 10 in between. 4 MISLEADING (below 0.5): friction in open water, its turning part, the turning part of shallow friction and one ice-slope term.
- The current terms come back at 0.45-0.77 of the truth in the all-terms fit, 0.61-0.96 after PASTIS.
- PASTIS keeps 16 of 18 true terms in both copies; false terms kept: 1 and 0.
- D comes back at 14.2-15.6 against 16.4-16.6.
- Reading: which terms matter is trustworthy, most sizes are not. Do not quote the fitted friction or turning coefficients as physical values.

### Is it the ice or the wind of the actual year? (2010-2014, wc, rule in PREREG): ICE CARRIES ALMOST ALL
| Actual | 30 d against typical | 90 d |
|---|---|---|
| Ice only | -10.2% [-15.5, -7.0] | -8.5% [-12.9, -5.0] |
| Wind only | -1.9% [-2.9, -1.3] | -0.9% [-2.2, -0.2] |
| Both | -10.9% [-16.2, -7.5] | -8.4% [-12.7, -5.0] |

- Both carry a share by the rule, wind a very small one. Wind that pushes the ice, which then pushes the berg, counts as ice here.
- Not forecasts: actual ice is not known ahead.

### Can a forecast start from today's ice? (2010-2014, wc, rule in PREREG): NO
- How long unusual ice lasts at the icebergs (training years, 8,788 berg x 10-day blocks): cover correlation 0.76 / 0.55 / 0.41 / 0.32 for days 1-10 / 11-20 / 21-30 / 31-40; motion only 0.21 / 0.14 / 0.08 / 0.06. A year later about 0.
- Forecast = typical ice + last known anomaly, fading at that rate: +0.3% [-0.1, +1.0] at 30 d, +0.2% [-0.2, +0.9] at 90 d against typical. Wrong-year control +0.1 / +0.3%.
- Reading: the gain from the actual ice comes from its motion on the days of the forecast, which is not known from the ice at launch.

### Would a weather forecast help, or past years as scenarios? (2010-2014, wc, rules in PREREG)
| Ice (against typical) | 30 d | 90 d | Verdict |
|---|---|---|---|
| Actual for days 0-9, then typical | -3.6% [-5.6, -2.6] | -1.0% [-1.7, -0.5] | Worth building (best case) |
| Each path one past year's ice and wind | -0.3% [-0.7, +0.1] | -0.8% [-1.8, +0.1] | Not useful |
| Same, half a year out of season | +6.6% [+3.9, +12.1] | +11.9% [+4.9, +24.4] | Control, worse |

- First10 is not a forecast: observed ice, and its 10-day means blur in some days past day 10.
- The right season matters; the spread between years does not improve the forecast.

### The version without any position terms on 2015-2019, and is the pool only blending? (rules in PREREG)
| 2015-2019, against current model | 30 d | 90 d |
|---|---|---|
| wc alone (43 terms offered, 18 kept, no position) | -2.6% [-7.7, +2.7] | -0.6% [-7.4, +5.9] |
| wc, current turned 180 degrees | +9.6% [+3.0, +16.4] | +18.7% [+8.1, +25.9] |
| Pool wc + current model | -3.6% [-6.6, -0.7] | -3.5% [-7.6, -0.3] |
| Control pool, turned current | +0.4% [-2.4, +3.2] | +3.0% [-2.1, +6.0] |

- wc is level with the 2,284-term map without knowing where it is. Not clearly better alone.
- Current confirmed in the second period: turned against right +12.5% [+8.1, +16.6] / +19.4% [+11.5, +23.5].
- The pool gain needs the right physics; mixing in a wrong model gives nothing.
- Weak spot: 0 to 60 E, +8% / +13% (6-7 families). Best: 120 to 60 W, -15% / -17%.

### Ice of the actual year, second period (2015-2019, wc, rule in PREREG): REPLICATED
- Actual ice against typical: -5.5% [-8.0, -3.9] at 30 d, -5.7% [-8.6, -3.4] at 90 d. Ice and wind one year off: +7.2% [+4.1, +11.1] / +8.1% [+4.6, +11.5]. About half the size of 2010-2014 at 30 d. Not a forecast.
- Terms are stable: training to 2009 and to 2014 keeps the same 18 of 43 terms, with similar sizes (largest change about 30%, the turned wind term). The second training period contains the first, so this is not an independent check.
- Figure: out/forces/cov/fig/versions.png (scripts/covbasis/fig_versions.py).

### Median and average miss in km, as in the dashboard table (wc and wcl, typical conditions, against the current model): NOTHING CLEAR
- Miss = distance from the geometric median of the cloud, as in stopgo/table_v8.py. Moving = the dashboard's rule (gpast). No pass rule; descriptive. Script: scripts/covbasis/table_dash.py.
- wc, moving, median: 30 d 43.8 -> 45.3 (+3%, 2015-19), 59.4 -> 62.3 (+5%, 2010-14); 90 d 104.2 -> 111.3 (+7%), 144.3 -> 148.7 (+3%). Worse in all four, none clear.
- wc, moving, average: 30 d 69.7 -> 68.6 (-2%), 84.0 -> 81.7 (-3%); 90 d 156.8 -> 158.5 (+1%), 201.1 -> 193.8 (-4%). None clear.
- wcl, moving, median: +2%, -1%, +1%, +1%; average: -3%, -4%, -2%, -6% (same order). None clear.
- Stuck: all medians within 0.2 km, none clear.
- So the energy-score gain of wc does not show up as a smaller typical miss.

### New SFI against boosted trees and stays put, moving bergs, same starts (table_trees.py, 2026-12-27; descriptive, no pass rule)
Trees: blind/trees.py with its saved settings (chosen on these same two periods), refitted up to 2014 / 2009. Only starts matched to the trees' tracks (439, 473, 537, 498; 45, 29, 46, 29 families). Miss from the geometric median, km. "Both" = half of each cloud.
| | stays put | trees | wc | both | current model | wcl |
|---|---|---|---|---|---|---|
| 30 d 2015-19 median (average) | 55 (100) | 51 (68) | 47 (65) | 46 (64) | 46 (66) | 46 (64) |
| 30 d 2010-14 | 100 (133) | 67 (91) | 69 (86) | 65 (85) | 65 (89) | 67 (86) |
| 90 d 2015-19 | 139 (263) | 120 (170) | 117 (160) | 111 (158) | 110 (158) | 112 (155) |
| 90 d 2010-14 | 298 (349) | 175 (233) | 161 (198) | 154 (207) | 158 (209) | 156 (196) |
- wc - trees, median: -3.6 [-9.7, +1.4], +1.5 [-8.4, +5.6], -2.5 [-16.5, +8.6], -14.6 [-42.5, +2.1]: none clear. Average: -2.8 [-5.7, -0.7], -4.7 [-12.4, +0.7], -10.3 [-19.0, +3.6], -35.4 [-64.1, -7.2]: clear in two of four.
- Both - trees, median: -5.0 [-8.2, -0.9], -2.6 [-7.0, +2.2], -8.9 [-17.4, -1.7], -21.0 [-37.3, -10.5]: clear in three of four; average clear in all four. Both against wc alone: interval not computed.
- wc against stays put, median: clear only in 2010-14. The current model still has a lower median than wc in all four.

## Force map updated with the covariate model: weak spots and closeness (2026-12-27)

Script: `scripts/covbasis/dash_new.py`. Model wc (no position terms), moving bergs, 2010-14 and 2015-19 pooled. Descriptive, no pass rule; both periods had been seen.

- Within 200 km after 90 days (1,035 shared starts): stays put 48%, trees 64%, wc 67%. wc - trees [-0.1, +5.8] points: not clear. Up to about 50 km "stays put" does as well.
- 90-day median on those starts: stays put 211, trees 144, wc 134 km. wc - trees [-21.7, +3.3]: not clear.
- The 90% areas hold 86% (30 d) and 84% (90 d): a little too small.
- Forecasts fall short on average: 10.6 km at 30 d, 26.9 km at 90 d.
- Largest misses north of 60S: median 163 km at 30 d against 52 overall. Real moves there are about twice as long.
- Least gain over "stays put": Amundsen-Bellingshausen, in both periods.
- Not redone for wc: where the shortfall comes from. The browser simulator still runs the previous equation.

## Mean drift map from the covariate model (2026-12-27)

Force balance of fit J_wc (18 terms, no position terms, fitted to 2014) with typical current, wind and ice, mean of 12 months, against the observed mean 10-day drift up to 2014 on 10,898 cells with at least 3 families. In-sample, no control run. A stable balance was found in every cell and month.

| | Covariate model | Previous model (fitted to 2019) |
|---|---|---|
| Vector correlation | 0.824 | 0.842 |
| Within 30 degrees | 76% | 76% |
| Mean speed, observed 4.92 km/day | 5.29 | 3.85 |

West of the Antarctic Peninsula in deep water the covariate model goes north, as the two tracked families did; the previous model did not. Script: paper/v3/fig2_map.py model new.

## The covariate model on 2020 - April 2026: fails, and so does its current control (2026-12-27, covbasis/test2020.sh, score_2020.py)
Trained to 2019 (22 of 43 terms kept), typical ice, wind and current, stop multipliers 0.485, 0.694 from 2000-2009. Scored once. Second model tested on these years, so a reused test. Rule in PREREG.

| Moving bergs | Stays put | Analogues | Trees | Map model | Covariate model | Current turned 180 | Half map, half covariate |
|---|---|---|---|---|---|---|---|
| 30 d median, km | 79.8 | 55.3 | 55.1 | 57.1 | 55.0 | 55.5 | 55.1 |
| 30 d average, km | 105.4 | 76.3 | 74.4 | 74.8 | 73.5 | 74.9 | 72.3 |
| 30 d energy, km | 105.4 | 55.7 | 54.4 | 54.1 | 53.5 | 54.5 | 52.3 |
| 90 d median, km | 222.5 | 137.1 | 132.8 | 125.8 | 132.2 | 134.0 | 121.9 |
| 90 d average, km | 265.8 | 176.3 | 171.2 | 172.7 | 171.9 | 169.4 | 168.2 |
| 90 d energy, km | 265.8 | 127.7 | 123.6 | 124.0 | 122.6 | 120.8 | 119.5 |

638 starts, 50 families at 30 d; 517, 48 at 90 d.
- **Rule FAILS:** against analogues -4.0% [-9.7, +1.1] and -4.0% [-14.9, +6.4].
- **Current control FAILS:** the wrong current is not clearly worse (+2.0% [-2.0, +6.2]) at 30 d and slightly better at 90 d (-1.5% [-7.1, +5.2]). "The ocean current matters most" is therefore not confirmed on new years. The control is refitted, so other terms can take over part of the current's work; not tested whether they do. In the fit to 2019 the real current does carry more information (4,610 against 4,285).
- Against trees: -1.8% [-6.7, +3.8], -0.8% [-9.4, +7.1]: level. Against the map model: -1.2%, -1.1%, level (BETTER by the point rule, not clear).
- Half map, half covariate (secondary, not the rule): clearly below the map model (-3.4% [-5.2, -1.8], -3.6% [-5.8, -1.1]); below analogues clearly at 30 d (-6.1% [-11.4, -1.3]), not at 90 d (-6.4% [-17.5, +5.0]).
- Stuck bergs: 90 d energy 16.9 against 16.3 for the map model and 15.8 for staying put, neither clear.

Two mistakes found while preparing this test:
- Typical ice and wind stood still after 31 Dec 2020, the end of the files. Fixed before the run (load_fields, late dates folded back by whole years).
- confirm.sh measured the stop multipliers for 2015-19 on 2015-19 itself. All 2015-19 scores of wc, wcl, wc180 and their mixes in this log are suspect until the rerun (tags wcx, wclx, wc180x) replaces them. 2010-14 and 2020-26 are not affected.

### 2026-12-27: more numbers from the 2020-2026 run of wc (same single run, description only)
- **Limit** (covbasis, paper/v3/limit_wc.py; % of the no-motion score removed, against the limit if icebergs moved exactly as the model says). 30 d: all 49.3 vs 54.7 (gap 5.5 [-0.3, 11.6]), south of 60 S 52.0 vs 54.4 (2.3 [-1.5, 7.4]), north 19.7 vs 57.0 (44 starts, 4 families). 90 d: all 53.9 vs 62.6 (8.7 [1.7, 16.6]), south 58.1 vs 62.5 (4.4 [-0.2, 9.9]), north -3.4 vs 63.2 (32 starts, 4 families): no better than no motion there.
- **Families new since 2020** (final_wc.csv), wc minus other, 30 / 90 d: analogues -3.1 [-6.0, -0.1] / -7.6 [-22.2, 8.2] km; trees -0.6 / -6.2, not clear; current reversed -3.4 [-5.7, -1.3] / -3.7 [-10.4, 2.4]. One clear current result among several comparisons.
- **A23a alone** (covbasis/a23a.py): without it wc minus analogues is -3.0 km at 30 d (79 of 638 starts are A23a) and -10.6 at 90 d (69 of 517), against -2.2 and -5.1 with it.
- **D32**: 6 of 8 90-day areas hold the real position; misses 156, 36, 67, 68, 70, 17, 342, 338 km.
- **Mean drift map from the fit to 2019** (in-sample, no wrong-place control): vector correlation 0.81, 74% within 30 degrees, 5.1 against 4.7 km/day observed.
- **Simulate and refit, both sets** (figs1_wc.py): averaged over the two sets, 4 of 18 sizes within 20%; in both sets separately only 1 (wind). Open-water friction returns at 0.68 and -0.02 of its true value.

### What the "current turned 180 degrees" control really is (2026-12-27)
The control reads the current field 180 degrees of longitude away and turns the vectors with it. It is a current from the wrong place, NOT a reversed current; "reversed" in the notes above and in PREREG is a wrong word. At 12,573 iceberg positions (every 10th day, 1992-2019) the two currents have a vector correlation of 0.09 and point into the same half-plane in 53% of cases, with mean speeds of 2.7 and 3.1 km/day. So the control carries almost none of the local current, and its result on 2020-26 stands as reported: the local current is not confirmed there.

### Corrected 2015-2019 scores (2026-12-27, score_fix.py, tags wcx and wc180x)
Stop multipliers now measured on 2000-2009 (0.531 / 0.806). Moving icebergs, same starts as before, 30 d (439 starts, 45 families) / 90 d (537, 46). These replace the suspect 2015-19 scores of wc and wc180.
- Median miss, km: stays put 55.2 / 139.2, trees 50.8 / 119.8, new model 47.0 / 119.4. Average miss: 100.1 / 262.9, 68.2 / 170.2, 65.5 / 161.1. Energy score: 100.1 / 262.9, 49.8 / 123.1, 48.5 / 116.9.
- Effect of the mistake: energy +0.2 [0.0, 0.3] / +0.7 [-0.5, 2.3] km worse once corrected; median -0.2 / +2.2 km, not clear.
- New model minus trees: average -2.7 [-5.6, -0.6] / -9.1 [-18.1, 5.6]; median -3.7 [-9.1, 1.5] / -0.4 [-13.5, 13.5]. Only the 30-day average is clear.
- New model minus the model with the current from the wrong place: average -5.3 [-8.7, -2.5] / -22.8 [-29.7, -12.1], energy -4.6 [-6.9, -2.6] / -21.0 [-27.3, -11.1], clear; median +0.8 / +1.2, not clear. So the current control passes on 2015-19 (scores and averages) and fails on 2020-26.
- Not redone: the version with longitude terms (wcl) and the mixes. That run was stopped when the computer ran low on memory. Their 2015-19 scores stay suspect.

### How often is the linear state-dependent D not positive? (2026-12-27, covbasis/diff_check.py)
Linear fit of the 7-term D on 1992-2014, 87,772 points, 211 tracks. In-sample, no pass rule; unit km2/day3.
- Smallest eigenvalue at or below zero at 4.97% of points (4,358; both eigenvalues at 1,974), in 83 of 211 tracks. With the terms PASTIS keeps: 4.40%, 82 tracks. Lowest value -12.5.
- Where: partial ice (cover 0.15-0.8) 9.8%, ice above 0.8 2.2%, open water 0.2%. Bergs slower than 1 km/day 7.8%, faster than 15 km/day 2.6%. Median distance to the coast 44 km at these points, 128 km overall.
- Size of D (mean of the two eigenvalues): median 13, 5-95% range 1.2 to 52, about 44 times. Medians: open water 31, partial ice 9, full ice 12; below 1 km/day 7, above 15 km/day 52. Ratio of the eigenvalues where D is positive: median 1.3, 95th percentile 8.5.
- Reading: a minority of points, but concentrated in ice near the coast. A constant D (18) misses a large variation.

### infer() on 47 long tracks, first fit: constant D (2026-12-27, covbasis/infer_cmp.py real const; rule in PREREG.md)
47 gap-free 200-day tracks up to 2014, 9,400 positions, one dataset each, the 18 kept terms. Rest of the comparison (PSF for D, simulated twins) still running.
- NOT CONVERGED: the optimizer settled at 8 substeps a day, but the result changes with the substeps (decrement 13539 / 280 / 18956 at 4 / 8 / 16). Coefficients are not to be used. 85 min.
- It gives |v|v = +0.0140 +- 0.0003: a push that grows with speed. Together with friction -0.69 per day, damping in open water vanishes near 50 km/day and faster bergs run away. The full linear fit has -0.0032.
- Other values: position noise about 2.4 km, D about 17.5 km2/day3, open-water friction -0.69 (linear on the same tracks -0.32).
- Raw data: 17 of 9,353 daily steps exceed 50 km. Some are tracking jumps: A34a goes 83 km out and 85 km back (days 10130-10131), C08 jumps 62 km while otherwise not moving (day 10292). Suspected cause of the runaway term, not tested. The simulated twins have no jumps, so they separate the two.
- Implementation: fields enter as daily Taylor coefficients (rms error 1.2% median, 3.4% worst term), because spline reads ran out of memory.
- Check of the 17 steps over 50 km (post hoc): 4 belong to out-and-back moves (A34a days 10130-10131, back within 3 km; C18b 10455, back within 12 km; C19c 10335, only partly back), 3 are leaps with no movement the day before or after (C08 10292, C19c 10302 and 10305: a position that froze and then caught up fits, so C08 may have really drifted that far over several days), 10 continue in the same direction (4 of them A38c, open water, 172-230 km in 7 days). No other source has a position within a day of any of them, so none is confirmed or refuted independently. Speed alone does not separate errors from drift.

### All 348 tracks scanned for position errors (2026-12-27, scripts/raw_sources.py, scripts/track_errors.py; rules in PREREG.md)
314,606 measured positions. BYU marks filled-in days and build_dataset.py already drops them: every position we use is flagged as measured.
| Type | Cases | Positions | Verdict by the rule |
|---|---|---|---|
| COPY A43a = A34a | 1 track | 1,556 | Error |
| SPEED, over 131 km/day | 19 steps, 14 tracks | side unknown | Error |
| SPIKE, out and back | 475, 124 tracks | 1,858 | SUSPECT |
| LEAP, 3+ identical days then 15+ km | 2,081, 204 tracks | 15,648 (11,936 moving, 7.7% of moving) | SUSPECT |
| MOVE, lone 30+ km step | 49 | 42 | SUSPECT |
| LAND | 31 tracks | 2,254 | Not judged: mostly 77S 49W by the Filchner-Ronne front, 10 km map |
- **The second-source check could not decide.** OSCAT positions are copies of ASCAT (99.9% identical), so they check nothing. NIC sits a median 13 km from ours for moving bergs, 99 km at the 90% point: spikes confirmed 52% [42, 63] (n = 114), control 48% [42, 53]; leaps 65% [54, 71] on the last frozen day (n = 168), placebo 46% [37, 53]. Post hoc: spikes in otherwise quiet tracks 7 of 10.
- **The scan misses many spikes.** Planted spikes found: 15 km 18 / 12 / 5% (1 / 3 / 7 days), 30 km 57 / 44 / 17%, 60 km 78 / 60 / 42%. The return test does not allow for drift during the spike.
- **Hole in build_dataset.py:** after a move over 100 km/day only the landing day is dropped, the following days stay. D21a sits at one point, is 460 km away from 27 June to 9 July 2017, then returns to exactly the old point. All 19 SPEED steps are such leftovers, 2013-2025.
- Leaps are concentrated in 2000-09 (1,118) and 2015-24 (852); 2010-14 has 38. Spread over the frozen days, 94% imply under 20 km/day, so a late update fits, but a real wait and rush is not excluded.
- Nothing deleted, no fit or forecast redone.
- In the 47 tracks of the infer() comparison: 810 LEAP and 13 SPIKE positions of 9,400 (8.8%), in 28 tracks.

### Blind radar check of the SPIKE and LEAP suspects (2026-12-27, scripts/radar_suspects.py, radar_suspects_score.py, stopgo/radar_labels3.json; rule in PREREG.md): both stay SUSPECT
90 cases, ASCAT, late 2014 on, Sentinel-1 image of the same day, two numbered rings, judged by eye by Claude before the key was read.
| Group | Cases | Undecided | Recorded position wrong | 95% |
|---|---|---|---|---|
| SPIKE | 30 | 10 | 13 of 20, 65% | [45, 84] |
| steady control | 15 | 2 | 0 of 13 | |
| LEAP | 30 | 16 | 7 of 14, 50% | [27, 75] |
| frozen control | 15 | 4 | 1 of 11, 9% | [0, 20] |
- The rule needed 70% wrong, so neither type is an ERROR. Both are far above their controls: the flags do point at trouble, but deleting every flagged position would also delete right ones.
- In 7 of 20 decided spikes the iceberg was at the spike. Then the fixes around it may be the wrong ones, or it really went out and back; not tested. Example: B15aa, May 2017, where the earlier position lies on the ice shelf and the berg is at the "spike".
- Undecided cases are mostly bergs so large that both rings lie on them (then 15 km is not an error of place), or no berg recognised. More undecided among leaps (16 of 30) than controls.
- Limits: one judge; reference images older than 12 days (only possible for LEAP and frozen controls) make the blinding partial there; without them LEAP is 4 of 9. Nothing holds for 1999-2009 (QuikSCAT), where most leaps are.
- Nothing deleted, no fit redone.

### infer() with state-dependent D as a PSF, same 47 real tracks (2026-12-27, infer_cmp.py real psf): NOT converged
- Stopped after 20 iterations, converged False, 2 substeps, 108 min. Coefficients and the D variation it gives are not usable.
- Same two oddities as the constant-D fit, which did not converge either: open-water friction -0.69 (linear -0.32) and |v|v positive (+0.0079, constant D +0.0140, linear -0.0027). So letting D vary did not remove them.
- Position noise about 2.2 km (constant D 2.4 km).

## Edge against edge: do icebergs follow their own stretch of the shelf edge? (2026-12-27, paper/v3/fig2_edge.py)
Designed after seeing the data, no pass rule written, one version of the test. In-sample, all years.
- **Why:** the old control (same moves, seabed at eight other longitudes) mostly read places that are not on the edge. Only 3% of its pairs were in water 1,000-2,000 m deep. The paper's "within about 30 degrees" was also wrong: the bins reach 37.5 degrees (78% against 38%). Within exactly 30 degrees the old test gives 73% against 32% (5,176 moves, 85 families).
- **New test:** the same 10-day moves at 1,000-2,000 m depth, kept only where the other longitude is also 1,000-2,000 m deep. Within 30 degrees of west along the contour: **own edge 78% [74, 82], edge elsewhere 37% [31, 44], gap 41 points [35, 48]** (1,095 moves, 1,132 pairs, 58 families; family bootstrap).
- **By region (own / elsewhere, gap):** Weddell 60 W-0: 85 / 36 [41, 59]; 0-80 E: 74 / 41 [27, 41]; 80-160 E: 77 / 41 [29, 41]; 160 E-60 W: 80 / 19 [43, 72], 18 families.
- **Limit:** only about a fifth of the moves can be tested this way. It shows that the local direction of the edge matters, not why (current, ice or wind along the edge are not separated).

## Do icebergs turn when the shelf edge turns? (2026-12-27, paper/v3/fig2_eight.py, option 1)
Rule in PREREG.md before the run, one version, one try. In-sample, all years; the related own-edge test (fig2_edge.py) had been seen.
- **FOLLOW (passes the rule).** Slope of iceberg direction on edge direction, both measured from due west: **0.89 [0.83, 0.93]** (0 = only go west, 1 = follow the edge; 133 pieces of 100 km, 97 families, family bootstrap). Control, edge direction from elsewhere on the line: mean -0.04, range -0.45 to 0.49.
- Icebergs are within 20 degrees of the edge direction in 86% of pieces, of due west in 49%. Correlation 0.77. Two of the 133 pieces have icebergs heading more than 90 degrees from west.
- **Where it fails:** at the sharpest busy bend (33 E) most tracks cut across the shallow ridge instead of following the 1,000 m line around it (seen on the map, not measured).
- **Limit:** neighbouring pieces share moves. The edge is roughly parallel to the coast, so this does not separate edge from coast, nor current from ice or wind.
- Descriptive, no rule: 90 days after a start within 50 km of the edge, icebergs moving before the start are within 50 km of their starting distance in 75% of 1,113 cases (76 families), and 90% are further west. Of 30-day moves of 15 km or more within 100 km of the edge, 93% go west (1,633 moves, 95 families).
- Iceberg against GLORYS current, 1992-2009, rerun: correlation 0.96 over the 10 sectors with at least 5 families.

## Ice around icebergs that leave the edge and icebergs that stay (2026-12-27, paper/v3/fig2_leave.py)
Descriptive, no pass rule, made for figure options; same starts as slope_strict.py (3,022 starts with ice data, 137 leave, 47 families leaving). Ice and iceberg over the same 30 days, so this is not a forecast.
- **Mean over 30 days, offshore:** leavers move 89 km, the ice at their position 82 km. Stayers move -6 km, their ice 19 km. That leavers move offshore is by definition; the ice is the finding.
- **Control, same place and dates in other years:** ice offshore around leavers 2.89 km/day in the real year, 1.94 in other years, difference +0.95 [0.60, 1.27] (family bootstrap). Stayers 0.72 against 0.84. So about two thirds of the leavers' offshore ice motion is normal for the place and season, and one third is special to that year.
- **Where:** 61% of departure starts are at 60 W-0. Share leaving there 9.5%, elsewhere 2.5%.
- **Failed as an illustration:** C19C and B15B (2004) looked like a clean pair, but B15B also drifted about 60 km offshore within weeks and C19C came back. Of 17 icebergs that passed D32's exit, only D32 left within 30 days, and two that stayed had faster offshore ice (3.2 and 4.8 against 2.9 km/day).

## Tuned stop factors barely change the forecast of moving icebergs (2026-12-27, covbasis/stopfactor.sh, score_stopfactor.py)
Rule in PREREG.md first, one try. Model wc fitted to 2009, forecasts 2010-2014 (years already used to choose the terms), same starts and random draws. Check passed: the rerun gives exactly the saved scores.

| Energy score, km | Factors 0.485, 0.694 | Factors 1 (measured rates) | Change |
|---|---|---|---|
| Moving, 30 d (n 472) | 62.2 | 62.2 | +0.1% [-0.4, 0.3] |
| Moving, 90 d (n 500) | 143.3 | 144.4 | +0.7% [-1.3, 1.6] |
| Stuck, 30 d (n 614) | 8.4 | 8.2 | -1.7% [-2.8, -0.9] |
| Stuck, 90 d (n 643) | 23.9 | 22.3 | -6.6% [-10.3, -3.8] |

- **By the rule: NO CLEAR EFFECT** on moving icebergs.
- **Bad news (description only):** for stuck icebergs the tuned factors make the forecast worse, clearly at both horizons. Cause not tested. The factors stay as they are, as the rule says.
- The factors come from the fit to 2019, so this measures sensitivity, not skill. 29 families.

## Do findings of six iceberg papers hold in our tracks? (2026-12-27, paper/v3/lit_tests.py)
Rules in PREREG.md before the run, one version, one try each, in-sample, 10-day moves to 2020 (C, D, S: daily tracks). A first run stopped at a sign check (west and east swapped) before any season result was printed; fixed, then rerun. Family bootstrap.
- **A1, Aoki 2003, ice at 30 W-70 E: ICE HOLDS THERE, but weaker.** Correlation 0.28 [0.19, 0.38] (850 moves, 17 families), next-year ice 0.07, gap 0.22 [0.12, 0.32]; elsewhere 0.48. At 30 W-0 nothing is seen: 0.12 [-0.04, 0.22] (236 moves).
- **A2, season there: NOT EXPLAINED BY ICE.** Westward speed along the contours, April-July minus September-November, same 200 km cells, km/day: iceberg 4.3 [3.0, 6.0], ice 2.0 [1.3, 2.8], iceberg minus ice 2.3 [0.8, 3.9] (1,397 moves, 20 families). Elsewhere: 0.5 [-0.1, 1.0], 0.8, -0.2 [-0.7, 0.1].
- **Exploratory, added after seeing A2:** the GLORYS mean current (0-250 m) has the season there too, 2.4 [2.0, 2.5], elsewhere 0.4 [0.2, 0.6]. By month the iceberg peaks in April (11.7), the current in May (7.1). Both are fastest at 10 W-10 E (11.2 and 7.3) and slower at 50-70 E (4.9 and 3.9). Agreement in timing and place, not proof of cause; no control run.
- **M, Marson 2024: wind NOT SUPPORTED, edge UNDECIDED.** Cover of 95% or more: change of slope in strong wind -0.04 [-0.13, 0.06]; near the ice edge +0.35 [-0.56, 0.69], only 40 of 2,786 moves. Water over 3000 m +0.31 [0.25, 0.37].
- **T, Turnbull 2010: PUSH NOT SEEN.** The pressure gradient adds +0.0003 [-0.0008, 0.0018] to the held-out explained variance (0.145 with ice and wind); rule was 0.01. Its coefficient points away from low pressure. Pressure and wind are tied (0.92), so a push is not excluded, and trapping near Ross Island was not tested.
- **C, MacAyeal 2008: NOT SHOWN.** With another tracked iceberg within 50 km, stuck 30 days later 1.23 [1.04, 1.41] times as often in the same 100 km cells; with neighbours of a year later 1.10, earlier 1.11; real over control 1.12 [0.91, 1.30]. Most of the raw gap (29% against 12%) is the place.
- **D, Dowdeswell & Bamber 2007, description:** of stuck positions in 500-700 m of water, 2% [1, 4] have a seabed under 350 m within 10 km (moving 4%), and 34% [23, 48] within 25 km (moving 26%). So nearby shallow ground on the map does not explain most of these stops. Not separated: thicker icebergs, unmapped shoals, stops without grounding.
- **S, Stuart & Long 2011, description:** net westward 79% of 176 icebergs south of 63 S with a net move of 200 km or more, 64% over whole tracks (they turn east further north). Not their measure, so not a contradiction of 90%. 111 of 133 icebergs seen north of 63 S first appear there at 60-30 W.
- **Limits of M, T and C, added after reading the papers in full (Turnbull: abstract only).** None is a like-for-like test. M: Marson's tracks are three icebergs of 270-700 m, daily, in Baffin Bay; wind and ice edge are the authors' suggested reasons, not tested there. T: Turnbull's claim is local, a standing pressure pair made by Ross Island. C: MacAyeal's collisions are with the coast, the ice shelf and the grounded C16; C only sees other tracked icebergs.

### infer() on simulated tracks, seed 1, constant D (2026-12-28, infer_cmp.py sim1 const): NOT converged, worse than both linear fits
| Fit | Median error of the 18 terms | Within 20% | Wrong sign |v|v |
|---|---|---|---|
| linear | 20.4% | 9 | no |
| linear, gyroscopic | 19.6% | 10 | no |
| infer(), constant D | 32.0% | 3 | yes (+0.0160, truth -0.0032) |
- Open-water friction -0.67, truth -0.26. The fit stopped after 17 iterations at 2 substeps, 3.5 h, no usable error bars.
- Same two oddities as on the real tracks, in data without tracking errors. So tracking errors are not needed to explain them; the earlier suspicion (jumps in the real data) is not supported. They may still add to it.
- Caveat: constant D is a wrong model here (the twin is made with the varying D of the unconverged real psf fit), so sim1 psf is the fairer test; running.
- By the written rule constant-D infer() can no longer be BETTER (it had to win in all 3 seeds), so its seeds 2 and 3 are not run. The queue was stopped twice for low memory; the first stop lost a partial fit, the second none.
- Not tested: whether infer() is held at a wrong optimum by its start from zero, or by the |v|v term.

### infer() on simulated tracks, seed 1, state-dependent D as a PSF (2026-12-28, infer_cmp.py sim1 psf): CONVERGED, still worse than linear. infer() fails the BETTER rule
- Median error of the 18 terms 33.4% (linear 20.4%, gyroscopic 19.6%); within 20%: 5 of 18 (9, 10); within 2 error bars: 14 of 18 (13, 16; 17 expected). 18 min, 4 substeps.
- Open-water friction -0.557 +- 0.033, truth -0.260: 9 error bars off. |v|v +0.0067 +- 0.0010, truth -0.0032: wrong sign, 10 error bars off. The other 16 terms are within about 3 error bars.
- Position noise is recovered (6.8 and 6.6 against 6.76 km2), D and its variation roughly.
- So non-convergence is not the reason for the odd friction. Seeds 2 and 3 are not run: the rule needed a win in all 3.
- Correction to the entry above: infer() can be started from other values than zero.

### The same infer() fit started from the true force (2026-12-28, infer_cmp.py sim1 psftrue): same wrong answer
- Converged in 7 iterations to nll 59990.967 and to every coefficient of the fit started from zero. By the written reading: the start is not the cause, the likelihood itself prefers friction -0.557 (truth -0.260) and |v|v +0.0067 (truth -0.0032) on these data.
- Suspects, not tested yet: the likelihood's small-noise treatment of speed-dependent friction and D when one day's random push (about 6 km/day) and the noise in the day's speed (about 3.7 km/day) are as large as the speed itself; or something in our set-up. Two controls written in PREREG.md.

### What makes infer() get friction wrong: two controls (2026-12-28, infer_cmp.py sim1linear, sim1clean; readings in PREREG.md): not our set-up; |v|v or the varying D
| Simulation, seed 1 | Fit | Median error | Within 20% | Within 2 bars | Friction (truth 0.260) | |v|v (truth) |
|---|---|---|---|---|---|---|
| nothing depends on speed | linear | 24.1% | 8 of 17 | 13 of 18 | 0.260 | -0.0002 (0) |
| nothing depends on speed | infer(), constant D | 8.2% | 13 of 17 | 17 of 18 | 0.265 +- 0.024 | -0.0011 (0) |
| full, no position noise | linear | 25.3% | 7 of 18 | 12 of 18 | 0.277 | -0.0029 (-0.0032) |
| full, no position noise | infer(), PSF, Lambda=0 | 25.1% | 6 of 18 | 15 of 18 | 0.420 +- 0.025 | +0.0012 (-0.0032) |
| full, 2.6 km noise (earlier) | infer(), PSF | 33.4% | 5 of 18 | 14 of 18 | 0.557 +- 0.033 | +0.0067 (-0.0032) |
- sim1linear RIGHT: our set-up and simulator are sound, and there infer() is clearly the better fit, position noise included. All infer() fits here converged.
- sim1clean WRONG (6 error bars on friction, 5 on |v|v): position noise is not needed for the error, but the error is larger with it.
- So the cause is among what sim1linear leaves out: the |v|v force, or a D that varies with speed, place and ice. Not separated. Speed dependence is the main suspect, because the errors sit in the friction terms.
- The linear fit gets open-water friction right in all three, but misses shallow friction and part of the ice drag by about 4 error bars in the two controls.
- One simulated seed each.

### Do short track pieces bias the linear fit? (2026-12-28, covbasis/short_runs.py; rule in PREREG.md): friction no, some shallow-water terms move
- Fit J data: 94,646 moving positions fall into 3,733 gap-free pieces, median length 9 days; pieces of 30+ days hold 76.8% of the positions, pieces under 10 days 6.9%. 1,667 pieces begin after a stuck day (removed by our 15 km in 30 days rule, which looks ahead in time), 1,933 after a gap, 133 at the start of a segment.
- Open-water friction: all 0.330 +- 0.031; 30+ day pieces 0.309; 100+ day pieces 0.323; without the first 10 days 0.340; without the last 10 days 0.315.
- THE RULE'S ERROR BAR FAILED: sqrt(se_subset^2 - se_all^2) is imaginary for several terms (the smaller sample has the smaller bar), so the counts it printed (11, 7, 5, 6 of 18) are inflated and the rule is UNDECIDED. Post hoc, in ordinary bars of the full fit: no term moves by 2 with 30+ day pieces or with either cut of 10 days; with 100+ day pieces four do (shallow current -1.09 to -0.65, shallow depth slope 177 to 232, ice depth-slope turn -41.8 to -52.2, ice drag 0.401 to 0.363).
- Bridging gaps with uneven dt (possible in infer(), not in the linear fit): 1,851 breaks are only missing days, 1,099 of them a single day. Bridging gaps of one or two missing days (dt up to 3) gives 2,351 pieces and 87.1% of positions in 30+ day pieces. Breaks at stuck days remain.
- The infer() comparison used 47 gap-free 200-day tracks, so short pieces and gaps cannot explain its friction error.
- The refit of the 18 kept terms differs from the stored PASTIS coefficients by up to 2.3 bars; not looked into.
- infer() without any fields (scripts/covbasis/infer_min.py, 20 tracks x 100 days, 5 seeds per cell, all 40 infer() fits converged; truth 0.26 per day). infer() friction without / with 2.6 km noise: linear force, constant D 0.228 / 0.230; |v|v drag, constant D 0.222 / 0.229; linear force, D(v) 0.301 / 0.372; both 0.329 / 0.447. Biased by the written rule: D(v) with noise, and both with and without noise. So the gridded fields are not needed for the error and |v|v alone is harmless; the velocity-dependent D is the ingredient. The linear fit is biased LOW with D(v) (0.205 / 0.202). Limits: two D(v) cells with noise hold 73 and 80 nats, under the 100 asked for.
- Smallest version (scripts/covbasis/infer_repro.py, force = V only, 2.6 km noise; new seeds after a 3-seed look; all 35 fits converged): D(v) fitted 0.310 +- 0.009 (BIASED, +19%); with the noise fixed at the truth 0.306 +- 0.009 (BIASED); D fitted as a constant 0.275 +- 0.013 (not biased); 80 tracks 0.316 +- 0.004 (BIASED, does not fade with data). Without noise, 3 seeds: 0.272, 0.267, 0.263 at dt 1, 0.5, 0.25. Cause inside infer() not identified. Constant D as a workaround is shown only for this simple force; on the real tracks the constant-D fit did not converge.
- BUG in our D factor, found 2026-12-28: we passed the D factor in the wrong form, so every infer() fit with a velocity-dependent D (real_psf, sim1_psf, sim1_psftrue, sim1clean_psf, cases C and D of infer_min.py, first run of infer_repro.py) used a wrong D. Those numbers are VOID. Constant-D and linear fits are not affected.
- Rerun with the right factor, same seeds (infer_repro.py): D(v) fitted 0.333 +- 0.010 (truth 0.26, +28%, BIASED), noise known 0.328 +- 0.010 (BIASED), constant D 0.275 +- 0.013 (not biased), 80 tracks 0.334 +- 0.004 (BIASED). So the bias was not due to our bug.
- Form of D (infer_kernels.py): true D growing as v v^T, fitted with Gaussian kernels of |v|^2: 0.318 +- 0.008 (BIASED); with an MLP of |v|^2 (18 parameters): 0.342 +- 0.014 (BIASED, 0 of 10 converged); true D levelling off at high speed, kernels: 0.260 +- 0.004 (not biased, 10 of 10 converged). By the written rule the flexible form is not a fix by itself; the bias needs a true D that keeps growing with speed.
- Small real subset, 12 tracks x 200 days, corrected factor (infer_cmp.py real, rule in PREREG 2026-12-28). Linear: open-water friction 0.340 +- 0.065, |v|v -0.0044 +- 0.003. infer() constant D: CONVERGED, 177 nats, friction 0.846 +- 0.071, |v|v +0.0178 +- 0.0011 (wrong sign), position noise about 2.4 km; both differ from linear by more than 5 combined errors, so they DISAGREE. It passes the written "usable" rule (friction still 0.31 at 30 km/day) but friction reaches zero near 48 km/day. infer() with D from Gaussian kernels of |v|^2: NOT CONVERGED after 255 iterations (40 min), position noise went to 0, D along v 205 at 10 km/day and 1301 at 30: no levelling off, but not readable because the fit did not converge.
- Same 12 tracks, D quadratic in v (psf): NOT CONVERGED (stopped at 104 iterations, infinite decrement, 32 min). MLP of |v|^2 (psfm): NOT CONVERGED (200 iterations, infinite decrement, 10 min), network weights ran off to the thousands. So 0 of 3 fits with D(v) converge on real tracks; by the written rule none is usable on the 47 tracks.
- The three failed fits stop in a similar place: position noise goes to about 0 (constant D: 2.4 km), D along v is 1300-1490 km2/day3 at 30 km/day, open-water friction is 1.7-2.1 per day and shallow water removes it (+2.2 to +2.8). Post hoc, coefficients not to be read as physics. Untested guess: frozen positions and jumps in the tracks are being fitted as D(v) instead of position noise.

### Night of 2026-12-28/29: newer SFI, state-dependent noise in the linear route, held positions (rules in PREREG.md, 2026-12-29)
**1. Newer SFI does not cure the D(v) friction bias.** Main is unchanged since 2026-12-18. A newer development version gives the same numbers as ours on the same simulated tracks (truth 0.26 per day): D(v) 0.333 +- 0.010, noise known 0.328, constant D 0.275, 80 tracks 0.334, kernels 0.318, levelling-off D 0.260; MLP 0.334 (ours 0.342), 0 of 10 converged. By the rule the real tracks were not refitted with it.

**2. Linear route with D(x,v).** Check on simulated tracks (mult_check.py): the "model-free" estimator is usable (30-day distances 50/90%: 125/333 km, truth 133/319; 90-day 270/666, truth 275/611; friction 0.264), "drift-corrected" is not. The D coefficients scatter a lot between seeds (s2 13.0 +- 12.3, truth 14.85).
- PASTIS keeps 4 of 7 terms in both folds: constant 23.2 / 33.2, near coast -23.1 / -36.8, ice -13.5 / -21.5, v v^T 0.158 / 0.154 (train to 2009 / 2014). Not positive at 0.57% / 4.4% of points.
- On the five unseen years (diff_heldout.py) the coefficient on the fitted D(x,v) is 1.07 +- 0.29 (2010-14) and 0.67 +- 0.28 (2015-19), 1 = right: DOES NOT CARRY OVER by the rule (needed 0.7 or more and 2.5 se in both). Positive in both, but noisy.
- FORECASTS ARE WORSE (score_mult.py, 2010-2019, same starts, energy score, moving icebergs, 52-53 families): against the current model +2.0% [+1.3, +2.9] at 30 days, +2.4% [+0.4, +3.7] at 90; against the same D from a wrong state (control) +1.3% [+0.5, +2.4] and +1.0% [-1.1, +2.9]; against plain constant D +1.1% [+0.4, +2.2] and +1.1% [-0.8, +2.9]. The real position is in the 90% area 79% of the time (current model 85% / 84%). Median miss is slightly smaller (57.2 against 58.7 km at 30 days, 139.3 against 142.4 at 90), so the centre is fine and the area is too small.
- Which part: place terms only +0.8% [+0.2, +1.6] at 30 days against constant D; speed term only +0.2% [-0.2, +0.7]. Post hoc: where D(x,v) narrows the area (near coast, in ice) coverage falls from 88% to 62% at 30 days; where it widens it, coverage rises from 78% to 88%.
- Stuck icebergs at 90 days: 2.8% better than the current model [-5.1, -1.4]; no difference at 30 days.
- SHORT FORECASTS (score_mult.py short): against plain constant D -1.4% [-2.3, -0.1] at 3 days and against the wrong-state control -1.6% [-2.5, -0.4], same sign in both folds; gone by 7 days, reversed by 14. Against the current model no clear gain at any lead time (-0.6% [-1.3, +0.4] at 3 days). The 90% area holds 71% at 3 days. Reading: the state dependence of the random pushes is real for a few days; why it stops helping is not known. A first guess, that the longer error is something slower than white pushes, was tested and is NOT supported (spread_growth.py): error over spread (root mean square) falls from 1.37 / 1.72 at 3 days to 1.18 / 1.14 at 30 days (2010-14 / 2015-19), where a slow error needs a rise. The 3-day figure may be raised by tracking jumps. In the middle of the distribution D(x,v) is too narrow at 30 days (median error / median spread 1.20 / 1.05) and plain constant D is about right or too wide (0.98 / 0.79).
- 2010-2019 has been used for many choices, so these are development scores. 2020-2026 was not touched.

**3. Held positions.** Many recorded positions repeat the last one exactly. For icebergs covering 60 km or more in the 30 days around, 25% of daily steps in 1992-2014 are zero (QuikSCAT 31%, ERS 21%, NSCAT 13%, ASCAT 2.4%). Nonzero steps pile up at 4.46, 6.31, 8.93 and 9.98 km, so positions look rounded to a 4.46 km grid (inferred from the steps, not checked with the source).
- Rounding explains about half of it (holds_rounding.py, steady motion rounded to that grid): at 3-5 km/day 17% zero days expected, 31% seen; at 5-8 km/day 5% and 20%; at 8-15 km/day 0% and 11%. The rest looks like stale reports: the step after a zero day is 1.6 to 2.3 times the mean daily distance.
- SIMULATED tracks with 30% stale days (infer_holds.py, 10 seeds, truth friction 0.26, D 14.85): friction 0.377 +- 0.013 with infer(), 0.424 +- 0.009 linear; linear D 34.9. Held days dropped and bridged by uneven steps: infer() 0.264 +- 0.005, D 15.2. So bridging works there. With a true D(v): constant-D infer() 0.406 to 0.272; D(v) 0.195 with holds, 0.267 +- 0.016 bridged (7 of 10 converged; 0.333 on exact days).
- That 0.267 is not a cure of the D(v) bias: on tracks without holds, dropping one day changes nothing (0.331), dropping 10% nothing (0.329), dropping 30% gives 0.286 +- 0.014 with only 5 of 10 converged (infer_gap.py).
- HOLDS EXPLAIN (position noise near 0 with a huge D(v), as on the real tracks) FAILS: 0 of 10 seeds.
- REAL tracks almost free of held days, 2010-2013 (holds_real.py, linear): 30% artificial holds raise D by 66% (all 5 seeds) and leave friction within its error (-9%). Taking the held days out again overshoots: D -39%, friction -25% on average, so it does not repair the linear fit. D there hangs on few days: the largest 1% of days carry about 45% of it.
- REAL training tracks: taking out the 15,777 held days (13%) leaves the noise-cancelling estimate of D at 11.4 (10.9 before). So real held days do not inflate D the way the simulated ones do.
- FORECAST WITH THE FORCE FITTED WITHOUT HELD DAYS (score_mult.py, H against the current model B, 2010-2019, moving icebergs): WORSE. +1.5% [+0.6, +2.3] at 30 days, +3.2% [+0.9, +4.7] at 90. By period +2.2% / +5.7% (2010-14) and +0.7% / +0.8% (2015-19, not clear). Stuck icebergs a little better: -1.4% [-2.2, -0.5] and -2.7% [-4.9, -0.7]. 90% area holds 90% / 87% (B 85% / 84%). The current model keeps the held days. These fits hold far less information (1200 / 1668 nats against 3615 / 4237); whether that is the reason was not tested.

**4. infer() on 12 real tracks of 200 days, held days bridged by uneven steps (infer_cmp.py; 547 of 2400 positions held).**
- Own bug: our light field expansion was read up to 35 km from its centre on bridged steps of up to 7 days and blew up. The bridged fits without the levelled-off field distance (option -s) are void: const-h, const-h-n, psf-h.
- Converged, constant D, no |v|v: friction 0.519 +- 0.049 as recorded, 0.532 +- 0.058 bridged. Linear without |v|v: 0.416 +- 0.044 as recorded, 0.246 +- 0.067 with held days masked. So bridging does not move infer() here, and the two routes still disagree.
- Constant D with |v|v, bridged and levelled (const-h-s): did NOT converge (138 iterations). By the rule: NOT CURED. As recorded it converges, but with the wrong sign on |v|v (+0.018).
- The guess that |v|v is what breaks the bridged fit failed its first test (without it the fit also stopped, because of the field bug). With the field bug fixed, the fit without |v|v converges and the fit with it does not. One data set, seen after the fact.
- D(v) (factor form), bridged and levelled (psf-h-s): did NOT converge (19 iterations). So neither D(v) fit on the real tracks converges, and nothing is read from its coefficients.

**5. Is the noise that grows with speed made by tracking errors? (diff_check.py ... all errors; clean_control.py; score_mult.py, variant E)**
- D refitted with the 13,597 suspect positions of track_errors.csv masked (11%): v v^T 0.088 / 0.084 (was 0.158 / 0.154), about 55% of its size, 7 standard errors from zero, kept in both folds. Constant 21.2 / 24.2, shallow -8.4 / -8.7, near coast -16.8 / -20.1, ice -11.1 / -12.5. The two folds now agree far better than before (they share the years to 2009, so this is not independent evidence).
- Control, simulated tracks without errors, 5 seeds: the same scan keeps 72% of v v^T on average (single seeds 34% to 171%). By the rule SPEED NOISE SURVIVES. The size stays uncertain between about 0.08 and 0.16. In the control the scan also makes the estimate steadier: v v^T ranges 0.11-0.59 before and 0.16-0.20 after (truth 0.176), because a few extreme days no longer decide it.
- Forecast with this D (E, moving icebergs): still WORSE than the current model, +1.6% [+1.1, +2.0] at 30 days and +1.9% [+0.1, +2.9] at 90; no clear difference from plain constant D at 90 days (+0.6% [-1.1, +2.1]) and +0.6% [+0.1, +1.4] at 30. 90% area holds 76-77%. At 3 days no longer a clear gain over plain noise (-0.7% [-1.5, +0.3]). So dirty tracks are not why D(x,v) forecasts worse.

**Where this leaves us:** the current model stays: linear fit, held days kept, constant D with our place factors. D(x,v) is worth keeping as physics (random pushes grow with speed, and are weaker near the coast and in ice), not as a forecast ingredient. Eight versions were scored tonight on 2010-2019 (A, B, C, S, P, V, H, E); none beats the current model at 30 or 90 days.

## 2026-12-30: nonlinear friction, and why linear and infer() disagree (friction.py, rules in PREREG of the same day)
Small real sets (12 tracks x 200 days, J fold terms, fields held at one value per day, held days bridged for infer() and masked for linear). Friction = mean along v over the days' own fields.
- **NONLINEAR FRICTION: NOT SUPPORTED.** Seven forms: |v|, Rayleigh-Helmholtz (v^2), v^2 with shallow/coast/ice, Gaussian kernels of v^2, saturating, v^2 relative to current and ice drift, second order in v with the depth and coast gradients. Linear route on QuikSCAT/ASCAT tracks (24 + 11 separate tracks, no more were left): none of the 13 added terms with usable errors passes 3 errors in either set. The kernel form gave no usable errors (not tested). Slip: the rule says 17 added terms, there are 16.
- First 12 tracks (3 of them ERS): linear shows friction rising with speed (v^2 -0.025 +- 0.008), infer() falling (+0.02), and all 7 infer() fits did not converge. On clean tracks the linear rise is gone (-0.006 +- 0.010, then -0.008 +- 0.007 on 24). There infer() converges only for the current/ice-relative and the second-order form; the first gains 34 nats for 2 terms with friction FALLING with speed (-0.0193 +- 0.0012), while linear gives +0.009 +- 0.008. In the switchD sim infer() gains 13-17 nats for a false fall.
- So no production fit and no forecast was run with nonlinear terms.
- **The mismatch, open:** friction per day, linear / infer(): first 12 tracks 0.43 +- 0.04 / 0.75 +- 0.07; clean 12: 0.46 +- 0.03 / 0.53 +- 0.04; next clean 12: 0.42 +- 0.10 / 0.84 +- 0.09. Ratios 1.75, 1.17, 2.02; a right model gives 1.15 in simulation.
- Explanations tried on real tracks, all FAILED by their rule: daily weather (+21.8 nats for 6 terms, needs 37; year-old control +3.0; gap unchanged), D varying with place or by track (infer() goes to zero position noise and friction 1.4-1.8), suspect positions out (0.40 / 0.68), filled days out (below), every 3rd day (0.53 to 0.43 and 0.84 to 0.69, 1.6 and 1.2 combined errors), one friction per track (0.42 / 0.66; second set not converged).
- infer() is not stable on the real tracks: with every 2nd day the second set gives 1.51 with zero position noise. The first set at every 2nd day was not run: the held-field check failed (13% median error).
- **NEW DATA FAULT: filled days.** 1992-1999 (ERS, NSCAT): about 36% of moving days lie exactly halfway between their neighbours, so they are linear interpolation in the source, not observations (3,029 positions, 3.2% of the moving set; 0.1-0.9% from 2000 on by sensor and year, 4% in 2000). They do not explain the mismatch: FILLED DAYS CONFIRMED failed on the next 12 clean tracks. Effect on the production fit: not tested.
- Sims, true friction 0.26 (5 seeds each), infer()/linear ratio: linear 1.15, Rayleigh-Helmholtz truth 1.22, weakening truth 1.12, pushes lasting 2 days 2.27, D switching 1.14, both 1.18, filled days 1.21, position error with 3-day memory 1.11, rare big position errors (13 km on 5% of days) 1.17.
- **Lead, not proof:** rare big position errors give the real pattern of the nonlinear fits in 5 of 5 seeds: false rise in linear, false fall in infer(), no convergence. They do not give the ratio. Pushes lasting 2 days give the ratio, not the pattern. Neither MATCHES alone by the written rule; for the two together, see below.
- **Later the same day, the two noise faults together** (pushes lasting 2 days + rare big position errors; heavyslow, 5 seeds) REPRODUCE THE DATA by the 14:05 rule: ratio 3.0 (0.149 / 0.049), linear rising, infer() falling, no convergence in 5 of 5. This is the tenth noise or data fault simulated, and the size of the ratio was not tuned: a lead.
- HUBER TEST VOID: the outlier option never took effect in infer(), so every number was identical to the plain fit (hub_*.csv and the simh runs in out/forces/friction are plain fits).
- **Big position errors taken out** (friction.py letter p: over 4 robust sd off the line between the neighbours, two passes). In the sims it works for infer(): heavynoise converges 5 of 5 with no false slope (0.283 to 0.264), linear truth unchanged, a true Rayleigh-Helmholtz rise is kept at 80% (3 of 5 converged). The linear route recovers only 30% of a true rise, pruned or not, so its "nothing found" excludes strong v^2 friction, not weak.
- **On the real tracks pruning FAILS its rule.** linear / infer(): 0.43 +- 0.04 / 0.45 +- 0.03 (realq, now agree), 0.31 +- 0.04 / 0.70 +- 0.06 (realqn), 0.33 +- 0.04 / 0.50 +- 0.03 (first 12). infer() still wants friction FALLING with speed: v^2 +0.030 +- 0.003 (converged, 32 nats), +0.026 and +0.037 (not converged); linear says rising: -0.012 +- 0.006, -0.014 +- 0.012, -0.024 +- 0.008. So big position errors are at most part of it.
- Reading: no friction form reconciles the two routes. The class seems wrong in the noise (pushes with a memory, or bursts), which is not proven.

**What is not on GitHub (2026-12-30).** The scripts covbasis/infer_*.py and covbasis/friction.py named above stay off GitHub because they use a method of SFI that is not released yet. Their results, failures included, are all in this log.
