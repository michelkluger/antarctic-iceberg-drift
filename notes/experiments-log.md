# Experiment log (iceberg drift + SFI)

Updated 2026-12-14. One row per idea. The outcome column is the verdict; numbers are moving-berg typical miss (median, km) unless noted.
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
| IBCSO seafloor | `*_ib_fine100`, `*_mtc10ib_past` | running (started 10:38) | — |
| Earlier, ruled out | deepslow, drag, shalfric variants, frloc, slope, seasons, polar, fine bumps, stride2, t4 noise | No gain | Closed |

## ML and other baselines
| Model | Runs | Outcome (30 d, all bergs, A) | Verdict |
|---|---|---|---|
| **Trees + history inputs** | `mc_treesplushist_past` | 13.0 (pick score) | **Best ML (pre-registered)** |
| LightGBM / XGBoost / CatBoost | `mc_lgbm*`, `mc_xgb*`, `mc_catboost*` | 13.4 / 14.0 / 15.2 | Not better |
| GRU (reads 30-day track) | `mc_gru*` | 13.5 | Ties trees |
| NGBoost, Gaussian process | `mc_ngboost*`, `mc_gp*` | running | — |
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
| Fourier cycle on depth term (Pierre's idea) | Dec 11 | 2014–17 | −1.3 (−2.2 to −0.4), 19 min fit | Real, but seasonal depth does as well, faster |
| Ridge strong vs light (separately) | Dec 11 | A / B | strong: +1.3 / −2.9; open ocean 86 → 76, 158 → 107 | Ridge kept (λ = 1 with 200 km) |
| Wind × shallow water | Dec 11 | 2014–17 | 65.3 vs 65.2 | No gain |
| Stuck share by seabed × sea ice | Dec 11 | training | Depth decides (66–76% < 400 m, 2–6% > 2,000 m); ice barely | Diagnosis: grounding by depth only |
| **Pierre's banded fit (SFI `infer()`)** | Dec 11 | 2-year slice | Ran out of memory (0.9 GB free) within a minute | **Not runnable on this laptop** |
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
| One lane = one record; warning for packed lanes (c05c4cab6, d7f51c667) | **Yes:** our pack() puts track pieces 1 masked frame apart; SFI lags reach 7 frames | Test queued: PACK_GAP=8 (`*_g8_fine100`, `*_mtc10g8_past`) |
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
- To do: refit area_scale.json on the hzs 0.3 model.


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


## Force map (2026-12-22, branch physics-map in C:/Users/miche/iceberg-map, not committed)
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
Next: filter one-step moves in the whole record, re-measure release rates, re-score, then repeat the melting and coastal-ice tests on clean releases.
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
Environment: the Temp venv and sfi-pastis copy have lost files (Temp cleanup). New environment: C:/Users/miche/.venvs/iceberg-sfi; run.sh takes SFI= and PY=. It reproduces A_m_hykg (median path difference 0 km, 3% of paths off by > 1 km). Older .sh scripts still point to the broken one.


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

**Written up (2026-12-22, evening).** Force map on main (0cd7464): 2018-26 result replaces the tie, error shares, miss correction as a statistical fix. Paper: sections 5.34-5.37, an abstract paragraph and a note in section 7.

## Which known push explains the repeated misses? (2026-12-22, evening)
push_find.py; rules in PREREG.md. Six candidates, strength and turning angle fitted to hykg's 30-day misses of the training years, test clouds shifted, windows A, B, C, F, moving bergs.
- Screen 1 (least squares): none passes. GLORYS current +2.1%, wind +2.8%, slope +0.6 to +0.8%, forecast length +1.6% (all worse); ice motion x cover -0.7% [-1.4, +0.0].
- Screen 2 (robust fit, second attempt): **only mean ice motion x ice cover passes**, -0.8% [-1.3, -0.4] pooled, negative in all four windows. All six together -1.7% [-2.6, -0.6], but no other one helps alone.
- Next: the same term as a force inside SFI (experiments.py iced), running.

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
- **The slow month after a release is real.** Dated honestly (first day 15 km away) the 30-day distance is 0.40 [0.38, 0.42] (median ratio) or 0.52 [0.47, 0.58] (ratio of means) of the usual one; we had said 0.6.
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

**Written up (2026-12-23, morning).** Force map live (8c042dd): fourth chart (shape of the misses) and all scores moved to v14. Paper: new sections 5.43 (shape of the misses, chart), 5.44 (coastal current and speed memory, both failed), 5.45 (free drift fitted on stopped days), 5.46 (v14, its failed mechanism check, v13 and v15 failures, 2026 result); one abstract paragraph; 0.6 corrected to about half in the abstract and pointed at from 5.45. The scripts, pass rules and this log since d270c6c are not pushed.
Over the three old windows v14 beats the trees' median at 90 d (122 against 132 km, difference -18.4 to -1.0) and ties at 30 d (53.9 both). It beats stays put in all six window tests.
Open: why the map refit hurts; the 37 km shortfall at 500-2000 m; first-week slowness under 500 m; the 91-day 2026 result.

## Depth contours also steer the random motion (2026-12-23, morning): real, but no forecast gain
- **gap_where.py (exploratory, v14):** the 500-2000 m shortfall sits in fast bergs (over 150 km in the past month: 0.5 to 1.1 km/day at every age) and in the East (+71 km at 90 d [+17, +107]; x<0: -5 [-21, +11]). Simulated bergs cross depth contours too easily: after 30 d 75% are still in 500-2000 m, real 87%. But paths that stayed in the band carry the shortfall, not those that left.
- **slope_kicks.py (training starts, rule first): passes.** Real spread around the forecast at 500-2000 m needs variance factors of 0.60-0.64 across the slope and 1.09-1.16 along it: ratio **0.55-0.58** ([0.50, 0.69] to [0.52, 0.72]) in all three fits. Randomly turned frame: 0.97-1.04. Weaker at 350-500 m (0.83-0.86).
- **v16 = v14 + pushes scaled this way: fails the score.** Moving 90 d +0.0% [-0.2, +0.3], 30 d -0.0% [-0.1, +0.0]; against the control without direction (v16c) -0.1% [-0.3, +0.1]. The mechanism works: 81% stay on the slope (half the gap closed). Shortfall 38 to 37 km. v14 stays the best model.
- **place_or_berg.py (exploratory):** the leftover at 500-2000 m follows the place (how fast other families moved there: +0.06 [+0.01, +0.16], +0.07 [+0.02, +0.17]) and not the berg's own past speed (+0.02, +0.03, not clear). Small, and not clear in the East alone.
- Next: does the map smooth out the narrow East Antarctic slope current? Bumps are 100 km wide there.
- The force map now has the full before/after table (median and average, all tests).
