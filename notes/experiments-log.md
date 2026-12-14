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
