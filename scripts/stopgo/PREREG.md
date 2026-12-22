Frozen 2026-12-22 before any B/C run of these versions.
sg = best SFI + hdur + relseason + reground + relslow=0.6 (0.6 = measured ratio of just-released vs long-moving distance in the same cell; A scan flat over 0.5-0.75).
c1 = drift map refit with drifter current (ridge 1), best 30-day map variant on A; already worse on A at 90 d.
Helps if moving-berg energy is better at 30 AND 90 d in BOTH B and C, family CI < 0 in at least one, stuck bergs not significantly worse. Then pool 50/50 with trees, no tuning.
2026-12-22, before the runs. Post-hoc idea: the split by coverage was seen on A, B and C.
hy = base map everywhere, current map (c1) blended in only where drifters measured the current (>=30 drifter-days within ~100 km, mask smoothed 100 km). No tuning.
hyg = hy + stop-and-go (frozen settings). Helps if moving-berg energy beats the base at 30 and 90 d in all three windows, family CI < 0 in at least two of the six, none significantly worse.

2026-12-22, before the run. Berg memory: shift each moving berg's cloud by a x (its own miss from the latest forecast that had already ended when this one starts, at most 60 d old, same track).
a picked per horizon on 2014-17 (grid 0-0.6, energy), applied to 2010-13 and 1992-99. Helps if 90-day energy is better in BOTH and family CI < 0 in at least one. 30 d reported too.
Why-question asked with it: does the miss repeat along the forecast direction (berg faster or slower than thought) or across it (berg turned)? Not a pass/fail test.

2026-12-22, before the run. hyk = blended current map, but every other term kept from the base fit (no refit). hykg = hyk + stop-and-go (frozen). Post-hoc: seen on all windows that the loss sits on bergs that never come near drifter coverage.
Helps if moving-berg energy beats the base at 30 and 90 d in all three windows, family CI < 0 in at least two of the six, none significantly worse.

2026-12-22, before the run. Whose pace is it, the berg's or the water's? (size, depth, sea ice as causes: already tested, paper 5.10, 0-0.9%.)
pace = log(real / forecast 30-day travel) of moving bergs, best physics model (hykg), window mean removed. Correlation of pairs of non-overlapping forecasts:
berg's own trait -> same berg still correlated > 1 y apart and > 500 km apart, and more than other bergs in the same place. Water -> same berg fades within months, and other bergs nearby at the same time share it.
Diagnosis, no pass/fail.

2026-12-22, before the run (neighbours.py). Do finished 30-day misses of moving bergs nearby (ended 0-120 d before the start) lower the energy score of hykg?
Sources: own past / other bergs / all. Forms: shift the cloud by a x mean miss; scale its travel by exp(a x mean pace). Radius 200 or 400 km. Mean over bergs, shrunk by n/(n+1).
Radius and a picked on A for each source x form x horizon. Passes if B and C both improve at 30 and 90 d, moving bergs, with at least one 90 d CI below 0. Also printed: what the leftover error consists of (diagnosis).

2026-12-22, before any daily current was downloaded (daily_currents.py). Do currents that change day to day explain the misses?
Data: GLORYS daily 0.25 deg, one level near 110 m (mid keel), 2010-2017. Anomaly = day's current minus the 2010-2017 mean (a constant map: the seasonal swing stays in).
Forecast: hykg cloud, moving bergs, shifted by b x the anomaly summed day by day along the forecast's own line (x0 to cloud median). Never uses the berg's real path.
1. Best case: real currents over the whole window. b in 0, 0.25, 0.5, 0.75, 1 picked on A (2014-17), checked on B (2010-13). C has no data in this download.
   Passes if B improves at 30 and 90 d with at least one CI below 0. If it fails: stop, daily GLORYS is not the missing piece.
2. Only if 1 passes, fair: mean anomaly of the 7 days before the start, fading with 10, 30 or 60 days; same picking and rule.
Placebo: same calendar days from another year; it must not help.
Step 1 failed (b = 0 picked). Control added after seeing that (daily_check.py, diagnosis only): same current code against drifting buoys and against 10-day berg moves along their REAL path. Buoys must match, or the pipeline is wrong.

2026-12-22, before any chart was compared with a berg (fastice.py). IDEA 1: does ice frozen to the coast (fast ice) hold stuck bergs, and does its breakup release them?
Data: US National Ice Center charts (NSIDC G10013), south, 2003-2023, every 1-2 weeks; fast ice = first ice form 08. The better MODIS maps (Fraser 2020) need an email address, not used.
Stuck = moved < 15 km in the past 30 d; leaves = moves > 25 km in the next 30 d; every 10th day. Fast ice around a berg = share of sea cells 15-50 km away (the ring skips the berg itself, so a leaving berg cannot change its own reading). Held = share >= 0.5.
Why-test, past charts only, compared within the same calendar month and stuck-age band (<90 d, 90-365 d, >365 d):
 a. held vs not held on the latest chart before the start: ratio of leaving chances.
 b. broke up (held 30 d before the start, not held at the start) vs still held.
 c. does the Oct-Mar / Apr-Sep ratio shrink towards 1 among bergs that are not held?
 Supported if a is < 0.67 and b is > 1.5 with family CI clear of 1, a in both halves (2003-2012, 2013-2023). Placebo: same place and calendar day, chart from another year; if it does as well, it is the place, not the ice.
Forecast test only if supported: reweight the paths of stuck bergs that leave by the measured ratio (learned outside each window), hykg clouds, windows 2014-17 and 2010-13 (no charts for 1992-99). Passes if energy of stuck bergs improves at 30 and 90 d in both, at least one CI below 0.

2026-12-22, before the run (icemotion.py). IDEA 3 and 5: do giant bergs move with dense drifting ice, and does wind act only through it?
Data: OSI-455 daily ice motion 1991-2020. Moving bergs, 10-day moves on REAL paths. Mean berg velocity of the place and season is NOT removed first; reported both raw and after removing the berg field's local mean (200 km cell, half-year).
Split by ice cover (<15%, 15-86%, >=86%), season (Apr-Oct / Nov-Mar), length (<20, 20-40, >40 km).
Supported if, in dense ice Apr-Oct, the leftover berg motion follows the leftover ice motion with corr >= 0.3 and slope CI above 0, using only ice 100-250 km away, and clearly more than a wrong-year placebo.
Forecast test only if supported: best case first (real ice motion in the window along the forecast's own line), b from 0-1 picked on 2014-17, checked on 2010-13 and 1992-99; then past-only. Same pass rule as daily currents.
Idea 3 diagnosis: supported (leftover corr 0.46, wrong year 0.02). Details fixed before the forecast run (ice_forecast.py): hykg clouds, moving bergs; ice = ring 100-250 km only (never the berg's own pixels); leftover = day's ice motion minus the monthly mean of all years outside the test window; counted only on days when the monthly cover at the forecast line is >= 86%.
Best case: b in 0-1 step 0.125 picked on 2014-17 per horizon. Past-only: mean leftover of the 7 or 30 days before the start, fading with 10, 30 or 60 days, b in 0-1; all three picked on 2014-17. Real cover may be used in the best case; past-only uses cover of the same month in other years. Checked on 2010-13 and 1992-99. Placebo: ice one year later.

2026-12-22, before the run (keel.py). IDEA 2: do bergs differ in keel depth, so that a berg's own past tells where it grounds? No thickness data: the past is the gauge.
Moving bergs (moved > 25 km in the past 30 d) over seabed < 1000 m (10 km grid); outcome: moves < 15 km in the next 30 d. Evidence from the same berg only, older than 180 d and > 100 km away from here:
 deep keel = it was stuck (30 d) over seabed at least as deep as here; shallow keel = it moved freely (> 25 km in 30 d) over seabed at least 50 m shallower than here, and never stuck this deep.
Ratio of stopping chances within the same 200 km cell and half-year. Supported if deep vs shallow > 1.5 with family CI above 1, and > 1 in both halves (up to 2008, from 2009). Also: home sector (letter A-D) in the same cells.
IDEA 4: are the biggest misses tracking jumps or breakups? 30 d misses of moving bergs, hykg, three windows. Suspicious = in the 30 days a day-to-day step > 40 km, or a jump out and back (> 25 km, returning within 5 d), or a gap > 5 d, or a new lettered piece of the same berg appears within 100 km.
Supported if the worst 10% hold suspicious cases at > 2x the rate of the rest in all windows AND they hold > 25% of the worst cases' loss.
IDEA 6: do spring tides free stuck bergs? Release day = last day within 5 km of the resting place before moving > 25 km in 30 d after >= 30 d stuck. Phase in the 14.765 d (new/full moon) and 13.661 d (moon's tilt) cycles. Supported if either phase is uneven (Rayleigh, families resampled, p < 0.025) in both halves with peaks within a quarter cycle of each other.

2026-12-22, before the run (added to icemotion.py and ice_forecast.py).
IDEA 8, air pressure, without new data: a pressure push points across the wind (geostrophic balance). Regress leftover berg motion on leftover wind along AND across it, by ice cover. Supported if the across part in open water is clear of 0 and at least half the along part, with corr of both together >= 0.2.
IDEA 3 in practice: real ice motion for the first 10 days only (what a perfect 10-day weather forecast could give), b picked on 2014-17. An upper limit, not a forecast score.

2026-12-22, before the run (summer.py). Why do long-stuck bergs leave 2-5 times more often in October-March? Hypothesis: warm summer water melts the berg thinner until it lifts off the seabed.
Stuck, leaves, age bands, cells as in fastice.py. Long-stuck = stuck >= 90 d.
1. Is it real? Summer melt changes how a berg looks to the radar, so a release could be a tracking error. Real if, 60 d after the release start, the berg is still > 15 km from its resting place in >= 80% of cases in both half-years, and US National Ice Center positions (nearest within 15 d before, and 20-60 d after) also moved > 15 km in >= 70% of the cases they cover, in both half-years. If summer fails, stop: the effect is at least partly the sensor.
2. Shape by month (description). Melting builds up, so it predicts a late peak (January-April). Ice loss or light predicts November-January.
3. Heat. Ocean temperature above the local freezing point near the berg (GLORYS monthly, mean of the past 90 d, surface-100 m and at 200 m), as anomaly from the same place and calendar month in other years. Warm third vs cold third, same calendar month and age band. Supported if warm/cold > 1.5 with family CI above 1, for one of the two depths, and > 1 in both halves (to 2008, from 2009). Two depths = two tries: use 97.5% intervals. Placebo: heat two years later.
Forecast test only if 3 holds.
Check 1 failed (ice centre moved > 15 km in 47% of Oct-Mar and 33% of Apr-Sep leavers it covers; rule 70%). Follow-up written before running it (diagnosis): for each leaver covered, compare BYU and ice-centre positions before and after. "confirmed" = both moved; "BYU was wrong before" = ice centre before already near (< 25 km) BYU's after and > 25 km from BYU's before; "BYU wrong or ice centre late after" = ice centre after still near BYU's before. Late = ice centre repeats its earlier position to the decimal. Then the season ratio with confirmed cases only. The heat test runs only on releases that survive this, and is labelled exploratory.

2026-12-22, written after counting image coverage, before opening any image (radar_cases.py, radar_chips.py). Are the releases of long-stuck bergs real?
Images: Sentinel-1 radar (Microsoft Planetary Computer), since Oct 2014. Cases: all long-stuck leavers (stuck >= 90 d, then > 25 km in 30 d) and as many stayers (moved < 5 km), both with an image before and after.
Shown per case: the resting place, 120 km wide, before (last image up to 25 d before it left) and after (first image once BYU puts it > 25 km away; stayers: 15-45 d later). Order shuffled, case type, name and date hidden. Judged by Claude by eye, before unblinding: GONE (a large berg near the centre before, not there after), STILL THERE, NO BERG BEFORE, UNCLEAR.
A release is real if GONE. Unclear cases are left out and counted.
Trust the judging only if >= 85% of clear stayers are STILL THERE. Then: >= 80% of clear leavers GONE = releases are fine, the summer effect needs a physical cause; < 60% = many releases are tracking errors, the stop-and-go rates are too high; between = report as mixed.
Season: share GONE in Oct-Mar vs Apr-Sep (description only, small numbers). If the share is lower in Oct-Mar, recompute the season ratio with it.

2026-12-22, before fetching any new image (radar_cases2.py). Does the one-jump signature find false releases in cases it was not chosen on?
Rule, frozen from the 48 long-stuck cases: a release is FALSE if its largest single step is >= 50% of the farthest distance from the resting place within 40 days (radar_jump.py "share"). There it caught 85% of false and wrongly flagged 10% of real releases.
Fresh cases: bergs stuck < 90 d that then moved > 25 km in 30 d, since Oct 2014, random 70, none within 60 d of a long-stuck case of the same berg; plus 20 stayers mixed in. Same images, crops, labels and blind judging as before; labels saved before the key and the shares are read.
Passes if, on clear leavers, it catches >= 70% of false and wrongly flags <= 20% of real releases. If it passes, clean the whole record with it. If fewer than 10 false cases turn up, report as underpowered and use it only for long-stuck bergs.

2026-12-22, before the run. Latest development version of SFI (18 Dec) on our model, window A, 30 d, all starts:
1. same linear second-stage fit (mtc10 on A_nw_fine100): expect the same coefficients and medians as the b728aa0 run (A_mtc10nw_past). If medians differ by > 0.3 km, find out why.
2. joint banded fit infer() (force, noise and position error together) of the same terms. If it runs in this laptop's memory: worth pursuing only if moving-berg energy at 30 d beats the linear fit on A with family CI below 0; then repeat on B and C before any claim. Out of memory or > 60 min = not usable here.
Result: the one-jump rule FAILED on fresh cases (caught 10 of 13 false = 77%, wrongly flagged 9 of 34 real = 26%, limit 20%). No event is deleted from the record. Radar shares of real releases (gone / clear): stuck < 90 d 72% (34/47), >= 90 d 51% (21/41).

2026-12-22, before the run (experiments.py option relreal). STOP-AND-GO WITH CORRECTED RATES
hykg as is, except that every measured 30-day chance to leave is multiplied by the radar share of real releases: by stuck age (< 60, 60-180, 180-365, > 365 d; age counts from 30 d before the first stuck fix) 0.72, 0.62, 0.51, 0.51; and for bergs stuck at the start the chance of already being free by 0.62. "relreal=1". Variant 2, "relreal=2" + relseason: by half-year, Apr-Sep 0.65, 0.48, 0.31, 0.31; Oct-Mar 0.77, 0.70, 0.64, 0.64. Nothing is tuned.
The recorded targets contain false moves, so a model with true rates can look worse on them. Scores, stuck bergs, energy, 30 and 90 d, windows A, B, C:
 a. as recorded; b. targets that make >= 50% of their farthest distance in one step within the window set back to the start (imperfect, see above; it favours "stays").
Adopt relreal=1 if (b) improves in all six cells with CI < 0 in at least three AND (a) is not significantly worse in any. Variant 2 replaces it only if it beats variant 1 on (a) and (b) in at least four of six cells each. Moving bergs reported; they must not get significantly worse.
Limits known now: shares come from 2014-2026 (overlaps window A) and are applied to older sensors.

2026-12-22, before the run (new2026.py). FINAL TEST ON UNSCORED POSITIONS
fixes.parquet ends 30 Apr 2026, so nothing was ever scored after that. US National Ice Center weekly positions May-December 2026 are the targets (BYU has published no newer daily record). Models frozen: window C fits (trained 2000-2017), no refit: hykg, m_b1 (old best), relreal=1, and stays put.
Weekly positions made daily by straight lines; starts only on real report dates from 1 May 2026, every 14 days; targets are real reports 28 and 91 d later. Moving = moved >= 15 km in the 28-30 d before the start.
Primary: moving bergs, 28 d, energy and median miss, hykg vs stays put. Confirmed if both are better with family CI below 0. Secondary: 91 d; hykg vs m_b1; 90% area coverage; stuck bergs.
Limits known now: one half-year (Apr-Dec), about 34 bergs, weekly positions that sometimes repeat old values, start speed from the last week instead of the last 4 days.

2026-12-22, before the run. WHY SUMMER, AGAIN, on cleaner releases: repeat heat.py and fastice.py for bergs stuck >= 90 d, counting a leaver as real only if its largest step is < 50% of its farthest distance (this split was 85% / 10% right on long-stuck cases, but those are the cases it was chosen on). Same rules and placebos as the first time. Exploratory: second look at the same record.

2026-12-22, before the run (widen.py). WIDER 90% AREAS for hykg-r (relreal=1). 2026 coverage of the unwidened areas is already known (moving 81% / 67%), so 2026 is a check, not a sealed test.
One factor k per horizon (30, 90 d) and state (moving, stuck): the 90% ellipse of the paths is stretched by k about their mean. k = the stretch that makes the ellipse hold 90% of real positions, windows A, B, C weighted equally; never below 1.
Check 1: k from two windows, coverage on the third. Check 2: k from all three, coverage on 2026 (28 and 91 d use the 30 and 90 d k).
Adopt per cell if the left-out coverage is closer to 90% than unwidened on average over the three windows, with none above 96%. Moving bergs: also report energy of the paths stretched by k (a wider cloud must not cost > 1%); if it does, widen only the drawn area, not the paths.
Result: moving bergs pass (k 1.28 at 30 d, 1.43 at 90 d); drawn area only, since stretching the paths costs up to 2.7% / 6.1% energy. Stuck bergs: the ellipse is the wrong shape (k 14.9 fails; 5.8 at 90 d passes on paper but covers 99% of 2026).
Second try for stuck bergs, written after seeing that, before running it: a circle around the start with radius max(90% of the paths' distances from the start, R0). R0 per horizon learned as above, windows weighted equally. Same adoption rule. Post-hoc: a second attempt on the same data.
Attempts 1 and 2 of infer() ran out of memory (stopped 12:28 and 12:48) before any score. Attempt 3: same command and scoring rule with a local change to SFI, 60 min limit. (Technical details of SFI removed from this entry before publishing, 2026-12-23.)
14:46: 60 min limit of attempt 3 lifted, before any score: the starting passes were done and the first joint pass was running. New limit 16:50. The run counts as slower than the limit set at first; the scoring rule is unchanged.

2026-12-22, before the run. Formula search for the drag (PySR).
Question: is our assumed shape of shallow-water drag, exp(-depth / 500 m), the one the data want?
1. Window A training data (to 2013), same terms as the mtc10 fit, but drag left free at nine depths (100, 200, 350, 500, 800, 1300, 2200, 3500, 5000 m; straight lines in log depth between them).
2. PySR searches short formulas for drag against depth, weighted by the error bars. The candidate is the best trade-off PySR reports, not picked by forecast score.
3. The candidate replaces exp(-depth/500) in the full fit. Primary: energy score of moving bergs at 30 days on window A (2014-2017) with a family interval below 0; then the same on B and C. Fails if any is worse than +0.5% or A is not clear.
Speed dependence is left out: position error makes one-day speeds too noisy for the linear fit; it needs infer().

2026-12-22 16:40, no score seen yet. infer() attempt 3: the main pass converged (NLL 372695.86, 37 parameters) and its curvature was confirmed at about 16:33; SFI is now repeating the fit with a finer integrator (n_sub 2). Limit moved from 16:50 to 18:30 so that it can end by itself, as Michel asked. The scoring rule is unchanged (scripts/stopgo/score_joint.py).

2026-12-22 18:30, before any score. infer() attempt 3 stopped at its limit. With RK4 steps halved twice the likelihood improved by 365 and then 697 nats, and the estimate at n_sub 4 had settled (next step worth 0.008 nats) but its curvature was not confirmed and n_sub 8 was not checked. Its parameters were read from memory (joint_A_settled.npz). Deviation from the plan: that unconfirmed estimate is scored with the same rule, as A_joint4 (primary); A_joint2 (n_sub 2) for information only.
Seen before scoring: only the standard printout (typical miss over all bergs 21.9 -> 20.2 km, in 90% area 89 -> 82%). Shallow-water friction (up to about 11 per day) is unstable with the simulator's 4 steps per day, so all versions are rerun with 16 steps per day; that run is the one judged, the 4-step one is reported beside it.
Formula search, change before any search or score: with a 100 m knot the fit has no valid error bars (Gram not positive), so the knots are now 350 (and shallower), 500, 800, 1300, 2200, 3500, 5000 m.
Search result, before any forecast: candidate drag = 0.667 exp(-h / 4.2 km) per day (chi2 4.5 on 7 depths, 2 numbers; ours, a + b exp(-h / 0.5 km), 78). It ties with 1.124 / sqrt(h^2 + 3.44); the exponential is tested because it is simpler. Test: shscale=4225 in experiments.py, refitted (constant + depth term), against shscale=500 with the same terms.

2026-12-22, before the run. Fair test of the drag formula: the drift map (nw_fine100 flags) is refitted with shscale=4225, then the full model on that map, also with shscale=4225. Judged against the current model (A_mtc10d5f_past), window A, 30 days, moving bergs' energy: passes only with the family interval below 0. Then B and C with the same steps; no window may be worse than +0.5%. If A fails, the formula is closed for forecasting.
19:30, no score seen: the map refit was restarted without SFI's error bars (scripts/stopgo/noerr.py), which would have taken about 2 hours and are not used. The rule is unchanged.

2026-12-22, before the run (missmap.py). Can the shared part of the miss be fixed? Predict each moving berg's 30-day miss from past misses and shift its cloud (hykg) by it.
Past misses: the model's forecasts on its own training years (trainpred, mtc10), plus test-window misses of hykg that had ended before the start. No other information.
Model: kriging (weighted average by nearness) with three parts: place (never fades), place that fades with time, own berg. Misses are divided by their expected size (grows with the forecast distance). All distances, times and weights are fitted on the last 5 training years only, using only misses that had ended by then.
Primary: all parts, moving bergs, energy at 30 days, windows A, B, C. Passes if the family interval is below 0 in at least two windows and none is worse than +0.5%. Also shown: place only; own berg only.
Result, missmap run 1: fails (A +4.0% [+1.1, +7.6], C -1.0% [-1.6, -0.2], B not run). Design flaw found afterwards: the training misses came from mtc10, which has no ocean current, but were used on hykg, which has it, so part of the error was corrected twice (on mtc10 itself: A +0.4% [-1.0, +2.4], C -1.8% [-2.6, -0.7]).
Run 2, before the run: identical, but the training misses are hykg's own (batched trainpred, a start every 15 days, all moving starts kept). Same rule; it counts as a second attempt.
Result, missmap run 2: energy at 30 d A -1.0% [-1.8, +0.6], B -2.4% [-5.5, +0.6], C -0.8% [-1.9, +0.5]. Fails the rule (no window clear), though all three have the same sign.
Follow-up, before the run (missmap90.py): 90-day clouds of hykg shifted by the same 30-day shift times (1 - exp(-90/T)) / (1 - exp(-30/T)), T = the fitted fading time of that window; nothing refitted. Passes if two of three windows are clear and none is worse than +0.5%. The pooled 30-day test (all windows, families resampled within windows) is post hoc and only described.
Result, 90 days: A -2.3% [-2.9, -1.1], B -3.0% [-6.6, +0.6], C -1.4% [-2.2, -0.8]: passes. Pooled 30 d (post hoc) -1.4% [-2.5, -0.2].
Confirmation, before the run: 2018-2026 (window F; used before for other models, never for this idea). Model hykg with the fits of window C (trained 2000-2017). Miss correction frozen: parameters of missmap2_C, nothing tuned; past misses = 2000-2017 plus window misses that had ended. Primary: moving bergs, 90 d energy, clear below 0. Secondary: 30 d. If the primary fails, the correction is not adopted.

2026-12-22 21:30, before the run (push_find.py). Which known push matches hykg's repeated misses? Screen only: for each candidate (mean monthly GLORYS current 0-250 m, mean monthly ERA5 wind, mean monthly ice motion x ice cover, seabed slope directions, the forecast move itself) a strength and a turning angle are fitted to the 30-day misses of the training years, and the clouds of the test years are shifted by it. A candidate goes on to a real refit inside SFI if its energy change is negative in at least three of the windows A, B, C, F and pooled clear below 0. Six candidates: one pooled chance pass in about 40 is expected each.
Result, screen 1 (least squares): none passes. Ice motion x cover -0.7% [-1.4, +0.0] pooled, negative in A, B, F(0.0); its strength is stable (6.8-7.4 in training, 7.8-13 in the test years). The rest hurt, because a few huge misses set their strength.
Screen 2, before the run: same candidates and rule, strengths fitted by least total distance (robust). Second attempt.
Result, screen 2 (robust): ice motion x cover passes (A -0.6, B -1.7, C -0.5, F -0.5%; pooled -0.8% [-1.3, -0.4]); no other single push does.

Before the run: sea-ice drift as a force inside SFI (experiments.py iced). Term: 2x2 matrix x (mean ice motion of the month x mean ice cover of the month), averages over the window's training years only. Primary: only the new matrix is fitted, all other coefficients of hykg stay (onlynew). Secondary: all coefficients refitted.
Judged on moving bergs' energy against hykg at 30 and 90 days, windows A, B, C and F (F with C's fit). Adopted if at least one horizon is pooled clear below 0 and the other is not worse than +0.5% pooled, and no window is worse than +1%.

2026-12-22, before the run (slowpush.py). Is the falling drag in deep water really drag, or a missing slow push? Daily velocities of moving bergs, training years to 2013, minus the mean velocity of other families nearby. Autocovariance at lags 2-40 days (position error does not reach lag 2) by depth: under 1000, 1000-3000, over 3000 m. Fit one decay, and a fast plus a slow decay.
Slow-push reading supported if the slow part's share of the variance is clearly larger over 3000 m than under 1000 m (family bootstrap) while the fast decay rates do not clearly differ. Refuted if the fast rate itself is clearly lower in deep water and the slow share does not differ. Otherwise undecided.
Result, slowpush.py: the slow-push reading of the deep-water drag is NOT supported; it is the reverse. Slow share of the velocity variance: 0.27 under 1000 m, 0.26 at 1000-3000 m, 0.02 over 3000 m (deep minus shallow -0.25 [-0.29, -0.07]). Single decay rate over 3000 m 0.50/day against 0.05. The fast rates do not clearly differ, so the refuted case of the rule is not met either.

2026-12-22 23:05, before the run: stronger random kicks far offshore (experiments.py kick=). Seen before writing this: over all four windows, starts in water over 3000 m and more than 3000 km from the pole ("far") have a 30-day rms miss of 220 km against a cloud of 133 km, and 59% in the 90% area. So the region was chosen from test misses; only the factor is not.
Factor F on the kick variance in the far region (smooth edge), 1 elsewhere. F = 112 K / (mean cloud variance of the far starts), K = local spreading rate from daily velocities of moving bergs in the window's training years (kick_fit.py). No test outcome enters F. All other coefficients stay.
Primary: energy of far moving starts, pooled A, B, C, F, at 30 days clear below 0. Also required: 90 days not worse than +1% on far starts, and all moving bergs not worse than +0.3% at both horizons.

2026-12-22, before the run (kicks_why.py), descriptive: what are the daily kicks, wind or eddies? Day-to-day velocity departures of moving bergs (own-family-free local mean removed), all years, four regions, against ERA5 wind anomalies (same day and 1-3 days earlier) and GLORYS daily current anomalies (0-250 m, 2010-2017). Complex correlation: size and turning angle, family intervals. Control: the same dates one year later. A source counts as supported in a region if its size is clearly above its wrong-year value.
Result, kick=: passes. Far starts 30 d energy -3.6% [-4.9, -2.6], 90 d -0.6% [-2.5, +2.7]; all moving -0.6% [-1.0, -0.4] and -0.2% [-0.5, +0.1].
Result, kicks_why.py: wind supported in all regions, weakest far offshore (0.08); eddies (GLORYS daily) not clearly above the wrong year in any region. A first run had land filler values (-32768) in the currents and is void for them.
Result, iced: primary (only the new matrix fitted) passes: moving energy -0.2% [-0.3, -0.1] at 30 d, -0.4% [-0.6, -0.1] at 90 d, pooled over A, B, C, F; no window worse than +0.0%. Secondary (all refitted) not adopted: 90 d A +1.5%, B +0.8%, and it mixes the ice term with a plain refit of everything else.

2026-12-22, before the run: combined model "v5" = hykg + iced (only-new fit) + kick + radar-corrected release rates (relreal=1). Windows A, B, C, F, 30 and 90 days, against hykg. Its parts each passed, so this is a check that they add up: moving energy pooled clear below 0 at 30 d, not worse at 90 d, stuck not worse.
Result, v5: passes. Moving -0.9% [-1.3, -0.6] at 30 d, -0.6% [-1.1, -0.2] at 90 d; stuck -1.1% [-2.9, +0.2] and -6.3% [-11.1, -2.5].

2026-12-22 23:00, before the run: v5 frozen on the 2026 ice-centre positions, 28 and 91 days, against rr1 (hykg with the same release rates). These positions scored older models but played no part in choosing v5's new terms. Read as a check of direction only: 68 and 46 moving forecasts cannot show a 1% gain.

2026-12-22 23:15, before the run: v6 = v5 + gv4. Found by reading the code after shallow_tails.py: the daily grounding chance is measured by depth and the net speed over the last 4 days, but the simulation looks it up with the speed at that instant. gv4 looks it up with the path's own net 4-day speed (real past positions before the start). Nothing is refitted or tuned.
Primary: moving bergs, energy v6 against v5, pooled A, B, C, F: clear below 0 at 30 or 90 days, the other not worse than +0.3%, no window worse than +1%, stuck not worse than +1%. Also reported: starts under 500 m; frozen share of fast bergs there (real 8%, v5 22% at 30 days). If it fails on score, it is still reported, and the mismatch is described.
Result, v6: fails. 30 d -0.0% [-0.2, +0.1], 90 d +0.3% [-0.2, +0.6]; frozen share of fast bergs under 500 m 24% (v5 22%, real 8%). The mismatch is real but is not the cause.

2026-12-22 23:35, before the run (clearance): does a berg's past 30-day distance predict sticking, beyond depth and its 4-day speed? Training years only. Ratio of recorded to expected daily groundings, by past-30-day distance class (15-30, 30-60, 60-120, over 120 km) measured 5-25 days earlier, and 35-75 days earlier, for water under and over 600 m. Then v7 = v6 + these ratios (gcls), held from the start of each forecast.
Clearance supported if the ratio for the fastest class under 600 m is clearly below that of the slowest (family bootstrap) at both lags in window A's training years. v7 is adopted if moving energy against v5 is pooled clear below 0 at 30 or 90 days, the other not worse than +0.3%, no window worse than +1%, stuck not worse than +1%.
Result, clearance: supported in window A's training years at both lags (0.61 [0.19, 0.99] and 0.61 [0.32, 0.96]). v7 fails: 30 d -0.1% [-0.3, +0.0], 90 d -0.2% [-0.6, +0.1]. v5 stays the best forecast model.

2026-12-22, late, before the run: v8 = v5 + p0cal. Idea prompted by a look at test-window outcomes (start state by past distance, windows A, B, C), so this is not a blind test. P0, the chance that a moving berg starts stuck, is set to the training share that moved under 15 km in 30 days. Paths that start free also end under 15 km, so stops are counted twice. Correction for starts that moved 15 km or more: P0' = (S - f) / (s - f), clipped to 0-1; S = training share as now, f and s = simulated share under 15 km when these starts are all free / all stuck. f and s use the test starts' inputs, not their outcomes. By past move x depth x speed cell, 20 starts or more, else past move x depth under / over 600 m. Nothing tuned.
Adopted if moving energy against v5 is pooled clear below 0 at 30 or 90 days, the other not worse than +0.3%, no window worse than +1%, stuck not worse than +1%. Also reported: frozen share of bergs that moved over 60 km, under 500 m (real 8%, v5 22%).
Result, v8: passes. 30 d -0.1% [-0.3, +0.2], 90 d -0.4% [-0.7, -0.1], worst window +0.2%, stuck 0.0%. Third change tried on this problem tonight, on the same windows (v6, v7 failed).
