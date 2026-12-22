# What moves giant Antarctic icebergs? Literature round (2026-12-22)

Why: daily currents failed (experiments-log.md), so check the physics before testing sea-ice motion.
Method: 14 searches (search tool hit its weekly limit during follow-ups), full text read in part for the papers marked *. Not a full review.

## What the papers say
| Paper | Finding | Limits |
|---|---|---|
| Lichey & Hellmer 2001*, J. Glaciol. 47 | Wind + currents alone do not reproduce berg C-7 in the western Weddell Sea; adding a sea-ice force does. In ice-covered sea, switching off the direct wind or the ocean current changes little; switching off the ice makes the berg clearly slower. Ice >= 90% locks the berg and collects wind momentum over an area much larger than the berg | Model, one giant berg |
| Schodlok et al. 2006*, JGR (read as 2005 manuscript draft) | 52 bergs with GPS. Ice >= 86% (east) or 93% (west): berg and ice move together. Berg vs berg velocity r2 > 0.95, berg vs wind r2 > 0.85, end of March to October. No relation December to March. Coherent over < 250 km (draft; the published abstract says at least 200 km) | Most bergs 0.1-1.5 km long, only a few large (A43b 40 x 17 km) |
| Marson et al. 2024*, JGR Oceans | Ice locking also seen in Baffin Bay; changes iceberg routes in the model. Lock depends on cover AND ice strength (thickness) | Arctic, small bergs |
| Review, BAMS 2026* | Locking is accepted, but unconfirmed "in particular for supersized icebergs" | Workshop summary |
| Wagner et al. 2017*, JPO | Large bergs in weak wind follow the surface current | No sea ice |
| Turnbull 2010, Antarct. Sci. (abstract) | Air-pressure gradients kept B15A and others trapped near Ross Island for years without grounding | Four bergs, one place |
| Le Paih et al. 2020*, JGR Oceans | Weddell slope current: fastest in autumn, slowest in summer, driven by wind upstream | Moorings, no bergs |
| MacAyeal et al. 2008*, J. Glaciol. | Near the coast, tides dominate daily motion | Loops, small net drift |

## What this explains in our results
- Daily currents failing fits Lichey & Hellmer: under dense ice the current matters little.
- Neighbours within ~200 km sharing fast and slow spells matches the coherence length seen for ice-locked bergs.
- Our depth-contour flow being stronger March-August matches the autumn peak of the slope current.
- Wind gave no gain, but it was tested on all bergs pooled. The papers predict it acts through dense ice only.
- Ice cover alone gave no gain: cover says whether a berg can be locked, not which way the ice goes.

## Refined hypothesis (H1)
In dense pack ice (>= 86%), April-October, giant bergs move with the ice. In open water and in summer they do not.
Open question in the literature: does this hold for giants, not just small bergs?

Test before any forecast (diagnosis on real paths, 10-day moves, OSI-455 ice motion):
- by ice cover (< 15, 15-86, >= 86%), season, and berg length (< 20, 20-40, > 40 km)
- H1 holds if dense-ice slope is clearly above 0 AND clearly above the lower-cover groups, after removing the average drift. It fails if all groups look alike.
- Trap: a 75 km ice-motion cell may be tracking the berg itself. Repeat with ice 100-250 km away only.
- Wrong-year ice as placebo; satellite-only values scored apart from wind-filled ones.
Only if H1 holds: forecast test, same rules as the daily currents.

## Backups
- H2: air-pressure gradients push giant bergs directly (Turnbull). ERA5 sea-level pressure needed.
- H3: long-stuck bergs leave in summer because landfast ice breaks out. Not checked in the literature yet (search limit until 25 Dec).
