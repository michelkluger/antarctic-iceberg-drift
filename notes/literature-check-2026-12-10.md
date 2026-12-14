# Literature check: learning iceberg drift equations from tracks (2026-12-10)

Quick check: 12 web searches, abstracts only. Not a full review: confirm on Google Scholar before writing.

## Novelty
No paper found that learns a drift + spreading equation (force field and diffusion) directly from the full
Antarctic iceberg tracking database, with stochastic force inference or a similar SDE method.

Closest work:
- Frishman & Ronceray 2020, Phys. Rev. X 10, 021009: the SFI method itself (cells, colloids; no icebergs).
- Ying, Maddison & Vanneste 2019, Ocean Modelling 140: Bayesian drift + diffusivity fields from Lagrangian
  trajectories (simulated ocean particles). Same idea, different data and method. Must cite and contrast.
- Budge & Long 2018, IEEE JSTARS: the consolidated BYU/NIC iceberg database (our data source). Cite.
- Stuart (BYU PhD thesis) and Stuart & Long 2011, Deep-Sea Res. II: motion trends from the same database.
  Read before claiming novelty of the drift map.
- Barbat & Mata 2022: machine learning on 450 Weddell Sea iceberg tracks, mean drift 3.4 +/- 2.7 km/day.
- IDRIFTNET 2025 (arXiv 2507.00036): physics + neural network, only two bergs (A23A, B22A).
- No iceberg-based eddy diffusivity estimate found for the Southern Ocean (drifter-based ones exist).
  The spreading map may be a contribution on its own.

## Models to compare against
| Model | What it needs | Cost for us |
|---|---|---|
| Stays put | nothing | done |
| Wind rule (drift = fixed share of wind, turned) | wind (have NCEP) | done as exp 4 |
| Wagner, Dell & Eisenman 2017, J. Phys. Oceanogr. (analytical) | ocean surface current, wind, SST | needs currents (free account: Copernicus GLORYS or NASA OSCAR) |
| NEMO-ICB (Marsh et al. 2015, GMD; Bigg et al. 1997 physics) | full ocean model | too heavy; compare to published numbers |
| FESOM icebergs (Rackow et al. 2017, JGR Oceans) | full ocean model | same; they validated against the same database + GPS beacons |

Published reference points:
- A McGill thesis hindcast 29 giant Antarctic iceberg tracks; 11 drifted the wrong way, blamed on forcing data.
- Lichey & Hellmer (AWI): wind + currents alone gave a large mismatch for giant berg C-7 in the Weddell Sea.
- No paper found that scores 30-day iceberg forecasts against a stays-put guess. Our scoring may be new too.

## Recommended comparison
Implement Wagner et al. 2017 with ocean currents + NCEP wind, run it on the same 2018-2026 test
and score with the same error and coverage numbers. It is the standard physics model, cheap to run,
and the one reviewers will name first.
