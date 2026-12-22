# Idea ranking after the broad literature search (2026-12-22)

Search: OpenAlex, ~45 queries, ~200 iceberg-related papers screened by abstract; a few read in part (see literature-drift-physics-2026-12-22.md). Percentages are judgement, not statistics. "Helps" = lowers the 30- or 90-day error of the physics model.

| Idea | True for giant bergs | Helps | Why |
|---|---|---|---|
| Coastal fast ice holds stuck bergs until summer | 60% | 35% (stuck) | Our Oct-Mar release; Fraser 2012: fast ice has a broad maximum and short, abrupt minimum, forms around grounded bergs |
| Keel depth differs by home ice shelf, so grounding does | 70% | 30% | Olive Abello 2025: models' 250 m is too thin, thickness set by the calving shelf. Not in our model |
| Dense pack ice carries bergs (Apr-Oct) | 65% | 25% | Lichey & Hellmer 2001, Schodlok 2006; ice motion must be guessed ahead |
| Big misses come from tracking jumps or breakups | 40% | 25% | Worst 10% hold a third of the miss; breakups are frequent |
| Wind acts only through dense ice | 55% | 10% | Schodlok 2006: r2 > 0.85; wind unknown beyond ~10 days |
| Spring tides free grounded bergs | 35% | 10% | Tides matter near the coast (MacAyeal 2008); no paper found on release |
| Slope current stronger in some years | 30% | 10% | Le Paih 2020, but daily currents already contained this and failed |
| Air-pressure push / sea-surface tilt | 50% | 5% | Turnbull 2010, four bergs near Ross Island |
| Satellite sea level for eddies | 15% | 5% | Daily currents failed; poor cover under ice |
| Seamount traps | 90% (rare) | 2% | A23a, A68a only |

Dropped: daily currents, neighbours' misses, size, ice cover alone, wind on all bergs, SAM (all tested); seabed creep (measured 0-2%); waves, spin, meltwater drag, collisions (no support for month-scale drift of giants at our resolution, or only near Ross Island).

Limit: a 2023 study of three very large bergs found path modelling reasonable for up to 2 weeks even with well-known forcing (doi 10.1017/s0954102022000517). Part of the 30-90 day error may not be removable.
Novelty watch: a 2026 master's thesis (Las Palmas, accedacris.ulpgc.es 10553/176499) uses the same BYU/NIC database plus GLORYS for 161 Weddell giants, 1978-2023. Descriptive by its abstract, no forecasts; finds no clear SAM/ENSO link to calving or decay. Read and cite.

Fast-ice data for the top idea: Fraser et al. 2020 (doi 10.5194/essd-12-2987-2020), whole coast, 1 km, every 15 days, March 2000 to March 2018. Covers 2010-13 and 2014-17, not 1992-99. Download not checked.

**Tested 2026-12-22** (see experiments-log.md): 3 and 5 supported (they are one mechanism: wind -> dense ice -> berg). 1, 2, 4, 6, 8 not supported. 7, 9, 10 not run.
