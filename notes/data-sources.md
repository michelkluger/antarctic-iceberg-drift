# Data sources (2026-12-22)

Everything is free; only Copernicus Marine needs a (free) login. Files go to raw/, which is not in git.

| Data | Source | Years on disk | Script |
|---|---|---|---|
| Iceberg tracks | BYU/NIC consolidated database v8.0, scp.byu.edu | 1978-2026 | load step of the repo |
| Newest iceberg positions | US National Ice Center, usicecenter.gov | May-Dec 2026 used for the test | fetch_usnic.py |
| Monthly currents, 0-250 m mean | Copernicus Marine, GLORYS (ocean model with data) | 2014-2025 | get_currents.py |
| Daily currents, 108 m | same | 2010-2017 | get_currents_daily.py (mm/s as int16, -32768 = land) |
| Ocean temperature | same | monthly | get_temp_monthly.py |
| Drifting buoys | NOAA Global Drifter Program, public AWS copy; sea-ice drifters from PANGAEA | 1987 on | fetch_gdp_zarr.py, fetch_drifters.py |
| Sea-ice cover | NSIDC CDR G02202 v4 through NOAA CoastWatch ERDDAP | monthly, 1979 on | read by seaice.py |
| Sea-ice motion | OSI-455, thredds.met.no; partly filled in from wind | daily, 1991-2020 | read by stopgo/icemotion_grid.py |
| Sea-ice motion, recent | OSI-405 merged, thredds.met.no | 48 h, 62.5 km, Apr 2016 - Aug 2026 | paper/v3/ice_leave_new.py |
| Coastal (fast) ice | US National Ice Center charts, NSIDC G10013 | 2003-2023 | stopgo/fastice_grid.py |
| Wind | ERA5 (Google WeatherBench2 and ARCO copies); NCEP reanalysis (NOAA PSL) | daily, 1978-2025 | fetch_era5_wb2.py, fetch_era5_arco.py |
| Sea depth | ETOPO and IBCSO | fixed | bathy.py, bathy_ibcso.py |
| Radar images | Sentinel-1, Microsoft Planetary Computer | 2014 on, selected cases | stopgo/radar_chips.py |

## Smaller icebergs: what exists (searched 2026-12-24, nothing downloaded yet)

| Source | Size | Years | Tracks? | Where |
|---|---|---|---|---|
| Schodlok et al. 2006, GPS buoys on 52 Weddell Sea icebergs | edges up to 5 km | deployed from 1999 | start and end positions public; daily tracks not found online | doi 10.1594/PANGAEA.854974 |
| Barbat & Mata 2022, radar tracking of 450 icebergs, NW Weddell | 1-2,765 km2 | 2002-2010 | yes, but no download found | authors |
| CI2D3, Canadian ice islands (Arctic) | down to 0.25 km2 or less | calvings 2008-2013 and others | yes, with parent-child links | doi 10.21963/12678 |
| Circum-Antarctic icebergs 2018-2023 | from 0.04 km2 | every October | no, yearly maps | doi 10.5281/zenodo.17165466 |
| ALTIBERG, altimeters | under 8 km2 | from 1992 (paper: to 2014) | no, detections and monthly grids | doi 10.12770/06770b5a-b8aa-4a59-b66d-304c2bf9b548 |
| Grounded icebergs, Sentinel-1 | from 0.016 km2 | Feb-Apr 2025 | no, grounded only | doi 10.5281/zenodo.19228332 |
| SCAR International Iceberg Database, ships | all | 1982-2010 | no, sightings | doi 10.21334/npolar.2021.e4b9a604 |

From search results and abstracts, except the Schodlok table, read in full: raw/schodlok2006/PANGAEA.854974.tab, 51 rows (number 3 is missing), deployed Jan 1999 - Dec 2002, last signal Mar 2004, median edge 600 m, 39 tracked 80 days or more, 49 start south of 60 S. Only start and end. Two end positions marked doubtful (7 and 51). One, number 38 (40 x 17 km), started 3 km from our A43B on the same date: probably the same iceberg or a neighbour, leave out. No start-and-end match with our iceberg tracks. Match with our buoy files (2 days, 15 km):
```
rows 51 start 1999-01-15 00:00:00 2002-12-29 00:00:00 last 2004-03-07 00:00:00 | length m {'count': 51.0, 'mean': 2204.0, 'std': 6045.0, 'min': 180.0, '25%': 370.0, '50%': 600.0, '75%': 1150.0, 'max': 40000.0} | days {'count': 51.0, 'mean': 385.0, 'std': 309.0, 'min': 3.0, '25%': 113.0, '50%': 398.0, '75%': 457.0, 'max': 1481.0} | moved km {'count': 51.0, 'mean': 1022.0, 'std': 682.0, 'min': 17.0, '25%': 402.0, '50%': 1144.0, '75%': 1469.0, 'max': 2374.0}
80+ days: 39 300+ days: 29 | start south of 60S 49
pangaea_seaice tracks in period 65 | same track within 15 km at both ends: 0
     n  argos  km0     id0     km1     id1
8   10   8069  1.0  131992   583.7  131986
10  12   8057  0.2  131991  3509.3  464498
31  33   8067  0.3  131987  3085.9  748387
36  38   8068  0.1  131988  1828.6  126703
38  40   8066  0.2  131986  3148.0  748387
Argos numbers used in both: ['8056', '8057', '8061', '8066', '8067', '8068', '8069', '9360', '9781', '9832']
gdp_daily_s50 tracks in period 282 | same track within 15 km at both ends: 0
Empty DataFrame
Columns: [n, argos, km0, id0, km1, id1]
Index: []
```

**Barbat et al. 2019** (https://goal.furg.br/producao-cientifica/supplements; raw/barbat2019/): titled "iceberg tracking database" but holds positions and areas, no dates or tracks. 7,649 icebergs in 1997, 13,712 in 2000, 7,246 in 2008; from 0.1 km2, median 0.6 km2, 98-99% under 10 km2; near the coast, all around Antarctica. The 450 tracks of Barbat & Mata 2022 are not there. Contact: the authors' address on that page. Detection code: github.com/maubat/IceDT.

Lead 2026-12-24: Martin, Long & Schodlok 2022 (doi 10.1017/jog.2022.111) plotted the daily AWI iceberg-buoy tracks. Also public: 6,912 SIMULATED tracks, 1997-2008, Rackow et al. 2017 (doi 10.5281/zenodo.8130748), a model, not observations.

| Sentinel-1 daily images, pilot | Microsoft Planetary Computer, EW HH, 100 m | March to May 2019, off Larsen C | ../paper/v3/s1_get.py |

Sentinel-1 additions (2026-12-26), same source as the pilot: south-western Weddell Sea March-May 2018-2021, 2025, 2026 and off Larsen C 2018, 2020, 2021 (raw/s1/, about 20 GB, script paper/v3/s1_get.py); image pairs of giants April-October 2015-2020, read online, only small copies kept (raw/s1/giants/, script paper/v3/s1_giants.py).
