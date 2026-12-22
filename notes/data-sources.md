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
| Coastal (fast) ice | US National Ice Center charts, NSIDC G10013 | 2003-2023 | stopgo/fastice_grid.py |
| Wind | ERA5 (Google WeatherBench2 and ARCO copies); NCEP reanalysis (NOAA PSL) | daily, 1978-2025 | fetch_era5_wb2.py, fetch_era5_arco.py |
| Sea depth | ETOPO and IBCSO | fixed | bathy.py, bathy_ibcso.py |
| Radar images | Sentinel-1, Microsoft Planetary Computer | 2014 on, selected cases | stopgo/radar_chips.py |
