#!/usr/bin/env bash
D='C:/Users/miche/iceberg-drift'; L="$D/out/forces/era5_more.log"; S="$D/raw/wind_staging"
echo "== WB2 1978-1998, 2018-2022 $(date)" >> "$L"
for r in "1978 1998" "2018 2022"; do
  ( cd "$D" && uv run --no-project --python 3.13 --with xarray --with zarr --with gcsfs --with dask --with numpy --with pandas python -I scripts/fetch_era5_wb2.py raw $r "$S" >> "$L" 2>&1 )
done
echo "WB2 MORE DONE $(date)" >> "$L"
