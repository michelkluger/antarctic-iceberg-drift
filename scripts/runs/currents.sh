#!/bin/bash
cd "C:/Users/miche/iceberg-drift" && uv run --no-project --python 3.13 --with copernicusmarine --with xarray --with netcdf4 python -I scripts/get_currents.py raw 2014 2025 >> out/forces/currents.log 2>&1
echo "=== CURRENTS DONE $?" >> out/forces/currents.log
