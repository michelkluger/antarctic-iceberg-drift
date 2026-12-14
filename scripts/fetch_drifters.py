"""Public drifter tracks for the SFI dark-spot check -> raw/drifters/
  pangaea_seaice.parquet : Antarctic sea-ice drifters on PANGAEA (Atlas of Antarctic sea ice drift etc.), all positions
  gdp_daily_s50.parquet  : NOAA Global Drifter Program 6-hourly QC, south of 50S, one fix per drifter per day
Usage: fetch_drifters.py RAW_DIR
"""
import io, json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

OUT = Path(sys.argv[1]) / "drifters"; OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "research-script/1.0"}

def get(url, tries=4, timeout=300):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read().decode("utf-8", "replace")
        except Exception as e:
            if k == tries - 1: raise
            time.sleep(10 * (k + 1))

def pangaea():
    uris = set()
    for q in ['"sea ice drifter" AND Antarctic', '"Atlas of Antarctic sea ice drift"', 'iceberg AND buoy AND drift AND Weddell']:
        j = json.loads(get("https://ws.pangaea.de/es/pangaea/panmd/_search?size=500&_source=URI&q=" + urllib.parse.quote(q)))
        uris |= {h["_source"]["URI"] for h in j["hits"]["hits"]}
    def one(u):
        try:
            txt = get(u.replace("https://doi.org/", "https://doi.pangaea.de/") + "?format=textfile", timeout=120)
            head, body = txt.split("*/\n", 1)
            t = pd.read_csv(io.StringIO(body), sep="\t")
            c = {k: next((x for x in t.columns if x.startswith(k)), None) for k in ("Date/Time", "Latitude", "Longitude")}
            if None in c.values(): return None
            title = next((l for l in head.splitlines() if l.startswith("Citation:")), "")[:300]
            d = pd.DataFrame({"id": u.rsplit(".", 1)[-1], "time": pd.to_datetime(t[c["Date/Time"]], errors="coerce"),
                              "lat": pd.to_numeric(t[c["Latitude"]], errors="coerce"), "lon": pd.to_numeric(t[c["Longitude"]], errors="coerce")})
            d["iceberg"] = "iceberg" in head.lower(); d["title"] = title
            return d.dropna(subset=["time", "lat", "lon"])
        except Exception as e:
            print("skip", u, type(e).__name__, flush=True); return None
    with ThreadPoolExecutor(4) as ex: parts = [p for p in ex.map(one, sorted(uris)) if p is not None and len(p) > 1]
    df = pd.concat(parts, ignore_index=True); df = df[df.lat < -40]
    df.to_parquet(OUT / "pangaea_seaice.parquet"); print("pangaea datasets", len(uris), "tracks kept", df.id.nunique(), "fixes", len(df), flush=True)

def gdp():
    base = "https://erddap.aoml.noaa.gov/gdp/erddap/tabledap/drifter_6hour_qc.csv?ID,time,latitude,longitude"
    def year(y):
        f = OUT / f"gdp_{y}.csv"
        if f.exists(): return f
        q = f'&latitude<=-50&time>={y}-01-01&time<{y + 1}-01-01&orderByClosest("ID,time/1day")'
        txt = get(base + urllib.parse.quote(q, safe="&=<>"), timeout=600)
        f.write_text(txt); print("gdp", y, txt.count("\n") - 2, flush=True); return f
    with ThreadPoolExecutor(2) as ex: files = list(ex.map(year, range(1979, 2026)))
    df = pd.concat([pd.read_csv(f, skiprows=[1]) for f in files if f.stat().st_size > 100], ignore_index=True)
    df.columns = ["id", "time", "lat", "lon"]; df["time"] = pd.to_datetime(df.time)
    df.to_parquet(OUT / "gdp_daily_s50.parquet"); print("gdp drifters", df.id.nunique(), "fixes", len(df), flush=True)

if __name__ == "__main__":
    pangaea(); gdp()
