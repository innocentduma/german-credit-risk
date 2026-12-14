"""Download real ERA5 daily precipitation from the keyless Open-Meteo Historical API into ./cache.

Run:  python fetch_open_meteo.py            (Somerset Levels oracle + client site, 1980-2024)
Then: python build_notebook.py --execute    (the notebook finds the cache and prints DATA MODE: OPEN-METEO ERA5)
Edit SITES to move the oracle (e.g. KwaZulu-Natal -29.78, 30.76 with client -29.58, 31.00); keep Config in the notebook in sync.
"""
import json, time, urllib.parse, urllib.request
from pathlib import Path

SITES = [(51.13, -2.83), (51.35, -2.55)]          # oracle, client (must match Config in the notebook)
START, END = "1980-01-01", "2024-12-31"
cache = Path("cache"); cache.mkdir(exist_ok=True)

for lat, lon in SITES:
    f = cache / f"openmeteo_{lat:.2f}_{lon:.2f}_{START}_{END}.json"
    q = urllib.parse.urlencode(dict(latitude=lat, longitude=lon, start_date=START, end_date=END, daily="precipitation_sum", timezone="UTC"))
    for attempt in range(4):
        try:
            with urllib.request.urlopen("https://archive-api.open-meteo.com/v1/archive?" + q, timeout=60) as r: js = json.load(r)
            n = len(js["daily"]["time"]); miss = sum(v is None for v in js["daily"]["precipitation_sum"])
            f.write_text(json.dumps(js)); print(f"{f.name}: {n} days, {miss} missing, grid cell ({js.get('latitude')}, {js.get('longitude')})"); break
        except Exception as exc:
            print(f"attempt {attempt + 1} failed for ({lat}, {lon}): {exc}"); time.sleep(5 * (attempt + 1))
    else:
        raise SystemExit(f"could not download ({lat}, {lon}); open the URL in a browser and save it as {f}")
