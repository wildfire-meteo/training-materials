#
# Copyright 2026 Wageningen University & Research (WUR)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Writes the data of the Tamarit fire (25 June 2026) into odet_meteo/data/, so the
book builds without downloading anything. Run once by whoever updates the data;
the book itself does not import this module.

    python -m odet_meteo.prepare_data isochrones <isochrones_tamarit.kmz>
    python -m odet_meteo.prepare_data weather
    python -m odet_meteo.prepare_data fuelbeds <Global_fuelbeds_map_Tile4.tif> <Global_fuelbeds_parameters_v1.2.xlsx>

The fuel bed map needs rasterio and the parameter sheet openpyxl and pandas;
neither is a dependency of odet_meteo.
"""

import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import xarray as xr

DATA = Path(__file__).parent / "data"

# Box around the fire, in degrees: the weather on the ICON-EU grid (0.0625 deg),
# the fuel beds at the map's own resolution (1/360 deg).
WEATHER_LON = np.arange(0.0, 0.751, 0.0625)
WEATHER_LAT = np.arange(41.625, 42.251, 0.0625)
FUEL_BOUNDS = (0.15, 41.75, 0.55, 42.10)

# Thirty days of spin-up for the dead fuel moisture before the day of the fire.
WEATHER_START, WEATHER_END = "2026-05-26", "2026-06-26"
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "shortwave_radiation", "precipitation", "wind_speed_10m"]
OPEN_METEO = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def isochrones(kmz):
    """
    Convert the isochrones of the Tamarit fire (Catalan Fire and Rescue
    Service, from the Wildfire Data Portal, https://wildfiredataportal.eu/,
    CC BY 4.0) to a CSV with one row per
    vertex: time (UTC), part, lon, lat, and the analysts' minutes since the
    previous isochrone, longest spread distance (m), ROS (km/h) and area (ha).
    """
    kml = zipfile.ZipFile(kmz).read("doc.kml").decode()
    rows, part = [], 0
    for placemark in re.findall(r"<Placemark.*?</Placemark>", kml, re.S):
        name = re.search(r"<name>([^<]*)", placemark).group(1)
        att = dict(re.findall(r"<td>(\w+)</td>\s*<td>([^<]*)</td>", placemark))
        for ring in re.findall(r"<outerBoundaryIs>.*?<coordinates>(.*?)</coordinates>", placemark, re.S):
            for vertex in ring.split():
                lon, lat = vertex.split(",")[:2]
                rows.append(f"{name},{part},{lon},{lat},{att['tiempoT']},{att['MaxDist']},{att['ROS']},{att['area']}")
            part += 1
    header = "time,part,lon,lat,minutes_since_previous,max_dist_m,ros_kmh,area_ha"
    (DATA / "tamarit_isochrones.csv").write_text("\n".join([header] + rows) + "\n")


def weather():
    """
    Download hourly ICON-EU weather from Open-Meteo on a grid around the fire.
    """
    lon2d, lat2d = np.meshgrid(WEATHER_LON, WEATHER_LAT)
    lons, lats = lon2d.ravel(), lat2d.ravel()
    fields, elevation, times = {v: [] for v in WEATHER_VARS}, [], None
    for start in range(0, lons.size, 40):
        query = (f"{OPEN_METEO}?latitude={','.join(f'{x:.4f}' for x in lats[start:start + 40])}"
                 f"&longitude={','.join(f'{x:.4f}' for x in lons[start:start + 40])}"
                 f"&hourly={','.join(WEATHER_VARS)}&start_date={WEATHER_START}&end_date={WEATHER_END}"
                 "&models=icon_eu&timezone=GMT")
        with urllib.request.urlopen(query) as response:
            answer = json.load(response)
        for point in answer if isinstance(answer, list) else [answer]:
            times = point["hourly"]["time"]
            elevation.append(point["elevation"])
            for v in WEATHER_VARS:
                fields[v].append(point["hourly"][v])
    shape = (len(WEATHER_LAT), len(WEATHER_LON), len(times))
    units = {"temperature_2m": "degC", "relative_humidity_2m": "%", "shortwave_radiation": "W m-2",
             "precipitation": "mm", "wind_speed_10m": "km h-1"}
    ds = xr.Dataset(
        {v: (("lat", "lon", "time"), np.array(fields[v], dtype=np.float32).reshape(shape), {"units": units[v]})
         for v in WEATHER_VARS},
        coords={"lat": WEATHER_LAT, "lon": WEATHER_LON, "time": np.array(times, dtype="datetime64[ns]")})
    ds["elevation"] = (("lat", "lon"), np.array(elevation).reshape(shape[:2]), {"units": "m"})
    ds.attrs = {"source": "ICON-EU via the Open-Meteo historical forecast API (open-meteo.com), CC BY 4.0",
                "note": "time in UTC; radiation and precipitation over the preceding hour"}
    ds.to_netcdf(DATA / "tamarit_weather.nc")


def fuelbeds(tif, xlsx):
    """
    Crop the Global Fuelbed Dataset (Pettinari and Chuvieco, 2016) around the
    fire, with the name, land cover and dominant species of each fuel bed.
    """
    import pandas as pd
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open(tif) as src:
        window = from_bounds(*FUEL_BOUNDS, src.transform)
        code = src.read(1, window=window)
        transform = src.window_transform(window)
    lon = transform.c + transform.a * (np.arange(code.shape[1]) + 0.5)
    lat = transform.f + transform.e * (np.arange(code.shape[0]) + 0.5)
    code = np.where(code == 2147483647, -1, code)

    table = pd.read_excel(xlsx, "Fuelbeds_metric").set_index("JOIN_VALUE")
    present = [c for c in np.unique(code) if c >= 0]
    describe = {c: f"{table.loc[c, 'LandCover'].split(' - ')[1]} ({table.loc[c, 'FUELBED']})" for c in present}
    ds = xr.Dataset({"fuelbed": (("lat", "lon"), code.astype(np.int32))}, coords={"lat": lat, "lon": lon})
    ds.attrs = {
        "source": "Pettinari, M. L. (2015): Global Fuelbed Dataset. PANGAEA, https://doi.org/10.1594/PANGAEA.849808",
        "license": "CC BY-NC-SA 3.0",
        "fuelbeds": json.dumps({str(c): describe[c] for c in present}),
        "note": "fuelbed -1: no data"}
    ds.to_netcdf(DATA / "tamarit_fuelbeds.nc")


if __name__ == "__main__":
    task, args = sys.argv[1], sys.argv[2:]
    {"isochrones": isochrones, "weather": weather, "fuelbeds": fuelbeds}[task](*args)
