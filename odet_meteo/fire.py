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
Semi-empirical plume model input: the heat flux and area of the fire's head
flaming zone, from its geometry, fire line intensity, fuel and residence time.
SI units throughout (m, s, kg, J, W).
"""

import json
from pathlib import Path

import numpy as np
import xarray as xr

DATA = Path(__file__).parent / "data"

# Fraction of the fire's heat radiated away rather than heating the air, as
# RADIATIVE_HEAT_LOSS in the web tool's web/skewt.js.
l_rad = 0.6

# Effective fuel heat content (J/kg), and the textbook value for dry fuel.
Hf = 14_700e3
Hf_dry = 18_608e3

# Table 1: live, dead and total fuel load (kg/m2), packing ratio beta (-) and
# area-to-volume ratio sigma (1/m).
FUEL_TYPES = {
    "Short grass":       dict(live=np.nan, dead=0.2, total=0.2, beta=0.003, sigma=1500),
    "Tall grass":        dict(live=0.1,    dead=0.5, total=0.6, beta=0.003, sigma=1500),
    "Brush":             dict(live=0.5,    dead=0.9, total=1.4, beta=0.008, sigma=1683),
    "Tall brush":        dict(live=0.6,    dead=1.2, total=1.8, beta=0.008, sigma=1564),
    "Brush litter":      dict(live=np.nan, dead=0.3, total=0.3, beta=0.03,  sigma=1500),
    "Dry forest litter": dict(live=np.nan, dead=0.5, total=0.5, beta=0.03,  sigma=1500),
    "Dry forest brush":  dict(live=0.7,    dead=1.1, total=1.8, beta=0.008, sigma=1582),
    "Dry forest crowns": dict(live=2.1,    dead=1.3, total=3.4, beta=0.005, sigma=2000),
    "Forest litter":     dict(live=np.nan, dead=0.5, total=0.5, beta=0.03,  sigma=1500),
    "Forest brush":      dict(live=np.nan, dead=0.7, total=0.7, beta=0.008, sigma=1883),
    "Forest crowns":     dict(live=1.5,    dead=0.7, total=2.2, beta=0.005, sigma=2000),
}

# Fuel beds of the Global Fuelbed Dataset around Tamarit, as the Table 1 fuel
# types that burn in them. Forests burn as a surface fire through their litter
# and brush; the last type carries the fire and sets the residence time.
FUELBED_TYPES = {
    12010: ("Tall grass",),                           # crops: wheat, barley, sorghum
    12020: ("Short grass",),                          # mosaic of crops and vegetation
    12150: ("Short grass",),                          # sparse vegetation
    12130: ("Brush litter", "Tall brush"),            # shrubs
    12110: ("Brush litter", "Brush"),                 # mosaic of trees, shrubs and grasses
    9112061: ("Forest litter", "Forest brush"),       # broadleaf deciduous trees (12061a)
    9212061: ("Forest litter", "Forest brush"),       # broadleaf deciduous trees (12061b)
    9112091: ("Dry forest litter", "Dry forest brush"),  # needleleaf evergreen trees (12091a)
    9212091: ("Dry forest litter", "Dry forest brush"),  # needleleaf evergreen trees (12091b)
}


def plume_area(L_fire, d_fire):
    """
    Area of the plume base (m2), the rectangle spanned by the head flaming
    zone's length L_fire (m) and depth d_fire (m).
    """
    return L_fire * d_fire


def fire_heat_flux(FLI, d_fire):
    """
    Heat flux of the fire (W/m2) from its fire line intensity FLI (W/m) and
    depth d_fire (m).
    """
    return FLI / d_fire


def plume_heat_flux(FLI, d_fire):
    """
    Heat flux into the plume (W/m2): the part of the fire's heat flux that is
    not radiated away.
    """
    return fire_heat_flux(FLI, d_fire) * (1 - l_rad)


def fire_line_intensity(w, ROS, Hf=Hf):
    """
    Fire line intensity (W/m) from the fuel load w (kg/m2), rate of spread
    ROS (m/s) and fuel heat content Hf (J/kg).
    """
    return Hf * w * ROS


def fire_depth(ROS, t_r):
    """
    Depth of the head flaming zone (m) from the rate of spread ROS (m/s) and
    residence time t_r (s).
    """
    return ROS * t_r


def fire_heat_flux_from_fuel(w, t_r, Hf=Hf):
    """
    Heat flux of the fire (W/m2) from the fuel load w (kg/m2), residence time
    t_r (s) and fuel heat content Hf (J/kg), without the rate of spread.
    """
    return Hf * w / t_r


def available_fuel(w_present, FFMC):
    """
    Fuel load that burns (kg/m2) out of the fuel load present w_present
    (kg/m2), at fine-fuel moisture content FFMC (%).
    """
    # The linear fit leaves [0, 1] below about 0.6 % and above about 21.5 %.
    return w_present * np.clip(1.0308 - 0.048 * FFMC, 0, 1)


def fuel_load(types):
    """
    Fuel load present (kg/m2) of a fuel bed in which the Table 1 fuel types
    `types` burn: the sum of their total fuel loads.
    """
    return sum(FUEL_TYPES[t]["total"] for t in types)


def residence_time(beta, sigma, w, f_M):
    """
    Residence time of the flaming front (s), from the Wilson formula as
    adjusted by Finney.

    Parameters:
    ----------
    beta : float
        Packing ratio (-).
    sigma : float
        Area-to-volume ratio (1/m).
    w : float
        Fuel load (kg/m2).
    f_M : float
        Fuel complex moisture (fraction).
    """
    return 125 * beta + 39061 / sigma + 6.7 * w + 64 * f_M + 2257 * beta * f_M - 12.9


def load_fuelbeds(name="tamarit_fuelbeds"):
    """
    Fuel bed map from odet_meteo/data/<name>.nc.

    Returns:
    -------
    dict with lon, lat (deg), fuelbed (2D, -1 for no data) and names
    (fuel bed code to description).
    """
    ds = xr.open_dataset(DATA / f"{name}.nc")
    names = {int(k): v for k, v in json.loads(ds.attrs["fuelbeds"]).items()}
    return dict(lon=ds["lon"].values, lat=ds["lat"].values, fuelbed=ds["fuelbed"].values,
                names=names, source=ds.attrs["source"])
