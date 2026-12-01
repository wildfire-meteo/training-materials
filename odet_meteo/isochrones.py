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
Isochrones of a fire: the area burned between consecutive mapped times. From
them, the burned area up to each time, an ellipse fitted to it along the axis
of propagation and the length of the head flaming zone along the ellipse's 60
degree head arc.
"""

from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
R_EARTH = 6_371_000.0


def load_isochrones(name="tamarit_isochrones"):
    """
    Isochrones from odet_meteo/data/<name>.csv, on a local grid in metres.

    Returns:
    -------
    dict with
        times : list of str, the mapped times (YYYYmmdd_HHMM, UTC), sorted
        parts : list of (time index, x, y), one polygon per part (m)
        minutes, max_dist, ros_kmh, area_ha : arrays per time, as the analysts
            measured them (minutes since the previous time, longest spread
            distance in m, ROS in km/h, area in ha)
        lon0, lat0 : origin of the local grid (deg)
    """
    rows = np.genfromtxt(DATA / f"{name}.csv", delimiter=",", names=True, encoding="utf-8",
                         dtype=["U13", int, float, float, float, float, float, float])
    time = rows["time"].astype(str)
    times = sorted(set(time))
    lon0, lat0 = rows["lon"].mean(), rows["lat"].mean()
    x = np.radians(rows["lon"] - lon0) * R_EARTH * np.cos(np.radians(lat0))
    y = np.radians(rows["lat"] - lat0) * R_EARTH
    parts = []
    for part in np.unique(rows["part"]):
        sel = rows["part"] == part
        parts.append((times.index(time[sel][0]), x[sel], y[sel]))
    first = {t: np.flatnonzero(time == t)[0] for t in times}
    per_time = {k: np.array([rows[k][first[t]] for t in times], dtype=float)
                for k in ("minutes_since_previous", "max_dist_m", "ros_kmh", "area_ha")}
    return dict(times=times, parts=parts, minutes=per_time["minutes_since_previous"],
                max_dist=per_time["max_dist_m"], ros_kmh=per_time["ros_kmh"], area_ha=per_time["area_ha"],
                lon0=lon0, lat0=lat0)


def inside_polygon(x, y, px, py):
    """
    Whether the points (x, y) lie inside the polygon (px, py), by ray casting.
    """
    inside = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    for x1, y1, x2, y2 in zip(px, py, np.roll(px, -1), np.roll(py, -1)):
        crosses = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (x < x_cross)
    return inside


def burned_masks(iso, dx=25.0):
    """
    The burned area up to each mapped time, on a grid of dx metres.

    Returns:
    -------
    x, y : 1D grid coordinates (m)
    burned : bool array (time, y, x)
    """
    px = np.concatenate([p[1] for p in iso["parts"]])
    py = np.concatenate([p[2] for p in iso["parts"]])
    x = np.arange(px.min() - 500, px.max() + 500, dx)
    y = np.arange(py.min() - 500, py.max() + 500, dx)
    X, Y = np.meshgrid(x, y)
    new = np.zeros((len(iso["times"]),) + X.shape, dtype=bool)
    for i, part_x, part_y in iso["parts"]:
        new[i] |= inside_polygon(X, Y, part_x, part_y)
    return x, y, np.logical_or.accumulate(new, axis=0), new


def _overlap(X, Y, mask, origin, axis, n_b):
    """
    Best overlap (intersection over union) with the region mask of an ellipse
    whose major axis lies along `axis` through `origin` and spans the mask's
    extent along it, and the ellipse's centre, a and b.
    """
    px, py = X[mask] - origin[0], Y[mask] - origin[1]
    along = px * axis[0] + py * axis[1]
    a = (along.max() - along.min()) / 2
    centre = np.asarray(origin) + (along.max() + along.min()) / 2 * axis
    u = (X - centre[0]) * axis[0] + (Y - centre[1]) * axis[1]
    v = -(X - centre[0]) * axis[1] + (Y - centre[1]) * axis[0]
    # A point lies inside the ellipse with semi-minor axis b if b exceeds this.
    with np.errstate(divide="ignore", invalid="ignore"):
        b_min = np.where(np.abs(u) < a, np.abs(v) / np.sqrt(1 - np.minimum((u / a) ** 2, 1)), np.inf)
    b = np.linspace(a / n_b, a, n_b)
    inside_mask = np.searchsorted(np.sort(b_min[mask]), b, side="right")
    inside_out = np.searchsorted(np.sort(b_min[~mask]), b, side="right")
    overlap = inside_mask / (mask.sum() + inside_out)
    k = np.argmax(overlap)
    return overlap[k], centre, a, b[k]


def fit_ellipse(x, y, mask, origin, n_angle=91, n_b=200):
    """
    Ellipse centred on the axis of propagation: its major axis passes through
    the ignition point `origin` and spans the region mask's extent along it.
    The direction of that axis (within 45 degrees of the point of the mask
    farthest from the ignition) and the minor axis are those that make the
    ellipse overlap the mask best, so that narrow runs out of the main body
    do not distort it.

    Returns:
    -------
    centre : (x, y) (m)
    a, b : semi-major and semi-minor axis (m)
    axis : unit vector along the major axis, towards the head
    """
    X, Y = np.meshgrid(x, y)
    px, py = X[mask] - origin[0], Y[mask] - origin[1]
    far = np.argmax(np.hypot(px, py))
    heading = np.arctan2(py[far], px[far])
    best = (-1.0,)
    for angle in heading + np.radians(np.linspace(-45, 45, n_angle)):
        axis = np.array([np.cos(angle), np.sin(angle)])
        fit = _overlap(X, Y, mask, origin, axis, n_b)
        if fit[0] > best[0]:
            best = fit + (axis,)
    return best[1], best[2], best[3], best[4]


def head_arc(centre, a, b, axis, angle=60.0, n=61):
    """
    The arc of the ellipse spanning `angle` degrees as seen from its centre,
    around the end of the major axis that `axis` points to.

    Returns:
    -------
    x, y : points along the arc (m)
    length : arc length (m)
    """
    theta = np.radians(np.linspace(-angle / 2, angle / 2, n))
    r = a * b / np.sqrt((b * np.cos(theta)) ** 2 + (a * np.sin(theta)) ** 2)
    normal = np.array([-axis[1], axis[0]])
    xy = centre + np.outer(r * np.cos(theta), axis) + np.outer(r * np.sin(theta), normal)
    return xy[:, 0], xy[:, 1], np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))


def ellipse_outline(centre, a, b, axis, n=181):
    """
    Points along the whole ellipse (m).
    """
    t = np.linspace(0, 2 * np.pi, n)
    normal = np.array([-axis[1], axis[0]])
    xy = centre + np.outer(a * np.cos(t), axis) + np.outer(b * np.sin(t), normal)
    return xy[:, 0], xy[:, 1]


def head_geometry(iso, dx=25.0):
    """
    For each mapped time: the burned area, its fitted ellipse with the first
    isochrone's centre as ignition point, the 60 degree head arc and its length.

    Returns:
    -------
    x, y, burned : as from burned_masks
    heads : list of dicts (centre, a, b, axis, arc_x, arc_y, L_fire), one per time
    """
    x, y, burned, new = burned_masks(iso, dx)
    X, Y = np.meshgrid(x, y)
    origin = np.array([X[burned[0]].mean(), Y[burned[0]].mean()])
    heads = []
    for i in range(len(iso["times"])):
        centre, a, b, axis = fit_ellipse(x, y, burned[i], origin)
        arc_x, arc_y, L = head_arc(centre, a, b, axis)
        heads.append(dict(centre=centre, a=a, b=b, axis=axis, arc_x=arc_x, arc_y=arc_y, L_fire=L))
    return x, y, burned, heads


def to_local(iso, lon, lat):
    """
    Longitude and latitude (deg) on the local grid of the isochrones (m).
    """
    x = np.radians(np.asarray(lon) - iso["lon0"]) * R_EARTH * np.cos(np.radians(iso["lat0"]))
    y = np.radians(np.asarray(lat) - iso["lat0"]) * R_EARTH
    return x, y


def sample(iso, x, y, lon, lat, field):
    """
    The value of a field on a regular longitude-latitude grid (lon, lat in
    deg, field indexed [lat, lon]) at the nearest point to each point of the
    local grid x, y (m).
    """
    fx, fy = to_local(iso, lon, lat)
    ix = np.abs(fx[np.newaxis, :] - np.asarray(x)[:, np.newaxis]).argmin(axis=1)
    iy = np.abs(fy[np.newaxis, :] - np.asarray(y)[:, np.newaxis]).argmin(axis=1)
    return field[np.ix_(iy, ix)]
