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
Figures of notebooks/2_plume_input.ipynb, one function per figure. The figures
show the units of the text: m, m2, m/s, s, kg/m2, kJ/kg, kW/m and kW/m2.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from . import fire
from . import isochrones as iso_
from .introduction import ANNOTATION_BOX
from .skewt import FONT_SIZE

COLOR_FUEL = "#E3EBD3"
COLOR_BURNED = "#CFC8BD"
COLOR_FLAME = "#E4572E"
COLOR_NEW = "#F4A259"
COLOR_PLUME = "#B2182B"
COLOR_LINE = "#333333"
COLOR_INPUT = "#1F5F8B"
COLOR_ASSUMED = "#7A7A7A"
HEAT_SCALE = "YlOrRd"

# Head of an idealised fire: an ellipse twice and a half as long as it is wide.
ELLIPSE_RATIO = 2.5
HEAD_ANGLE = 60.0

# Traces moved to this axis pair are out of sight: the second slider of a
# figure hides them this way, so that both sliders together pick one state.
HIDDEN = dict(visible=False, range=[1e9, 1e9 + 1], fixedrange=True, domain=[0.999, 1])

AXIS = dict(showgrid=False, zeroline=False, showline=True, mirror=True, linecolor="#ccc")

# Tallest figure, sliders included, that fits a laptop screen (px).
MAX_HEIGHT = 720


def _layout(fig, height, **kwargs):
    if height > MAX_HEIGHT:
        raise ValueError(f"figure height {height} px exceeds MAX_HEIGHT = {MAX_HEIGHT} px")
    if any(trace.xaxis == "x99" for trace in fig.data):
        fig.update_layout(xaxis99=dict(HIDDEN, anchor="y99"), yaxis99=dict(HIDDEN, anchor="x99"))
    fig.update_layout(height=height, font=dict(size=FONT_SIZE), plot_bgcolor="white", paper_bgcolor="white",
                      showlegend=False, **kwargs)


def _add_two_sliders(fig, combos, labels, prefixes, active=(0, 0)):
    """
    Add two sliders that together pick one group of traces.

    Parameters:
    ----------
    fig : plotly.graph_objects.Figure
        Figure holding the traces that are always shown.
    combos : nested list
        combos[i][j] is a list of (trace, row, col) shown when the first
        slider is at step i and the second at step j; row and col are None
        for a figure without subplots.
    labels : (list of str, list of str)
        Step labels of the first and second slider.
    prefixes : (str, str)
        Text before the current label of each slider.
    active : (int, int)
        Steps shown initially.
    """
    first, home, owner = len(fig.data), [], []
    for i, row in enumerate(combos):
        for j, group in enumerate(row):
            for trace, r, c in group:
                trace.showlegend = False
                fig.add_trace(trace, row=r, col=c)
                added = fig.data[-1]
                home.append((added.xaxis or "x", added.yaxis or "y"))
                owner.append((i, j))
                added.visible = i == active[0]
                if j != active[1]:
                    added.xaxis, added.yaxis = "x99", "y99"
    indices = list(range(first, len(fig.data)))
    steps_a = [dict(method="restyle", label=label, args=[{"visible": [o[0] == i for o in owner]}, indices])
               for i, label in enumerate(labels[0])]
    steps_b = [dict(method="restyle", label=label,
                    args=[{"xaxis": [h[0] if o[1] == j else "x99" for h, o in zip(home, owner)],
                           "yaxis": [h[1] if o[1] == j else "y99" for h, o in zip(home, owner)]}, indices])
               for j, label in enumerate(labels[1])]
    fig.update_layout(sliders=[
        dict(steps=steps_a, active=active[0], currentvalue=dict(prefix=prefixes[0]), y=0, yanchor="top",
             pad=dict(t=50), len=0.95, x=0.025),
        dict(steps=steps_b, active=active[1], currentvalue=dict(prefix=prefixes[1]), y=0, yanchor="top",
             pad=dict(t=160), len=0.95, x=0.025)])


def _add_slider(fig, steps, labels, prefix, annotations=None, active=0, box=ANNOTATION_BOX):
    """
    Add a slider that shows one group of traces at a time. steps[i] is a list
    of (trace, row, col); annotations[i] is the text of the box `box` at step i.
    """
    first, owner = len(fig.data), []
    for i, group in enumerate(steps):
        for trace, r, c in group:
            trace.showlegend = False
            fig.add_trace(trace, row=r, col=c)
            fig.data[-1].visible = i == active
            owner.append(i)
    indices = list(range(first, len(fig.data)))
    fixed_annotations = list(fig.layout.annotations)
    slider_steps = []
    for i, label in enumerate(labels):
        step = dict(method="restyle", label=label, args=[{"visible": [o == i for o in owner]}, indices])
        if annotations:
            step = dict(method="update", label=label,
                        args=[{"visible": [True] * first + [o == i for o in owner]},
                              {"annotations": fixed_annotations + [dict(box, text=annotations[i])]}])
        slider_steps.append(step)
    fig.update_layout(sliders=[dict(steps=slider_steps, active=active, currentvalue=dict(prefix=prefix),
                                    y=0, yanchor="top", pad=dict(t=50), len=0.95, x=0.025)])
    if annotations:
        fig.update_layout(annotations=fixed_annotations + [dict(box, text=annotations[active])])


def ellipse_with_head(L_fire, ratio=ELLIPSE_RATIO, angle=HEAD_ANGLE):
    """
    Semi-axes (m) of an ellipse whose head arc of `angle` degrees, seen from
    its centre, is L_fire (m) long.
    """
    _, _, unit = iso_.head_arc(np.zeros(2), 1.0, 1.0 / ratio, np.array([0.0, 1.0]), angle)
    a = L_fire / unit
    return a, a / ratio


def crescent(a, b, d_fire, angle=HEAD_ANGLE, n=61):
    """
    The head flaming zone: the band of depth d_fire (m) behind the head arc of
    an ellipse with semi-axes a, b (m), whose tip lies at (0, 0) and which
    spreads towards +y.

    Returns:
    -------
    x, y : closed outline of the band (m)
    """
    theta = np.radians(np.linspace(-angle / 2, angle / 2, n))
    r = a * b / np.sqrt((b * np.cos(theta)) ** 2 + (a * np.sin(theta)) ** 2)
    u, v = r * np.cos(theta), r * np.sin(theta)
    normal = np.column_stack([u / a ** 2, v / b ** 2])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    u_in, v_in = u - d_fire * normal[:, 0], v - d_fire * normal[:, 1]
    x = np.concatenate([v, v_in[::-1], v[:1]])
    y = np.concatenate([u, u_in[::-1], u[:1]]) - a
    return x, y


def _ellipse_xy(a, b, n=181):
    t = np.linspace(0, 2 * np.pi, n)
    return b * np.sin(t), a * np.cos(t) - a


def _circle_xy(area, centre=(0.0, 0.0), n=73):
    t = np.linspace(0, 2 * np.pi, n)
    r = np.sqrt(area / np.pi)
    return centre[0] + r * np.cos(t), centre[1] + r * np.sin(t)


def _shape(x, y, color, line=None, opacity=1.0, hover=None, **kwargs):
    return go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=color, opacity=opacity,
                      line=line or dict(width=0, color=color), hoverinfo="text" if hover else "skip",
                      text=hover, hoveron="fills", **kwargs)


def _readout(x, y, text):
    return go.Scatter(x=[x], y=[y], mode="text", text=[text], textposition="bottom right",
                      textfont=dict(size=FONT_SIZE - 1), hoverinfo="skip")


def _bar(value, color, hover, label=None):
    return go.Bar(x=[0], y=[value], marker=dict(color=color), width=0.6, hovertemplate=hover + "<extra></extra>",
                  text=[label] if label else None, textposition="outside", cliponaxis=False,
                  textfont=dict(size=FONT_SIZE - 2))


def _m(x):
    return f"{x:,.0f}"


def plume_base_figure(L_values=(500, 1000, 2000, 3000, 4000), d_values=(10, 25, 50, 100, 200), active=(2, 1)):
    """
    An idealised fire in plan view, with its head flaming zone of length
    L_fire and depth d_fire (sliders), and the circular plume base of the same
    area (equation eq-area), all to scale.
    """
    fig = go.Figure()
    combos = []
    for L in L_values:
        a, b = ellipse_with_head(L)
        ex, ey = _ellipse_xy(a, b)
        row = []
        for d in d_values:
            cx, cy = crescent(a, b, d)
            area = fire.plume_area(L, d)
            px, py = _circle_xy(area, (0.0, -d / 2))
            diameter = 2 * np.sqrt(area / np.pi)
            text = (f"Head flaming zone: L<sub>fire</sub> = {_m(L)} m, d<sub>fire</sub> = {d} m<br>"
                    f"A<sub>fire</sub> = L<sub>fire</sub> × d<sub>fire</sub> = {_m(L)} × {d} = {_m(area)} m² (equation 1)<br>"
                    f"Plume base: a circle of {_m(area)} m², {diameter:.0f} m across")
            row.append([
                (_shape(ex, ey, COLOR_BURNED, hover="Burned area"), None, None),
                (_shape(cx, cy, COLOR_FLAME, hover=f"Head flaming zone<br>{_m(L)} m long, {d} m deep"), None, None),
                (_shape(px, py, COLOR_PLUME, opacity=0.45, line=dict(color=COLOR_PLUME, width=1.5),
                        hover=f"Plume base<br>{_m(area)} m², {diameter:.0f} m across"), None, None),
                (_readout(-1280, 880, text), None, None)])
        combos.append(row)
    _add_two_sliders(fig, combos, ([_m(L) for L in L_values], [f"{d}" for d in d_values]),
                     ("Length of the head flaming zone, L<sub>fire</sub> (m): ",
                      "Depth of the head flaming zone, d<sub>fire</sub> (m): "), active)
    fig.add_annotation(x=1150, y=350, ax=1150, ay=-250, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                       arrowhead=2, arrowwidth=1.5, arrowcolor=COLOR_LINE, text="")
    fig.add_annotation(x=1100, y=50, xref="x", yref="y", text="spread", showarrow=False, xanchor="right",
                       font=dict(size=FONT_SIZE - 2))
    fig.update_xaxes(title="Distance (m)", range=[-1300, 1300], **AXIS)
    fig.update_yaxes(title="Distance (m)", range=[-1700, 900], scaleanchor="x", **AXIS)
    _layout(fig, 720, margin=dict(l=70, r=20, t=20, b=250))
    return fig


def narrower_front_figure(FLI=10_000e3, L=2000, d_values=(5, 10, 20, 40, 80, 160), active=2):
    """
    The head flaming zone and plume base at fixed fire line intensity and
    length, for a range of depths (slider): the heat flux of the fire and into
    the plume (equations eq-hfire and eq-hplume), the plume base area
    (equation eq-area) and the total heat flowing into the plume.
    """
    fig = make_subplots(rows=1, cols=3, column_widths=[0.56, 0.22, 0.22], horizontal_spacing=0.06,
                        subplot_titles=("Head of the fire, seen from above", "H<sub>plume</sub> (kW/m²)",
                                        "H<sub>plume</sub> × A<sub>plume</sub><br>(MW)"))
    a, b = ellipse_with_head(L)
    ex, ey = _ellipse_xy(a, b)
    fig.add_trace(_shape(ex, ey, COLOR_BURNED, hover="Burned area"), row=1, col=1)
    H_max = fire.plume_heat_flux(FLI, min(d_values))
    total = fire.plume_heat_flux(FLI, 1.0) * L
    steps, annotations = [], []
    for d in d_values:
        H_fire = fire.fire_heat_flux(FLI, d)
        H = fire.plume_heat_flux(FLI, d)
        area = fire.plume_area(L, d)
        cx, cy = crescent(a, b, d)
        px, py = _circle_xy(area, (0.0, -d / 2))
        color = sample_colorscale(HEAT_SCALE, [0.15 + 0.85 * H / H_max])[0]
        steps.append([
            (_shape(cx, cy, COLOR_FLAME, hover=f"Head flaming zone<br>{_m(L)} m long, {d} m deep"), 1, 1),
            (_shape(px, py, color, opacity=0.8, line=dict(color=COLOR_PLUME, width=1.5),
                    hover=f"Plume base: {_m(area)} m²<br>Heat flux: {H / 1e3:.0f} kW/m²"), 1, 1),
            (_bar(H / 1e3, color, f"{H / 1e3:,.0f} kW/m²", f"{H / 1e3:,.0f}"), 1, 2),
            (_bar(H * area / 1e6, COLOR_PLUME, f"{H * area / 1e6:,.0f} MW", f"{H * area / 1e6:,.0f}"), 1, 3)])
        annotations.append(
            f"FLI = {_m(FLI / 1e3)} kW/m, L<sub>fire</sub> = {_m(L)} m, d<sub>fire</sub> = {d} m<br>"
            f"H<sub>fire</sub> = FLI / d<sub>fire</sub> = {_m(FLI / 1e3)} / {d} = {_m(H_fire / 1e3)} kW/m² (equation 2)<br>"
            f"H<sub>plume</sub> = H<sub>fire</sub> × (1 − l<sub>rad</sub>) = {_m(H_fire / 1e3)} × {1 - fire.l_rad:g}"
            f" = {_m(H / 1e3)} kW/m² (equation 3)<br>"
            f"A<sub>plume</sub> = L<sub>fire</sub> × d<sub>fire</sub> = {_m(L)} × {d} = {_m(area)} m² (equation 1)<br>"
            f"H<sub>plume</sub> × A<sub>plume</sub> = {_m(H * area / 1e6)} MW")
    _add_slider(fig, steps, [f"{d}" for d in d_values], "Depth of the head flaming zone, d<sub>fire</sub> (m): ",
                annotations, active, box=dict(ANNOTATION_BOX, x=0, xanchor="left", y=1.1, yanchor="bottom",
                                              font=dict(size=FONT_SIZE - 2)))
    fig.update_xaxes(title="Distance (m)", range=[-1400, 1400], row=1, col=1, **AXIS)
    fig.update_yaxes(title="Distance (m)", range=[-1900, 500], scaleanchor="x", row=1, col=1, **AXIS)
    for col in (2, 3):
        fig.update_xaxes(range=[-0.6, 0.6], showticklabels=False, row=1, col=col, **AXIS)
    fig.update_yaxes(range=[0, 1.15 * H_max / 1e3], showticklabels=False, row=1, col=2, **AXIS)
    fig.update_yaxes(range=[0, 1.6 * total / 1e6], showticklabels=False, row=1, col=3, **AXIS)
    _layout(fig, 700, margin=dict(l=70, r=20, t=170, b=130))
    return fig


def spread_concept_figure(ros_values=(0.5, 1, 1.5, 2), t_r_values=(10, 20, 30, 45, 60), active=(1, 2)):
    """
    A straight front seen from above, with the rate of spread and the
    residence time on two sliders: the fuel at the front edge of the flaming
    zone ignites now, the fuel at its back edge ignited t_r ago and burns out
    now, so the zone is as deep as the front travels in t_r (equation
    eq-depth).
    """
    half_width, bottom, top = 100.0, -150.0, 30.0
    fig = go.Figure()
    fig.add_trace(_shape([-half_width, half_width, half_width, -half_width], [0, 0, top, top], COLOR_FUEL,
                         hover="Not burning yet"))
    fig.add_trace(_shape([-half_width, half_width, half_width, -half_width], [2 * bottom, 2 * bottom, 0, 0],
                         COLOR_BURNED, hover="Burned out"))
    fig.add_annotation(x=half_width - 8, y=top - 3, ax=half_width - 8, ay=5, xref="x", yref="y", axref="x",
                       ayref="y", showarrow=True, arrowhead=2, arrowwidth=1.5, arrowcolor=COLOR_LINE, text="")
    fig.add_annotation(x=half_width - 12, y=15, text="spread", showarrow=False, xanchor="right",
                       font=dict(size=FONT_SIZE - 2))
    combos = []
    for ros in ros_values:
        row = []
        for t_r in t_r_values:
            d = fire.fire_depth(ros, t_r)
            row.append([
                (_shape([-half_width, half_width, half_width, -half_width], [-d, -d, 0, 0], COLOR_FLAME,
                        hover=f"Burning: flaming zone, {d:g} m deep"), None, None),
                (go.Scatter(x=[-half_width + 4], y=[2], mode="text", textposition="top right",
                            text=["▼ front arrives now: the fuel here ignites"], textfont=dict(size=FONT_SIZE - 2),
                            hoverinfo="skip"), None, None),
                (go.Scatter(x=[-half_width + 4], y=[-d - 2], mode="text", textposition="bottom right",
                            text=[f"▲ ignited {t_r} s ago: the fuel here burns out now"],
                            textfont=dict(size=FONT_SIZE - 2), hoverinfo="skip"), None, None),
                (go.Scatter(x=[44, 44], y=[-d, 0], mode="lines+markers", hoverinfo="skip",
                            line=dict(color=COLOR_LINE, width=2),
                            marker=dict(symbol=["triangle-down", "triangle-up"], size=9, color=COLOR_LINE)),
                 None, None),
                (go.Scatter(x=[48], y=[-d / 2], mode="text", textposition="middle right",
                            text=[f"d<sub>fire</sub> = ROS × t<sub>r</sub><br>= {ros:g} × {t_r} = {d:g} m"],
                            textfont=dict(size=FONT_SIZE - 2), hoverinfo="skip"), None, None)])
        combos.append(row)
    _add_two_sliders(fig, combos, ([f"{r:g}" for r in ros_values], [f"{t}" for t in t_r_values]),
                     ("Rate of spread, ROS (m/s): ", "Residence time, t<sub>r</sub> (s): "), active)
    fig.update_xaxes(title="Distance (m)", range=[-half_width, half_width], constrain="domain", **AXIS)
    fig.update_yaxes(title="Distance (m)", range=[bottom, top], scaleanchor="x", constrain="domain", **AXIS)
    _layout(fig, 680, margin=dict(l=70, r=20, t=20, b=230))
    return fig


def _front_background(fig, fuel, w, half_width, bottom, top):
    """
    The unburned fuel ahead of a straight front spreading towards +y and the
    burned area behind it, in the first subplot.
    """
    fig.add_trace(_shape([-half_width, half_width, half_width, -half_width], [0, 0, top, top], COLOR_FUEL,
                         hover=f"Unburned {fuel.lower()}, w = {w} kg/m²"), row=1, col=1)
    fig.add_trace(_shape([-half_width, half_width, half_width, -half_width], [2 * bottom, 2 * bottom, 0, 0],
                         COLOR_BURNED, hover="Burned out"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[-half_width + 4], y=[top - 3], mode="text", textposition="bottom right",
                             text=[f"unburned {fuel.lower()},<br>w = {w} kg/m²"], textfont=dict(size=FONT_SIZE - 2),
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[-half_width + 4], y=[bottom + 2], mode="text", textposition="top right",
                             text=["burned out"], textfont=dict(size=FONT_SIZE - 2), hoverinfo="skip"), row=1, col=1)
    fig.add_annotation(x=half_width - 12, y=top - 4, ax=half_width - 12, ay=4, xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=2, arrowwidth=1.5, arrowcolor=COLOR_LINE, text="")
    fig.add_annotation(x=half_width - 16, y=6, xref="x", yref="y", text="spread", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(size=FONT_SIZE - 2))


def _flaming_zone(d, half_width):
    return [
        (_shape([-half_width, half_width, half_width, -half_width], [-d, -d, 0, 0], COLOR_FLAME,
                hover=f"Flaming zone, {d:g} m deep"), 1, 1),
        (go.Scatter(x=[0], y=[-d / 2 if d >= 20 else -d - 2], mode="text",
                    textposition="middle center" if d >= 20 else "bottom center",
                    text=[("" if d >= 20 else "▲ ") + f"flaming zone: d<sub>fire</sub> = {d:g} m"],
                    textfont=dict(size=FONT_SIZE - 2, color="white" if d >= 20 else COLOR_LINE),
                    hoverinfo="skip"), 1, 1)]


def residence_only_figure(t_r_values=(10, 20, 30, 40, 50, 60), ROS=1.0, fuel="Brush", L=2000, active=2):
    """
    The heat flux into the plume from the fuel and the residence time alone
    (equation eq-hplume-fuel), with the residence time on a slider, and the
    depth of the flaming zone and plume base area that a forecast rate of
    spread ROS (m/s) gives with it (equations eq-depth and eq-area).
    """
    w = fire.FUEL_TYPES[fuel]["total"]
    half_width, bottom, top = 100.0, -90.0, 40.0
    fig = make_subplots(rows=1, cols=3, column_widths=[0.56, 0.22, 0.22], horizontal_spacing=0.1,
                        subplot_titles=("Fire front, seen from above", "H<sub>plume</sub> (kW/m²)", "A<sub>plume</sub> (m²)"))
    _front_background(fig, fuel, w, half_width, bottom, top)
    H_max = fire.fire_heat_flux_from_fuel(w, min(t_r_values)) * (1 - fire.l_rad)
    A_max = fire.plume_area(L, fire.fire_depth(ROS, max(t_r_values)))
    steps, annotations = [], []
    for t_r in t_r_values:
        H = fire.fire_heat_flux_from_fuel(w, t_r) * (1 - fire.l_rad)
        d = fire.fire_depth(ROS, t_r)
        A = fire.plume_area(L, d)
        steps.append(_flaming_zone(d, half_width) + [
            (_bar(H / 1e3, COLOR_PLUME, f"{_m(H / 1e3)} kW/m²", _m(H / 1e3)), 1, 2),
            (_bar(A, COLOR_FLAME, f"{_m(A)} m²", _m(A)), 1, 3)])
        annotations.append(
            f"H<sub>plume</sub> = H<sub>f</sub> × w / t<sub>r</sub> × (1 − l<sub>rad</sub>) = "
            f"{_m(fire.Hf / 1e3)} × {w} / {t_r} × {1 - fire.l_rad:g} = {_m(H / 1e3)} kW/m² (equation 7)<br>"
            f"d<sub>fire</sub> = ROS × t<sub>r</sub> = {ROS:g} × {t_r} = {d:g} m (equation 6), "
            f"with a forecast ROS = {ROS:g} m/s<br>"
            f"A<sub>plume</sub> = L<sub>fire</sub> × d<sub>fire</sub> = {_m(L)} × {d:g} = {_m(A)} m² (equation 1)")
    box = dict(ANNOTATION_BOX, x=0, xanchor="left", y=1.1, yanchor="bottom", font=dict(size=FONT_SIZE - 2))
    _add_slider(fig, steps, [f"{t}" for t in t_r_values], "Residence time, t<sub>r</sub> (s): ", annotations,
                active, box=box)
    fig.update_xaxes(title="Distance (m)", range=[-half_width, half_width], row=1, col=1, **AXIS)
    fig.update_yaxes(title="Distance (m)", range=[bottom, top], scaleanchor="x", row=1, col=1, **AXIS)
    for col in (2, 3):
        fig.update_xaxes(range=[-0.6, 0.6], showticklabels=False, row=1, col=col, **AXIS)
    fig.update_yaxes(range=[0, 1.15 * H_max / 1e3], showticklabels=False, row=1, col=2, **AXIS)
    fig.update_yaxes(range=[0, 1.15 * A_max], showticklabels=False, row=1, col=3, **AXIS)
    _layout(fig, 620, margin=dict(l=70, r=20, t=130, b=130))
    return fig


def ros_practice_figure(ros_values=(0.25, 0.5, 1, 1.5, 2, 2.5), t_r=30, fuel="Brush", L=2000, active=2):
    """
    How the inputs to the plume model are found in practice, from an observed
    or forecast rate of spread (slider) at a fixed residence time t_r (s): the
    fire line intensity (equation eq-fli), the depth of the flaming zone
    (equation eq-depth), the heat flux of the fire and into the plume
    (equations eq-hfire and eq-hplume) and the plume base area (equation
    eq-area).
    """
    w = fire.FUEL_TYPES[fuel]["total"]
    half_width, bottom, top = 100.0, -90.0, 40.0
    fig = make_subplots(rows=1, cols=4, column_widths=[0.46, 0.18, 0.18, 0.18], horizontal_spacing=0.05,
                        subplot_titles=("Fire front, seen from above", "FLI (kW/m)",
                                        "H<sub>plume</sub> (kW/m²)", "A<sub>plume</sub> (m²)"))
    _front_background(fig, fuel, w, half_width, bottom, top)
    FLI_max = fire.fire_line_intensity(w, max(ros_values))
    H_fixed = fire.plume_heat_flux(FLI_max, fire.fire_depth(max(ros_values), t_r))
    A_max = fire.plume_area(L, fire.fire_depth(max(ros_values), t_r))
    steps, annotations = [], []
    for ros in ros_values:
        FLI = fire.fire_line_intensity(w, ros)
        d = fire.fire_depth(ros, t_r)
        H_fire = fire.fire_heat_flux(FLI, d)
        H = fire.plume_heat_flux(FLI, d)
        A = fire.plume_area(L, d)
        steps.append(_flaming_zone(d, half_width) + [
            (_bar(FLI / 1e3, COLOR_FLAME, f"{_m(FLI / 1e3)} kW/m", _m(FLI / 1e3)), 1, 2),
            (_bar(H / 1e3, COLOR_PLUME, f"{_m(H / 1e3)} kW/m²", _m(H / 1e3)), 1, 3),
            (_bar(A, COLOR_FLAME, f"{_m(A)} m²", _m(A)), 1, 4)])
        annotations.append(
            f"1. FLI = H<sub>f</sub> × w × ROS = {_m(fire.Hf / 1e3)} × {w} × {ros:g} = {_m(FLI / 1e3)} kW/m (equation 4)<br>"
            f"2. d<sub>fire</sub> = ROS × t<sub>r</sub> = {ros:g} × {t_r} = {d:g} m (equation 6)<br>"
            f"3. H<sub>fire</sub> = FLI / d<sub>fire</sub> = {_m(FLI / 1e3)} / {d:g} = {_m(H_fire / 1e3)} kW/m² (equation 2)<br>"
            f"    H<sub>plume</sub> = H<sub>fire</sub> × (1 − l<sub>rad</sub>) = {_m(H_fire / 1e3)} × {1 - fire.l_rad:g}"
            f" = {_m(H / 1e3)} kW/m² (equation 3)<br>"
            f"4. A<sub>plume</sub> = L<sub>fire</sub> × d<sub>fire</sub> = {_m(L)} × {d:g} = {_m(A)} m² (equation 1)")
    box = dict(ANNOTATION_BOX, x=0, xanchor="left", y=1.1, yanchor="bottom", font=dict(size=FONT_SIZE - 2))
    _add_slider(fig, steps, [f"{r:g}" for r in ros_values],
                f"Observed or forecast rate of spread, ROS (m/s), at t<sub>r</sub> = {t_r} s: ", annotations, active,
                box=box)
    fig.update_xaxes(title="Distance (m)", range=[-half_width, half_width], row=1, col=1, **AXIS)
    fig.update_yaxes(title="Distance (m)", range=[bottom, top], scaleanchor="x", row=1, col=1, **AXIS)
    for col in (2, 3, 4):
        fig.update_xaxes(range=[-0.6, 0.6], showticklabels=False, row=1, col=col, **AXIS)
    fig.update_yaxes(range=[0, 1.15 * FLI_max / 1e3], showticklabels=False, row=1, col=2, **AXIS)
    fig.update_yaxes(range=[0, 2 * H_fixed / 1e3], showticklabels=False, row=1, col=3, **AXIS)
    fig.update_yaxes(range=[0, 1.15 * A_max], showticklabels=False, row=1, col=4, **AXIS)
    _layout(fig, 680, margin=dict(l=70, r=20, t=170, b=130))
    return fig


def residence_time_figure(f_M_values=(0.05, 0.1, 0.2, 0.3, 0.5), active=1):
    """
    The residence time of each fuel type of Table 1 (equation eq-tr), and the
    heat flux into the plume it gives (equation eq-hplume-fuel), with the fuel
    complex moisture on a slider.
    """
    names = list(fire.FUEL_TYPES)[::-1]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("t<sub>r</sub> (s), equation (9)", "H<sub>plume</sub> (kW/m²), equation (7)"))
    H_max = 0.0
    steps = []
    for f_M in f_M_values:
        t_r = np.array([fire.residence_time(f["beta"], f["sigma"], f["total"], f_M)
                        for f in (fire.FUEL_TYPES[n] for n in names)])
        w = np.array([fire.FUEL_TYPES[n]["total"] for n in names])
        H = fire.fire_heat_flux_from_fuel(w, t_r) * (1 - fire.l_rad)
        H_max = max(H_max, H.max())
        hover = [f"<b>{n}</b><br>β = {fire.FUEL_TYPES[n]['beta']}, σ = {fire.FUEL_TYPES[n]['sigma']} m⁻¹, "
                 f"w = w<sub>present</sub> = {fire.FUEL_TYPES[n]['total']} kg/m², f<sub>M</sub> = {100 * f_M:.0f}%<br>"
                 f"t<sub>r</sub>(β, σ, w, f<sub>M</sub>) = {t:.0f} s (equation 9)<br>"
                 f"H<sub>plume</sub> = H<sub>f</sub> × w / t<sub>r</sub> × (1 − l<sub>rad</sub>) = "
                 f"{_m(fire.Hf / 1e3)} × {fire.FUEL_TYPES[n]['total']} / {t:.0f} × {1 - fire.l_rad:g}"
                 f" = {_m(h / 1e3)} kW/m² (equation 7)" for n, t, h in zip(names, t_r, H)]
        steps.append([
            (go.Scatter(x=t_r, y=names, mode="markers", marker=dict(size=11, color=COLOR_LINE),
                        hovertext=hover, hoverinfo="text"), 1, 1),
            (go.Bar(x=H / 1e3, y=names, orientation="h", marker=dict(color=COLOR_PLUME),
                    hovertext=hover, hoverinfo="text"), 1, 2)])
    _add_slider(fig, steps, [f"{100 * f:.0f}" for f in f_M_values], "Fuel complex moisture, f<sub>M</sub> (%): ",
                active=active)
    fig.update_xaxes(range=[0, 70], title="s", row=1, col=1, **AXIS)
    fig.update_xaxes(range=[0, 1.1 * H_max / 1e3], title="kW/m²", row=1, col=2, **AXIS)
    fig.update_yaxes(tickfont=dict(size=FONT_SIZE - 2), row=1, col=1, **AXIS)
    fig.update_yaxes(row=1, col=2, **AXIS)
    _layout(fig, 560, margin=dict(l=140, r=20, t=40, b=130))
    return fig


def available_fuel_figure(FFMC_values=(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), active=1):
    """
    The fraction of the fuel present that burns against the fine-fuel
    moisture content (equation eq-available), and the fuel load present and
    available of each fuel type of Table 1, with the moisture on a slider.
    """
    names = list(fire.FUEL_TYPES)[::-1]
    w_present = np.array([fire.FUEL_TYPES[n]["total"] for n in names])
    fig = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55], horizontal_spacing=0.2,
                        subplot_titles=("w / w<sub>present</sub>, equation (8)", "Fuel load (kg/m²)"))
    FFMC = np.linspace(0, 25, 251)
    fig.add_trace(go.Scatter(x=FFMC, y=fire.available_fuel(1.0, FFMC), mode="lines", showlegend=False,
                             line=dict(color=COLOR_LINE, width=2),
                             hovertemplate="FFMC = %{x:.1f}%: w / w<sub>present</sub> = %{y:.2f}<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=w_present, y=names, orientation="h", name="present, w<sub>present</sub>",
                         marker=dict(color="rgba(0,0,0,0)", line=dict(color=COLOR_LINE, width=1.5)),
                         hovertemplate="%{y}: w<sub>present</sub> = %{x} kg/m² (Table 1)<extra></extra>",
                         showlegend=True), row=1, col=2)
    steps = []
    for value in FFMC_values:
        w = fire.available_fuel(w_present, value)
        fraction = float(fire.available_fuel(1.0, value))
        hover = [f"{n}: w = w<sub>present</sub> × (1.0308 − 0.048 × FFMC) = {wp} × {fraction:.2f}"
                 f" = {wa:.2f} kg/m² (equation 8)" for n, wp, wa in zip(names, w_present, w)]
        steps.append([
            (go.Scatter(x=[value], y=[fraction], mode="markers",
                        marker=dict(size=14, color="white", line=dict(color=COLOR_FLAME, width=3)),
                        hovertemplate=f"FFMC = {value}%: 1.0308 − 0.048 × {value} = {fraction:.2f}<extra></extra>"),
             1, 1),
            (go.Bar(x=w, y=names, orientation="h", marker=dict(color=COLOR_FLAME), width=0.5,
                    hovertext=hover, hoverinfo="text"), 1, 2)])
    _add_slider(fig, steps, [f"{v}" for v in FFMC_values], "Fine-fuel moisture content, FFMC (%): ", active=active)
    fig.data[-1].showlegend = False
    fig.add_trace(go.Bar(x=[None], y=[None], name="available, w", marker=dict(color=COLOR_FLAME)), row=1, col=2)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="FFMC (%)", range=[0, 25], row=1, col=1, **AXIS)
    fig.update_yaxes(title="w / w<sub>present</sub>", range=[0, 1.05], row=1, col=1, **AXIS)
    fig.update_xaxes(title="kg/m²", range=[0, 3.6], row=1, col=2, **AXIS)
    fig.update_yaxes(tickfont=dict(size=FONT_SIZE - 2), row=1, col=2, **AXIS)
    _layout(fig, 560, margin=dict(l=70, r=20, t=40, b=130))
    fig.update_layout(showlegend=True, legend=dict(x=1, xanchor="right", y=1, yanchor="top",
                                                   bgcolor="rgba(255,255,255,0.8)", font=dict(size=FONT_SIZE - 2)))
    return fig


def _local_time(utc):
    hour, minute = int(utc[9:11]) + 2, utc[11:13]
    return f"{hour:02d}:{minute}"


def isochrones_figure(name="tamarit_isochrones"):
    """
    The isochrones of the Tamarit fire, with a slider over the mapped times:
    the burned area so far, the newly burned area, the ellipse fitted to the
    burned area and its 60 degree head arc, of length L_fire.
    """
    iso = iso_.load_isochrones(name)
    x, y, burned, heads = iso_.head_geometry(iso)
    times = iso["times"]
    n = len(times)
    fig = go.Figure()

    def parts_of(i):
        xs, ys = [], []
        for k, px, py in iso["parts"]:
            if k == i:
                xs += list(px) + [None]
                ys += list(py) + [None]
        return xs, ys

    # One grey and one orange copy of each mapped time's polygons.
    for i in range(n):
        xs, ys = parts_of(i)
        fig.add_trace(_shape(xs, ys, COLOR_BURNED, line=dict(color="#9a9389", width=0.5),
                             hover=f"Burned by {_local_time(times[i])}"))
    for i in range(n):
        xs, ys = parts_of(i)
        fig.add_trace(_shape(xs, ys, COLOR_NEW, line=dict(color="#9a9389", width=0.5),
                             hover=f"Newly burned by {_local_time(times[i])}"))
    for i in range(n):
        h = heads[i]
        ex, ey = iso_.ellipse_outline(h["centre"], h["a"], h["b"], h["axis"])
        cx, cy = h["centre"]
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=COLOR_LINE, width=1.5, dash="4px,3px"),
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[h["arc_x"][0], cx, h["arc_x"][-1]], y=[h["arc_y"][0], cy, h["arc_y"][-1]],
                                 mode="lines+markers", line=dict(color=COLOR_LINE, width=1),
                                 marker=dict(size=[0, 6, 0], color=COLOR_LINE), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=h["arc_x"], y=h["arc_y"], mode="lines", line=dict(color=COLOR_FLAME, width=5),
                                 hovertemplate=f"Head arc: L<sub>fire</sub> = {_m(round(h['L_fire'], -1))} m"
                                               "<extra></extra>"))

    def visible(i):
        grey = [k < i for k in range(n)]
        new = [k == i for k in range(n)]
        geometry = [k == i for k in range(n) for _ in range(3)]
        return grey + new + geometry

    steps, annotations = [], []
    for i in range(1, n):
        text = (f"<b>{_local_time(times[i])}</b> (local time), {iso['minutes'][i]:.0f} min after the previous isochrone<br>"
                f"L<sub>fire</sub> = length of the 60° head arc = {_m(round(heads[i]['L_fire'], -1))} m")
        annotations.append(text)
        steps.append(dict(method="update", label=_local_time(times[i]),
                          args=[{"visible": visible(i)}, {"annotations": [dict(ANNOTATION_BOX, text=text)]}]))
    for trace, v in zip(fig.data, visible(1)):
        trace.visible = v
    fig.update_layout(
        annotations=[dict(ANNOTATION_BOX, text=annotations[0])],
        sliders=[dict(steps=steps, active=0, currentvalue=dict(prefix="Isochrone at "), y=0, yanchor="top",
                      pad=dict(t=50), len=0.95, x=0.025)])
    px = np.concatenate([p[1] for p in iso["parts"]])
    py = np.concatenate([p[2] for p in iso["parts"]])
    fig.update_xaxes(title="West–east distance (m)", range=[px.min() - 1000, px.max() + 1000], constrain="domain",
                     tickformat=",.0f", **AXIS)
    fig.update_yaxes(title="South–north distance (m)", range=[py.min() - 1000, py.max() + 1000], scaleanchor="x",
                     constrain="domain", tickformat=",.0f", **AXIS)
    _layout(fig, 700, margin=dict(l=80, r=20, t=20, b=130))
    return fig


FUEL_COLORS = {
    ("Short grass",): "#EADB8C",
    ("Tall grass",): "#C9A646",
    ("Brush litter", "Brush"): "#A9C97B",
    ("Brush litter", "Tall brush"): "#6C9E4F",
    ("Forest litter", "Forest brush"): "#3F7F6A",
    ("Dry forest litter", "Dry forest brush"): "#2D5A2D",
}


def _fuel_name(types):
    prefix = types[0].rsplit(" ", 1)[0] + " "
    rest = [t[len(prefix):] if t.startswith(prefix) else t.lower() for t in types[1:]]
    return " + ".join([types[0]] + rest)


def _time_iso(utc):
    return f"{utc[:4]}-{utc[4:6]}-{utc[6:8]} {_local_time(utc)}"


def fuel_mosaic_figure(name="tamarit_isochrones", fuelbeds="tamarit_fuelbeds", f_M=0.1, FFMC=5.0):
    """
    The Tamarit fire over its fuel map, with a slider over the isochrones.
    For each isochrone, the fuel load is the mean over the fuel beds of the
    newly burned area, weighted by their area, of the fuel load of each bed
    (summed over the fuel types that burn in it). The dominant fuel bed sets
    the packing ratio and area-to-volume ratio of the residence time. These which with the observed ROS and the
    length of the head arc give the heat flux into the plume and its area.
    The heat flux and area of all isochrones are shown against time.
    """
    iso = iso_.load_isochrones(name)
    x, y, burned, heads = iso_.head_geometry(iso)
    fb = fire.load_fuelbeds(fuelbeds)
    types = list(FUEL_COLORS)
    type_of_code = {code: types.index(t) for code, t in fire.FUELBED_TYPES.items()}

    # Fuel type of each point of the isochrone grid, and of each cell of the map.
    code = iso_.sample(iso, x, y, fb["lon"], fb["lat"], fb["fuelbed"])
    fuel = np.vectorize(lambda c: type_of_code.get(c, -1))(code)
    fx, fy = iso_.to_local(iso, fb["lon"], fb["lat"])
    keep_x = (fx > x[0] - 1000) & (fx < x[-1] + 1000)
    keep_y = (fy > y[0] - 1000) & (fy < y[-1] + 1000)
    fuel_map = np.vectorize(lambda c: type_of_code.get(c, -1))(fb["fuelbed"][np.ix_(keep_y, keep_x)]).astype(float)
    fuel_map[fuel_map < 0] = np.nan
    hover_map = np.vectorize(lambda c: fb["names"].get(c, "no data"))(fb["fuelbed"][np.ix_(keep_y, keep_x)])
    hover_type = np.where(np.isnan(fuel_map), "", np.array([_fuel_name(t) for t in types] + [""])[np.nan_to_num(fuel_map, nan=-1).astype(int)])

    fig = make_subplots(rows=2, cols=2, column_widths=[0.5, 0.5], row_heights=[0.72, 0.28],
                        horizontal_spacing=0.14, vertical_spacing=0.16,
                        specs=[[{}, None], [{}, {}]],
                        subplot_titles=("", "H<sub>plume</sub>, calculated (kW/m²)", "A<sub>plume</sub>, calculated (m²)"))
    n_types = len(types)
    scale = []
    for k, t in enumerate(types):
        scale += [[k / n_types, FUEL_COLORS[t]], [(k + 1) / n_types, FUEL_COLORS[t]]]
    fig.add_trace(go.Heatmap(
        x=fx[keep_x], y=fy[keep_y], z=fuel_map, zmin=-0.5, zmax=n_types - 0.5, colorscale=scale,
        showscale=False, customdata=np.dstack([hover_type, hover_map]),
        hovertemplate="%{customdata[0]}<br>Fuel map: %{customdata[1]}<extra></extra>"), row=1, col=1)
    for t in types:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=_fuel_name(t), showlegend=True,
                                 marker=dict(symbol="square", size=14, color=FUEL_COLORS[t])), row=1, col=1)

    def outline(i, now):
        xs, ys = [], []
        for k, px, py in iso["parts"]:
            if (k == i) if now else (k < i):
                xs += list(px) + [None]
                ys += list(py) + [None]
        return xs, ys

    rows, steps = [], []
    for i in range(1, len(iso["times"])):
        new = burned[i] & ~burned[i - 1]
        counts = np.bincount(fuel[new & (fuel >= 0)], minlength=n_types)
        share = counts / counts.sum()
        dominant = types[int(counts.argmax())]
        f = fire.FUEL_TYPES[dominant[-1]]
        loads = np.array([fire.fuel_load(t) for t in types])
        w_present = np.sum(share * loads)
        w = fire.available_fuel(w_present, FFMC)
        t_r = fire.residence_time(f["beta"], f["sigma"], w_present, f_M)
        H = fire.fire_heat_flux_from_fuel(w, t_r) * (1 - fire.l_rad)
        ROS = iso["ros_kmh"][i] / 3.6
        d = fire.fire_depth(ROS, t_r)
        L = heads[i]["L_fire"]
        A = fire.plume_area(L, d)
        order = [k for k in np.argsort(-counts) if counts[k] > 0]
        mix = ""
        for k in order[:2]:
            parts = " + ".join(f"{fire.FUEL_TYPES[t]['total']:g}" for t in types[k])
            parts += f" = {loads[k]:g}" if len(types[k]) > 1 else ""
            mix += f"   {100 * share[k]:.0f}% {_fuel_name(types[k]).lower()}: {parts} kg/m²<br>"
        if len(order) > 2:
            mix += f"   {100 * share[order[2:]].sum():.0f}% other fuel beds<br>"
        rows.append(dict(time=_time_iso(iso["times"][i]), H=H, A=A, text=(
            f"<b>{_local_time(iso['times'][i])}</b> (local time)<br>"
            f"<span style='color:{COLOR_INPUT}'><b>From the data</b><br>"
            f"Newly burned, with fuel loads from Table 1:<br>"
            f"{mix}"
            f"β = {f['beta']}, σ = {f['sigma']} m⁻¹ (of the dominant {dominant[-1].lower()})<br>"
            f"ROS = {ROS:.2f} m/s (observed)</span><br>"
            f"<span style='color:{COLOR_ASSUMED}'><b>Assumed</b><br>"
            f"FFMC = {FFMC:g}%, f<sub>M</sub> = {f_M}<br>"
            f"H<sub>f</sub> = {_m(fire.Hf / 1e3)} kJ/kg, l<sub>rad</sub> = {fire.l_rad}</span><br>"
            f"<b>Calculated</b><br>"
            f"w<sub>present</sub> = area-weighted mean = {w_present:.2f} kg/m²<br>"
            f"w = w<sub>present</sub> × (1.0308 − 0.048 × FFMC) (eq. 8)<br>"
            f"   = {w:.2f} kg/m²<br>"
            f"t<sub>r</sub>(β, σ, w<sub>present</sub>, f<sub>M</sub>) = {t_r:.0f} s (eq. 9)<br>"
            f"H<sub>plume</sub> = H<sub>f</sub> × w / t<sub>r</sub> × (1 − l<sub>rad</sub>) (eq. 7)<br>"
            f"   = <b>{_m(H / 1e3)} kW/m²</b><br>"
            f"L<sub>fire</sub> = {_m(round(L, -1))} m (60° head arc)<br>"
            f"d<sub>fire</sub> = ROS × t<sub>r</sub> = {d:.0f} m (eq. 6)<br>"
            f"A<sub>plume</sub> = L<sub>fire</sub> × d<sub>fire</sub> = <b>{_m(round(A, -3))} m²</b> (eq. 1)")))
        bx, by = outline(i, False)
        nx, ny = outline(i, True)
        h = heads[i]
        steps.append([
            (_shape(bx, by, "rgba(90,80,70,0.45)", line=dict(color="#5a5046", width=0.5),
                    hover=f"Burned before {_local_time(iso['times'][i])}"), 1, 1),
            (go.Scatter(x=nx, y=ny, mode="lines", fill="toself", fillcolor="rgba(0,0,0,0)",
                        line=dict(color=COLOR_LINE, width=2.5), hoveron="fills", hoverinfo="text",
                        text=f"Newly burned by {_local_time(iso['times'][i])}"), 1, 1),
            (go.Scatter(x=h["arc_x"], y=h["arc_y"], mode="lines", line=dict(color=COLOR_FLAME, width=5),
                        hovertemplate=f"Head arc: L<sub>fire</sub> = {_m(round(L, -1))} m<extra></extra>"), 1, 1)])

    times = [r["time"] for r in rows]
    fig.add_trace(go.Scatter(x=times, y=[r["H"] / 1e3 for r in rows], mode="lines+markers", showlegend=False,
                             line=dict(color=COLOR_PLUME, width=2), marker=dict(size=6),
                             hovertemplate="%{x|%H:%M}: %{y:,.0f} kW/m²<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=times, y=[r["A"] for r in rows], mode="lines+markers", showlegend=False,
                             line=dict(color=COLOR_FLAME, width=2), marker=dict(size=6),
                             hovertemplate="%{x|%H:%M}: %{y:,.0f} m²<extra></extra>"), row=2, col=2)
    for k, r in enumerate(rows):
        steps[k] += [(go.Scatter(x=[r["time"]], y=[r["H"] / 1e3], mode="markers", hoverinfo="skip",
                                 marker=dict(size=14, color="white", line=dict(color=COLOR_PLUME, width=3))), 2, 1),
                     (go.Scatter(x=[r["time"]], y=[r["A"]], mode="markers", hoverinfo="skip",
                                 marker=dict(size=14, color="white", line=dict(color=COLOR_FLAME, width=3))), 2, 2)]

    box = dict(ANNOTATION_BOX, x=1.0, xanchor="right", y=1.0, yanchor="top", font=dict(size=FONT_SIZE - 2))
    _add_slider(fig, steps, [_local_time(t) for t in iso["times"][1:]], "Isochrone at ",
                [r["text"] for r in rows], box=box)
    fig.update_xaxes(title="West–east distance (m)", range=[x[0] - 500, x[-1] + 500], tickformat=",.0f",
                     constrain="domain", row=1, col=1, **AXIS)
    fig.update_yaxes(title="South–north distance (m)", range=[y[0] - 500, y[-1] + 500], tickformat=",.0f",
                     scaleanchor="x", constrain="domain", row=1, col=1, **AXIS)
    for col in (1, 2):
        fig.update_xaxes(tickformat="%H:%M", row=2, col=col, **AXIS)
        fig.update_yaxes(rangemode="tozero", tickformat=",.0f", row=2, col=col, **AXIS)
    _layout(fig, 720, margin=dict(l=80, r=20, t=60, b=120))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom",
                                                   font=dict(size=FONT_SIZE - 2)))
    return fig
