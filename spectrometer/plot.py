"""Interactive (Plotly) drawing of a traced design."""

import numpy as np
import plotly.graph_objects as go

from .config import N_WAVELENGTH_SAMPLES, EXTRA_ORDERS
from .layout import build_components, trace
from .optics import Spec, Design, blaze_efficiency

ORDER_STYLE = {  # order: (dash, opacity, legend text)
    1: ("solid", 1.0, "design order"),
    0: ("dot", 0.35, "undiffracted (stray light)"),
    2: ("dash", 0.35, "second order (overlap)"),
}
ELEMENT_COLOR = {"lens": "#4C8DFF", "spherical_mirror": "#2E9E5B", "grating": "#C04BD6",
                 "sensor": "#00A3B4", "mirror": "#555", "dmd": "#555", "aperture": "#555"}


def wavelength_rgb(nm):
    """Approximate perceived colour of a wavelength (Bruton); dim violet/red outside 380–780 nm."""
    if nm < 380:
        return "rgb(110,40,140)"
    if nm > 780:
        return "rgb(140,30,30)"
    for lo, hi, rgb in [(380, 440, lambda t: (1 - t, 0, 1)), (440, 490, lambda t: (0, t, 1)),
                        (490, 510, lambda t: (0, 1, 1 - t)), (510, 580, lambda t: (t, 1, 0)),
                        (580, 645, lambda t: (1, 1 - t, 0)), (645, 781, lambda t: (1, 0, 0))]:
        if nm < hi:
            r, g, b = rgb((nm - lo) / (hi - lo))
            break
    # Dim toward the edges of vision, but keep lines visible.
    fade = 0.4 + 0.6 * min(1, (nm - 380) / 40, (780 - nm) / 80)
    return f"rgb({r * fade * 255:.0f},{g * fade * 255:.0f},{b * fade * 255:.0f})"


def _paths(bundles, reach, start=0):
    """
    x, y arrays (None-separated) for every ray from point `start`: up to the
    first NaN point, plus the last segment extended by `reach` if the ray is
    still travelling.
    """
    xs, ys = [], []
    x, y, a = bundles
    for i in range(x.shape[0]):
        n = int(np.argmax(np.isnan(x[i]))) if np.isnan(x[i]).any() else x.shape[1]
        px, py = list(x[i, start:n]), list(y[i, start:n])
        if n == x.shape[1] and not np.isnan(a[i, -1]):
            px.append(x[i, -1] + reach * np.cos(a[i, -1]))
            py.append(y[i, -1] + reach * np.sin(a[i, -1]))
        xs += px + [None]
        ys += py + [None]
    return xs, ys


def _landing(bundles):
    """Mean point where an order meets the element after the grating, or None."""
    hit = bundles[:2, :, 3]
    if np.isnan(hit).all():
        ok = ~np.isnan(bundles[2, :, 2])
        if not ok.any():
            return None
        x, y, a = bundles[0, ok, 2], bundles[1, ok, 2], bundles[2, ok, 2]
        hit = np.vstack([x + 30 * np.cos(a), y + 30 * np.sin(a)])
    return np.nanmean(hit, axis=1)


def _glyph(c, back, transmissive):
    """
    Outline of an element in its local frame (x = along the normal, y = along
    the aperture); `back` (±1) is the side light leaves through for
    transmissive parts and the non-reflecting side for reflectors.
    Returns (x, y) of a closed polygon, schematic but proportioned to the aperture.
    """
    h = c.aperture / 2
    t = np.linspace(-h, h, 41)
    if getattr(c, "surfaces", None):               # catalogue lens: its real surface profiles
        def sag(xv, R, y):
            return xv + (np.zeros_like(y) if R is None else R - np.sign(R) * np.sqrt(R ** 2 - y ** 2))
        (x1, R1, s1, _), (xn, Rn, sn, _) = c.surfaces[0], c.surfaces[-1]
        y1, yn = np.linspace(-s1, s1, 41), np.linspace(sn, -sn, 41)
        x, y = np.r_[sag(x1, R1, y1), sag(xn, Rn, yn)], np.r_[y1, yn]
        return np.r_[x, x[:1]], np.r_[y, y[:1]]
    if c.type == "lens":                           # biconvex
        w = 0.06 * c.aperture * (1 - (t / h) ** 2) + 0.4
        return np.r_[w, -w[::-1], w[:1]], np.r_[t, t[::-1], t[:1]]
    if c.type == "spherical_mirror":               # concave face, flat back
        # Ideal mirrors act at the chord (x = 0); exact ones have their vertex there.
        sag = (t ** 2 - (0 if getattr(c, "exact", False) else h ** 2)) / (4 * abs(c.f))
        x_face, x_back = -back * sag, np.full_like(t, back * 2.0)
        return np.r_[x_face, x_back[::-1], x_face[:1]], np.r_[t, t[::-1], t[:1]]
    if c.type == "grating":                        # substrate with sawtooth grooves
        n = 16
        ty = np.linspace(-h, h, 2 * n + 1)
        tooth = np.where(np.arange(2 * n + 1) % 2, 1.2, 0.0)
        face = -back if not transmissive else back  # grooves on the working face
        sub = -face * 3.0
        x = np.r_[face * tooth, sub, sub, 0]
        y = np.r_[ty, h, -h, -h]
        return x, y
    depth = 1.5 if c.type == "sensor" else 1.0     # sensor package, plane mirror, ...
    return np.array([0, 0, back * depth, back * depth, 0]), np.array([-h, h, h, -h, -h])


def _rgba(hex_color, a):
    r, g, b = (int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) if len(hex_color) == 7 \
        else (int(ch * 2, 16) for ch in hex_color.lstrip("#"))
    return f"rgba({r},{g},{b},{a})"


def ray_figure(spec: Spec, design: Design, extra_orders=EXTRA_ORDERS, height=520, exact=False):
    components, slit = build_components(spec, design, exact=exact)
    wavelengths = np.linspace(spec.wl_min, spec.wl_max, N_WAVELENGTH_SAMPLES)
    pts = np.array([c.pos for c in components] + [slit.mean(axis=1)])
    reach = 1.5 * np.ptp(pts, axis=0).max() + spec.grating_mm
    fig = go.Figure()

    # Before the grating every wavelength shares one path: draw it once, as white light.
    _, white = trace(spec, design, wavelengths[:1], exact=exact)
    xs, ys = _paths(white[:, :, :3], 0)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#9a9a9a", width=1),
                             showlegend=False, hovertemplate="white light<extra></extra>"))

    orders = [spec.m] + [m for m in extra_orders if m != spec.m]
    for m in reversed(orders):                     # design order drawn on top
        dash, opacity, text = ORDER_STYLE.get(m, ("dashdot", 0.45, ""))
        start = 2                                  # colour starts at the grating
        _, bundles = trace(spec, design, wavelengths, m=m, exact=exact)
        per_wl = bundles.shape[1] // len(wavelengths)
        exists = not np.isnan(bundles[2, :, 2]).all()
        label = f"m = {m}  {text}" + ("" if exists else " — not possible here")
        for k, wl in enumerate(wavelengths):
            xs, ys = _paths(bundles[:, k * per_wl:(k + 1) * per_wl], reach, start)
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", opacity=opacity,
                line=dict(color=wavelength_rgb(wl), width=1 if m == spec.m else 0.8, dash=dash),
                name=label, legendgroup=f"m{m}", showlegend=False,
                hovertemplate=f"{wl:.0f} nm · order {m}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=label,
                                 legendgroup=f"m{m}", legendrank=orders.index(m),
                                 line=dict(color="#9a9a9a", width=2, dash=dash)))
        spot = _landing(bundles)
        if spot is not None:
            fig.add_annotation(x=spot[0], y=spot[1], text=f"m = {m}", showarrow=True,
                               ax=30, ay=-30 + 22 * orders.index(m), arrowhead=2,
                               arrowsize=0.8, arrowcolor="#9a9a9a", font=dict(size=11),
                               bgcolor="rgba(128,128,128,0.25)", borderpad=2)

    centre = pts.mean(axis=0)
    for k, c in enumerate(components):
        h = c.aperture / 2
        color = ELEMENT_COLOR.get(c.type, "#555555")
        # Direction of the light arriving at this element (from the white-light trace).
        a = np.arctan2(np.nanmean(np.sin(white[2, :, k])), np.nanmean(np.cos(white[2, :, k])))
        nx, ny = np.subtract(c.to_global(np.ones(1), np.zeros(1)), c.to_global(np.zeros(1), np.zeros(1)))
        back = 1.0 if np.isnan(a) or nx[0] * np.cos(a) + ny[0] * np.sin(a) >= 0 else -1.0
        gx, gy = _glyph(c, back, spec.transmissive)
        ex, ey = c.to_global(gx, gy)
        detail = f"f = {abs(c.f):.0f} mm · " if hasattr(c, "f") else ""
        fig.add_trace(go.Scatter(
            x=ex, y=ey, mode="lines", fill="toself", fillcolor=_rgba(color, 0.35),
            line=dict(color=color, width=1.5), showlegend=False,
            hovertemplate=f"{c.name} · {detail}aperture {c.aperture:.1f} mm<extra></extra>"))
        # Reflectors and the sensor: label on the dark side. Light passes through
        # transmissive parts, so label those past the end farther from the centre.
        if c.type == "lens" or (c.type == "grating" and spec.transmissive) or np.isnan(a):
            lx, ly = c.to_global(np.zeros(2), np.array([-h - 7, h + 7]))
        else:
            lx, ly = np.array([c.pos[0] + 9 * np.cos(a)]), np.array([c.pos[1] + 9 * np.sin(a)])
        far = int(np.argmax(np.hypot(lx - centre[0], ly - centre[1])))
        fig.add_annotation(x=lx[far], y=ly[far], text=f"<b>{c.name}</b>", showarrow=False,
                           font=dict(size=12, color=color))
    # Slit: two jaws across the beam; the gap is µm, so it is drawn to scale only by hover.
    sx, sy = slit.mean(axis=1)
    across = slit[:, 0] - slit[:, -1]
    across = across / np.hypot(*across) if np.hypot(*across) else np.array([0.0, 1.0])
    g, jaw = design.slit_um * 1e-3 / 2 + 0.3, 4.0
    jx = [sx + g * across[0], sx + (g + jaw) * across[0], None, sx - g * across[0], sx - (g + jaw) * across[0]]
    jy = [sy + g * across[1], sy + (g + jaw) * across[1], None, sy - g * across[1], sy - (g + jaw) * across[1]]
    fig.add_trace(go.Scatter(x=jx, y=jy, mode="lines", line=dict(color="#d0a030", width=4),
                             showlegend=False,
                             hovertemplate=f"Slit · {design.slit_um:.1f} µm<extra></extra>"))
    fig.add_annotation(x=sx - (g + jaw + 4) * across[0], y=sy - (g + jaw + 4) * across[1],
                       text="<b>Slit</b>", showarrow=False, font=dict(size=12, color="#d0a030"))

    pad = spec.grating_mm * 0.6
    fig.update_xaxes(range=[pts[:, 0].min() - pad, pts[:, 0].max() + pad], title="x (mm)",
                     zeroline=False)
    fig.update_yaxes(range=[pts[:, 1].min() - pad, pts[:, 1].max() + pad], title="y (mm)",
                     scaleanchor="x", scaleratio=1, zeroline=False)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
                      hoverlabel=dict(namelength=-1), dragmode="pan")
    return fig


def detector_figure(wl_pix, signal, lines_nm, span=None, height=360):
    """Simulated detector read-out vs wavelength; true lines dotted, design span shaded."""
    fig = go.Figure()
    if span:
        fig.add_vrect(x0=span[0], x1=span[1], fillcolor="#9a9a9a", opacity=0.08, line_width=0,
                      annotation_text="design span", annotation_position="top left")
    for line in lines_nm:
        fig.add_vline(x=line, line=dict(color=wavelength_rgb(line), width=1, dash="dot"),
                      opacity=0.7)
    pix = np.arange(len(signal))
    fig.add_trace(go.Scatter(
        x=wl_pix, y=signal, mode="lines", line=dict(color="#4C8DFF", width=1.5, shape="hvh"),
        customdata=pix, showlegend=False,
        hovertemplate="pixel %{customdata} · %{x:.2f} nm · %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title="wavelength (nm)", range=[np.nanmin(wl_pix), np.nanmax(wl_pix)])
    fig.update_yaxes(title="signal (peak = 1)", rangemode="tozero")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), dragmode="zoom")
    return fig


def efficiency_figure(wl_min, wl_max, blaze_nm, m=1, height=300):
    """Relative blaze efficiency in orders m and m+1 across and around the span."""
    pad = 0.3 * (wl_max - wl_min)
    wl = np.linspace(max(wl_min - pad, 1.0), wl_max + pad, 400)
    fig = go.Figure()
    fig.add_vrect(x0=wl_min, x1=wl_max, fillcolor="#9a9a9a", opacity=0.08, line_width=0,
                  annotation_text="design span", annotation_position="top left")
    fig.add_vline(x=blaze_nm / m, line=dict(color="#C04BD6", width=1, dash="dot"),
                  annotation_text=f"blaze {blaze_nm:.0f} nm", annotation_position="top right")
    for k, dash in ((m, "solid"), (m + 1, "dash")):
        fig.add_trace(go.Scatter(
            x=wl, y=blaze_efficiency(wl, blaze_nm, k), mode="lines", name=f"order {k}",
            line=dict(color="#C04BD6", width=2 if k == m else 1.2, dash=dash),
            hovertemplate=f"order {k} · %{{x:.0f}} nm · %{{y:.0%}}<extra></extra>"))
    fig.update_xaxes(title="wavelength (nm)")
    fig.update_yaxes(title="relative efficiency", range=[0, 1.05], tickformat=".0%")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig


def resolution_figure(curve, target, height=320):
    """Resolution across the span and its parts (from optics.resolution_across)."""
    fig = go.Figure()
    fig.add_hline(y=target, line=dict(color="#9a9a9a", width=1, dash="dot"),
                  annotation_text=f"target {target:g} nm", annotation_position="top left")
    parts = [("total", "resolution", "#4C8DFF", 2.5, "solid"),
             ("slit", "slit image", "#d0a030", 1.2, "dash"),
             ("grating", "grating limit", "#C04BD6", 1.2, "dash"),
             ("aberration", "aberrations", "#2E9E5B", 1.2, "dash")]
    for key, name, color, width, dash in parts:
        if key == "aberration" and not np.any(curve[key]):
            continue
        fig.add_trace(go.Scatter(x=curve["wl"], y=curve[key], mode="lines", name=name,
                                 line=dict(color=color, width=width, dash=dash),
                                 hovertemplate=f"{name} · %{{x:.0f}} nm · %{{y:.3f}} nm<extra></extra>"))
    fig.update_xaxes(title="wavelength (nm)")
    fig.update_yaxes(title="FWHM (nm)", rangemode="tozero")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig


def regime(spot, pixel_um):
    """Short label for what limits a spot (the chips of a lens-design report)."""
    if not spot["n"]:
        return "off the sensor"
    if spot["geo"] <= spot["airy"]:
        return "diffraction-limited"
    if spot["defocus_blur_um"] < pixel_um:
        return "near best focus"
    return "part-defocused" if spot["defocus_blur_um"] < 3 * pixel_um else "defocused"


def sensor_strip_figure(spots, sensor_mm, n_pixels, height=150):
    """Where each wavelength lands: the sensor coloured by the traced wavelength at each position."""
    wl = np.array([s["wl"] for s in spots])
    x = np.array([s["centroid_mm"] for s in spots])
    good = np.isfinite(x)
    order = np.argsort(x[good])
    xs = np.linspace(-sensor_mm / 2, sensor_mm / 2, 240)
    wl_x = np.interp(xs, x[good][order], wl[good][order], left=np.nan, right=np.nan)
    colors = [wavelength_rgb(w) if np.isfinite(w) else "#3a3a3a" for w in wl_x]
    fig = go.Figure(go.Bar(x=xs, y=np.ones_like(xs), width=sensor_mm / 240 * 1.3, marker=dict(color=colors, line=dict(color=colors, width=1)),
                           customdata=wl_x, showlegend=False,
                           hovertemplate="%{x:.2f} mm · %{customdata:.1f} nm<extra></extra>"))
    for s in spots:
        if np.isfinite(s["centroid_mm"]):
            fig.add_annotation(x=s["centroid_mm"], y=1, text=f"{s['wl']:.0f}", showarrow=True, ax=0, ay=-18,
                               arrowhead=0, font=dict(size=11))
    fig.update_xaxes(title=f"detector position (mm) — {sensor_mm:.3f} mm / {n_pixels} px",
                     range=[-sensor_mm / 2 * 1.02, sensor_mm / 2 * 1.02], zeroline=False)
    fig.update_yaxes(visible=False, range=[0, 1.6])
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), bargap=0)
    return fig


def rms_figure(spots, pixel_um, height=320):
    """RMS spot size along the dispersion (sets the resolution) and along the slit, per wavelength."""
    wl = [s["wl"] for s in spots]
    fig = go.Figure()
    fig.add_hline(y=pixel_um, line=dict(color="#9a9a9a", width=1, dash="dot"),
                  annotation_text=f"{pixel_um:g} µm pixel", annotation_position="top left")
    fig.add_trace(go.Scatter(
        x=wl, y=[s["rms_x"] for s in spots], mode="lines+markers", name="RMSx — dispersion axis",
        line=dict(color="#4C8DFF", width=2), marker=dict(size=9, color=[wavelength_rgb(w) for w in wl],
                                                         line=dict(color="#4C8DFF", width=1.5)),
        customdata=[[s["n"], s["n_rays"], s["aberration_nm"]] for s in spots],
        hovertemplate="%{x:.0f} nm · RMSx %{y:.1f} µm · %{customdata[2]:.2f} nm blur · "
                      "rays %{customdata[0]}/%{customdata[1]}<extra></extra>"))
    fig.add_trace(go.Scatter(x=wl, y=[s["rms_y"] for s in spots], mode="lines", name="RMSy — along the slit",
                             line=dict(color="#9a9a9a", width=1.2, dash="dash"), visible="legendonly",
                             hovertemplate="%{x:.0f} nm · RMSy %{y:.1f} µm<extra></extra>"))
    fig.update_xaxes(title="wavelength (nm)")
    fig.update_yaxes(title="RMS spot size (µm)", rangemode="tozero")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig


def spot_figure(spots, pixel_um, resolution_nm, cols=4, panel=230):
    """
    Spot-diagram matrix on one common scale: hits relative to the centroid,
    dashed ring = RMS radius, filled dot = Airy disk, square = one pixel.
    `resolution_nm` — Δλ (FWHM) at each spot's wavelength.
    """
    from plotly.subplots import make_subplots
    rows = int(np.ceil(len(spots) / cols))
    fig = make_subplots(rows=rows, cols=cols, horizontal_spacing=0.03, vertical_spacing=0.16,
                        subplot_titles=[f"<b>{s['wl']:.0f} nm</b> · {regime(s, pixel_um)}" for s in spots])
    reach = max([s["geo"] for s in spots if np.isfinite(s["geo"])] + [pixel_um, 2 * max(s["airy"] for s in spots)])
    reach *= 1.1
    circle = np.linspace(0, 2 * np.pi, 73)
    for k, (s, res) in enumerate(zip(spots, resolution_nm)):
        r, c = k // cols + 1, k % cols + 1
        color = wavelength_rgb(s["wl"])
        fig.add_trace(go.Scatter(x=pixel_um / 2 * np.array([-1, 1, 1, -1, -1]),
                                 y=pixel_um / 2 * np.array([-1, -1, 1, 1, -1]), mode="lines",
                                 line=dict(color="#9a9a9a", width=1), hoverinfo="skip", showlegend=False),
                      row=r, col=c)
        fig.add_trace(go.Scatter(x=s["airy"] * np.cos(circle), y=s["airy"] * np.sin(circle), mode="lines",
                                 fill="toself", fillcolor="rgba(255,255,255,0.35)", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False), row=r, col=c)
        if np.isfinite(s["rms_r"]):
            fig.add_trace(go.Scatter(x=s["rms_r"] * np.cos(circle), y=s["rms_r"] * np.sin(circle), mode="lines",
                                     line=dict(color="#9a9a9a", width=1, dash="dash"), hoverinfo="skip",
                                     showlegend=False), row=r, col=c)
        fig.add_trace(go.Scatter(
            x=s["dx_um"], y=s["dz_um"], mode="markers", showlegend=False,
            marker=dict(size=4, color=color, line=dict(width=0)),
            hovertemplate=f"{s['wl']:.0f} nm<br>x %{{x:.1f}} µm · z %{{y:.1f}} µm<extra></extra>"), row=r, col=c)
        fig.add_annotation(
            text=(f"RMSx {s['rms_x']:.1f} µm · GEO {s['geo']:.0f} µm<br>"
                  f"rays {s['n']}/{s['n_rays']} · Δλ {res:.2f} nm" if s["n"] else
                  f"no rays reach the sensor<br>rays 0/{s['n_rays']}"),
            xref=f"x{k + 1 if k else ''} domain", yref=f"y{k + 1 if k else ''} domain",
            x=0.5, y=-0.02, yanchor="top", showarrow=False, font=dict(size=11))
        axis = dict(range=[-reach, reach], showticklabels=False, zeroline=False, showgrid=False)
        fig.update_xaxes(**axis, row=r, col=c)
        fig.update_yaxes(**axis, row=r, col=c, scaleanchor=f"x{k + 1 if k else ''}", scaleratio=1)
    fig.update_layout(height=rows * (panel + 60), margin=dict(l=10, r=10, t=30, b=40))
    fig.update_annotations(font_size=12, selector=dict(text=None))
    return fig


def budget_figure(wl, budget, total, height=360):
    """Light budget across the span: each catalogue part's share and the product."""
    fig = go.Figure()
    parts_style = [("collimator", "collimator", "#4C8DFF", "dot"), ("grating", "grating efficiency", "#C04BD6", "dash"),
                   ("focuser", "focusing optic", "#2E9E5B", "dot"), ("optics", "optics together", "#d0a030", "solid")]
    for key, name, color, dash in parts_style:
        if budget[key] is not None:
            fig.add_trace(go.Scatter(x=wl, y=budget[key], mode="lines", name=name,
                                     line=dict(color=color, width=2.5 if key == "optics" else 1.4, dash=dash),
                                     hovertemplate=f"{name} · %{{x:.0f}} nm · %{{y:.1%}}<extra></extra>"))
    if budget["sensor"] is not None:
        name = "sensor QE" if budget["sensor_absolute"] else "sensor response (relative)"
        fig.add_trace(go.Scatter(x=wl, y=budget["sensor"], mode="lines", name=name,
                                 line=dict(color="#00A3B4", width=1.4, dash="dashdot"),
                                 hovertemplate=f"{name} · %{{x:.0f}} nm · %{{y:.1%}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=wl, y=np.broadcast_to(total, np.shape(wl)), mode="lines", name="end to end",
                             line=dict(color="#e8e8e8", width=3),
                             hovertemplate="end to end · %{x:.0f} nm · %{y:.2%}<extra></extra>"))
    fig.update_xaxes(title="wavelength (nm)")
    fig.update_yaxes(title="fraction", range=[0, 1.05], tickformat=".0%")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),     # legend below: curves sit near 100 %
                      legend=dict(orientation="h", yanchor="top", y=-0.18, x=0))
    return fig
