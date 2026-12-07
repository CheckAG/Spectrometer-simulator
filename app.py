"""Spectrometer designer: single-page Streamlit workbench."""

import json
from urllib.parse import urlencode
from dataclasses import asdict, replace

import numpy as np
import streamlit as st

from spectrometer.config import (
    GROOVE_OPTIONS, GRATING_TYPES, GRATING_TYPE_TRANSMISSIVE, DIFFRACTION_ORDER,
    DEFAULT_SPAN_START, DEFAULT_SPAN_END, DEFAULT_SPECTRAL_RES, DEFAULT_GRATING_TYPE,
    DEFAULT_PIXEL_SIZE, DEFAULT_N_PIXELS, DEFAULT_SAMPLING, DEFAULT_F1, DEFAULT_F2,
    SPECTRAL_RES_MIN, SPECTRAL_RES_MAX, WAVELENGTH_MIN, WAVELENGTH_MAX,
    PIXEL_SIZE_MIN, PIXEL_SIZE_MAX, N_PIXELS_MIN, N_PIXELS_MAX,
    FOCAL_LENGTH_MIN, FOCAL_LENGTH_MAX, INCLUDED_ANGLE_MIN, INCLUDED_ANGLE_MAX,
    LENS_APERTURE, GRATING_APERTURE,
)
from spectrometer import parts
from spectrometer.layout import spot_analysis, sensor_tilt
from spectrometer.optics import (Spec, analyze, recommend_groove_density, detector_signal, line_dip,
                    HG_AR_LINES, blaze_efficiency, default_blaze_wavelength, resolution_across)
from spectrometer.plot import (ray_figure, detector_figure, efficiency_figure, resolution_figure,
                               spot_figure, rms_figure, sensor_strip_figure, budget_figure)

st.set_page_config(page_title="Spectrometer Designer", page_icon="🔭", layout="wide")

# ── State ────────────────────────────────────────────────────────────────────
# Every input lives in st.session_state under the key below and is mirrored to
# the URL query string, so a design can be shared by copying the link.
# "angle", "G", "blaze" and "slit" are None while they follow the computed value.
OPTICS = ["Mirrors", "Lenses"]   # what collimates and images around a reflective grating
DEFAULTS = {
    "grating_type": DEFAULT_GRATING_TYPE, "optics": OPTICS[0],
    "wl_min": DEFAULT_SPAN_START, "wl_max": DEFAULT_SPAN_END,
    "resolution": DEFAULT_SPECTRAL_RES,
    "pixel_um": DEFAULT_PIXEL_SIZE, "n_pixels": DEFAULT_N_PIXELS, "sampling": DEFAULT_SAMPLING,
    "f1": DEFAULT_F1, "f2": DEFAULT_F2,
    "beam_mm": LENS_APERTURE, "exact": False,
    "angle": None, "G": None, "blaze": None, "slit": None,
    # Catalogue part ids (spectrometer/parts.py); None = ideal / custom.
    "lens1": None, "lens2": None, "mirror1": None, "mirror2": None, "grating_part": None,
    "sensor": None, "slit_part": None, "fiber": None,
    # Beam and camera extras; None = off / fitted.
    "stop": None, "lens_scale": 1.0, "flat_f": None, "flat_gap": None, "tilt": None, "sensor_dist": None,
}
PART_KINDS = {"lens1": "lenses", "lens2": "lenses", "mirror1": "mirrors", "mirror2": "mirrors",
              "grating_part": "gratings", "sensor": "sensors", "slit_part": "slits", "fiber": "fibers"}
LIMITS = {
    "wl_min": (WAVELENGTH_MIN, WAVELENGTH_MAX), "wl_max": (WAVELENGTH_MIN, WAVELENGTH_MAX),
    "resolution": (SPECTRAL_RES_MIN, SPECTRAL_RES_MAX),
    "pixel_um": (PIXEL_SIZE_MIN, PIXEL_SIZE_MAX), "n_pixels": (N_PIXELS_MIN, N_PIXELS_MAX),
    "sampling": (1.0, 10.0), "f1": (FOCAL_LENGTH_MIN, FOCAL_LENGTH_MAX),
    "f2": (FOCAL_LENGTH_MIN, FOCAL_LENGTH_MAX),
    "angle": (INCLUDED_ANGLE_MIN, INCLUDED_ANGLE_MAX),
    "blaze": (WAVELENGTH_MIN, WAVELENGTH_MAX), "beam_mm": (2.0, GRATING_APERTURE),
    "slit": (1.0, 2000.0),
    "stop": (1.0, GRATING_APERTURE), "lens_scale": (0.2, 5.0), "flat_f": (-500.0, -5.0),
    "flat_gap": (0.0, 300.0), "tilt": (-30.0, 30.0), "sensor_dist": (0.0, 300.0),
}
ss = st.session_state


def clamp(key, value):
    lo, hi = LIMITS[key]
    value = min(max(value, lo), hi)
    return int(value) if key == "n_pixels" else float(value)


def parse(key, raw):
    """Query-string value → typed, clamped value; None if unusable."""
    try:
        if key == "exact":
            return raw == "True"
        if key == "grating_type":
            return raw if raw in GRATING_TYPES else None
        if key == "optics":
            return raw if raw in OPTICS else None
        if key in PART_KINDS:
            return raw if raw in parts.ids(PART_KINDS[key]) else None
        if key == "G":
            return int(raw) if int(raw) in GROOVE_OPTIONS else None
        return clamp(key, float(raw))
    except (TypeError, ValueError):
        return None


def use_sensor():
    """Sensor picked from the catalogue: its pixels replace the custom inputs."""
    if ss.sensor:
        part = parts.sensor(ss.sensor)
        ss.pixel_um, ss.n_pixels = float(part["pixel_um"]), int(part["n_pixels"])


for key, default in DEFAULTS.items():
    # Streamlit drops the state of an input it does not draw on a run (a hidden expander, the
    # other layout's optics): store every setting again so each one always exists.
    ss[key] = ss[key] if key in ss else default
if "loaded" not in ss:
    ss.loaded = True
    for key, default in DEFAULTS.items():
        parsed = parse(key, st.query_params[key]) if key in st.query_params else None
        ss[key] = default if parsed is None else parsed
    if ss.wl_min >= ss.wl_max:
        ss.wl_min, ss.wl_max = DEFAULT_SPAN_START, DEFAULT_SPAN_END
    use_sensor()                                     # a sensor in the link sets the pixels


def apply_fix(fix):
    """Button callback: write a fix's Spec overrides into the inputs."""
    for field, value in fix.items():
        key = {"included_deg": "angle", "blaze_nm": "blaze", "slit_um": "slit"}.get(field, field)
        ss[key] = value if value is None or key not in LIMITS else clamp(key, value)


def follow_computed(key):
    ss[key] = None


def lens_label(part_id):
    if part_id is None:
        return "Ideal lens (set f below)"
    part = parts.lens(part_id)
    return f"{part_id} · {part['vendor']} · {part['kind']} f = {part['f_nominal']:g} mm"


def part_label(kind, none_text):
    """format_func for a catalogue selectbox."""
    def label(part_id):
        if part_id is None:
            return none_text
        p = parts.part(kind, part_id)
        detail = {"mirrors": lambda: f"f = {p['f']:g} mm, Ø{p['diameter']:g} mm, silver",
                  "gratings": lambda: f"{p['G']}/mm · {p['blaze_nm']:.0f} nm blaze · {p['size_mm'][0]:g} mm",
                  "slits": lambda: f"{p['width_um']:g} µm × {p['height_mm']:g} mm",
                  "fibers": lambda: f"Ø{p['core_um']:g} µm core, NA {p['na']}"}[kind]()
        return f"{part_id} · {p['vendor']} · {detail}"
    return label


def sensor_label(part_id):
    if part_id is None:
        return "Custom (set pixels below)"
    part = parts.sensor(part_id)
    return f"{part_id} · {part['vendor']} · {part['n_pixels']} × {part['pixel_um']:g} µm"


# ── Inputs (sidebar) ─────────────────────────────────────────────────────────
# Each section gets a slot where warnings about its inputs appear.
slots = {}
with st.sidebar:
    st.title("🔭 Spectrometer Designer")
    st.caption("Change any input; everything updates live.")

    st.subheader("Spectrum")
    c1, c2 = st.columns(2)
    c1.number_input("From (nm)", *LIMITS["wl_min"], step=10.0, key="wl_min")
    c2.number_input("To (nm)", *LIMITS["wl_max"], step=10.0, key="wl_max")
    st.number_input("Target resolution (nm)", *LIMITS["resolution"], step=0.1, key="resolution",
                    help="Smallest wavelength difference to tell apart (FWHM).")
    slots["spectrum"] = st.container()

    st.subheader("Detector")
    st.selectbox("Sensor", [None] + list(parts.catalog()["sensor_by_id"]), key="sensor",
                 format_func=sensor_label, on_change=use_sensor, placeholder=sensor_label(None),
                 help="A catalogue sensor sets the pixel pitch and count, and its pixel height "
                      "clips the spots along the slit.")
    c1, c2 = st.columns(2)
    c1.number_input("Pixel pitch (µm)", *LIMITS["pixel_um"], step=0.5, key="pixel_um",
                    disabled=ss.sensor is not None)
    c2.number_input("Pixels", *LIMITS["n_pixels"], step=64, key="n_pixels",
                    disabled=ss.sensor is not None)
    st.slider("Pixels per resolution element", *LIMITS["sampling"], step=0.5, key="sampling",
              help="2 = Nyquist minimum, 3 = common practice.")
    slots["detector"] = st.container()

    st.subheader("Light input")
    st.selectbox("Fibre", [None] + parts.ids("fibers"), key="fiber",
                 format_func=part_label("fibers", "None (free-space slit)"), placeholder="None (free-space slit)",
                 help="A fibre-fed input: its NA sets how wide the beam is at the collimator, and "
                      "its core is the entrance slit unless a slit is placed in front of it.")
    st.selectbox("Slit", [None] + parts.ids("slits"), key="slit_part",
                 format_func=part_label("slits", "Custom width (below)"), placeholder="Custom width (below)",
                 help="A Thorlabs mounted slit: sets the slit width; its 3 mm height (or the fibre "
                      "core) sets how tall the slit image is on the pixels.")
    slit_slot = st.container()   # filled once the computed slit is known

    st.subheader("Optics")
    st.radio("Grating", GRATING_TYPES, horizontal=True, key="grating_type",
             on_change=follow_computed, args=("angle",),
             help="Transmissive: 4f layout with lenses. Reflective: concave mirrors "
                  "(Czerny–Turner) or lenses around a reflection grating.")
    if ss.grating_type != GRATING_TYPE_TRANSMISSIVE:
        st.radio("Collimating & imaging optics", OPTICS, horizontal=True, key="optics",
                 on_change=follow_computed, args=("angle",),
                 format_func=lambda o: "Mirrors (Czerny–Turner)" if o == "Mirrors" else o,
                 help="Mirrors: folded Czerny–Turner, compact, achromatic, off-axis "
                      "aberrations. Lenses: each lens on its own arm from the grating, "
                      "on-axis (no fold), flat focal plane; real lenses add chromatic focus shift.")
    czerny_turner = ss.grating_type != GRATING_TYPE_TRANSMISSIVE and ss.optics == "Mirrors"
    has_lenses = ss.grating_type == GRATING_TYPE_TRANSMISSIVE or ss.optics == "Lenses"
    if has_lenses:
        options = [None] + parts.lens_options()
        st.selectbox("F1, collimating lens", options, key="lens1", format_func=lens_label,
                     placeholder=lens_label(None),
                     help="A Thorlabs or Edmund Optics lens, traced surface by surface from its "
                          "Zemax prescription (colour focus shift, spherical aberration, field "
                          "curvature). Ideal = a perfect lens of focal length f1.")
        st.selectbox("F2, focusing lens", options, key="lens2", format_func=lens_label,
                     placeholder=lens_label(None))
        centre = (ss.wl_min + ss.wl_max) / 2
        for key, lens_key in (("f1", "lens1"), ("f2", "lens2")):
            if ss[lens_key]:                         # shown as the lens's EFL at the span centre
                ss[key] = round(float(parts.efl(ss[lens_key], centre, ss.lens_scale)), 2)
        if ss.lens1 or ss.lens2:
            st.number_input("Scale catalogue lenses ×", *LIMITS["lens_scale"], step=0.05, key="lens_scale",
                            help="Every radius, thickness and diameter × this: the same design and "
                                 "glasses at another focal length (a custom-made lens).")
    if czerny_turner:
        options = [None] + parts.ids("mirrors")
        label = part_label("mirrors", "Ideal mirror (set f below)")
        st.selectbox("M1, collimating mirror", options, key="mirror1", format_func=label,
                     placeholder="Ideal mirror (set f below)",
                     help="A Thorlabs Ø1\" protected-silver concave mirror: fixes f, its size "
                          "limits the beam and the spectrum it can catch, its coating the light.")
        st.selectbox("M2, focusing mirror", options, key="mirror2", format_func=label,
                     placeholder="Ideal mirror (set f below)")
        for key, mirror_key in (("f1", "mirror1"), ("f2", "mirror2")):
            if ss[mirror_key]:
                ss[key] = parts.part("mirrors", ss[mirror_key])["f"]
    fixed1 = (has_lenses and ss.lens1 is not None) or (czerny_turner and ss.mirror1 is not None)
    fixed2 = (has_lenses and ss.lens2 is not None) or (czerny_turner and ss.mirror2 is not None)
    c1, c2 = st.columns(2)
    c1.number_input("f1, collimator (mm)", *LIMITS["f1"], step=5.0, key="f1", disabled=fixed1)
    c2.number_input("f2, focusing (mm)", *LIMITS["f2"], step=5.0, key="f2", disabled=fixed2,
                    help="Longer f2 spreads the spectrum more: finer resolution, longer spectrum.")
    beam_slot = st.container()   # a fibre sets the beam: shown once computed
    st.number_input("Aperture stop Ø (mm)", *LIMITS["stop"], step=1.0, key="stop", placeholder="None",
                    help="An iris in the collimated beam: caps the beam (and a fibre's cone) at this "
                         "diameter. Slower optics: less aberration, less light.")
    if has_lenses:
        with st.expander("Field flattener & sensor placement",
                         expanded=any(ss[k] is not None for k in ("flat_f", "tilt", "sensor_dist"))):
            c1, c2 = st.columns(2)
            c1.number_input("Flattener f (mm)", *LIMITS["flat_f"], step=5.0, key="flat_f", placeholder="None",
                            help="Plano-cylindrical N-BK7 lens after F2, curved in the dispersion plane "
                                 "only: flattens the curved focal surface along the spectrum and "
                                 "lengthens the camera (longer spectrum). Typical: −0.9 × f2.")
            c2.number_input("Gap after F2 (mm)", *LIMITS["flat_gap"], step=1.0, key="flat_gap",
                            placeholder="0.8 × back focus", disabled=ss.flat_f is None,
                            help="F2's last surface to the flattener's curved face.")
            c1, c2 = st.columns(2)
            c1.number_input("Sensor tilt (°)", *LIMITS["tilt"], step=0.5, key="tilt", placeholder="fitted",
                            help="From square to F2's axis. Empty: fitted through the best foci at the "
                                 "two ends of the span.")
            c2.number_input("Sensor distance (mm)", *LIMITS["sensor_dist"], step=0.5, key="sensor_dist",
                            placeholder="fitted",
                            help="Last camera surface (flattener or F2) to the sensor centre, on F2's "
                                 "axis. Empty: at the best focus of the span centre.")
    st.toggle("Exact mirrors (aberrations)", key="exact",
              disabled=not czerny_turner,
              help="Czerny–Turner only. Trace real spherical mirrors instead of ideal ones: "
                   "spherical aberration, coma and the off-axis focus shift blur the spectrum. "
                   "The sensor is placed at the traced best focus.")
    slots["optics"] = st.container()

    angle_slot = st.container()   # filled once the computed angle is known
    grating_slot = st.container()

# ── Compute ──────────────────────────────────────────────────────────────────
if ss.wl_min >= ss.wl_max:
    st.error("The spectrum must end at a longer wavelength than it starts.", icon="🚨")
    st.stop()

spec = Spec(wl_min=ss.wl_min, wl_max=ss.wl_max, resolution=ss.resolution,
            pixel_um=ss.pixel_um, n_pixels=int(ss.n_pixels), sampling=ss.sampling,
            f1=ss.f1, f2=ss.f2, included_deg=ss.angle, blaze_nm=ss.blaze,
            beam_mm=ss.beam_mm, exact_mirrors=ss.exact, slit_um=ss.slit,
            transmissive=ss.grating_type == GRATING_TYPE_TRANSMISSIVE,
            lenses=ss.optics == "Lenses", m=DIFFRACTION_ORDER,
            stop_mm=ss.stop, lens_scale=ss.lens_scale, flattener_f=ss.flat_f, flattener_gap=ss.flat_gap,
            sensor_tilt_deg=ss.tilt, sensor_distance=ss.sensor_dist,
            **{key: ss[key] for key in PART_KINDS})
recommended = recommend_groove_density(spec)
G = recommended.G if spec.grating_used else ss.G or recommended.G
design = analyze(spec, G)
computed_angle = analyze(replace(spec, included_deg=None, exact_mirrors=False), G,
                         fixes=False).included_deg
exact = bool(design.aberration_wl)               # real-optics blur traced into the resolution
resolution = design.resolution
auto_slit = analyze(replace(spec, slit_um=None, slit_part=None, fiber=None, trace=False), G,
                    fixes=False).slit_um
image_px = spec.sampling * design.slit_um / auto_slit   # slit image width on the sensor

with beam_slot:
    if spec.fiber:
        ss.beam_mm = round(spec.beam_mm, 2)
    st.number_input("Beam diameter (mm)", *LIMITS["beam_mm"], step=1.0, key="beam_mm",
                    disabled=bool(spec.fiber),
                    help="Collimated beam width, set by the collimator's clear aperture (with a "
                         "fibre: by its NA). Narrower = slower optics (f/number = f1 / beam): "
                         "less aberration and less light.")

with slit_slot:
    # Shows the slit sized for `sampling` pixels until the user types a width.
    by_part = bool(spec.slit_part or (spec.fiber and ss.slit is None))
    ss.slit_input = spec.slit_um if by_part else ss.slit if ss.slit is not None else round(auto_slit, 1)
    st.number_input("Slit width (µm)", *LIMITS["slit"], step=5.0, key="slit_input", disabled=by_part,
                    on_change=lambda: ss.update(slit=ss.slit_input),
                    help="Computed: the width whose image spans the chosen pixels per resolution "
                         "element. Set it to a slit you own: wider = more light, coarser "
                         "resolution; an image under 2 pixels is limited by the detector.")
    if by_part:
        st.caption(f"Set by the {'slit' if spec.slit_part else 'fibre core'} · image {image_px:.1f} px "
                   f"· computed would be {auto_slit:.1f} µm")
    elif ss.slit is None:
        st.caption(f"Computed for {spec.sampling:g} px. Type a width to override.")
    else:
        c1, c2 = st.columns([3, 2])
        c1.caption(f"Manual · {image_px:.1f} px · computed {auto_slit:.1f} µm")
        c2.button("Use computed", key="slit_reset", on_click=follow_computed, args=("slit",))

with angle_slot:
    # The slider shows the computed angle until the user moves it.
    ss.angle_slider = ss.angle if ss.angle is not None else computed_angle
    st.slider("Included angle α − β (°)", *LIMITS["angle"], step=1.0, key="angle_slider",
              on_change=lambda: ss.update(angle=ss.angle_slider),
              help="Angle between the beam arriving at the grating and the diffracted beam. "
                   "Computed: 0° transmissive (symmetric, best efficiency); reflective = "
                   "smallest angle at which the two arms (M1/M2 or F1/F2) clear, + 5°.")
    if ss.angle is None:
        st.caption(f"Computed for {G} lines/mm. Drag to override.")
    else:
        c1, c2 = st.columns([3, 2])
        c1.caption(f"Manual · computed: {computed_angle:g}°")
        c2.button("Use computed", key="angle_reset", on_click=follow_computed, args=("angle",))

with grating_slot:
    gtype = "transmissive" if spec.transmissive else "reflective"
    choices = [None] + parts.ids("gratings", type=gtype)
    if ss.grating_part not in choices:           # layout changed to the other grating kind
        ss.grating_part = None
    st.selectbox("Grating part", choices, key="grating_part",
                 format_func=part_label("gratings", "Generic (choose grooves and blaze)"),
                 placeholder="Generic (choose grooves and blaze)",
                 help="A Thorlabs or Edmund grating: fixes grooves/mm, blaze and size; its measured "
                      "efficiency (Thorlabs curves, digitised) feeds the light budget.")
    ss.G_select = G
    st.selectbox("Grooves per mm", sorted(set(GROOVE_OPTIONS) | {G}), key="G_select",
                 disabled=spec.grating_used,
                 format_func=lambda g: f"{g}  ★ recommended" if g == recommended.G else str(g),
                 on_change=lambda: ss.update(G=ss.G_select),
                 help="Recommended: the lowest stock density that meets the target and fits "
                      "the sensor.")
    if ss.G is not None and ss.G != recommended.G and not spec.grating_used:
        st.button(f"Use recommended ({recommended.G})", key="G_reset",
                  on_click=follow_computed, args=("G",))
    computed_blaze = default_blaze_wavelength(spec.wl_min, spec.wl_max)
    ss.blaze_input = (spec.blaze_nm if spec.grating_used else
                      ss.blaze if ss.blaze is not None else round(computed_blaze))
    st.number_input("Blaze wavelength (nm)", *LIMITS["blaze"], step=10.0, key="blaze_input",
                    disabled=spec.grating_used,
                    on_change=lambda: ss.update(blaze=ss.blaze_input),
                    help="Wavelength of peak grating efficiency. Computed to centre the span "
                         "in the 0.67–1.8 × blaze window; set it to the blaze of a grating "
                         "you own or plan to buy.")
    if ss.blaze is not None and not spec.grating_used:
        c1, c2 = st.columns([3, 2])
        c1.caption(f"Manual · computed: {computed_blaze:.0f} nm")
        c2.button("Use computed", key="blaze_reset", on_click=follow_computed, args=("blaze",))

# Mirror inputs to the URL so the page link reproduces this design.
st.query_params.from_dict({k: ss[k] for k in DEFAULTS if ss[k] is not None})

# Same query keys as the browser version, so the link opens this exact design there.
WEB_APP = "https://checkag.github.io/Spectrometer-simulator/"
design_query = urlencode({k: ss[k] for k in DEFAULTS if ss[k] is not None})
st.sidebar.link_button("✨ Open in the interactive bench", f"{WEB_APP}?{design_query}", width="stretch",
                       help="The browser version: drag the optics on an optical bench, see what the sensor sees.")

# ── Warnings next to their inputs ────────────────────────────────────────────
SECTION = {"wl_min": "spectrum", "wl_max": "spectrum", "resolution": "spectrum",
           "n_pixels": "detector", "f2": "optics", "included_deg": "optics", "blaze_nm": "optics",
           "slit_um": "optics"}
for issue in design.warnings:
    with slots[SECTION.get(issue.field, "optics")]:
        st.caption(f"⚠️ {issue.split('. ')[0].split('; ')[0]}")

# ── Main panel ───────────────────────────────────────────────────────────────
st.title("Spectrometer Designer")
kind = ("4f transmissive" if spec.transmissive else
        "Czerny–Turner" if spec.czerny_turner else "Reflective grating with lenses")
st.caption(f"{kind} · {spec.wl_min:g}–{spec.wl_max:g} nm · {G} lines/mm · "
           f"{spec.n_pixels} × {spec.pixel_um:g} µm sensor")


def fmt(x, digits=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


k = st.columns(5)
k[0].metric("Resolution" + (" (real optics)" if exact else ""), f"{fmt(resolution, 3)} nm",
            delta=f"{resolution - spec.resolution:+.3f} nm vs target" if design.ok else None,
            delta_color="inverse", border=True)
k[1].metric("Sensor used", f"{fmt(design.spectrum_mm / spec.sensor_mm * 100, 0)} %",
            delta=f"{fmt(design.spectrum_mm, 1)} of {spec.sensor_mm:.1f} mm", delta_color="off",
            border=True)
k[2].metric("Grating", f"{G} l/mm",
            delta=f"blaze {fmt(design.blaze_angle, 1)}° @ {design.blaze_nm:.0f} nm",
            delta_color="off", border=True)
k[3].metric("Slit width", f"{fmt(design.slit_um, 1)} µm",
            delta=f"{'manual' if spec.slit_um else 'computed'} · image {image_px:.1f} px",
            delta_color="off", border=True)
k[4].metric("Included angle", f"{fmt(design.included_deg, 0)}°",
            delta=f"α {fmt(design.alpha, 1)}°", delta_color="off", border=True)

if design.warnings:
    with st.container(border=True):
        for i, issue in enumerate(design.warnings):
            st.warning(issue, icon="⚠️")
            if issue.fixes:
                cols = st.columns(len(issue.fixes) + 1)
                for j, (label, fix) in enumerate(issue.fixes.items()):
                    cols[j].button(f"Fix: {label}", key=f"fix_{i}_{j}", on_click=apply_fix,
                                   args=(fix,), width="stretch")
else:
    st.success("Design meets the target and fits the sensor.", icon="✅")

trace_tab, quality_tab, detector_tab, budget_tab, values_tab, learn_tab, export_tab = st.tabs(
    ["Ray trace", "Image quality", "Detector", "Light budget", "Design values", "How it works",
     "Share & export"])

span_wl = np.linspace(spec.wl_min, spec.wl_max, 121)
budget = parts.light_budget(spec, design, span_wl)


def line_weights(lines):
    """Relative line strength on the sensor: catalogue throughput where known, else the blaze model."""
    if not (budget["optics"] is not None or budget["sensor"] is not None):
        return blaze_efficiency(lines, design.blaze_nm, spec.m)
    b = parts.light_budget(spec, design, np.asarray(lines, dtype=float))
    w = np.ones(len(lines))
    for key in ("optics", "sensor"):
        if b[key] is not None:
            w = w * b[key]
    if b["grating"] is None:                     # generic grating: still weight by its blaze
        w = w * blaze_efficiency(lines, design.blaze_nm, spec.m)
    return w

with trace_tab:
    show_stray = st.toggle("Show stray orders (0 and 2)", value=True)
    if design.ok:
        st.plotly_chart(ray_figure(spec, design, extra_orders=(0, 2) if show_stray else (),
                                   exact=exact),
                        width="stretch", config={"scrollZoom": True})
        st.caption("Scroll to zoom, drag to pan, double-click to reset. Hover a ray for its "
                   "wavelength and order; click a legend entry to hide an order.")
    else:
        st.error("No valid geometry for this grating — nothing to trace.")

with quality_tab:
    if not design.ok:
        st.error("No valid geometry for this grating — nothing to trace.")
    else:
        # One 3-D spot trace (slit centre, 127-ray hexapolar pupil) drives this whole tab.
        wls = np.linspace(spec.wl_min, spec.wl_max, 25)
        spots = spot_analysis(spec, design, wls, exact=exact)
        curve = resolution_across(spec, design, wls, [s["aberration_nm"] for s in spots])
        best, worst = int(np.nanargmin(curve["total"])), int(np.nanargmax(curve["total"]))
        q = st.columns(5)
        q[0].metric("Plate scale", f"{np.nanmin(curve['rld']):.1f}–{np.nanmax(curve['rld']):.1f}",
                    delta="nm/mm, local", delta_color="off", border=True)
        q[1].metric("Spectrum on sensor", f"{design.spectrum_mm:.2f} mm",
                    delta=f"{design.spectrum_mm / spec.sensor_mm:.0%} of {spec.sensor_mm:.2f} mm",
                    delta_color="off", border=True)
        q[2].metric("Best Δλ", f"{curve['total'][best]:.2f} nm", delta=f"@ {wls[best]:.0f} nm",
                    delta_color="off", border=True)
        q[3].metric("Worst Δλ", f"{curve['total'][worst]:.2f} nm", delta=f"@ {wls[worst]:.0f} nm",
                    delta_color="off", border=True)
        q[4].metric("Airy radius", f"{spots[0]['airy']:.1f}–{spots[-1]['airy']:.1f} µm",
                    delta="diffraction floor", delta_color="off", border=True)

        st.markdown("#### Where each wavelength lands")
        st.plotly_chart(sensor_strip_figure(spots[::4], spec.sensor_mm, spec.n_pixels), width="stretch")

        st.markdown("#### Spectral resolution across the span")
        st.plotly_chart(resolution_figure(curve, spec.resolution), width="stretch")
        note = ""
        if exact:
            gap = np.nanmax(curve["aberration"]) / np.nanmax(design.aberration_nm) - 1
            note = (f" The aberration term here comes from the whole round pupil, {gap:+.0%} against the "
                    f"in-plane ray fan behind the headline resolution: the fan over-weights the "
                    f"pupil edge, and it misses the skew rays, which add blur along the dispersion.")
        st.caption("Δλ (FWHM) at each wavelength = slit image ⊕ grating limit ⊕ aberration blur "
                   "(2.355·RMSx divided by the local dispersion). The slit term is the same in nm "
                   "everywhere: the slit image and the dispersion both grow with 1/cos β." + note)

        st.markdown("#### RMS spot size vs wavelength")
        st.plotly_chart(rms_figure(spots, spec.pixel_um), width="stretch")
        st.caption("Only the blur along the dispersion axis (RMSx) costs resolution; RMSy, along "
                   "the slit, only costs light on a short sensor (show it from the legend).")

        st.markdown("#### Spot diagrams")
        shown = spots[::4]
        st.plotly_chart(spot_figure(shown, spec.pixel_um, curve["total"][::4]), width="stretch")
        st.caption(f"Slit-centre point, {shown[0]['n_rays']} hexapolar pupil rays per wavelength, "
                   f"traced in 3-D and plotted relative to the spot centroid, all on one scale. "
                   f"Horizontal = dispersion, vertical = along the slit. Dashed ring = RMS radius, "
                   f"white dot = Airy disk (1.22·λ·f/#), grey square = one {spec.pixel_um:g} µm "
                   f"pixel. Δλ is the FWHM resolution element at that wavelength. Geometric "
                   f"trace: the Airy disk is computed, not propagated.")

with detector_tab:
    source = st.segmented_control("Light source", ["Hg–Ar lamp", "Custom lines"],
                                  default="Hg–Ar lamp", key="source")
    if source == "Custom lines":
        text = st.text_input("Emission lines (nm, comma-separated)", "589.0, 589.6",
                             help="Try the sodium D doublet (589.0, 589.6) or any pair "
                                  "closer than your resolution.")
        try:
            lines = [float(v) for v in text.replace(";", ",").split(",") if v.strip()]
        except ValueError:
            st.error("Enter numbers separated by commas.")
            lines = []
    else:
        lines = [l for l in HG_AR_LINES if spec.wl_min <= l <= spec.wl_max]
    if not design.ok:
        st.error("No valid geometry for this grating — nothing to simulate.")
    elif lines:
        # Lamp lines taken as equally bright; the optics and sensor weight them.
        wl_pix, signal = detector_signal(spec, design, lines, line_weights(lines))
        st.plotly_chart(detector_figure(wl_pix, signal, lines,
                                        (spec.wl_min, spec.wl_max)), width="stretch")
        st.caption(f"{spec.n_pixels} pixels of {spec.pixel_um:g} µm. Each line is blurred to the "
                   f"design resolution ({resolution:.3f} nm FWHM) and scaled by the grating "
                   f"efficiency below; dotted lines mark the true wavelengths. Drag to zoom "
                   f"in on a pair, double-click to reset.")
        close = sorted(lines)
        pairs = [(a, b) for a, b in zip(close, close[1:]) if b - a < 3 * design.resolution]
        for a, b in pairs:
            dip = line_dip(wl_pix, signal, a, b)
            if np.isnan(dip):
                st.info(f"{a:g} / {b:g} nm: not both on the sensor.")
            elif dip <= 0.81:
                st.success(f"{a:g} / {b:g} nm ({b - a:.2f} nm apart): **resolved**, signal dips "
                           f"to {dip:.0%} between them.", icon="✅")
            else:
                st.warning(f"{a:g} / {b:g} nm ({b - a:.2f} nm apart): **not resolved**"
                           + (f", dip only to {dip:.0%}" if dip < 1 else ", seen as one peak")
                           + " (Rayleigh needs ≤ 81 %).", icon="⚠️")
    else:
        st.info("No lines inside the span.")

    st.markdown("#### Grating efficiency")
    st.plotly_chart(efficiency_figure(spec.wl_min, spec.wl_max, design.blaze_nm, spec.m),
                    width="stretch")
    eta = blaze_efficiency([spec.wl_min, spec.wl_max], design.blaze_nm, spec.m)
    st.caption(f"Blaze {design.blaze_nm:.0f} nm ({design.blaze_angle:.1f}° facets). Relative "
               f"efficiency {eta[0]:.0%} at {spec.wl_min:g} nm and {eta[1]:.0%} at "
               f"{spec.wl_max:g} nm. Order 2 peaks at half the blaze wavelength, so short "
               f"wavelengths in order 2 are what an order-sorting filter has to block. "
               f"Scalar model: real gratings differ with polarisation.")

with values_tab:
    rows = [
        ("Resolution", "Achieved", fmt(resolution, 3), "nm"),
        ("Resolution", "Slit / pixel limit", fmt(design.resolution_image, 3), "nm"),
        ("Resolution", "Grating limit", fmt(design.resolution_grating, 3), "nm"),
        ("Grating", "Grooves", f"{G}", "lines/mm"),
        ("Grating", "Blaze wavelength", fmt(design.blaze_nm, 0), "nm"),
        ("Grating", "Blaze angle", fmt(design.blaze_angle, 2), "°"),
        ("Angles", "Included α − β", fmt(design.included_deg, 1), "°"),
        ("Angles", "Incidence α", fmt(design.alpha, 2), "°"),
        ("Angles", f"β at {spec.wl_min:g} nm", fmt(design.beta_min, 2), "°"),
        ("Angles", f"β at {spec.wl_max:g} nm", fmt(design.beta_max, 2), "°"),
        ("Optics", "Layout", kind, ""),
        ("Optics", "Slit width" + (" (manual)" if spec.slit_um else ""), fmt(design.slit_um, 1), "µm"),
        ("Optics", "Slit image on the sensor", fmt(image_px, 1), "px"),
        ("Optics", "Beam diameter (f1 f/number)", f"{spec.beam_mm:g} (f/{spec.f1 / spec.beam_mm:.1f})", "mm"),
        ("Optics", "Reciprocal linear dispersion", fmt(design.rld, 2), "nm/mm"),
        ("Optics", "Spectrum length", fmt(design.spectrum_mm, 2), "mm"),
        ("Optics", "Sensor length", fmt(spec.sensor_mm, 2), "mm"),
    ]
    if spec.stop_mm:
        rows.append(("Optics", "Aperture stop", f"{spec.stop_mm:g}", "mm"))
    if not spec.czerny_turner:
        if spec.flattened:
            rows.append(("Optics", f"Camera EFL with the f = {spec.flattener_f:g} mm flattener",
                         fmt(spec.camera_efl, 2), "mm"))
        rows.append(("Optics", "Sensor tilt" + (" (set)" if spec.sensor_tilt_deg is not None else " (fitted)"),
                     fmt(sensor_tilt(spec, design), 2), "°"))
    if spec.czerny_turner:
        rows += [("Optics", "M1 off-axis angle", fmt(design.fold1, 1), "°"),
                 ("Optics", "M2 off-axis angle (detector tilt)", fmt(design.fold2, 1), "°")]
    if exact:
        rows.insert(3, ("Resolution", "Aberration blur (real optics)",
                        f"{min(design.aberration_nm):.3f} – {max(design.aberration_nm):.3f}", "nm"))
    st.dataframe([dict(zip(["Group", "Quantity", "Value", "Unit"], r)) for r in rows],
                 hide_index=True, width="stretch")

    bom = []
    roles = [("Fibre", "fibers", spec.fiber), ("Slit", "slits", spec.slit_part)]
    if spec.lenses_used:
        roles += [("F1, collimating lens", "lenses", spec.lens1), ("F2, focusing lens", "lenses", spec.lens2)]
    if spec.mirrors_used:
        roles += [("M1, collimating mirror", "mirrors", spec.mirror1), ("M2, focusing mirror", "mirrors", spec.mirror2)]
    if spec.grating_used:
        roles += [("Grating", "gratings", spec.grating_part)]
    roles += [("Sensor", "sensors", spec.sensor)]
    for role, kind, part_id in roles:
        if part_id:
            p = parts.part(kind, part_id)
            bom.append({"Role": role, "Part": part_id, "Vendor": p["vendor"], "Description": p["name"],
                        "Link": p["url"]})
    if bom:
        st.markdown("#### Parts")
        st.dataframe(bom, hide_index=True, width="stretch",
                     column_config={"Link": st.column_config.LinkColumn("Link", display_text="datasheet / shop")})
        st.caption(f"From the vendors' Zemax files, data files, product pages and datasheets, retrieved "
                   f"{parts.catalog()['retrieved']}; Thorlabs grating and sensor curves digitised from "
                   f"their plots. Glass indices: Schott / Ohara Sellmeier data.")

with budget_tab:
    if not design.ok:
        st.error("No valid geometry for this grating — nothing to budget.")
    else:
        b = budget
        known = [k for k in ("collimator", "grating", "focuser", "sensor") if b[k] is not None]
        if not known:
            st.info("Pick catalogue parts (lenses or mirrors, grating, sensor, fibre or slit) to see "
                    "where the light goes. Ideal parts are lossless here.")
        else:
            total = b["geometric"] * (b["optics"] if b["optics"] is not None else np.ones_like(span_wl))
            if b["sensor"] is not None and b["sensor_absolute"]:
                total = total * b["sensor"]
            q = st.columns(3)
            q[0].metric("Optics throughput (span centre)",
                        f"{np.interp(spec.wl_center, span_wl, b['optics']):.0%}" if b["optics"] is not None else "—",
                        delta="lenses/mirrors × grating", delta_color="off", border=True)
            q[1].metric("Geometric factor", f"{b['geometric']:.0%}", delta="fibre, slit, apertures, pixels",
                        delta_color="off", border=True)
            q[2].metric("Detected per photon in" if b["sensor_absolute"] else "Reaches the pixels",
                        f"{np.interp(spec.wl_center, span_wl, total):.1%}",
                        delta=f"at {spec.wl_center:g} nm" + ("" if b["sensor_absolute"] or b["sensor"] is None
                                                             else " (sensor response is relative)"),
                        delta_color="off", border=True)
            st.plotly_chart(budget_figure(span_wl, b, total), width="stretch")
            if b["geometry"]:
                st.dataframe([{"Factor": k, "Fraction": f"{v:.1%}"} for k, v in b["geometry"].items()],
                             hide_index=True)
            notes = []
            if spec.grating_used:
                g = parts.part("gratings", spec.grating_part)
                notes.append("grating efficiency " + ("digitised from the Thorlabs plot (Littrow, average "
                             "polarisation), shifted for the included angle" if g["efficiency"] else
                             "modelled, scaled to the published peak"))
            if b["sensor"] is not None:
                notes.append("sensor " + ("quantum efficiency from the datasheet A/W curve" if b["sensor_absolute"]
                             else "relative response (no absolute QE published)"))
            notes.append("ideal parts and anything not listed count as lossless; lens glass absorption and "
                         "cemented interfaces are neglected")
            text = "; ".join(notes)
            st.caption(text[0].upper() + text[1:] + ".")

with learn_tab:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### How a spectrometer works")
        st.image("img/optics_work.gif")
        st.markdown(
            "Light enters through a narrow **slit**. The first lens or mirror (**f1**) makes "
            "the beam parallel, the **grating** sends each wavelength off at a slightly "
            "different angle, and the second lens or mirror (**f2**) focuses each angle to a "
            "different spot on the **sensor**.")
        st.markdown("#### Resolution and span")
        st.image("img/resolution_and_span_2.png")
        st.markdown(
            "Resolution is set by how wide the slit's image is on the sensor (aimed at a few "
            "pixels) divided by how far apart neighbouring wavelengths land (the dispersion). "
            "More lines per mm or a longer f2 spreads wavelengths further: finer resolution, "
            "but a longer spectrum that has to fit on the sensor.")
    with c2:
        st.markdown("#### Blazed gratings")
        st.image("img/Blazed_grating.png")
        st.markdown(
            "A blazed grating's sawtooth grooves are tilted at the blaze angle θB. Efficiency "
            "peaks at the blaze wavelength and stays useful from about 0.67·λB to 1.8·λB "
            "in first order, so the blaze wavelength is chosen to centre the span in that window.")
        st.markdown("#### Order overlap")
        st.image("img/order_overlap.png")
        st.markdown(
            "Light at λ in second order leaves the grating at the same angle as 2λ in first "
            "order. If the span reaches past twice its start, both land on the same pixels; "
            "a long-pass (order-sorting) filter blocks the short wavelengths there.")

with export_tab:
    st.markdown("**Share:** the page address already contains this design — copy it from "
                "the browser's address bar.")
    payload = {"spec": asdict(spec),
               "design": {k: v for k, v in asdict(design).items() if k != "warnings"},
               "warnings": [str(w) for w in design.warnings]}
    st.download_button("Download design (JSON)", json.dumps(payload, indent=2, default=float),
                       file_name="spectrometer-design.json", mime="application/json")
    st.json(payload, expanded=False)
