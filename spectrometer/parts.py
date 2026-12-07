"""
Off-the-shelf parts: lenses (Thorlabs, Edmund Optics) with their real
prescriptions, glass dispersion, and linear sensors. Data in data/parts.json,
each entry with its vendor link and source (Zemax file or datasheet).
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .tracer import RealLens

DATA = Path(__file__).with_name("data") / "parts.json"


@lru_cache(maxsize=1)
def catalog():
    data = json.loads(DATA.read_text())
    data["lens_by_id"] = {l["id"]: l for l in data["lenses"]}
    data["sensor_by_id"] = {s["id"]: s for s in data["sensors"]}
    return data


def lens(part_id):
    return catalog()["lens_by_id"][part_id]


def sensor(part_id):
    return catalog()["sensor_by_id"][part_id]


def index(glass, wl_um):
    """Refractive index (Sellmeier: n² − 1 = Σ B·λ² / (λ² − C), λ in µm); air (None) = 1."""
    wl_um = np.asarray(wl_um, dtype=float)
    if glass is None:
        return np.ones_like(wl_um)
    B1, C1, B2, C2, B3, C3 = catalog()["glasses"][glass]["sellmeier"]
    w2 = wl_um ** 2
    return np.sqrt(1 + B1 * w2 / (w2 - C1) + B2 * w2 / (w2 - C2) + B3 * w2 / (w2 - C3))


def _sequence(part_id, reverse, scale=1.0):
    """[(R, thickness to the next surface, glass after it, semi)] in travel order,
    every length × `scale` (a prescription scaled to another focal length, same glasses)."""
    s = [{**x, "R": None if x["R"] is None else x["R"] * scale, "t": x["t"] * scale,
          "semi": x["semi"] * scale} for x in lens(part_id)["surfaces"]]
    seq = [(x["R"], x["t"], x["glass"], x["semi"]) for x in s]
    if not reverse:
        return seq
    # Flipped: the last surface comes first with its radius negated; each gap
    # keeps its glass, and the medium after a surface is the one before it originally.
    out = []
    for i in range(len(s) - 1, -1, -1):
        R = None if s[i]["R"] is None else -s[i]["R"]
        before = s[i - 1] if i > 0 else None
        out.append((R, before["t"] if before else 0.0, before["glass"] if before else None, s[i]["semi"]))
    return out


def paraxial(part_id, wl_nm, reverse=False, scale=1.0):
    """
    (EFL, front focal distance before the first vertex, back focal distance
    after the last vertex, total glass length), mm, at wl_nm.
    """
    seq = _sequence(part_id, reverse, scale)
    M = np.eye(2)
    n1 = 1.0
    for k, (R, t, glass, _) in enumerate(seq):
        n2 = float(index(glass, wl_nm * 1e-3))
        power = 0.0 if R is None else (n2 - n1) / R
        M = np.array([[1, 0], [-power, 1]]) @ M
        if k < len(seq) - 1:
            M = np.array([[1, t / n2], [0, 1]]) @ M
        n1 = n2
    (A, _), (C, D) = M
    length = sum(t for _, t, _, _ in seq[:-1])
    return -1 / C, -D / C, -A / C, length


def efl(part_id, wl_nm, scale=1.0):
    return paraxial(part_id, wl_nm, scale=scale)[0]


def make_lens(part_id, pos, theta, f, aperture, role, wl_nm, name="", scale=1.0):
    """
    A RealLens standing in for an ideal lens of focal length f at `pos`:
    role "collimator" puts its front focal point (at wl_nm) where the ideal
    lens has it (local x = −f), so the slit stays in place; "camera" puts its
    back focal point at +f, where the sensor goes. The collimator is turned
    round (flatter side to the slit), as catalogue lenses are designed for a
    collimated beam on their first surface.
    """
    reverse = role == "collimator"
    seq = _sequence(part_id, reverse, scale)
    lens_f, ffd, bfd, length = paraxial(part_id, wl_nm, reverse, scale)
    x = -f + ffd if role == "collimator" else f - bfd - length
    surfaces = []
    for R, t, glass, semi in seq:
        surfaces.append((x, R, semi, lambda w, g=glass: index(g, w)))
        x += t
    return RealLens(surfaces, lens_f, aperture, pos, theta, name=name or part_id)


FLATTENER_GLASS, FLATTENER_T = "N-BK7", 2.5      # mm, centre thickness


def flattener_prescription(f, wl_nm):
    """(R of the curved face, thickness, index) of a plano-cylindrical field flattener of
    focal length f: curved face toward F2, plano face toward the sensor."""
    n = float(index(FLATTENER_GLASS, wl_nm * 1e-3))
    return (n - 1) * f, FLATTENER_T, n


def make_flattener(f, x_front, semi, pos, theta, wl_nm):
    """The flattener as a cylindrical RealLens in F2's local frame, curved face at x_front."""
    R, t, _ = flattener_prescription(f, wl_nm)
    surfaces = [(x_front, R, semi, lambda w: index(FLATTENER_GLASS, w)),
                (x_front + t, None, semi, lambda w: index(None, w))]
    return RealLens(surfaces, f, 2 * semi, pos, theta, name=f"Flattener f = {f:g}", cylinder=True)


def lens_options():
    """Catalogue lens ids, by vendor then focal length."""
    return [l["id"] for l in sorted(catalog()["lenses"], key=lambda l: (l["vendor"], l["kind"], l["f_nominal"]))]


def nearest_lens(part_id, f_max):
    """Longest lens of the same vendor and kind with nominal f ≤ f_max, or None."""
    me = lens(part_id)
    same = [l for l in catalog()["lenses"] if l["vendor"] == me["vendor"] and l["kind"] == me["kind"]
            and l["f_nominal"] <= f_max]
    return max(same, key=lambda l: l["f_nominal"])["id"] if same else None


# ── gratings, mirrors, slits, fibres, coatings, sensor response ───────────────

def part(kind, part_id):
    """Catalogue entry by kind ("gratings", "mirrors", "slits", "fibers", "sensors", "lenses")."""
    return next(p for p in catalog()[kind] if p["id"] == part_id)


def ids(kind, **match):
    return [p["id"] for p in catalog()[kind] if all(p.get(k) == v for k, v in match.items())]


def curve_at(curve, wl_nm):
    """Tabulated curve at wl_nm; the end values hold outside the measured range."""
    return np.interp(np.asarray(wl_nm, dtype=float), curve["wl_nm"], curve["value"])


def coating_reflectance(coating_id, wl_nm):
    return curve_at(catalog()["coatings"][coating_id], wl_nm)


def lens_transmission(part_id, wl_nm):
    """Two air–glass surfaces with the lens's AR coating (cemented interfaces and glass absorption
    neglected); None when the catalogue has no curve for its coating."""
    coating = lens(part_id).get("coating")
    return None if coating is None else (1 - coating_reflectance(coating, wl_nm)) ** 2


def mirror_reflectance(part_id, wl_nm):
    return coating_reflectance(part("mirrors", part_id)["coating"], wl_nm)


def grating_efficiency(part_id, wl_nm, included_deg=0.0, m=1):
    """
    Absolute first-order efficiency of a catalogue grating. Measured (Littrow,
    average polarisation) curves are shifted for the included angle 2K: the
    blaze condition λB = 2·sin θB·cos K / (m·G) moves the peak to λ_Littrow·cos K,
    so η(λ) ≈ η_Littrow(λ / cos K). Parts without a curve: the scalar model
    scaled to the published peak efficiency. Order ≠ 1: the scalar model.
    """
    from .optics import blaze_efficiency
    g = part("gratings", part_id)
    cos_k = np.cos(np.radians(included_deg) / 2) if g["type"] == "reflective" else 1.0
    wl = np.asarray(wl_nm, dtype=float)
    if g["efficiency"] is not None and m == 1:
        return curve_at(g["efficiency"], wl / cos_k)
    peak = g.get("peak_efficiency") or max(g["efficiency"]["value"])
    return peak * blaze_efficiency(wl, g["blaze_nm"] * cos_k, m)


def sensor_qe(part_id, wl_nm):
    """(response, absolute?) — quantum efficiency when the datasheet gives A/W, else relative response."""
    r = part("sensors", part_id)["response"]
    v = curve_at(r, wl_nm)
    if r["kind"] == "A/W":
        return v * 1239.84 / np.asarray(wl_nm, dtype=float), True
    return v, False


def disc_through_slit(core_um, width_um, height_um, n=2001):
    """Fraction of a uniformly lit round fibre core that passes a centred slit width × height."""
    r = core_um / 2
    x = np.linspace(-min(width_um / 2, r), min(width_um / 2, r), n)
    chord = np.minimum(np.sqrt(np.maximum(r ** 2 - x ** 2, 0)), height_um / 2)   # half-height inside both
    return float(np.trapezoid(2 * chord, x) / (np.pi * r ** 2))


def light_budget(spec, design, wl_nm):
    """
    Where the light goes, per wavelength and overall. Spectral terms (arrays):
    collimator, grating and focuser transmission/reflectance/efficiency (catalogue
    data, else None = not modelled), sensor response (QE, or relative), and
    `optics`, their product. Geometric factors (scalars, 0–1): fibre light the
    slit passes, fibre cone the collimator catches, beam the grating catches,
    and slit-image height the pixels catch.
    """
    wl = np.asarray(wl_nm, dtype=float)
    terms, notes = {}, {}

    def element(lens_id, mirror_id):
        if spec.lenses_used and lens_id:
            return lens_transmission(lens_id, wl)
        if spec.mirrors_used and mirror_id:
            return mirror_reflectance(mirror_id, wl)
        return None

    terms["collimator"] = element(spec.lens1, spec.mirror1)
    terms["grating"] = (grating_efficiency(spec.grating_part, wl, design.included_deg, spec.m)
                        if spec.grating_used else None)
    terms["focuser"] = element(spec.lens2, spec.mirror2)
    known = [v for v in terms.values() if v is not None]
    terms["optics"] = np.prod(known, axis=0) if known else None
    qe, absolute = sensor_qe(spec.sensor, wl) if spec.sensor else (None, False)
    terms["sensor"], terms["sensor_absolute"] = qe, absolute

    geometry = {}
    if spec.fiber:
        fiber = part("fibers", spec.fiber)
        if spec.slit_part:
            slit = part("slits", spec.slit_part)
            geometry["slit passes of the fibre core"] = disc_through_slit(
                fiber["core_um"], slit["width_um"], slit["height_mm"] * 1e3)
        if spec.fiber_cone_mm > spec.beam_mm:          # collimator clear aperture or the stop
            geometry["collimator catches of the fibre cone"] = (spec.beam_mm / spec.fiber_cone_mm) ** 2
    footprint = spec.beam_mm / np.cos(np.radians(design.alpha))
    geometry["grating catches of the beam"] = float(min(1.0, spec.grating_mm / footprint))
    if spec.pixel_height_um:
        source_mm = (min(part("fibers", spec.fiber)["core_um"] * 1e-3,
                         part("slits", spec.slit_part)["height_mm"] if spec.slit_part else np.inf)
                     if spec.fiber else part("slits", spec.slit_part)["height_mm"] if spec.slit_part else None)
        if source_mm:
            image_mm = source_mm * spec.f2 / spec.f1
            geometry["pixels catch of the slit-image height"] = float(min(1.0, spec.pixel_height_um * 1e-3 / image_mm))
    terms["geometry"] = geometry
    terms["geometric"] = float(np.prod(list(geometry.values()))) if geometry else 1.0
    return terms
