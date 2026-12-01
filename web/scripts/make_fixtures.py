"""
Reference outputs from the Python core (spectrometer/) for the TypeScript port.

Run from the repo root:  python web/scripts/make_fixtures.py
Writes web/src/physics/fixtures.json; the Vitest suite checks the TS physics against it.
NaN is written as null (JSON has no NaN); floats are rounded to 12 significant digits.
"""

import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spectrometer import parts  # noqa: E402
from spectrometer.layout import trace, sensor_hits, spot_analysis  # noqa: E402
from spectrometer.optics import (  # noqa: E402
    HG_AR_LINES, Spec, analyze, detector_signal, line_dip, recommend_groove_density, resolution_across,
)

BASE = dict(wl_min=400, wl_max=700, resolution=1.0, pixel_um=5.0, n_pixels=2048, f1=50, f2=50)
CASES = [  # (name, spec overrides, G or None = recommended)
    ("defaults", {}, None),
    ("reflective", dict(transmissive=False), None),
    ("reflective exact", dict(transmissive=False, exact_mirrors=True), None),
    ("reflective exact, loose target", dict(transmissive=False, exact_mirrors=True, resolution=2.0), 300),
    ("overflow 4f", dict(f1=150, f2=150), 300),
    ("overflow CT", dict(f1=150, f2=150, transmissive=False), 300),
    ("too few pixels", dict(resolution=0.1, n_pixels=512), 600),
    ("target missed", dict(resolution=0.3), 300),
    ("order overlap", dict(wl_min=400, wl_max=900), 300),
    ("mirrors collide", dict(transmissive=False, included_deg=10), 300),
    ("off-span blaze", dict(blaze_nm=300), 300),
    ("grazing", dict(transmissive=False, included_deg=77), 2400),
    ("manual angle 4f", dict(included_deg=25, beam_mm=2.0), 600),
    ("NIR CT", dict(wl_min=900, wl_max=1700, resolution=5, pixel_um=25, n_pixels=512,
                    f1=100, f2=100, transmissive=False), None),
    ("slit 5 um (pixel-limited)", dict(slit_um=5.0), 300),
    ("slit 60 um (too wide)", dict(slit_um=60.0), 300),
    ("lens layout, ideal", dict(transmissive=False, lenses=True), None),
    ("4f real lenses", dict(lens1="AC254-050-A", lens2="EO-49-360", beam_mm=10), 300),
    ("lens layout, real parts", dict(wl_min=450, wl_max=750, resolution=1.5, f2=100, beam_mm=12, transmissive=False,
                                     lenses=True, lens1="EO-49-356", lens2="EO-49-360", grating_part="GR25-0305",
                                     sensor="S15796-2048", slit_part="S20R"), None),
    ("CT parts and fibre", dict(wl_min=500, wl_max=800, resolution=1.5, transmissive=False, exact_mirrors=True,
                                mirror1="CM254-100-P01", mirror2="CM254-100-P01", grating_part="GR25-0605",
                                sensor="S15796-2048", fiber="M15L01", slit_part="S50R"), None),
    ("transmission grating part", dict(lens1="EO-49-356", lens2="EO-49-362", grating_part="GT25-03",
                                       sensor="TCD1304DG", fiber="M14L01"), None),
    ("CT stock mirrors overflow", dict(transmissive=False, mirror1="CM254-150-P01", mirror2="CM254-150-P01",
                                       grating_part="EO-43-743"), None),
]


def clean(x):
    """numpy → plain JSON values; NaN → None."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        # 12 significant digits (and tiny values as 0): the last bits of libm/BLAS
        # results differ between machines, and CI regenerates and diffs this file.
        if math.isnan(x):
            return None
        return 0.0 if abs(x) < 1e-12 else float(f"{x:.12g}")
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def case(name, overrides, G):
    spec = Spec(**{**BASE, **overrides})
    recommended = recommend_groove_density(spec).G
    G = G or recommended
    d = analyze(spec, G)
    lines = [l for l in HG_AR_LINES if spec.wl_min <= l <= spec.wl_max] or [spec.wl_center]
    wl_pix, signal = detector_signal(spec, d, lines)
    wls = list(np.linspace(spec.wl_min, spec.wl_max, 5))
    traced = {}
    if d.ok:
        for exact in ([False, True] if spec.czerny_turner else [False]):
            comps, bundles = trace(spec, d, wls, exact=exact)
            hits = sensor_hits(comps, bundles).reshape(len(wls), -1)
            traced["exact" if exact else "ideal"] = {
                "mean": [float(np.nanmean(h)) if np.isfinite(h).any() else None for h in hits],
                "sensor_pos": list(comps[-1].pos), "sensor_theta": float(comps[-1].theta),
            }
    design = {k: v for k, v in asdict(d).items() if k != "warnings"}
    extra = {}
    if d.ok:
        exact = bool(d.aberration_wl)
        across = resolution_across(spec, d, wls)
        extra["across"] = {k: list(across[k]) for k in ("slit", "grating", "aberration", "total", "rld")}
        mids = [spec.wl_min, spec.wl_center, spec.wl_max]
        extra["spots"] = {"wavelengths": mids, "exact": exact, "items": [
            {k: v for k, v in sp.items() if k not in ("dx_um", "dz_um")} for sp in spot_analysis(spec, d, mids, exact=exact)]}
        # A point 1 mm up the slit, traced past the pixel row's height, and clipped by it.
        extra["field"] = {"field_mm": 1.0, "items": [
            {k: v for k, v in sp.items() if k not in ("dx_um", "dz_um")}
            for sp in spot_analysis(spec, d, mids, exact=exact, field_mm=1.0, clip_height=False)],
            "clipped_n": [sp["n"] for sp in spot_analysis(spec, d, mids, exact=exact, field_mm=1.0)]}
        b = parts.light_budget(spec, d, np.array(mids))
        extra["budget"] = {k: (list(v) if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    return {
        "name": name, "spec": asdict(spec), "G": G, "recommended": recommended,
        "design": design,
        "warnings": [{"text": str(w), "field": w.field, "fixes": w.fixes} for w in d.warnings],
        "detector": {"lines": lines, "step": 64, "wl_pix": list(wl_pix[::64]), "signal": list(signal[::64]),
                     "dip_577": line_dip(wl_pix, signal, 576.96, 579.07)},
        "trace": {"wavelengths": wls, **traced},
        **extra,
    }


paraxial = {pid: {"forward": list(parts.paraxial(pid, 587.6)), "reverse": list(parts.paraxial(pid, 587.6, reverse=True))}
            for pid in parts.lens_options()}
out = ROOT / "web" / "src" / "physics" / "fixtures.json"
out.write_text(json.dumps(clean({"cases": [case(*c) for c in CASES], "paraxial": paraxial,
                                 "lens_options": parts.lens_options()}),
                          indent=1, ensure_ascii=False, allow_nan=False))
print(f"wrote {len(CASES)} cases to {out.relative_to(ROOT)}")
