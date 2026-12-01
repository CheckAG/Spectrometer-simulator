"""Layouts traced end to end, checked against the analytic design (optics.py)."""

import numpy as np
import pytest

from spectrometer.layout import trace, sensor_hits, aberration_blur
from spectrometer.optics import Spec, analyze, sensor_position, detector_signal, line_dip
from spectrometer.plot import ray_figure

def _spec(**kw):
    base = dict(wl_min=400, wl_max=700, resolution=1.0, pixel_um=5.0, n_pixels=2048,
                f1=50, f2=50)
    return Spec(**{**base, **kw})


@pytest.mark.parametrize("transmissive,included", [(True, 0), (True, 20), (False, 40), (False, 60)])
@pytest.mark.parametrize("G", [300, 600])
def test_traced_spectrum_matches_analytic(transmissive, included, G):
    spec = _spec(included_deg=included, transmissive=transmissive, n_pixels=4096)
    design = analyze(spec, G)
    assert design.spectrum_mm <= spec.sensor_mm
    components, bundles = trace(spec, design, [spec.wl_min, spec.wl_max])
    y = sensor_hits(components, bundles).reshape(2, -1)
    assert not np.isnan(y).any()                       # every ray lands on the sensor
    assert np.isclose(abs(y[1].mean() - y[0].mean()), design.spectrum_mm, rtol=1e-4)
    # Slit image spans `sampling` pixels (ideal optics: no aberration blur).
    assert np.allclose(np.ptp(y, axis=1), spec.sampling * spec.pixel_um * 1e-3, rtol=0.15)


@pytest.mark.parametrize("transmissive,included", [(True, 0), (False, 40)])
def test_second_order_overlaps_first_order_at_double_wavelength(transmissive, included):
    spec = _spec(wl_min=400, wl_max=900, included_deg=included, transmissive=transmissive)
    design = analyze(spec, 300)
    c, first = trace(spec, design, [800])
    _, second = trace(spec, design, [400], m=2)
    assert np.isclose(np.nanmean(sensor_hits(c, first)), np.nanmean(sensor_hits(c, second)))


# ── plot ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("transmissive", [True, False])
def test_ray_figure_has_every_order_and_element(transmissive):
    spec = _spec(wl_min=400, wl_max=900, transmissive=transmissive)
    fig = ray_figure(spec, analyze(spec, 300))
    legend = {t.name for t in fig.data if t.showlegend is not False}
    assert {n.split()[2] for n in legend} == {"0", "1", "2"}      # "m = k ..."
    labels = {a.text for a in fig.layout.annotations}
    names = {"<b>F1</b>", "<b>F2</b>"} if transmissive else {"<b>M1</b>", "<b>M2</b>"}
    assert names | {"<b>Grating</b>", "<b>Sensor</b>"} <= labels


@pytest.mark.parametrize("transmissive,angle", [(True, 0.0), (False, 40.0)])
def test_sensor_position_matches_trace(transmissive, angle):
    """Analytic wavelength → detector mapping agrees with where traced rays land."""
    spec = _spec(transmissive=transmissive, included_deg=angle)
    design = analyze(spec, 300)
    wls = np.array([400.0, 480.0, 550.0, 620.0, 700.0])
    components, bundles = trace(spec, design, wls)
    hits = np.nanmean(sensor_hits(components, bundles).reshape(len(wls), -1), axis=1)
    x = sensor_position(spec, design, wls)
    assert abs(x[2]) < 1e-9                        # centre wavelength at the sensor centre
    assert np.allclose(np.abs(hits - hits[2]), np.abs(x), atol=1e-3)


def test_detector_signal_peaks_and_doublet():
    spec = _spec()
    design = analyze(spec, 300)                    # resolution ≈ 1 nm
    wl, sig = detector_signal(spec, design, [450.0, 650.0])
    for line in (450.0, 650.0):
        near = np.abs(wl - line) < 5
        assert abs(wl[near][np.argmax(sig[near])] - line) < design.rld * spec.pixel_um * 1e-3
    split = lambda sep: line_dip(*detector_signal(spec, design, [577, 577 + sep]), 577, 577 + sep)
    assert split(2 * design.resolution) < 0.81 < split(0.6 * design.resolution)
    assert np.isnan(line_dip(wl, sig, 100, 110))     # off the sensor



def test_aberration_blur_scales_with_beam_and_vanishes_for_lenses():
    blur = lambda **kw: aberration_blur(_spec(**kw), analyze(_spec(**kw), 300))[1]
    assert not blur(transmissive=True).any()                # ideal lenses: no aberration
    wide, narrow = blur(transmissive=False), blur(transmissive=False, beam_mm=6.35)
    assert np.all(narrow < wide / 5)                         # coma ∝ y², spherical ∝ y³
    slow = blur(transmissive=False, beam_mm=6.35, f1=200, f2=200, n_pixels=4096)
    assert np.all(slow < 0.1)                                # slow, barely folded: near ideal


# ── reflective grating with lenses, slit width, resolution across the span, spots ──
from dataclasses import replace  # noqa: E402

from spectrometer.layout import build_components, spot_analysis  # noqa: E402
from spectrometer.tracer import fan_rays, propagate_rays, propagate_3d  # noqa: E402
from spectrometer.optics import resolution_across  # noqa: E402


@pytest.mark.parametrize("included", [None, 50])
def test_lens_layout_traces_onto_flat_focal_plane(included):
    spec = _spec(transmissive=False, lenses=True, included_deg=included, n_pixels=4096)
    design = analyze(spec, 300)
    assert design.fold1 == design.fold2 == 0 and design.mirrors_clear
    components, bundles = trace(spec, design, [spec.wl_min, spec.wl_center, spec.wl_max])
    y = sensor_hits(components, bundles).reshape(3, -1)
    assert not np.isnan(y).any()
    assert np.allclose(y.mean(axis=1), sensor_position(spec, design, [spec.wl_min, spec.wl_center, spec.wl_max]),
                       atol=1e-6)
    assert np.allclose(np.ptp(y, axis=1), spec.sampling * spec.pixel_um * 1e-3, rtol=0.15)


def test_lens_arms_collide_at_small_angles():
    design = analyze(_spec(transmissive=False, lenses=True, included_deg=10), 300)
    assert not design.mirrors_clear
    assert any(w.startswith("F1 and F2") for w in design.warnings)


def test_manual_slit_sets_resolution_and_fixes_clear_their_warnings():
    spec = _spec()
    auto = analyze(spec, 300)
    wide = replace(spec, slit_um=4 * auto.slit_um)
    d = analyze(wide, 300)
    assert d.slit_um == wide.slit_um
    assert np.isclose(d.resolution_image, 4 * auto.resolution_image)
    for fix in d.warnings[-1].fixes.values():
        assert analyze(replace(wide, **fix), 300).resolution <= replace(wide, **fix).resolution
    narrow = analyze(replace(spec, slit_um=auto.slit_um / 6), 300)   # image 0.5 px
    assert np.isclose(narrow.resolution_image, auto.resolution_image * 2 / spec.sampling)  # 2-px floor
    assert any(w.field == "slit_um" for w in narrow.warnings)


@pytest.mark.parametrize("kw", [{}, dict(transmissive=False), dict(transmissive=False, exact_mirrors=True),
                                dict(slit_um=40.0)])
def test_resolution_across_span_matches_design_at_centre(kw):
    spec = _spec(**kw)
    design = analyze(spec, 300)
    curve = resolution_across(spec, design, [spec.wl_min, spec.wl_center, spec.wl_max])
    assert np.isclose(curve["rld"][1], design.rld)
    ideal = np.hypot(design.resolution_image, design.resolution_grating)
    assert np.isclose(np.hypot(curve["slit"][1], curve["grating"][1]), ideal)
    assert curve["grating"][2] > curve["grating"][0]                  # λ / (m·N) grows with λ
    if design.aberration_wl:
        assert np.isclose(curve["total"].max(), design.resolution, rtol=0.05)


@pytest.mark.parametrize("kw,exact", [({}, False), (dict(included_deg=20), False),
                                      (dict(transmissive=False), False), (dict(transmissive=False), True),
                                      (dict(transmissive=False, lenses=True), False)])
def test_3d_trace_matches_2d_for_in_plane_rays(kw, exact):
    spec = _spec(**kw)
    design = analyze(spec, 300)
    components, slit = build_components(spec, design, exact=exact)
    rays = fan_rays(slit, components[0], 15)
    end = propagate_rays(components, rays, lmb=600e-9)[:2, :, -1]
    y2 = (components[-1].H @ np.vstack([end, np.ones(end.shape[1])]))[1]
    zeros = np.zeros(len(rays))
    hits = propagate_3d(components, np.vstack([rays[:, 0], rays[:, 1], zeros]),
                        np.vstack([np.cos(rays[:, 2]), np.sin(rays[:, 2]), zeros]), 600e-9)
    assert np.array_equal(np.isnan(hits[1]), np.isnan(y2))
    assert np.nanmax(np.abs(hits[1] - y2)) < 1e-9


def test_spot_analysis():
    ideal = _spec(transmissive=False, lenses=True)
    for spot in spot_analysis(ideal, analyze(ideal, 300), [400, 550, 700]):
        assert spot["n"] == spot["n_rays"] == 127 and spot["geo"] < 1e-6   # ideal optics: a point
        assert spot["airy"] > 0
    ct = _spec(transmissive=False, exact_mirrors=True)
    design = analyze(ct, 300)
    spots = spot_analysis(ct, design, np.linspace(400, 700, 7), exact=True)
    blur = [s["aberration_nm"] for s in spots]
    # Same order as the in-plane fan; skew rays only add to it.
    assert np.all(np.array(blur) > 0.8 * np.interp([s["wl"] for s in spots], design.aberration_wl,
                                                   design.aberration_nm))
    assert all(s["rms_y"] > s["rms_x"] for s in spots)   # off-axis sphere: astigmatic line along the slit
