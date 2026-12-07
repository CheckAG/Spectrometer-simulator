"""Physical layouts (4f, Czerny–Turner, reflective grating with lenses) built from a design, and traced."""

import warnings

import numpy as np

from .tracer import (Lens, SphericalMirror, ExactSphericalMirror, Grating, Sensor,
                     fan_rays, propagate_rays, propagate_3d, angle_wrap)
from .config import N_RAYS, N_SOURCE_POINTS
from .optics import Spec, Design, diffraction_angle
from . import parts


def _unit(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def build_components(spec: Spec, design: Design, m=None, exact=False):
    """
    Transmissive: 4f inline, slit → F1 → grating → F2 → sensor.
    Reflective: Czerny–Turner, slit → M1 → grating → M2 → sensor.
    Reflective with lenses: slit → F1 → grating → F2 → sensor, the two lens
    arms at α and β from the grating normal (no folds, flat focal plane).
    `m` overrides the grating order (to trace stray orders).
    `exact` (reflective only): real spherical mirrors. The slit then sits at
    M1's tangential focus (f1·cos fold1) and the sensor on the traced
    best-focus line, as one would align a real instrument.
    Returns (components, slit_points (2, N_SOURCE_POINTS)).
    """
    f1, f2 = spec.f1, spec.f2
    alpha, beta = np.radians(design.alpha), np.radians(design.beta_center)
    m = spec.m if m is None else m
    # The focusing element (F2 / M2) catches the beam, widened by cos β / cos α
    # at the grating, plus its walk across the span over the f2 distance.
    beam2 = spec.beam_mm * np.cos(beta) / np.cos(alpha)
    spread = f2 * abs(np.radians(design.beta_max - design.beta_min))

    # F2 faces the centre ray, so edge wavelengths land off-centre and slanted:
    # size it for the worse side (spread is not symmetric about the centre).
    worst = np.radians(max(abs(design.beta_max - design.beta_center),
                           abs(design.beta_min - design.beta_center)))
    f2_aperture = 1.02 * (beam2 / np.cos(worst) + 2 * f2 * np.tan(worst))

    def lens(part_id, f, aperture, pos, theta, name, role):
        """Ideal lens, or the catalogue lens standing in for it (parts.make_lens)."""
        if part_id:
            return parts.make_lens(part_id, pos, theta, f, aperture, role, spec.wl_center,
                                   name=f"{name} · {part_id}", scale=spec.lens_scale)
        return Lens(f=f, aperture=aperture, pos=pos, theta=theta, name=name)

    if spec.transmissive:
        # Tracer measures β with the opposite sign to optics.py, hence −(α + β).
        out_dir = -(alpha + beta)
        theta_elem = -out_dir                     # F2 and sensor face the centre ray
        p_f2 = np.array([2 * f1, 0]) + f2 * _unit(out_dir)
        p_sensor = p_f2 + f2 * _unit(out_dir)
        components = [
            lens(spec.lens1, f1, spec.beam_mm, [f1, 0], 0, "F1", "collimator"),
            Grating(ngroves=design.G, aperture=spec.grating_mm, pos=[2 * f1, 0],
                    theta=alpha, m=m, transmissive=True),
            lens(spec.lens2, f2, f2_aperture, p_f2, theta_elem, "F2", "camera"),
            Sensor(aperture=spec.sensor_mm, pos=p_sensor, theta=theta_elem),
        ]
        slit_pos, slit_dir = np.zeros(2), 0.0
    elif spec.lenses:
        # Same grating placement as the Czerny–Turner below; each lens sits on
        # its arm facing the grating, slit and sensor one focal length beyond.
        to_f1, to_f2 = alpha - np.pi / 2, beta - np.pi / 2
        slit_dir = to_f1 + np.pi                  # slit → F1 → grating
        slit_pos = 2 * f1 * _unit(to_f1)
        components = [
            lens(spec.lens1, f1, spec.beam_mm, f1 * _unit(to_f1), -slit_dir, "F1", "collimator"),
            Grating(ngroves=design.G, aperture=spec.grating_mm, pos=[0, 0],
                    theta=-np.pi / 2, m=m, transmissive=False),
            lens(spec.lens2, f2, f2_aperture, f2 * _unit(to_f2), -to_f2, "F2", "camera"),
            Sensor(aperture=spec.sensor_mm, pos=2 * f2 * _unit(to_f2), theta=-to_f2),
        ]
    else:
        # Czerny–Turner: grating at the origin, normal pointing down (−y).
        # M1 sits at angle α from the normal (right), M2 at β (left for β < 0).
        # Tracer: grating theta = −90° makes local incidence = α for a beam
        # arriving from M1, and the diffracted centre ray heads to M2.
        to_m1, to_m2 = alpha - np.pi / 2, beta - np.pi / 2
        p_m1, p_m2 = f1 * _unit(to_m1), f2 * _unit(to_m2)

        Mirror = ExactSphericalMirror if exact else SphericalMirror

        def fold(f, pos, psi_in, off, aperture, name):
            """
            Ideal spherical mirror at `pos` hit by a chief ray travelling at
            psi_in, at local incidence `off`; it leaves at π + psi_in − 2·off.
            Returns (mirror, point on its focal plane along the chief ray).
            """
            mirror = Mirror(f=f, aperture=aperture, pos=pos,
                                     theta=off - psi_in, name=name)
            fx, fy = mirror.to_global(np.array([-f]), np.array([f * np.tan(off)]))
            return mirror, np.array([fx[0], fy[0]])

        # Negative off-axis angles fold the beam outward, away from the grating.
        # ponytail: ideal mirrors; real off-axis coma/astigmatism needs exact surfaces
        off1, off2 = -np.radians(design.fold1), -np.radians(design.fold2)

        # M1: choose the incoming direction so the reflection heads to the grating.
        slit_dir = to_m1 + 2 * off1               # (to_m1 + π) − π + 2·off1
        m1, _ = fold(f1, p_m1, slit_dir, off1, spec.beam_mm,
                     f"M1 · {spec.mirror1}" if spec.mirrors_used and spec.mirror1 else "M1")
        # Slit sits on M1's front focal plane (ideal element: local x = −f1).
        # Exact sphere: off-axis (tangential) focus is at f·cos(off) (Coddington).
        slit_pos = p_m1 - (f1 * np.cos(off1) if exact else f1 / np.cos(off1)) * _unit(slit_dir)

        m2_aperture = (beam2 + spread) / np.cos(off2)
        if spec.mirrors_used and spec.mirror2:            # a catalogue mirror is only so big
            m2_aperture = min(m2_aperture, spec.focuser_aperture)
        m2, sensor_pos = fold(f2, p_m2, to_m2, off2, m2_aperture,
                              f"M2 · {spec.mirror2}" if spec.mirrors_used and spec.mirror2 else "M2")
        grating = Grating(ngroves=design.G, aperture=spec.grating_mm, pos=[0, 0],
                          theta=-np.pi / 2, m=m, transmissive=False)
        sensor_theta = m2.theta
        if exact:
            # Sensor through the best foci of the span ends, centred on the centre focus.
            # Design order always, so stray orders hit the same sensor.
            g1 = Grating(ngroves=design.G, aperture=spec.grating_mm, pos=[0, 0],
                         theta=-np.pi / 2, m=spec.m, transmissive=False)
            foci = [_best_focus([m1, g1, m2], slit_pos, wl)
                    for wl in (spec.wl_min, spec.wl_center, spec.wl_max)]
            along = foci[2] - foci[0]
            sensor_pos, sensor_theta = foci[1], np.pi / 2 - np.arctan2(along[1], along[0])
        components = [m1, grating, m2,
                      Sensor(aperture=spec.sensor_mm, pos=sensor_pos, theta=sensor_theta)]

    if spec.flattened:
        # Field flattener between F2 and the sensor, in F2's frame (light along local +x).
        cam = components[2]
        x_front = spec.f2 - spec.camera_back_focus + spec.flattener_gap_mm
        components.insert(3, parts.make_flattener(spec.flattener_f, x_front, cam.aperture / 2,
                                                  cam.pos, cam.theta, spec.wl_center))
    if spec.lenses_used or spec.flattened:
        # Real lenses: sensor through the traced best foci of the span ends, centred on the
        # centre focus (colour focus shift and field curvature move them off the ideal plane).
        design_order = list(components)
        design_order[1] = Grating(ngroves=design.G, aperture=spec.grating_mm, pos=components[1].pos,
                                  theta=components[1].theta, m=spec.m,
                                  transmissive=components[1].transmissive)
        foci = [_best_focus(design_order[:-1], slit_pos, wl) for wl in (spec.wl_min, spec.wl_center, spec.wl_max)]
        if np.isfinite(foci).all():
            along = foci[2] - foci[0]
            components[-1] = Sensor(aperture=spec.sensor_mm, pos=foci[1],
                                    theta=np.pi / 2 - np.arctan2(along[1], along[0]))
    if not spec.czerny_turner and (spec.sensor_tilt_deg is not None or spec.sensor_distance is not None):
        # Set by hand: centre on F2's axis `sensor_distance` past the last camera surface
        # (flattener's plano face, F2's back vertex, or an ideal F2 itself), and/or
        # turned about its centre from square to F2's axis (F2's theta).
        sensor, cam = components[-1], components[2]
        pos = sensor.pos
        if spec.sensor_distance is not None:
            last = (components[3].surfaces[-1][0] if spec.flattened
                    else spec.f2 - spec.camera_back_focus)
            gx, gy = cam.to_global(np.array([last + spec.sensor_distance]), np.array([0.0]))
            pos = np.array([gx[0], gy[0]])
        tilt = (np.radians(spec.sensor_tilt_deg) if spec.sensor_tilt_deg is not None
                else angle_wrap(sensor.theta - cam.theta))
        components[-1] = Sensor(aperture=sensor.aperture, pos=pos, theta=cam.theta + tilt)
    if spec.pixel_height_um:
        components[-1].height = spec.pixel_height_um * 1e-3

    # Slit: short line perpendicular to the chief ray leaving it.
    half_slit = design.slit_um * 1e-3 / 2
    across = _unit(slit_dir + np.pi / 2)
    slit = slit_pos[:, None] + across[:, None] * np.linspace(half_slit, -half_slit, N_SOURCE_POINTS)
    return components, slit


def sensor_tilt(spec: Spec, design: Design):
    """Sensor tilt (deg) from square to F2's axis in a lens layout, as built (fitted or set)."""
    components, _ = build_components(spec, design, exact=True)
    return float(np.degrees(angle_wrap(components[-1].theta - components[2].theta)))


def _best_focus(components, point, wl_nm, n_rays=101):
    """
    Point closest (least squares) to every ray of a fan from `point` that
    leaves the last component: the circle of least confusion in 2-D.
    """
    rays = fan_rays(np.asarray(point, float)[:, None], components[0], n_rays)
    out = propagate_rays(components, rays, lmb=wl_nm * 1e-9)[:, :, -1]
    out = out[:, np.isfinite(out).all(axis=0)]
    if out.shape[1] < 2:                                      # nothing gets through
        return np.full(2, np.nan)
    u = np.vstack([np.cos(out[2]), np.sin(out[2])])          # (2, N)
    P = np.eye(2)[None] - np.einsum("in,jn->nij", u, u)       # projectors ⟂ each ray
    return np.linalg.solve(P.sum(0), np.einsum("nij,jn->i", P, out[:2]))


def aberration_blur(spec: Spec, design: Design, n_wl=9, n_rays=201):
    """
    Spectral blur (nm, FWHM-equivalent 2.355·σ) that real optics (exact mirrors
    or catalogue lenses) add, per wavelength: a point on the slit traced, its RMS
    spot width on the sensor divided by the traced linear dispersion.
    Returns (wavelengths_nm, blur_nm); zeros for ideal optics.
    """
    wls = np.linspace(spec.wl_min, spec.wl_max, n_wl)
    if not (spec.czerny_turner or spec.lenses_used or spec.flattened):     # ideal lenses only
        return wls, np.zeros(n_wl)
    components, slit = build_components(spec, design, exact=True)
    rays = fan_rays(slit.mean(axis=1)[:, None], components[0], n_rays)
    bundles = propagate_rays(components, np.tile(rays, (n_wl, 1)), lmb=np.repeat(wls * 1e-9, n_rays))
    pts = bundles[:2, :, -1]                                  # unclipped: blur even off the sensor
    hits = (components[-1].H @ np.vstack([pts, np.ones(pts.shape[1])]))[1].reshape(n_wl, n_rays)
    if np.isnan(hits).all():
        return wls, np.full(n_wl, np.nan)
    with warnings.catch_warnings():                           # wavelengths that miss: NaN, quietly
        warnings.simplefilter("ignore", RuntimeWarning)
        return _blur(hits, wls)


def _blur(hits, wls):
    centre = np.nanmean(hits, axis=1)
    dx_dl = np.gradient(centre, wls)                          # mm/nm along the sensor
    with np.errstate(invalid="ignore", divide="ignore"):
        return wls, 2.355 * np.nanstd(hits, axis=1) / np.abs(dx_dl)


def trace(spec: Spec, design: Design, wavelengths_nm, m=None, exact=False):
    """
    Trace every wavelength in one call.
    Returns (components, bundles) with bundles shaped (3, n_wl·n_rays, n_comp+1),
    rays grouped by wavelength (wavelength i = rays i·n_rays … (i+1)·n_rays − 1).
    """
    components, slit = build_components(spec, design, m, exact)
    rays = fan_rays(slit, components[0], N_RAYS)
    n = len(rays)
    wl = np.repeat(np.asarray(wavelengths_nm, dtype=float) * 1e-9, n)
    return components, propagate_rays(components, np.tile(rays, (len(wavelengths_nm), 1)), lmb=wl)


def hexapolar_pupil(rings=6):
    """Unit-disc sample points (u, v): 1 + 6 + 12 + … rays; rings=6 gives 127."""
    u, v = [0.0], [0.0]
    for k in range(1, rings + 1):
        phi = 2 * np.pi * np.arange(6 * k) / (6 * k)
        u += list(k / rings * np.cos(phi))
        v += list(k / rings * np.sin(phi))
    return np.array(u), np.array(v)


def spot_analysis(spec: Spec, design: Design, wavelengths_nm, exact=False, rings=6, field_mm=0.0, clip_height=True):
    """
    Geometric spot diagrams at the sensor, as in a lens-design report: a point
    on the slit, `field_mm` up from its centre, a hexapolar pupil filling the
    collimator, traced in 3-D (propagate_3d). `clip_height` False: the sensor
    is taken as tall as needed, to see spots that land off a short pixel row.
    Per wavelength (list of dicts):
      dx_um, dz_um — hits relative to the centroid, along the dispersion (x)
                     and the slit height (z); n / n_rays — rays that arrive;
      rms_x, rms_y, rms_r, geo — RMS along x, along z, radial, and the largest
                     radius (µm); airy — Airy radius 1.22·λ·N (µm), N = f2 / beam;
      aberration_nm — 2.355·RMSx / |dx/dλ|, the spectral blur only x causes;
      centroid_mm  — centroid along the sensor; z_mm — centroid along the
                     slit height (0 = the pixel row's centre); defocus_mm — best focus
                     (tangential, layout._best_focus) minus the sensor plane.
    """
    components, slit = build_components(spec, design, exact=exact)
    first, sensor = components[0], components[-1]
    if not clip_height:
        sensor.height = None
    source = np.r_[slit.mean(axis=1), field_mm]
    u, v = hexapolar_pupil(rings)
    h = 0.999 * first.aperture / 2
    along = np.array([np.sin(first.theta), np.cos(first.theta)])   # element's in-plane axis
    target = np.vstack([first.pos[0] + h * u * along[0], first.pos[1] + h * u * along[1], h * v])
    d = target - source[:, None]
    d /= np.sqrt((d ** 2).sum(0))
    wls = np.asarray(wavelengths_nm, dtype=float)
    n = len(u)
    hits = propagate_3d(components, np.tile(source[:, None], (1, n * len(wls))), np.tile(d, (1, len(wls))),
                        np.repeat(wls * 1e-9, n))
    y, z = hits[1].reshape(len(wls), n), hits[2].reshape(len(wls), n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        centroid = np.nanmean(y, axis=1)
    dx_dl = np.gradient(centroid, wls) if len(wls) > 1 else np.array([np.nan])
    beta = np.radians(diffraction_angle(wls, design.G, design.alpha, spec.m))
    beam2 = spec.beam_mm * np.cos(beta) / np.cos(np.radians(design.alpha))
    spots = []
    for k, wl in enumerate(wls):
        ok = np.isfinite(y[k]) & np.isfinite(z[k])
        if not ok.any():
            dx = dz = np.array([])
        else:
            dx, dz = (y[k, ok] - y[k, ok].mean()) * 1e3, (z[k, ok] - z[k, ok].mean()) * 1e3
        focus = _best_focus(components[:-1], source[:2], wl)
        defocus = (sensor.H @ np.r_[focus, 1.0])[0]
        rms_x = float(np.sqrt(np.mean(dx ** 2))) if ok.any() else float("nan")
        spots.append(dict(
            wl=float(wl), dx_um=dx, dz_um=dz, n=int(ok.sum()), n_rays=n,
            rms_x=rms_x, rms_y=float(np.sqrt(np.mean(dz ** 2))) if ok.any() else float("nan"),
            rms_r=float(np.sqrt(np.mean(dx ** 2 + dz ** 2))) if ok.any() else float("nan"),
            geo=float(np.sqrt(dx ** 2 + dz ** 2).max()) if ok.any() else float("nan"),
            airy=float(1.22 * wl * 1e-3 * spec.f2 / beam2[k]),
            aberration_nm=float(2.355 * rms_x * 1e-3 / abs(dx_dl[k])),
            centroid_mm=float(centroid[k]), z_mm=float(z[k, ok].mean()) if ok.any() else float("nan"),
            defocus_mm=float(defocus),
            defocus_blur_um=float(abs(defocus) * beam2[k] / spec.f2 * 1e3)))
    return spots


def sensor_hits(components, bundles):
    """Local positions (mm) on the sensor; NaN for rays that miss it."""
    sensor = components[-1]
    pts = bundles[:2, :, -1]
    y = (sensor.H @ np.vstack([pts, np.ones(pts.shape[1])]))[1]
    return np.where(np.abs(y) <= sensor.aperture / 2, y, np.nan)
