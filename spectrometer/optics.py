"""
Spectrometer design physics.

Conventions (used everywhere in this module)
--------------------------------------------
Grating equation (Palmer & Loewen, *Diffraction Grating Handbook*):

    m·λ·G = sin α + sin β

α = incidence angle, β = diffraction angle, both measured from the grating
normal and positive when on the same side of it. The same equation holds for
reflective and transmissive gratings; only the physical layout differs.

Layout is fixed by the included angle 2K = α − β (0 = Littrow for reflective,
symmetric/minimum-deviation for transmissive). For a centre wavelength:

    sin φ = m·λ·G / (2·cos K),   α = φ + K,   β = φ − K

Units at the API: wavelength nm, lengths mm, pixel size µm, angles degrees,
groove density G lines/mm. Angles that cannot exist (|sin| > 1) come back NaN.

The ray tracer (tracer.py) measures β with the opposite sign
(β_tracer = −β); tests/test_layout.py checks the two agree.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from .config import (GROOVE_OPTIONS, GRATING_APERTURE, LENS_APERTURE, AUTO_ANGLE_MARGIN,
                    FOCAL_LENGTH_MAX)

NM_TO_MM = 1e-6
UM_TO_MM = 1e-3


def _asin_deg(x):
    with np.errstate(invalid="ignore"):
        return np.degrees(np.arcsin(x))


def diffraction_angle(wl_nm, G, alpha_deg, m=1):
    """β (deg) for incidence α. Vectorised over wl_nm."""
    wl_nm = np.asarray(wl_nm, dtype=float)
    return _asin_deg(m * wl_nm * NM_TO_MM * G - np.sin(np.radians(alpha_deg)))


def grating_angles(wl_nm, G, included_deg, m=1):
    """(α, β) in deg that send wl_nm along a layout with included angle α − β."""
    K = np.radians(included_deg) / 2
    phi = _asin_deg(m * wl_nm * NM_TO_MM * G / (2 * np.cos(K)))
    return phi + np.degrees(K), phi - np.degrees(K)


def angular_dispersion(G, beta_deg, m=1):
    """dβ/dλ in rad/nm at fixed incidence."""
    return m * G * NM_TO_MM / np.cos(np.radians(beta_deg))


def default_blaze_wavelength(wl_min, wl_max):
    """
    First-order rule of thumb: efficiency stays above ~50 % of peak over
    0.67·λB … 1.8·λB. Pick λB at the geometric centre of the window that
    covers the span.
    """
    # ponytail: rule-of-thumb window, replace with a real efficiency model later
    return float(np.sqrt((wl_max / 1.8) * (wl_min / 0.67)))


def blaze_efficiency(wl_nm, blaze_nm, m=1):
    """
    Relative diffraction efficiency (peak 1) of a blazed grating in order m,
    scalar theory: sinc²(π·(m − λB/λ)). Order m peaks at λB/m.
    Gives ≈ 40–50 % at 0.67·λB and 1.8·λB, the window used by default_blaze_wavelength.
    """
    # ponytail: scalar model; polarisation and Wood's anomalies need vector (RCWA) theory.
    return np.sinc(m - blaze_nm / np.asarray(wl_nm, dtype=float)) ** 2


def blaze_angle(wl_blaze_nm, G, included_deg, m=1, transmissive=False, n_glass=1.5):
    """Facet angle (deg) that puts peak efficiency at wl_blaze_nm."""
    alpha, beta = grating_angles(wl_blaze_nm, G, included_deg, m)
    if not transmissive:
        # Facet normal bisects incident and diffracted rays (specular off the facet).
        return float((alpha + beta) / 2)
    # Transmissive: the facet acts as a small prism that must bend the beam by
    # δ = α + β, i.e. n·sin θB = sin(θB + δ).
    # ponytail: assumes the ray inside the glass is ~normal to the flat face.
    delta = np.radians(alpha + beta)
    return float(np.degrees(np.arctan(np.sin(delta) / (n_glass - np.cos(delta)))))


def fold_angle(clearance, distance):
    """
    Off-axis angle (deg) of a Czerny–Turner mirror so the folded beam clears an
    element of half-size `clearance` placed `distance` away.
    """
    # ponytail: geometric clearance only; Shafer coma-cancelling angles need real mirrors
    return float(max(5.0, np.degrees(0.5 * np.arcsin(min(clearance / distance, 0.9)))))


class Issue(str):
    """
    A warning. Behaves as its message string; also carries:
    field — the Spec input it is about (so a UI can show it next to that input),
    fixes — {button label: {Spec field: new value}} one-click remedies.
    """
    def __new__(cls, text, field=None, fixes=None):
        obj = super().__new__(cls, text)
        obj.field, obj.fixes = field, fixes or {}
        return obj


@dataclass
class Spec:
    """What the user wants plus the hardware they picked."""
    wl_min: float                 # nm
    wl_max: float                 # nm
    resolution: float             # nm, target FWHM
    pixel_um: float               # detector pixel pitch
    n_pixels: int                 # detector pixel count
    f1: float                     # collimator focal length, mm
    f2: float                     # focusing focal length, mm
    included_deg: float | None = None  # α − β at the centre; None → auto_included_angle
    transmissive: bool = True
    m: int = 1
    sampling: float = 3.0         # pixels per resolution element
    beam_mm: float = LENS_APERTURE
    grating_mm: float = GRATING_APERTURE
    n_glass: float = 1.5          # transmissive grating substrate index
    blaze_nm: float | None = None  # None → default_blaze_wavelength
    exact_mirrors: bool = False   # Czerny–Turner: add traced mirror aberrations to the resolution
    lenses: bool = False          # reflective grating with lenses instead of mirrors (no folds)
    slit_um: float | None = None  # slit width; None → sized so its image spans `sampling` pixels
    lens1: str | None = None      # catalogue collimating lens (parts.py); None → ideal lens of focal length f1
    lens2: str | None = None      # catalogue focusing lens; None → ideal f2
    pixel_height_um: float | None = None  # sensor pixel height (clips the 3-D spot along the slit)
    # Further catalogue parts (parts.py); each fixes the inputs it stands for.
    mirror1: str | None = None    # Czerny–Turner collimating mirror → f1
    mirror2: str | None = None    # focusing mirror → f2
    grating_part: str | None = None  # → blaze, grating size (and G, passed to analyze by the caller)
    sensor: str | None = None     # → pixel pitch, count, height
    slit_part: str | None = None  # → slit width (height for the light budget)
    fiber: str | None = None      # → slit (its core, unless a slit is set) and beam size (its NA)
    trace: bool = True            # False: skip ray tracing (analytic searches)
    lens_scale: float = 1.0       # catalogue lenses scaled to another focal length (same glasses)
    stop_mm: float | None = None  # aperture stop in the collimated beam; caps the beam diameter
    # Lens layouts only (transmissive, or reflective with lenses):
    flattener_f: float | None = None    # plano-cylindrical N-BK7 field flattener after F2, mm (< 0)
    flattener_gap: float | None = None  # F2 back vertex → flattener, mm; None → 0.8 × F2 back focus
    sensor_tilt_deg: float | None = None  # sensor tilt from square to the F2 axis; None → fitted
    sensor_distance: float | None = None  # last camera surface → sensor centre on F2's axis, mm; None → fitted

    def __post_init__(self):
        if any((self.lens1, self.lens2, self.mirror1, self.mirror2, self.grating_part,
                self.sensor, self.slit_part, self.fiber)):
            self._apply_parts()
        if self.stop_mm:
            self.beam_mm = min(self.beam_mm, self.stop_mm)

    def _apply_parts(self):
        from . import parts
        # A catalogue lens or mirror fixes its focal length (lens: paraxial EFL at the span centre).
        if self.lenses_used:
            if self.lens1:
                self.f1 = float(parts.efl(self.lens1, self.wl_center, self.lens_scale))
            if self.lens2:
                self.f2 = float(parts.efl(self.lens2, self.wl_center, self.lens_scale))
        if self.mirrors_used:
            if self.mirror1:
                self.f1 = parts.part("mirrors", self.mirror1)["f"]
            if self.mirror2:
                self.f2 = parts.part("mirrors", self.mirror2)["f"]
        if self.sensor:
            sensor = parts.part("sensors", self.sensor)
            self.pixel_um, self.n_pixels = sensor["pixel_um"], sensor["n_pixels"]
            self.pixel_height_um = sensor["pixel_height_um"]
        if self.slit_part:
            self.slit_um = parts.part("slits", self.slit_part)["width_um"]
        if self.fiber:
            fiber = parts.part("fibers", self.fiber)
            if self.slit_um is None:
                self.slit_um = fiber["core_um"]            # the fibre end is the entrance slit
            ca = self.collimator_aperture
            self.beam_mm = min(self.fiber_cone_mm, ca) if ca else self.fiber_cone_mm
        if self.grating_used:
            grating = parts.part("gratings", self.grating_part)
            self.blaze_nm = float(grating["blaze_nm"])
            self.grating_mm = float(grating["size_mm"][0])

    @property
    def mirrors_used(self):
        return self.czerny_turner and bool(self.mirror1 or self.mirror2)

    @property
    def grating_used(self):
        """A catalogue grating of the kind this layout needs."""
        if not self.grating_part:
            return False
        from .parts import part
        return (part("gratings", self.grating_part)["type"] == "transmissive") == self.transmissive

    @property
    def fiber_cone_mm(self):
        """Beam diameter a fibre's NA fills at the collimator."""
        from .parts import part
        return float(2 * self.f1 * np.tan(np.arcsin(part("fibers", self.fiber)["na"])))

    @property
    def collimator_aperture(self):
        """Clear aperture (mm) of a catalogue collimator, None for an ideal one."""
        from . import parts
        if self.lenses_used and self.lens1:
            return 2 * self.lens_scale * min(s["semi"] for s in parts.lens(self.lens1)["surfaces"])
        if self.mirrors_used and self.mirror1:
            return 0.9 * parts.part("mirrors", self.mirror1)["diameter"]     # clear aperture > 90 %
        return None

    @property
    def focuser_aperture(self):
        """Clear aperture (mm) of a catalogue focusing lens or mirror, None for an ideal one."""
        from . import parts
        if self.lenses_used and self.lens2:
            return 2 * self.lens_scale * min(s["semi"] for s in parts.lens(self.lens2)["surfaces"])
        if self.mirrors_used and self.mirror2:
            return 0.9 * parts.part("mirrors", self.mirror2)["diameter"]
        return None

    @property
    def lenses_used(self):
        """Catalogue lenses only exist where the layout has lenses."""
        return (self.transmissive or self.lenses) and bool(self.lens1 or self.lens2)

    @property
    def flattened(self):
        """A field flattener sits in the camera arm (lens layouts only)."""
        return bool(self.flattener_f) and not self.czerny_turner

    @property
    def camera_back_focus(self):
        """F2's back vertex → its focus at the span centre (mm); f2 for an ideal lens."""
        if self.lenses_used and self.lens2:
            from .parts import paraxial
            return float(paraxial(self.lens2, self.wl_center, scale=self.lens_scale)[2])
        return self.f2

    @property
    def flattener_gap_mm(self):
        # ponytail: 0.8 × back focus is a heuristic default (JASPER uses 0.82); set flattener_gap to place it.
        return self.flattener_gap if self.flattener_gap is not None else 0.8 * self.camera_back_focus

    @property
    def camera_efl(self):
        """
        Focal length that sets the dispersion at the sensor: f2, or with a field
        flattener the paraxial EFL of F2 + gap + flattener at the span centre
        (a negative flattener lengthens it, which stretches the spectrum).
        """
        if not self.flattened:
            return self.f2
        from .parts import paraxial, flattener_prescription
        if self.lenses_used and self.lens2:
            efl, ffd, bfd, _ = paraxial(self.lens2, self.wl_center, scale=self.lens_scale)
            A, D = bfd / efl, ffd / efl
            M = np.array([[A, (A * D - 1) / (-1 / efl)], [-1 / efl, D]])
        else:
            M = np.array([[1.0, 0.0], [-1 / self.f2, 1.0]])
        R, t, n = flattener_prescription(self.flattener_f, self.wl_center)
        M = np.array([[1, self.flattener_gap_mm], [0, 1]]) @ M
        M = np.array([[1, 0], [-(n - 1) / R, 1]]) @ M
        M = np.array([[1, t / n], [0, 1]]) @ M          # plano back face: no power
        return float(-1 / M[1, 0])

    @property
    def traced(self):
        """Real optics whose aberrations are traced into the resolution."""
        return self.trace and ((self.exact_mirrors and self.czerny_turner) or self.lenses_used
                               or self.flattened)

    @property
    def czerny_turner(self):
        """Reflective grating with concave mirrors (folded, off-axis)."""
        return not self.transmissive and not self.lenses

    @property
    def wl_center(self):
        return (self.wl_min + self.wl_max) / 2

    @property
    def sensor_mm(self):
        return self.n_pixels * self.pixel_um * UM_TO_MM


@dataclass
class Design:
    G: int
    included_deg: float       # α − β actually used
    alpha: float              # deg
    beta_center: float        # deg
    beta_min: float           # deg, at wl_min
    beta_max: float           # deg, at wl_max
    blaze_nm: float
    blaze_angle: float        # deg
    dispersion: float         # rad/nm at centre
    rld: float                # reciprocal linear dispersion, nm/mm
    slit_um: float            # slit width whose image spans `sampling` pixels
    spectrum_mm: float        # length of the span on the detector
    fold1: float              # M1 off-axis angle, deg (0 for transmissive)
    fold2: float              # M2 off-axis angle = detector tilt to the chief ray, deg
    resolution_image: float   # nm, slit image / pixel sampling limit
    resolution_grating: float  # nm, λ / (m·N_illuminated)
    resolution: float         # nm, combined (includes aberrations when traced)
    warnings: list = field(default_factory=list)
    mirrors_clear: bool = True  # Czerny–Turner: M1 and M2 don't overlap
    resolution_aberration: float = 0.0  # nm, worst traced mirror blur (0 = ideal optics)
    aberration_wl: tuple = ()   # nm, wavelengths the blur was traced at
    aberration_nm: tuple = ()   # nm, blur at each of them

    @property
    def ok(self):
        return np.isfinite(self.resolution)


def auto_included_angle(spec: Spec, G: int, margin=AUTO_ANGLE_MARGIN) -> float:
    """
    Default included angle (deg).
    Transmissive: 0 — symmetric (Bragg) incidence gives the best efficiency and
    no anamorphic stretch, and nothing can collide.
    Reflective: smallest whole degree at which M1 and M2 clear, plus `margin`
    (closer to Littrow = better blaze efficiency, less off-axis aberration).
    """
    if spec.transmissive:
        return 0.0
    spec = _untraced(spec)                         # clearance is geometric; skip tracing
    for angle in range(0, 91):
        d = analyze(replace(spec, included_deg=float(angle)), G, fixes=False)
        if d.ok and d.mirrors_clear:
            return float(min(angle + margin, 90))
    return 90.0


def _untraced(spec, **changes):
    """Same parts, no ray tracing: for analytic-only searches."""
    return replace(spec, trace=False, **changes)


def _walk_until_fits(spec, G, overrides, start, step, max_steps=400):
    """
    First value from `start` (moving by `step`) at which the spectrum fits the
    sensor once `overrides(value)` is applied. Needed because in a Czerny–Turner
    f2, sensor size and angles also move the fold angles, so one-shot linear
    estimates can miss. None if nothing within max_steps works.
    """
    value = start
    for _ in range(max_steps):
        if value <= 0:                             # lengths, spans and pixel counts stay positive
            return None
        s = _untraced(spec, **overrides(value))   # length is analytic
        d = analyze(s, G, fixes=False)
        if d.ok and d.spectrum_mm <= s.sensor_mm:
            return value
        value += step
    return None


def _walk_until_resolves(spec, G, overrides, values, fit=False):
    """
    First of `values` at which the traced resolution meets the target once
    `overrides(value)` is applied (and, with fit=True, the spectrum also fits
    the sensor). None if none does.
    """
    for v in values:
        s = replace(spec, **overrides(v))
        d = analyze(s, G, fixes=False)
        if d.ok and d.resolution <= s.resolution and (not fit or d.spectrum_mm <= s.sensor_mm):
            return v
    return None


def analyze(spec: Spec, G: int, fixes: bool = True) -> Design:
    """
    Evaluate a spectrometer built from `spec` with a G lines/mm grating.
    fixes=False skips searching for one-click remedies (used for nested calls).
    """
    asked = spec                                   # before the angle is filled in, for fixes
    if spec.included_deg is None:
        spec = replace(spec, included_deg=auto_included_angle(spec, G))
    m, f1, f2 = spec.m, spec.f1, spec.f2
    mirrors_clear = True
    warnings = []

    alpha, beta_c = grating_angles(spec.wl_center, G, spec.included_deg, m)
    beta_min, beta_max = diffraction_angle([spec.wl_min, spec.wl_max], G, alpha, m)

    blaze_nm = spec.blaze_nm or default_blaze_wavelength(spec.wl_min, spec.wl_max)
    theta_b = blaze_angle(blaze_nm, G, spec.included_deg, m, spec.transmissive, spec.n_glass)

    if not spec.czerny_turner:                     # lenses sit on axis: nothing folds
        fold1 = fold2 = 0.0
    else:
        fold1 = fold_angle((spec.grating_mm + spec.beam_mm) / 2, f1)
        fold2 = fold_angle((spec.grating_mm + spec.sensor_mm) / 2, f2)

    # Detector on the focal plane, which is tilted by fold2 to the chief ray in
    # a Czerny–Turner: x(λ) = f2·[tan(Δβ − fold2) + tan(fold2)]. The tilt
    # stretches everything at the detector by 1/cos²(fold2).
    # ponytail: a set sensor_tilt_deg is traced only; the analytic mapping keeps a square sensor.
    t2 = np.radians(fold2)
    d_beta = np.radians([beta_min - beta_c, beta_max - beta_c])
    x_min, x_max = spec.camera_efl * (np.tan(d_beta - t2) + np.tan(t2))
    spectrum_mm = float(abs(x_max - x_min))
    f2_eff = spec.camera_efl / np.cos(t2) ** 2

    D = angular_dispersion(G, beta_c, m)
    rld = 1.0 / (f2_eff * D)

    # Slit imaged with magnification (f2/f1)·(cos α / cos β) (anamorphic term).
    pitch = spec.pixel_um * UM_TO_MM
    mag = (f2_eff / f1) * np.cos(np.radians(alpha)) / np.cos(np.radians(beta_c))
    auto_slit_um = spec.sampling * pitch / mag / UM_TO_MM
    slit_um = spec.slit_um or auto_slit_um
    image_mm = slit_um * UM_TO_MM * mag
    # A slit image narrower than 2 pixels can't be sampled (Nyquist): the pixels
    # then set the resolution. Only for a user-set slit; the sized one keeps `sampling`.
    # ponytail: hard 2-pixel floor; a slit ⊗ pixel convolution would blend the two.
    limit_mm = max(image_mm, 2 * pitch) if spec.slit_um else image_mm

    footprint = spec.beam_mm / np.cos(np.radians(alpha))
    if footprint > spec.grating_mm:
        warnings.append(Issue(f"Beam footprint on grating ({footprint:.1f} mm) exceeds grating "
                              f"size ({spec.grating_mm} mm); light is clipped.", "included_deg"))
        footprint = spec.grating_mm

    res_image = rld * limit_mm
    res_grating = spec.wl_center / (m * G * footprint)
    resolution = float(np.hypot(res_image, res_grating))

    with np.errstate(invalid="ignore"):            # |angle| ≥ 90°: light would graze or come from behind
        impossible = not np.all(np.abs([alpha, beta_min, beta_max]) < 90)
    if impossible:
        warnings.append(Issue(f"{G} lines/mm cannot diffract the full span at this included "
                              f"angle (an angle reaches 90°). Use fewer lines/mm or a smaller angle.",
                              "included_deg", {"Use computed angle": {"included_deg": None}}))
        resolution = float("nan")

    common = dict(
        G=G, included_deg=spec.included_deg, alpha=float(alpha), beta_center=float(beta_c),
        beta_min=float(beta_min), beta_max=float(beta_max),
        blaze_nm=blaze_nm, blaze_angle=theta_b,
        dispersion=float(D), rld=float(rld), slit_um=float(slit_um),
        spectrum_mm=spectrum_mm, fold1=fold1, fold2=fold2,
        resolution_image=float(res_image), resolution_grating=float(res_grating))
    aberration = {}
    if spec.traced and np.isfinite(resolution):
        from .layout import aberration_blur        # layout imports this module
        wl, blur = aberration_blur(spec, Design(**common, resolution=resolution))
        # No traced light at the sensor (NaN) → the design is not usable.
        ideal, worst = resolution, float(np.max(blur))
        resolution = float(np.hypot(ideal, worst))
        aberration = dict(resolution_aberration=worst, aberration_wl=tuple(map(float, wl)),
                          aberration_nm=tuple(map(float, blur)))
        if np.isnan(worst):
            warnings.append(Issue("With real optics part of the beam is clipped before the "
                                  "sensor, so no resolution can be traced. Try fewer lines/mm, "
                                  "the computed angle or a narrower beam.", "included_deg"))
        elif resolution > spec.resolution and ideal <= spec.resolution:
            remedies = {}
            if fixes:
                if spec.mirrors_used:
                    # Equal stock mirrors, longer than now: the first pair that resolves.
                    from .parts import catalog
                    stock = [m["id"] for m in sorted(catalog()["mirrors"], key=lambda m: m["f"])
                             if m["f"] > max(f1, f2)]
                    pair = lambda v: {"mirror1": v, "mirror2": v}
                    found = (_walk_until_resolves(asked, G, pair, stock, fit=True)
                             or _walk_until_resolves(asked, G, pair, stock))
                    if found:
                        remedies[f"Mirrors {found}"] = pair(found)
                elif spec.czerny_turner:
                    # Equal mirrors keep the Czerny–Turner coma cancellation; prefer a
                    # length that also fits the sensor.
                    lengths = np.arange(np.ceil(max(f1, f2) / 10) * 10, FOCAL_LENGTH_MAX + 1, 10.0)
                    same = lambda v: {"f1": float(v), "f2": float(v)}
                    f = (_walk_until_resolves(asked, G, same, lengths, fit=True)
                         or _walk_until_resolves(asked, G, same, lengths))
                    if f:
                        remedies[f"f1 = f2 = {f:g} mm"] = same(f)
                # A narrower beam (slower optics) works for mirrors and lenses alike; a fibre sets its own.
                beam = None if spec.fiber else _walk_until_resolves(
                    asked, G, lambda v: {"beam_mm": float(v)}, np.arange(np.floor(spec.beam_mm) - 1, 2, -1.0))
                if beam:
                    remedies[f"Beam {beam:g} mm"] = {"beam_mm": float(beam)}
            if spec.czerny_turner:
                text = (f"Mirror aberrations add up to {worst:.2f} nm of blur, so the resolution is "
                        f"{resolution:.3g} nm instead of {ideal:.3g} nm. Fast, strongly folded mirrors "
                        f"cause it: longer equal focal lengths or a narrower beam reduce it.")
            else:
                text = (f"Lens aberrations add up to {worst:.2f} nm of blur, so the resolution is "
                        f"{resolution:.3g} nm instead of {ideal:.3g} nm. Colour focus shift, spherical "
                        f"aberration and field curvature cause it: achromats, slower lenses or a "
                        f"narrower beam reduce it.")
            warnings.append(Issue(text, "f2", remedies))
    if spec.n_pixels < spec.sampling * (spec.wl_max - spec.wl_min) / spec.resolution:
        need = int(np.ceil(spec.sampling * (spec.wl_max - spec.wl_min) / spec.resolution))
        best = np.ceil(spec.sampling * (spec.wl_max - spec.wl_min) / spec.n_pixels * 100) / 100
        warnings.append(Issue(
            f"Detector has {spec.n_pixels} pixels but the span at the target resolution needs "
            f"≥ {need} (at {spec.sampling:g} px per resolution element). No grating fixes this; "
            f"widen the target or use a longer sensor.", "n_pixels",
            {f"Target {best:g} nm": {"resolution": float(best)},
             **({} if spec.sensor else {f"Use {need} pixels": {"n_pixels": need}})}))
    if spectrum_mm > spec.sensor_mm:
        # First guesses scale linearly (x = f2·tan Δβ); _walk_until_fits refines them.
        fit = spec.sensor_mm / spectrum_mm
        remedies = {}
        if fixes:
            c = spec.wl_center
            f2_fit = (None if (spec.lenses_used and spec.lens2) or (spec.mirrors_used and spec.mirror2) else
                      _walk_until_fits(spec, G, lambda v: {"f2": v}, float(np.floor(f2 * fit)), -1.0))
            half = _walk_until_fits(
                spec, G, lambda h: {"wl_min": float(np.ceil(c - h)), "wl_max": float(np.floor(c + h))},
                float(np.floor((spec.wl_max - spec.wl_min) * fit / 2)), -1.0)
            px = None if spec.sensor else _walk_until_fits(       # a catalogue sensor has its pixels
                spec, G, lambda n: {"n_pixels": n}, int(np.ceil(spectrum_mm / (spec.pixel_um * UM_TO_MM))), 16)
            if spec.lens2 and spec.lenses_used:
                from .parts import nearest_lens
                shorter = nearest_lens(spec.lens2, f2 * fit)
                if shorter and shorter != spec.lens2:
                    remedies[f"Lens {shorter}"] = {"lens2": shorter}
            elif spec.mirror2 and spec.mirrors_used:
                from .parts import catalog
                fitting = [m for m in catalog()["mirrors"] if m["f"] <= f2 * fit]
                if fitting:
                    shorter = max(fitting, key=lambda m: m["f"])["id"]
                    remedies[f"Mirror {shorter}"] = {"mirror2": shorter}
            elif f2_fit and f2_fit > 0:
                remedies[f"f2 = {f2_fit:g} mm"] = {"f2": f2_fit}
            if half and half > 0:
                lo, hi = float(np.ceil(c - half)), float(np.floor(c + half))
                remedies[f"Span {lo:g}–{hi:g} nm"] = {"wl_min": lo, "wl_max": hi}
            if px:
                remedies[f"Use {px} pixels"] = {"n_pixels": px}
        hint = (" or ".join(remedies) if remedies else
                f"f2 ≤ {f2 * fit:.0f} mm, or a sensor ≥ {spectrum_mm:.1f} mm, or a span of "
                f"~{(spec.wl_max - spec.wl_min) * fit:.0f} nm")
        warnings.append(Issue(
            f"Spectrum is {spectrum_mm:.1f} mm long but the sensor is only {spec.sensor_mm:.1f} mm; "
            f"the ends of the span fall off. To fit: {hint}.", "f2", remedies))
    if spec.slit_um and image_mm < 2 * pitch and np.isfinite(resolution):
        warnings.append(Issue(
            f"The {slit_um:g} µm slit images to {image_mm / pitch:.1f} pixels; below 2 pixels "
            f"the detector, not the slit, sets the resolution, so a wider slit gives more light "
            f"at no cost.", "slit_um",
            {f"Slit {np.ceil(2 * auto_slit_um / spec.sampling):g} µm (2 px)":
             {"slit_um": float(np.ceil(2 * auto_slit_um / spec.sampling))}}))
    if resolution > spec.resolution and not any(w.startswith(("Mirror aberrations", "Lens aberrations"))
                                                 for w in warnings):
        relaxed = float(np.ceil(resolution * 100) / 100)
        remedies = {f"Target {relaxed:g} nm": {"resolution": relaxed}}
        # A user-set slit that is too wide: the widest slit that still meets the target.
        room = spec.resolution ** 2 - res_grating ** 2
        if spec.slit_um and room > 0 and np.sqrt(room) / rld >= 2 * pitch:
            narrow = float(np.floor(np.sqrt(room) / rld / mag / UM_TO_MM))
            if narrow > 0:
                remedies[f"Slit {narrow:g} µm"] = {"slit_um": narrow}
        warnings.append(Issue(f"Achieved resolution {resolution:.3g} nm is worse than the "
                              f"{spec.resolution:g} nm target.", "resolution", remedies))
    if not spec.transmissive and np.isfinite(alpha):
        # Mirrors sit f1 and f2 from the grating, (α − β) apart as seen from it.
        gap = np.sqrt(f1**2 + f2**2 - 2 * f1 * f2 * np.cos(np.radians(spec.included_deg)))
        m2_mm = (spec.beam_mm * np.cos(np.radians(beta_c)) / np.cos(np.radians(alpha))
                 + f2 * abs(np.radians(beta_max - beta_min))) / np.cos(t2)
        need = (spec.beam_mm + m2_mm) / 2
        if spec.lenses:
            # Lenses sit on straight arms from the grating: the nearer one must clear the
            # other arm, so their separation is measured across, not between centres.
            from .parts import lens as part
            d1 = part(spec.lens1)["diameter"] if spec.lenses_used and spec.lens1 else spec.beam_mm
            d2 = part(spec.lens2)["diameter"] if spec.lenses_used and spec.lens2 else m2_mm
            gap = min(f1, f2) * np.sin(np.radians(spec.included_deg))
            need = (d1 + d2) / 2
        mirrors_clear = bool(gap >= need)
        if not mirrors_clear:
            pair = "M1 and M2" if spec.czerny_turner else "F1 and F2"
            warnings.append(Issue(f"{pair} would overlap ({gap:.0f} mm apart, need "
                                  f"≈{need:.0f} mm). Increase the included "
                                  f"angle or the focal lengths.", "included_deg",
                                  {"Use computed angle": {"included_deg": None}}))
    if spec.focuser_aperture and np.isfinite(alpha):
        need2 = (spec.beam_mm * np.cos(np.radians(beta_c)) / np.cos(np.radians(alpha))
                 + f2 * abs(np.radians(beta_max - beta_min))) / np.cos(t2)
        if need2 > spec.focuser_aperture:
            warnings.append(Issue(
                f"The focusing {'mirror' if spec.czerny_turner else 'lens'} clears "
                f"{spec.focuser_aperture:.1f} mm but the beam across the span needs {need2:.1f} mm: the "
                f"ends of the spectrum are vignetted. A narrower beam, a shorter span or a larger "
                f"optic avoids it.", "f2"))
    if spec.fiber and spec.fiber_cone_mm > spec.beam_mm + 1e-9:
        lost = 1 - (spec.beam_mm / spec.fiber_cone_mm) ** 2
        by_stop = spec.stop_mm and spec.beam_mm == spec.stop_mm
        passes = "but the aperture stop passes" if by_stop else "which clears"
        warnings.append(Issue(
            f"The fibre's NA fills {spec.fiber_cone_mm:.1f} mm at the collimator, {passes} "
            f"{spec.beam_mm:.1f} mm: about {lost:.0%} of the light misses it. A shorter "
            f"f1 or a lower-NA fibre avoids the loss.", "f2"))
    if 2 * spec.wl_min < spec.wl_max:
        warnings.append(Issue(f"Second order of {spec.wl_min:g} nm lands on {2 * spec.wl_min:g} nm; "
                              f"an order-sorting (long-pass) filter is needed.", "wl_max",
                              {f"Limit span to {spec.wl_min:g}–{2 * spec.wl_min:g} nm":
                               {"wl_max": float(2 * spec.wl_min)}}))
    if spec.wl_min < 0.67 * blaze_nm or spec.wl_max > 1.8 * blaze_nm:
        eta = blaze_efficiency([spec.wl_min, spec.wl_max], blaze_nm, m)
        auto = default_blaze_wavelength(spec.wl_min, spec.wl_max)
        fits = 0.67 * auto <= spec.wl_min and spec.wl_max <= 1.8 * auto
        warnings.append(Issue(
            f"Span extends beyond the efficient range of a {blaze_nm:.0f} nm blaze "
            f"(≈{0.67 * blaze_nm:.0f}–{1.8 * blaze_nm:.0f} nm); relative efficiency "
            f"{eta[0]:.0%} at {spec.wl_min:g} nm, {eta[1]:.0%} at {spec.wl_max:g} nm.", "blaze_nm",
            _blaze_remedy(spec, G, auto, fits)))

    return Design(**common, resolution=resolution, warnings=warnings,
                  mirrors_clear=mirrors_clear, **aberration)


def _blaze_remedy(spec, G, auto, fits):
    """Better blaze: a stock grating (same kind and grooves) whose window covers the span, else the computed blaze."""
    if spec.grating_used:
        from .parts import catalog, part
        kind = part("gratings", spec.grating_part)["type"]
        better = [g for g in catalog()["gratings"] if g["type"] == kind and g["G"] == G
                  and 0.67 * g["blaze_nm"] <= spec.wl_min and spec.wl_max <= 1.8 * g["blaze_nm"]]
        if better:
            pick = min(better, key=lambda g: abs(g["blaze_nm"] - auto))
            return {f"Grating {pick['id']}": {"grating_part": pick["id"]}}
        return {}
    return {f"Blaze at {auto:.0f} nm": {"blaze_nm": None}} if spec.blaze_nm and fits else {}


def recommend_groove_density(spec: Spec, options=GROOVE_OPTIONS) -> Design:
    """
    Lowest stock groove density that meets the target resolution and fits the
    span on the sensor. Lower G = smaller angles, wider coverage, cheaper.
    Falls back to the best-resolving design that still fits, then to the valid
    design whose spectrum comes closest to fitting the sensor.
    """
    if spec.grating_used:                          # a catalogue grating has one groove density
        from .parts import part
        return analyze(spec, part("gratings", spec.grating_part)["G"], fixes=False)
    designs = [analyze(spec, G, fixes=False) for G in sorted(options)]
    valid = [d for d in designs if d.ok]
    fits = [d for d in valid if d.spectrum_mm <= spec.sensor_mm]
    meets = [d for d in fits if d.resolution <= spec.resolution]
    if meets:
        return meets[0]
    if fits:
        return min(fits, key=lambda d: d.resolution)
    return min(valid, key=lambda d: d.spectrum_mm) if valid else designs[0]


# Mercury–argon calibration lamp, strongest lines (nm, air).
HG_AR_LINES = (404.66, 435.83, 546.07, 576.96, 579.07, 696.54, 706.72, 738.40, 750.39,
               763.51, 772.38, 794.82, 811.53, 826.45, 842.46, 852.14, 912.30)


def sensor_position(spec: Spec, design: Design, wl_nm):
    """
    Position (mm) of wavelength(s) along the detector, measured from where the
    centre wavelength lands (the sensor centre in layout.py). Same tilted
    focal-plane mapping as analyze(); NaN where the order cannot exist.
    """
    beta = diffraction_angle(wl_nm, design.G, design.alpha, spec.m)
    t2 = np.radians(design.fold2)
    return spec.camera_efl * (np.tan(np.radians(beta - design.beta_center) - t2) + np.tan(t2))


def detector_signal(spec: Spec, design: Design, lines_nm, weights=None):
    """
    Simulated detector read-out for a source of emission lines.

    Each line lands at sensor_position() and is blurred to the design's
    resolution (FWHM = resolution / rld on the detector, which combines the
    slit image and the grating limit) plus, when traced, the mirror blur at
    that wavelength in quadrature, then sampled at every pixel centre.
    Returns (wavelength_nm per pixel, signal per pixel); pixels outside the
    reachable range get NaN wavelength.
    """
    # ponytail: Gaussian line shape; a rect slit image ⊗ pixel would sharpen the edges.
    pitch = spec.pixel_um * UM_TO_MM
    x_pix = (np.arange(spec.n_pixels) - (spec.n_pixels - 1) / 2) * pitch
    lines = np.atleast_1d(np.asarray(lines_nm, dtype=float))
    blur = np.interp(lines, design.aberration_wl, design.aberration_nm) if design.aberration_wl else 0.0
    fwhm = np.hypot(design.resolution_image, design.resolution_grating) / design.rld
    fwhm = np.hypot(fwhm, blur / design.rld) * np.ones_like(lines)
    w = np.ones_like(lines) if weights is None else np.asarray(weights, dtype=float)
    x_line = sensor_position(spec, design, lines)
    ok = np.isfinite(x_line)
    signal = (w[ok, None] * np.exp(-4 * np.log(2) * ((x_pix - x_line[ok, None]) / fwhm[ok, None]) ** 2)).sum(0)

    # Pixel → wavelength by inverting the (monotonic) mapping on a fine grid.
    span = spec.wl_max - spec.wl_min
    grid = np.linspace(max(spec.wl_min - span, 1.0), spec.wl_max + span, 4000)
    x_grid = sensor_position(spec, design, grid)
    good = np.isfinite(x_grid)
    grid, x_grid = grid[good], x_grid[good]
    order = np.argsort(x_grid)
    wl_pix = np.interp(x_pix, x_grid[order], grid[order], left=np.nan, right=np.nan)
    return wl_pix, signal


def resolution_across(spec: Spec, design: Design, wl_nm, aberration_nm=None):
    """
    Resolution (nm FWHM) at each wavelength and its parts, as a dict of arrays:
    slit — slit image: the bandpass w·cos α / (m·G·f1) is the same at every
    wavelength (image width and dispersion both scale with 1/cos β); with a
    user-set slit it is floored at 2 pixels, and pixels in nm vary along the span.
    grating — λ / (m·N) grows with λ. aberration — `aberration_nm` at wl_nm if
    given (e.g. from layout.spot_analysis), else the design's traced mirror blur.
    total — the three in quadrature. Also rld (nm/mm) along the tilted sensor.
    """
    wl = np.asarray(wl_nm, dtype=float)
    beta = diffraction_angle(wl, design.G, design.alpha, spec.m)
    t2 = np.radians(design.fold2)
    with np.errstate(invalid="ignore", divide="ignore"):
        dx_dl = (spec.camera_efl / np.cos(np.radians(beta - design.beta_center) - t2) ** 2
                 * angular_dispersion(design.G, beta, spec.m))
        rld = 1 / dx_dl
    pitch = spec.pixel_um * UM_TO_MM
    # Constant bandpass, from the sized/limited image at the centre wavelength.
    slit = np.full_like(wl, design.resolution_image)
    if spec.slit_um:
        mag = ((spec.camera_efl / np.cos(t2) ** 2) / spec.f1 * np.cos(np.radians(design.alpha))
               / np.cos(np.radians(design.beta_center)))
        bandpass = design.rld * design.slit_um * UM_TO_MM * mag
        slit = np.maximum(bandpass, 2 * pitch * rld)
    grating = design.resolution_grating * wl / spec.wl_center
    if aberration_nm is not None:
        aberration = np.asarray(aberration_nm, dtype=float)
    else:
        aberration = (np.interp(wl, design.aberration_wl, design.aberration_nm)
                      if design.aberration_wl else np.zeros_like(wl))
    total = np.sqrt(slit ** 2 + grating ** 2 + aberration ** 2)
    return dict(wl=wl, slit=slit, grating=grating, aberration=aberration, total=total, rld=rld)


def line_dip(wl_pix, signal, a_nm, b_nm):
    """
    Lowest signal between two lines as a fraction of the weaker peak:
    ≈1 merged, ≤0.81 resolved (Rayleigh-equivalent), NaN if either is off the sensor.
    """
    lo, hi = sorted((a_nm, b_nm))
    with np.errstate(invalid="ignore"):
        between = (wl_pix >= lo) & (wl_pix <= hi)
    peaks = [signal[np.nanargmin(np.abs(wl_pix - x))] for x in (lo, hi)]
    if not between.any() or np.isnan(wl_pix).all() or not (np.nanmin(wl_pix) <= lo and hi <= np.nanmax(wl_pix)):
        return float("nan")
    return float(signal[between].min() / min(peaks))
