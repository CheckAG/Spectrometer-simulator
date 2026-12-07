"""
Sequential 2-D ray tracer with ideal (thin) elements.

A ray is [x, y, angle]. Every element works on arrays of rays, shape (3, N).
Each element is a line segment in its local frame (x = 0, |y| ≤ aperture/2);
`theta` rotates global → local (local angle = global angle + theta).

Note: grating angles here use the opposite sign for β to optics.py
(sin β_tracer = sin α − mλ/d); see optics.py docstring.
"""

import numpy as np


def angle_wrap(angle):
    """Wrap angle(s) to [-π, π]. Accepts scalars or arrays."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def fan_rays(points, element, n_rays):
    """
    A fan of `n_rays` from each source point (columns of `points`, shape (2, N))
    spanning `element`'s full aperture. Returns (N·n_rays, 3) rays, grouped by point.
    """
    half = element.aperture / 2 * np.array([np.sin(element.theta), np.cos(element.theta)])
    ends = np.stack([element.pos + half, element.pos - half])          # (2 ends, 2 xy)
    px, py = np.asarray(points, dtype=float)
    lo = np.arctan2(ends[0, 1] - py, ends[0, 0] - px)
    hi = np.arctan2(ends[1, 1] - py, ends[1, 0] - px)
    angles = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, n_rays)
    return np.column_stack([np.repeat(px, n_rays), np.repeat(py, n_rays), angles.ravel()])


def propagate_rays(components, rays, lmb=525e-9):
    """
    Propagate rays through a list of optical components.

    Parameters
    ----------
    components : list of OpticalObject
    rays : (N, 3) array or list of [x, y, angle]
    lmb : float or (N,) array, wavelength in metres (one per ray allowed)

    Returns
    -------
    ray_bundles : ndarray, shape (3, N_rays, N_components+1)
    """
    rays = np.asarray(rays, dtype=float).reshape(-1, 3)
    bundles = np.full((3, rays.shape[0], len(components) + 1), np.nan)
    bundles[:, :, 0] = rays.T
    for c_idx, component in enumerate(components):
        bundles[:, :, c_idx + 1] = component.propagate(bundles[:, :, c_idx], lmb)
    return bundles


class OpticalObject:
    """Base class for all optical elements."""

    type = ""

    def __init__(self, aperture, pos, theta, name=None):
        self.theta = theta
        self.pos = pos
        self.aperture = aperture
        self.name = name
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        R = np.array([[cos_t, -sin_t, 0], [sin_t, cos_t, 0], [0, 0, 1]], dtype=float)
        T = np.array([[1, 0, -pos[0]], [0, 1, -pos[1]], [0, 0, 1]], dtype=float)
        self.H = R @ T
        self.Hinv = np.linalg.inv(self.H)

    def to_global(self, x_local, y_local):
        p = self.Hinv @ np.vstack([x_local, y_local, np.ones_like(y_local)])
        return p[0], p[1]

    def get_intersection(self, orig, theta):
        """
        Hit points (global x, y) of rays on the element line, plus masks:
        `ahead` (ray actually travels to the element) and `inside` (within aperture).
        """
        p = self.H @ np.vstack([orig, np.ones(orig.shape[1])])
        th = theta + self.theta
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -p[0] / np.cos(th)
            y = p[1] + t * np.sin(th)
        ahead = np.isfinite(t) & (t > 1e-9)
        inside = ahead & (np.abs(y) <= self.aperture / 2 + 1e-9)  # edge rays aimed exactly at the rim
        x, y = self.to_global(np.zeros_like(y), y)
        return x, y, ahead, inside

    def propagate(self, rays, lmb=None):
        """rays: (3,) or (3, N). Same shape out. Blocked rays get angle NaN;
        rays that never reach the element get NaN everywhere."""
        rays = np.asarray(rays, dtype=float)
        r = rays.reshape(3, -1)
        x, y, ahead, inside = self.get_intersection(r[:2], r[2])
        with np.errstate(invalid="ignore"):
            angle = self._get_angle(r, lmb, np.vstack([x, y]))
        out = np.vstack([np.where(ahead, x, np.nan),
                         np.where(ahead, y, np.nan),
                         np.where(inside, angle, np.nan)])
        return out.reshape(rays.shape)

    def _get_angle(self, rays, lmb, dest):
        raise NotImplementedError


class FocalElement(OpticalObject):
    """
    Ideal thin lens / spherical mirror. A ray at local angle a is sent through
    the focal-plane point (±f, f·tan a), so rays from one point on the front
    focal plane leave parallel. No aberrations.
    """

    def __init__(self, f, aperture, pos, theta, reflective=False, name=""):
        self.f = f
        self.reflective = reflective
        self.type = "spherical_mirror" if reflective else "lens"
        super().__init__(aperture, pos, theta, name or f"f = {f:g}")

    def _get_angle(self, rays, lmb, dest):
        sign = -1.0 if self.reflective else 1.0
        local_a = rays[2] + self.theta
        fx, fy = self.to_global(np.full_like(local_a, sign * self.f), self.f * np.tan(local_a))
        theta = np.arctan2(fy - dest[1], fx - dest[0])
        return theta + np.pi if self.f < 0 else theta


class ExactSphericalMirror(OpticalObject):
    """
    Concave spherical mirror traced exactly: real ray-circle intersection and
    reflection about the surface normal, so spherical aberration, coma and the
    off-axis (tangential) focus shift appear. Same placement as the ideal
    SphericalMirror: vertex at `pos`, concave toward local −x, R = 2f.
    2-D trace = tangential plane only (the dispersion direction); sagittal
    astigmatism is out of plane and not modelled.
    """
    type = "spherical_mirror"
    exact = True

    def __init__(self, f, aperture, pos, theta, name=""):
        self.f = f
        self.R = 2 * f
        super().__init__(aperture, pos, theta, name or f"f = {f:g}")

    def get_intersection(self, orig, theta):
        p = self.H @ np.vstack([orig, np.ones(orig.shape[1])])
        th = theta + self.theta
        ux, uy = np.cos(th), np.sin(th)
        cx = p[0] + self.R                          # ray origin relative to the centre (−R, 0)
        b = cx * ux + p[1] * uy
        disc = b ** 2 - (cx ** 2 + p[1] ** 2 - self.R ** 2)
        with np.errstate(invalid="ignore"):
            roots = np.stack([-b - np.sqrt(disc), -b + np.sqrt(disc)])
            # The vertex-side cap only (x > −R), nearest hit ahead of the ray.
            on_cap = (p[0] + roots * ux > -self.R) & (roots > 1e-9)
            t = np.where(on_cap, roots, np.inf).min(axis=0)
        ahead = np.isfinite(t)
        t = np.where(ahead, t, np.nan)
        lx, ly = p[0] + t * ux, p[1] + t * uy
        inside = ahead & (np.abs(ly) <= self.aperture / 2 + 1e-9)
        self._local_hit = (lx, ly, ux, uy)
        x, y = self.to_global(lx, ly)
        return x, y, ahead, inside

    def _get_angle(self, rays, lmb, dest):
        lx, ly, ux, uy = self._local_hit
        nx, ny = (lx + self.R) / self.R, ly / self.R  # unit surface normal
        dot = ux * nx + uy * ny
        return angle_wrap(np.arctan2(uy - 2 * dot * ny, ux - 2 * dot * nx) - self.theta)


def Lens(f, aperture, pos, theta, name=""):
    return FocalElement(f=f, aperture=aperture, pos=pos, theta=theta,
                        reflective=False, name=name)


def SphericalMirror(f, aperture, pos, theta, name=""):
    return FocalElement(f=f, aperture=aperture, pos=pos, theta=theta,
                        reflective=True, name=name)


class Sensor(OpticalObject):
    """Sensor plane: terminates all rays. `height` (mm, optional) clips the 3-D trace along z."""
    type = "sensor"

    def __init__(self, aperture, pos, theta, name="Sensor", height=None):
        super().__init__(aperture, pos, theta, name)
        self.height = height

    def _get_angle(self, rays, lmb, dest):
        return np.full(rays.shape[1], np.nan)


class Grating(OpticalObject):
    """Reflective or transmissive grating, order m. Evanescent orders → NaN."""
    type = "grating"

    def __init__(self, ngroves, aperture, pos, theta, m=1, transmissive=False,
                 name="Grating"):
        super().__init__(aperture, pos, theta, name)
        self.ngroves = ngroves
        self.m = m
        self.transmissive = transmissive

    def _get_angle(self, rays, lmb, dest):
        d = 1e-3 / self.ngroves
        beta = np.arcsin(np.sin(rays[2] + self.theta) - self.m * np.asarray(lmb) / d)
        if self.transmissive:
            return angle_wrap(beta - self.theta)
        return angle_wrap(np.pi - beta - self.theta)


class RealLens(OpticalObject):
    """
    A catalogue lens traced surface by surface: real spherical surfaces, Snell's
    law, glass index per wavelength. Works in the 2-D tracer and in propagate_3d.
    `surfaces`: in travel order, [(vertex x in the local frame, R or None, semi-
    diameter, index after it as a function of wavelength in µm)]. Light travels
    toward local +x. `aperture` is the stop used to aim ray fans (the beam), the
    surfaces clip at their own semi-diameters. `cylinder`: curved surfaces are
    cylinders, curved in the dispersion plane (xy) and flat along z (the slit height).
    """
    type = "lens"

    def __init__(self, surfaces, f, aperture, pos, theta, name="", cylinder=False):
        self.surfaces, self.f, self.cylinder = surfaces, f, cylinder
        super().__init__(aperture, pos, theta, name)

    def trace_local(self, q, u, lmb):
        """q, u: (k, N) local points and unit directions, k = 2 or 3. Returns exit (point, direction)."""
        q, u = q.copy(), u.copy()
        wl_um = np.asarray(lmb, dtype=float) * 1e6 * np.ones(q.shape[1])
        n1 = np.ones(q.shape[1])
        k_dims = 2 if self.cylinder else q.shape[0]               # a cylinder ignores z
        with np.errstate(invalid="ignore", divide="ignore"):
            for xv, R, semi, n_after in self.surfaces:
                normal = np.zeros_like(q)
                if R is None:
                    t = (xv - q[0]) / u[0]
                    q = q + t * u
                    normal[0] = -1.0
                else:
                    c = np.zeros((q.shape[0], 1))
                    c[0] = xv + R
                    oc, uc = (q - c)[:k_dims], u[:k_dims]
                    a, b = (uc ** 2).sum(0), (oc * uc).sum(0)
                    t = (-b - np.sign(R) * np.sqrt(b ** 2 - a * ((oc ** 2).sum(0) - R ** 2))) / a
                    q = q + t * u
                    normal = (q - c) / R                  # faces the incoming light
                    normal[k_dims:] = 0.0
                lost = ~(t > -1e-9) | ((q[1:] ** 2).sum(0) > semi ** 2 + 1e-9)
                n2 = n_after(wl_um)
                eta = n1 / n2
                cos_i = -(normal * u).sum(0)
                k = 1 - eta ** 2 * (1 - cos_i ** 2)
                u = eta * u + (eta * cos_i - np.sqrt(k)) * normal   # k < 0: total internal reflection → NaN
                u = np.where(lost, np.nan, u)
                q = np.where(lost, np.nan, q)
                n1 = n2
        return q, u

    def propagate(self, rays, lmb=None):
        rays = np.asarray(rays, dtype=float)
        r = rays.reshape(3, -1)
        p = self.H @ np.vstack([r[0], r[1], np.ones(r.shape[1])])
        a = r[2] + self.theta
        q, u = self.trace_local(p[:2], np.vstack([np.cos(a), np.sin(a)]), lmb)
        x, y = self.to_global(q[0], q[1])
        return np.vstack([x, y, np.arctan2(u[1], u[0]) - self.theta]).reshape(rays.shape)


def propagate_3d(components, p, d, lmb):
    """
    3-D trace through the same planar layout, for spot diagrams. Every element
    is its 2-D line swept along z (the slit-height / sagittal axis): lenses and
    mirrors are round (circular aperture), grating grooves run along z, so a ray
    leaving the xy plane diffracts conically. In-plane rays reproduce
    propagate_rays exactly (tests/test_layout.py).
    p, d : (3, N) start points and unit directions; lmb : metres, scalar or (N,).
    Returns (3, N) hit points in the last element's local frame (x = 0,
    y along the element, z); NaN for rays lost on the way.
    """
    p, d = np.array(p, dtype=float), np.array(d, dtype=float)
    lmb = np.broadcast_to(np.asarray(lmb, dtype=float), p.shape[1])
    for k, c in enumerate(components):
        cs, sn = np.cos(c.theta), np.sin(c.theta)
        pos = np.r_[c.pos, 0.0][:, None]
        q, u = p - pos, d.copy()                             # rotate into the local frame
        q[0], q[1] = cs * q[0] - sn * q[1], sn * q[0] + cs * q[1]
        u[0], u[1] = cs * d[0] - sn * d[1], sn * d[0] + cs * d[1]
        if isinstance(c, RealLens):
            hit, out = c.trace_local(q, u, lmb)
        else:
            hit, out = _element_3d(c, q, u, lmb)
            if out is None:                                   # sensor: the end
                return hit
        p, d = hit.copy(), out.copy()                        # back to the global frame
        p[0], p[1] = cs * hit[0] + sn * hit[1], -sn * hit[0] + cs * hit[1]
        d[0], d[1] = cs * out[0] + sn * out[1], -sn * out[0] + cs * out[1]
        p += pos
    return p


def _element_3d(c, q, u, lmb):
    """One planar or mirror element in its local frame: (hit, new direction), direction None at the sensor."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if isinstance(c, ExactSphericalMirror):
            oc = q - np.array([[-c.R], [0.0], [0.0]])
            b = (oc * u).sum(0)
            disc = b ** 2 - ((oc ** 2).sum(0) - c.R ** 2)
            roots = np.stack([-b - np.sqrt(disc), -b + np.sqrt(disc)])
            on_cap = (q[0] + roots * u[0] > -c.R) & (roots > 1e-9)
            t = np.where(on_cap, roots, np.inf).min(axis=0)
            t = np.where(np.isfinite(t), t, np.nan)
        else:
            t = -q[0] / u[0]
            t = np.where(t > 1e-9, t, np.nan)
        hit = q + t * u
        r2 = hit[1] ** 2 + hit[2] ** 2
        if isinstance(c, Sensor):
            inside = np.abs(hit[1]) <= c.aperture / 2
            if c.height:
                inside &= np.abs(hit[2]) <= c.height / 2
            return np.where(inside, hit, np.nan), None
        if isinstance(c, Grating):
            inside = (np.abs(hit[1]) <= c.aperture / 2) & (np.abs(hit[2]) <= c.aperture / 2)
            uy = u[1] - c.m * lmb / (1e-3 / c.ngroves)
            ux = np.sqrt(1 - uy ** 2 - u[2] ** 2) * np.sign(u[0]) * (1 if c.transmissive else -1)
            out = np.vstack([ux, uy, u[2]])
        elif isinstance(c, ExactSphericalMirror):
            inside = r2 <= (c.aperture / 2) ** 2 + 1e-9
            n = (hit - np.array([[-c.R], [0.0], [0.0]])) / c.R
            out = u - 2 * (u * n).sum(0) * n
        else:                                            # ideal FocalElement: through the
            inside = r2 <= (c.aperture / 2) ** 2 + 1e-9  # focal-plane point, as in 2-D
            sign = -1.0 if c.reflective else 1.0
            focus = np.vstack([np.full_like(u[0], sign * c.f), c.f * u[1] / u[0], c.f * u[2] / u[0]])
            out = focus - hit
            out /= np.sqrt((out ** 2).sum(0))
    return hit, np.where(inside, out, np.nan)
