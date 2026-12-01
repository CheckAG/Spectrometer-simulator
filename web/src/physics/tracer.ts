/**
 * Sequential 2-D ray tracer — port of spectrometer/tracer.py.
 *
 * A ray is (x, y, angle). Rays travel as parallel arrays. Every element is a
 * line segment in its local frame (x = 0, |y| ≤ aperture/2); `theta` rotates
 * global → local (local angle = global angle + theta).
 * Grating β uses the opposite sign to optics.ts (β_tracer = −β).
 */

export interface Rays {
  x: Float64Array
  y: Float64Array
  a: Float64Array
}

export type ElementType = 'lens' | 'spherical_mirror' | 'grating' | 'sensor'

export const angleWrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a))

export function makeRays(n: number): Rays {
  return { x: new Float64Array(n), y: new Float64Array(n), a: new Float64Array(n) }
}

interface Hit {
  x: number // global
  y: number
  ahead: boolean // the ray actually travels to the element
  inside: boolean // within the aperture
  lx: number // local hit and local direction (exact mirror needs them)
  ly: number
  ux: number
  uy: number
}

export abstract class OpticalElement {
  abstract readonly type: ElementType
  readonly exact: boolean = false
  readonly c: number
  readonly s: number

  constructor(
    public aperture: number,
    public pos: [number, number],
    public theta: number,
    public name: string,
  ) {
    this.c = Math.cos(theta)
    this.s = Math.sin(theta)
  }

  toLocal(x: number, y: number): [number, number] {
    const dx = x - this.pos[0]
    const dy = y - this.pos[1]
    return [this.c * dx - this.s * dy, this.s * dx + this.c * dy]
  }

  toGlobal(lx: number, ly: number): [number, number] {
    return [this.c * lx + this.s * ly + this.pos[0], -this.s * lx + this.c * ly + this.pos[1]]
  }

  protected intersect(x: number, y: number, angle: number): Hit {
    const [px, py] = this.toLocal(x, y)
    const th = angle + this.theta
    const t = -px / Math.cos(th)
    const ly = py + t * Math.sin(th)
    const ahead = Number.isFinite(t) && t > 1e-9
    const inside = ahead && Math.abs(ly) <= this.aperture / 2 + 1e-9
    const [gx, gy] = this.toGlobal(0, ly)
    return { x: gx, y: gy, ahead, inside, lx: 0, ly, ux: Math.cos(th), uy: Math.sin(th) }
  }

  protected abstract outAngle(angle: number, lmb: number, hit: Hit): number

  /** Blocked rays get angle NaN; rays that never reach the element are NaN throughout. */
  propagate(rays: Rays, lmb: number | Float64Array): Rays {
    const n = rays.x.length
    const out = makeRays(n)
    for (let i = 0; i < n; i++) {
      const hit = this.intersect(rays.x[i], rays.y[i], rays.a[i])
      out.x[i] = hit.ahead ? hit.x : NaN
      out.y[i] = hit.ahead ? hit.y : NaN
      out.a[i] = hit.inside ? this.outAngle(rays.a[i], typeof lmb === 'number' ? lmb : lmb[i], hit) : NaN
    }
    return out
  }
}

/** Ideal thin lens / mirror: a ray at local angle a goes through (±f, f·tan a). */
export class FocalElement extends OpticalElement {
  readonly type: ElementType

  constructor(
    public f: number,
    aperture: number,
    pos: [number, number],
    theta: number,
    public reflective: boolean,
    name: string,
  ) {
    super(aperture, pos, theta, name)
    this.type = reflective ? 'spherical_mirror' : 'lens'
  }

  protected outAngle(angle: number, _lmb: number, hit: Hit): number {
    const sign = this.reflective ? -1 : 1
    const local = angle + this.theta
    const [fx, fy] = this.toGlobal(sign * this.f, this.f * Math.tan(local))
    const th = Math.atan2(fy - hit.y, fx - hit.x)
    return this.f < 0 ? th + Math.PI : th
  }
}

export const Lens = (f: number, aperture: number, pos: [number, number], theta: number, name: string) =>
  new FocalElement(f, aperture, pos, theta, false, name)
export const SphericalMirror = (f: number, aperture: number, pos: [number, number], theta: number, name: string) =>
  new FocalElement(f, aperture, pos, theta, true, name)

/** Concave sphere traced exactly (vertex at pos, concave toward local −x, R = 2f). */
export class ExactSphericalMirror extends OpticalElement {
  readonly type: ElementType = 'spherical_mirror'
  override readonly exact = true
  readonly R: number

  constructor(
    public f: number,
    aperture: number,
    pos: [number, number],
    theta: number,
    name: string,
  ) {
    super(aperture, pos, theta, name)
    this.R = 2 * f
  }

  protected override intersect(x: number, y: number, angle: number): Hit {
    const [px, py] = this.toLocal(x, y)
    const th = angle + this.theta
    const ux = Math.cos(th)
    const uy = Math.sin(th)
    const cx = px + this.R // origin relative to the centre (−R, 0)
    const b = cx * ux + py * uy
    const disc = b * b - (cx * cx + py * py - this.R * this.R)
    let t = Infinity
    for (const r of [-b - Math.sqrt(disc), -b + Math.sqrt(disc)]) {
      // vertex-side cap only, nearest hit ahead of the ray
      if (px + r * ux > -this.R && r > 1e-9 && r < t) t = r
    }
    const ahead = Number.isFinite(t)
    const lx = px + t * ux
    const ly = py + t * uy
    const inside = ahead && Math.abs(ly) <= this.aperture / 2 + 1e-9
    const [gx, gy] = ahead ? this.toGlobal(lx, ly) : [NaN, NaN]
    return { x: gx, y: gy, ahead, inside, lx, ly, ux, uy }
  }

  protected outAngle(_angle: number, _lmb: number, hit: Hit): number {
    const nx = (hit.lx + this.R) / this.R
    const ny = hit.ly / this.R
    const dot = hit.ux * nx + hit.uy * ny
    return angleWrap(Math.atan2(hit.uy - 2 * dot * ny, hit.ux - 2 * dot * nx) - this.theta)
  }
}

export class Sensor extends OpticalElement {
  readonly type: ElementType = 'sensor'
  /** Height (mm) along z, clipping the 3-D trace; null = unlimited. */
  height: number | null = null
  protected outAngle(): number {
    return NaN
  }
}

/** One surface of a RealLens: vertex x (local), radius (null = flat), semi-diameter, index after it. */
export interface LensSurface {
  x: number
  R: number | null
  semi: number
  n: (wlUm: number) => number
}

/**
 * A catalogue lens traced surface by surface: spherical surfaces, Snell's law,
 * glass index per wavelength. Light travels toward local +x. `aperture` is the
 * stop that aims ray fans; the surfaces clip at their own semi-diameters.
 */
export class RealLens extends OpticalElement {
  readonly type: ElementType = 'lens'

  constructor(
    public surfaces: LensSurface[],
    public f: number,
    aperture: number,
    pos: [number, number],
    theta: number,
    name: string,
  ) {
    super(aperture, pos, theta, name)
  }

  /** Local point q and unit direction u (2 or 3 components) → exit point and direction, NaN if lost. */
  traceLocal(q: number[], u: number[], lmb: number): [number[], number[]] {
    q = [...q]
    u = [...u]
    const k = q.length
    const lost = (): [number[], number[]] => [q.map(() => NaN), u.map(() => NaN)]
    const wlUm = lmb * 1e6
    let n1 = 1
    for (const { x: xv, R, semi, n } of this.surfaces) {
      let t: number
      const normal = new Array(k).fill(0)
      if (R === null) {
        t = (xv - q[0]) / u[0]
        q = q.map((v, i) => v + t * u[i])
        normal[0] = -1
      } else {
        const c = new Array(k).fill(0)
        c[0] = xv + R
        const oc = q.map((v, i) => v - c[i])
        const b = oc.reduce((s2, v, i) => s2 + v * u[i], 0)
        const cc = oc.reduce((s2, v) => s2 + v * v, 0) - R * R
        t = -b - Math.sign(R) * Math.sqrt(b * b - cc)
        q = q.map((v, i) => v + t * u[i])
        for (let i = 0; i < k; i++) normal[i] = (q[i] - c[i]) / R // faces the incoming light
      }
      const r2 = q.slice(1).reduce((s2, v) => s2 + v * v, 0)
      if (!(t > -1e-9) || r2 > semi * semi + 1e-9) return lost()
      const n2 = n(wlUm)
      const eta = n1 / n2
      const cosI = -normal.reduce((s2, v, i) => s2 + v * u[i], 0)
      const kk = 1 - eta * eta * (1 - cosI * cosI) // < 0: total internal reflection → NaN
      u = u.map((v, i) => eta * v + (eta * cosI - Math.sqrt(kk)) * normal[i])
      n1 = n2
    }
    return [q, u]
  }

  protected outAngle(): number {
    return NaN // unused: propagate is overridden
  }

  override propagate(rays: Rays, lmb: number | Float64Array): Rays {
    const n = rays.x.length
    const out = makeRays(n)
    for (let i = 0; i < n; i++) {
      const [px, py] = this.toLocal(rays.x[i], rays.y[i])
      const a = rays.a[i] + this.theta
      const [q, u] = this.traceLocal([px, py], [Math.cos(a), Math.sin(a)], typeof lmb === 'number' ? lmb : lmb[i])
      const [gx, gy] = this.toGlobal(q[0], q[1])
      out.x[i] = gx
      out.y[i] = gy
      out.a[i] = Math.atan2(u[1], u[0]) - this.theta
    }
    return out
  }
}

/** Reflective or transmissive grating, order m. Evanescent orders → NaN. */
export class Grating extends OpticalElement {
  readonly type: ElementType = 'grating'

  constructor(
    public ngroves: number,
    aperture: number,
    pos: [number, number],
    theta: number,
    public m: number,
    public transmissive: boolean,
    name = 'Grating',
  ) {
    super(aperture, pos, theta, name)
  }

  protected outAngle(angle: number, lmb: number): number {
    const d = 1e-3 / this.ngroves
    const beta = Math.asin(Math.sin(angle + this.theta) - (this.m * lmb) / d)
    return this.transmissive ? angleWrap(beta - this.theta) : angleWrap(Math.PI - beta - this.theta)
  }
}

/** Fan of nRays from each point spanning `element`'s aperture; grouped by point. */
export function fanRays(points: [number, number][], element: OpticalElement, nRays: number): Rays {
  const hx = (element.aperture / 2) * Math.sin(element.theta)
  const hy = (element.aperture / 2) * Math.cos(element.theta)
  const out = makeRays(points.length * nRays)
  points.forEach(([px, py], p) => {
    const lo = Math.atan2(element.pos[1] + hy - py, element.pos[0] + hx - px)
    const hi = Math.atan2(element.pos[1] - hy - py, element.pos[0] - hx - px)
    for (let k = 0; k < nRays; k++) {
      const i = p * nRays + k
      out.x[i] = px
      out.y[i] = py
      out.a[i] = lo + ((hi - lo) * k) / (nRays - 1)
    }
  })
  return out
}

/** Rays at every step: [initial, after element 0, after element 1, …]. */
export function propagateRays(elements: OpticalElement[], rays: Rays, lmb: number | Float64Array): Rays[] {
  const steps = [rays]
  for (const e of elements) steps.push(e.propagate(steps[steps.length - 1], lmb))
  return steps
}

/** Rays repeated `times` (for tracing several wavelengths at once). */
export function tileRays(rays: Rays, times: number): Rays {
  const n = rays.x.length
  const out = makeRays(n * times)
  for (let t = 0; t < times; t++) {
    out.x.set(rays.x, t * n)
    out.y.set(rays.y, t * n)
    out.a.set(rays.a, t * n)
  }
  return out
}


/**
 * 3-D trace through the same planar layout, for spot diagrams — port of
 * propagate_3d. Each element is its 2-D line swept along z: lenses and mirrors
 * round, grating grooves along z (conical diffraction off the plane). Returns
 * the hit points in the last element's local frame (x = 0, y along it, z).
 */
export function propagate3d(
  elements: OpticalElement[],
  start: [number, number, number],
  dirs: [number, number, number][],
  lmb: Float64Array,
): [number, number, number][] {
  return dirs.map((d0, i) => {
    let p: number[] = [...start]
    let d: number[] = [...d0]
    for (const el of elements) {
      const c = el.c, s = el.s
      const qx = p[0] - el.pos[0], qy = p[1] - el.pos[1]
      const q = [c * qx - s * qy, s * qx + c * qy, p[2]]
      const u = [c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]]
      let hit: number[], out: number[] | null
      if (el instanceof RealLens) [hit, out] = el.traceLocal(q, u, lmb[i])
      else [hit, out] = element3d(el, q, u, lmb[i])
      if (out === null) return [hit[0], hit[1], hit[2]] as [number, number, number]
      p = [c * hit[0] + s * hit[1] + el.pos[0], -s * hit[0] + c * hit[1] + el.pos[1], hit[2]]
      d = [c * out[0] + s * out[1], -s * out[0] + c * out[1], out[2]]
    }
    return [p[0], p[1], p[2]] as [number, number, number]
  })
}

/** One planar or mirror element in its local frame: [hit, new direction]; direction null at the sensor. */
function element3d(el: OpticalElement, q: number[], u: number[], lmb: number): [number[], number[] | null] {
  const nan = [NaN, NaN, NaN]
  let t: number
  if (el instanceof ExactSphericalMirror) {
    const oc = [q[0] + el.R, q[1], q[2]]
    const b = oc[0] * u[0] + oc[1] * u[1] + oc[2] * u[2]
    const disc = b * b - (oc[0] ** 2 + oc[1] ** 2 + oc[2] ** 2 - el.R ** 2)
    t = Infinity
    for (const r of [-b - Math.sqrt(disc), -b + Math.sqrt(disc)]) {
      if (q[0] + r * u[0] > -el.R && r > 1e-9 && r < t) t = r
    }
    if (!Number.isFinite(t)) t = NaN
  } else {
    t = -q[0] / u[0]
    if (!(t > 1e-9)) t = NaN
  }
  const hit = q.map((v, i) => v + t * u[i])
  const r2 = hit[1] ** 2 + hit[2] ** 2
  if (el instanceof Sensor) {
    let inside = Math.abs(hit[1]) <= el.aperture / 2
    if (el.height) inside = inside && Math.abs(hit[2]) <= el.height / 2
    return [inside ? hit : nan, null]
  }
  let inside: boolean
  let out: number[]
  if (el instanceof Grating) {
    inside = Math.abs(hit[1]) <= el.aperture / 2 && Math.abs(hit[2]) <= el.aperture / 2
    const uy = u[1] - (el.m * lmb) / (1e-3 / el.ngroves)
    const ux = Math.sqrt(1 - uy * uy - u[2] * u[2]) * Math.sign(u[0]) * (el.transmissive ? 1 : -1)
    out = [ux, uy, u[2]]
  } else if (el instanceof ExactSphericalMirror) {
    inside = r2 <= (el.aperture / 2) ** 2 + 1e-9
    const nrm = [(hit[0] + el.R) / el.R, hit[1] / el.R, hit[2] / el.R]
    const dot = u[0] * nrm[0] + u[1] * nrm[1] + u[2] * nrm[2]
    out = u.map((v, i) => v - 2 * dot * nrm[i])
  } else {
    const fe = el as FocalElement // ideal: through the focal-plane point, as in 2-D
    inside = r2 <= (fe.aperture / 2) ** 2 + 1e-9
    const sign = fe.reflective ? -1 : 1
    const focus = [sign * fe.f, (fe.f * u[1]) / u[0], (fe.f * u[2]) / u[0]]
    out = focus.map((v, i) => v - hit[i])
    const len = Math.hypot(out[0], out[1], out[2])
    out = out.map((v) => v / len)
  }
  return [hit, inside ? out : nan]
}
