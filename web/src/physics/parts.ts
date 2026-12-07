/**
 * Off-the-shelf parts — port of spectrometer/parts.py. The catalogue is the
 * Python core's own data file (spectrometer/data/parts.json), imported as is.
 */

import data from '../../../spectrometer/data/parts.json'
import { RealLens, type LensSurface } from './tracer'
// optics.ts imports this module too; the cycle is safe because these are only used inside functions.
import { type Design, type Spec, collimatorAperture, fiberConeMm, gratingUsed, lensesUsed, mirrorsUsed } from './optics'

type Curve = { wl_nm: number[]; value: number[] }
export interface LensPart {
  id: string
  vendor: string
  kind: string
  f_nominal: number
  diameter: number
  name: string
  url: string
  surfaces: { R: number | null; t: number; glass: string | null; semi: number }[]
  coating: string | null
  source: string
}
export interface GratingPart {
  id: string
  vendor: string
  type: 'reflective' | 'transmissive'
  G: number
  blaze_nm: number
  blaze_angle_deg: number
  size_mm: [number, number]
  name: string
  url: string
  efficiency: Curve | null
  peak_efficiency?: number
  source: string
}
export interface MirrorPart { id: string; vendor: string; f: number; R: number; diameter: number; coating: string; name: string; url: string; source: string }
export interface SensorPart {
  id: string
  vendor: string
  n_pixels: number
  pixel_um: number
  pixel_height_um: number
  name: string
  url: string
  source: string
  response: Curve & { kind: 'A/W' | 'relative'; source: string }
}
export interface SlitPart { id: string; vendor: string; width_um: number; height_mm: number; name: string; url: string; source: string }
export interface FiberPart { id: string; vendor: string; core_um: number; na: number; name: string; url: string; source: string }

export interface Catalog {
  retrieved: string
  glasses: Record<string, { sellmeier: number[]; range_um: number[]; source: string }>
  coatings: Record<string, Curve & { kind: string; name: string; url: string; source: string }>
  lenses: LensPart[]
  gratings: GratingPart[]
  mirrors: MirrorPart[]
  sensors: SensorPart[]
  slits: SlitPart[]
  fibers: FiberPart[]
}
export const catalog = data as unknown as Catalog

export type Kind = 'lenses' | 'gratings' | 'mirrors' | 'sensors' | 'slits' | 'fibers'
interface PartsByKind { lenses: LensPart; gratings: GratingPart; mirrors: MirrorPart; sensors: SensorPart; slits: SlitPart; fibers: FiberPart }

/** Catalogue entry by kind and id (throws for an unknown id, like the Python core). */
export function part<K extends Kind>(kind: K, id: string): PartsByKind[K] {
  const p = (catalog[kind] as PartsByKind[K][]).find((x) => x.id === id)
  if (!p) throw new Error(`unknown ${kind} part ${id}`)
  return p
}
export const lens = (id: string) => part('lenses', id)

/** Ids of a kind, optionally matching fields (e.g. {type: 'reflective'}). */
export const ids = (kind: Kind, match: Record<string, unknown> = {}) =>
  (catalog[kind] as unknown as Record<string, unknown>[])
    .filter((p) => Object.entries(match).every(([k, v]) => p[k] === v))
    .map((p) => p.id as string)

/** Refractive index (Sellmeier, λ in µm); air (null) = 1. */
export function index(glass: string | null, wlUm: number): number {
  if (glass === null) return 1
  const [B1, C1, B2, C2, B3, C3] = catalog.glasses[glass].sellmeier
  const w2 = wlUm * wlUm
  return Math.sqrt(1 + (B1 * w2) / (w2 - C1) + (B2 * w2) / (w2 - C2) + (B3 * w2) / (w2 - C3))
}

/** [R, thickness to the next surface, glass after it, semi] in travel order (flipped: last surface first). */
function sequence(id: string, reverse: boolean): [number | null, number, string | null, number][] {
  const s = lens(id).surfaces
  if (!reverse) return s.map((x) => [x.R, x.t, x.glass, x.semi])
  const out: [number | null, number, string | null, number][] = []
  for (let i = s.length - 1; i >= 0; i--) {
    const before = i > 0 ? s[i - 1] : null
    out.push([s[i].R === null ? null : -s[i].R!, before ? before.t : 0, before ? before.glass : null, s[i].semi])
  }
  return out
}

/** [EFL, front focal distance, back focal distance, glass length] (mm) at wlNm. */
export function paraxial(id: string, wlNm: number, reverse = false): [number, number, number, number] {
  const seq = sequence(id, reverse)
  // 2×2 ray-transfer matrix [[A, B], [C, D]], refraction then translation per surface.
  let A = 1, B = 0, C = 0, D = 1
  let n1 = 1
  seq.forEach(([R, t, glass], k) => {
    const n2 = index(glass, wlNm * 1e-3)
    const power = R === null ? 0 : (n2 - n1) / R
    ;[A, B, C, D] = [A, B, -power * A + C, -power * B + D]
    if (k < seq.length - 1) [A, B, C, D] = [A + (t / n2) * C, B + (t / n2) * D, C, D]
    n1 = n2
  })
  const length = seq.slice(0, -1).reduce((s, x) => s + x[1], 0)
  return [-1 / C, -D / C, -A / C, length]
}

export const efl = (id: string, wlNm: number) => paraxial(id, wlNm)[0]

/**
 * A RealLens standing in for an ideal lens of focal length f at `pos`: a
 * collimator keeps the front focal point at local x = −f (turned round, flatter
 * side to the slit), a camera its back focal point at +f.
 */
export function makeLens(
  id: string,
  pos: [number, number],
  theta: number,
  f: number,
  aperture: number,
  role: 'collimator' | 'camera',
  wlNm: number,
  name = '',
): RealLens {
  const reverse = role === 'collimator'
  const seq = sequence(id, reverse)
  const [lensF, ffd, bfd, length] = paraxial(id, wlNm, reverse)
  let x = role === 'collimator' ? -f + ffd : f - bfd - length
  const surfaces: LensSurface[] = []
  for (const [R, t, glass, semi] of seq) {
    surfaces.push({ x, R, semi, n: (w: number) => index(glass, w) })
    x += t
  }
  return new RealLens(surfaces, lensF, aperture, pos, theta, name || id)
}

/** Lens ids, by vendor, kind, then focal length (Python's tuple sort). */
export const lensOptions = () =>
  [...catalog.lenses]
    .sort((a, b) =>
      a.vendor !== b.vendor ? (a.vendor < b.vendor ? -1 : 1) : a.kind !== b.kind ? (a.kind < b.kind ? -1 : 1) : a.f_nominal - b.f_nominal,
    )
    .map((l) => l.id)

/** Longest lens of the same vendor and kind with nominal f ≤ fMax, or null. */
export function nearestLens(id: string, fMax: number): string | null {
  const me = lens(id)
  const same = catalog.lenses.filter((l) => l.vendor === me.vendor && l.kind === me.kind && l.f_nominal <= fMax)
  return same.length ? same.reduce((a, b) => (b.f_nominal > a.f_nominal ? b : a)).id : null
}

/** numpy.interp: the end values hold outside the range. */
export function curveAt(c: Curve, wl: number): number {
  const xs = c.wl_nm, ys = c.value, n = xs.length
  if (wl <= xs[0]) return ys[0]
  if (wl >= xs[n - 1]) return ys[n - 1]
  let lo = 0, hi = n - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (xs[mid] <= wl) lo = mid
    else hi = mid
  }
  return ys[lo] + ((ys[hi] - ys[lo]) * (wl - xs[lo])) / (xs[hi] - xs[lo])
}

export const coatingReflectance = (id: string, wl: number) => curveAt(catalog.coatings[id], wl)
/** Two air–glass surfaces with the lens's AR coating; null when the catalogue has no curve for it. */
export const lensTransmission = (id: string, wl: number) => {
  const coating = lens(id).coating
  return coating === null ? null : (1 - coatingReflectance(coating, wl)) ** 2
}
export const mirrorReflectance = (id: string, wl: number) => coatingReflectance(part('mirrors', id).coating, wl)

const sinc = (x: number) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x))

/** Absolute first-order efficiency; measured Littrow curves shifted to η(λ / cos K). */
export function gratingEfficiency(id: string, wl: number, includedDeg = 0, m = 1): number {
  const g = part('gratings', id)
  const cosK = g.type === 'reflective' ? Math.cos(((includedDeg * Math.PI) / 180) / 2) : 1
  if (g.efficiency && m === 1) return curveAt(g.efficiency, wl / cosK)
  const peak = g.peak_efficiency ?? Math.max(...g.efficiency!.value)
  return peak * sinc(m - (g.blaze_nm * cosK) / wl) ** 2
}

/** [response, absolute?]: QE from an A/W curve, else the relative response. */
export function sensorQe(id: string, wl: number): [number, boolean] {
  const r = part('sensors', id).response
  const v = curveAt(r, wl)
  return r.kind === 'A/W' ? [(v * 1239.84) / wl, true] : [v, false]
}

/** Fraction of a uniformly lit round core passing a centred slit (trapezoid rule, as numpy). */
export function discThroughSlit(coreUm: number, widthUm: number, heightUm: number, n = 2001): number {
  const r = coreUm / 2
  const a = Math.min(widthUm / 2, r)
  let area = 0
  let prev = 0
  for (let i = 0; i < n; i++) {
    const x = -a + (2 * a * i) / (n - 1)
    const chord = 2 * Math.min(Math.sqrt(Math.max(r * r - x * x, 0)), heightUm / 2)
    if (i > 0) area += ((chord + prev) / 2) * ((2 * a) / (n - 1))
    prev = chord
  }
  return area / (Math.PI * r * r)
}

export interface LightBudget {
  collimator: number[] | null
  grating: number[] | null
  focuser: number[] | null
  optics: number[] | null
  sensor: number[] | null
  sensor_absolute: boolean
  geometry: Record<string, number>
  geometric: number
}

/** Where the light goes: spectral terms per wavelength and geometric factors (0–1). */
export function lightBudget(spec: Spec, design: Design, wls: number[]): LightBudget {
  const element = (lensId: string | null, mirrorId: string | null) => {
    if (lensesUsed(spec) && lensId) return lens(lensId).coating === null ? null : wls.map((w) => lensTransmission(lensId, w)!)
    if (mirrorsUsed(spec) && mirrorId) return wls.map((w) => mirrorReflectance(mirrorId, w))
    return null
  }
  const collimator = element(spec.lens1, spec.mirror1)
  const grating = gratingUsed(spec) ? wls.map((w) => gratingEfficiency(spec.grating_part!, w, design.included_deg, spec.m)) : null
  const focuser = element(spec.lens2, spec.mirror2)
  const known = [collimator, grating, focuser].filter((v): v is number[] => v !== null)
  const optics = known.length ? wls.map((_, i) => known.reduce((p, v) => p * v[i], 1)) : null
  let sensor: number[] | null = null
  let absolute = false
  if (spec.sensor) {
    const r = wls.map((w) => sensorQe(spec.sensor!, w))
    sensor = r.map((x) => x[0])
    absolute = r.length ? r[0][1] : part('sensors', spec.sensor).response.kind === 'A/W'
  }
  const geometry: Record<string, number> = {}
  if (spec.fiber) {
    const fiber = part('fibers', spec.fiber)
    if (spec.slit_part) {
      const slit = part('slits', spec.slit_part)
      geometry['slit passes of the fibre core'] = discThroughSlit(fiber.core_um, slit.width_um, slit.height_mm * 1e3)
    }
    const ca = collimatorAperture(spec)
    if (ca && fiberConeMm(spec) > ca) geometry['collimator catches of the fibre cone'] = (ca / fiberConeMm(spec)) ** 2
  }
  const footprint = spec.beam_mm / Math.cos((design.alpha * Math.PI) / 180)
  geometry['grating catches of the beam'] = Math.min(1, spec.grating_mm / footprint)
  if (spec.pixel_height_um) {
    const sourceMm = spec.fiber
      ? Math.min(part('fibers', spec.fiber).core_um * 1e-3, spec.slit_part ? part('slits', spec.slit_part).height_mm : Infinity)
      : spec.slit_part
        ? part('slits', spec.slit_part).height_mm
        : null
    if (sourceMm) {
      const imageMm = (sourceMm * spec.f2) / spec.f1
      geometry['pixels catch of the slit-image height'] = Math.min(1, (spec.pixel_height_um * 1e-3) / imageMm)
    }
  }
  const factors = Object.values(geometry)
  return {
    collimator, grating, focuser, optics, sensor, sensor_absolute: absolute, geometry,
    geometric: factors.length ? factors.reduce((p, v) => p * v, 1) : 1,
  }
}
