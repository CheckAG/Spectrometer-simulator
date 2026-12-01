/** App inputs, their limits, and the URL query-string round trip (shareable links). */

import * as C from './physics/config'
import { type Spec, makeSpec, resolveSpec } from './physics/optics'
import { type Kind, ids } from './physics/parts'

/** Catalogue part inputs and the catalogue they come from; null = ideal / custom. */
export const PART_KINDS = {
  lens1: 'lenses', lens2: 'lenses', mirror1: 'mirrors', mirror2: 'mirrors',
  grating_part: 'gratings', sensor: 'sensors', slit_part: 'slits', fiber: 'fibers',
} as const satisfies Record<string, Kind>
export type PartKey = keyof typeof PART_KINDS

export interface Inputs {
  transmissive: boolean
  lenses: boolean // reflective grating with lenses instead of mirrors
  wl_min: number
  wl_max: number
  resolution: number
  pixel_um: number
  n_pixels: number
  sampling: number
  f1: number
  f2: number
  beam_mm: number
  exact: boolean
  angle: number | null // null: follow the computed angle
  G: number | null // null: follow the recommendation
  blaze: number | null // null: computed blaze
  slit: number | null // µm; null: sized for `sampling` pixels
  lens1: string | null
  lens2: string | null
  mirror1: string | null
  mirror2: string | null
  grating_part: string | null
  sensor: string | null
  slit_part: string | null
  fiber: string | null
}

export const DEFAULTS: Inputs = {
  transmissive: true,
  lenses: false,
  wl_min: C.DEFAULT_SPAN_START,
  wl_max: C.DEFAULT_SPAN_END,
  resolution: C.DEFAULT_SPECTRAL_RES,
  pixel_um: C.DEFAULT_PIXEL_SIZE,
  n_pixels: C.DEFAULT_N_PIXELS,
  sampling: C.DEFAULT_SAMPLING,
  f1: C.DEFAULT_F1,
  f2: C.DEFAULT_F2,
  beam_mm: C.LENS_APERTURE,
  exact: false,
  angle: null,
  G: null,
  blaze: null,
  slit: null,
  lens1: null,
  lens2: null,
  mirror1: null,
  mirror2: null,
  grating_part: null,
  sensor: null,
  slit_part: null,
  fiber: null,
}

type NumKey = Exclude<{ [K in keyof Inputs]: Inputs[K] extends number | null ? K : never }[keyof Inputs], PartKey>

export const LIMITS: Record<Exclude<NumKey, 'G'>, [number, number]> = {
  wl_min: [C.WAVELENGTH_MIN, C.WAVELENGTH_MAX],
  wl_max: [C.WAVELENGTH_MIN, C.WAVELENGTH_MAX],
  resolution: [C.SPECTRAL_RES_MIN, C.SPECTRAL_RES_MAX],
  pixel_um: [C.PIXEL_SIZE_MIN, C.PIXEL_SIZE_MAX],
  n_pixels: [C.N_PIXELS_MIN, C.N_PIXELS_MAX],
  sampling: [1, 10],
  f1: [C.FOCAL_LENGTH_MIN, C.FOCAL_LENGTH_MAX],
  f2: [C.FOCAL_LENGTH_MIN, C.FOCAL_LENGTH_MAX],
  beam_mm: [2, C.GRATING_APERTURE],
  angle: [C.INCLUDED_ANGLE_MIN, C.INCLUDED_ANGLE_MAX],
  blaze: [C.WAVELENGTH_MIN, C.WAVELENGTH_MAX],
  slit: [1, 2000],
}

export function clamp(key: keyof typeof LIMITS, v: number): number {
  const [lo, hi] = LIMITS[key]
  const c = Math.min(Math.max(v, lo), hi)
  return key === 'n_pixels' ? Math.round(c) : c
}

/** Inputs from a query string; anything missing or invalid falls back to the default. */
export function fromQuery(search: string): Inputs {
  const q = new URLSearchParams(search)
  const out: Inputs = { ...DEFAULTS }
  if (q.has('grating_type')) out.transmissive = q.get('grating_type') !== 'Reflective'
  if (q.has('optics')) out.lenses = q.get('optics') === 'Lenses'
  for (const key of Object.keys(PART_KINDS) as PartKey[]) {
    const id = q.get(key)
    if (id && ids(PART_KINDS[key]).includes(id)) out[key] = id
  }
  if (q.has('exact')) out.exact = q.get('exact') === 'True'
  if (q.has('G') && C.GROOVE_OPTIONS.includes(Number(q.get('G')))) out.G = Number(q.get('G'))
  for (const key of Object.keys(LIMITS) as (keyof typeof LIMITS)[]) {
    const raw = q.get(key)
    const v = raw === null ? NaN : Number(raw)
    if (Number.isFinite(v)) (out as unknown as Record<string, number>)[key] = clamp(key, v)
  }
  if (out.wl_min >= out.wl_max) [out.wl_min, out.wl_max] = [DEFAULTS.wl_min, DEFAULTS.wl_max]
  return withParts(out)
}

/** Query string for the current inputs; same keys as the Streamlit app, so links carry over. */
export function toQuery(s: Inputs): string {
  const q = new URLSearchParams()
  q.set('grating_type', s.transmissive ? 'Transmissive' : 'Reflective')
  q.set('optics', s.lenses ? 'Lenses' : 'Mirrors')
  for (const key of Object.keys(PART_KINDS) as PartKey[]) if (s[key]) q.set(key, s[key]!)
  for (const key of Object.keys(LIMITS) as (keyof typeof LIMITS)[]) {
    const v = s[key]
    if (v !== null) q.set(key, String(v))
  }
  if (s.G !== null) q.set('G', String(s.G))
  if (s.exact) q.set('exact', 'True')
  return q.toString()
}

/**
 * Catalogue parts write the values they fix back into the inputs (as the
 * Streamlit app does), so removing a part keeps the design where it was.
 */
export function withParts(s: Inputs): Inputs {
  if (!(Object.keys(PART_KINDS) as PartKey[]).some((k) => s[k])) return s
  const p = resolveSpec(toSpecRaw(s))
  const r2 = (v: number) => Math.round(v * 100) / 100
  return { ...s, f1: r2(p.f1), f2: r2(p.f2), pixel_um: p.pixel_um, n_pixels: p.n_pixels, beam_mm: s.fiber ? r2(p.beam_mm) : s.beam_mm }
}

/** The Spec, with catalogue parts applied (like the Python dataclass's __post_init__). */
export const toSpec = (s: Inputs): Spec => resolveSpec(toSpecRaw(s))

function toSpecRaw(s: Inputs): Spec {
  return makeSpec({
    wl_min: s.wl_min,
    wl_max: s.wl_max,
    resolution: s.resolution,
    pixel_um: s.pixel_um,
    n_pixels: s.n_pixels,
    sampling: s.sampling,
    f1: s.f1,
    f2: s.f2,
    included_deg: s.angle,
    transmissive: s.transmissive,
    m: C.DIFFRACTION_ORDER,
    beam_mm: s.beam_mm,
    blaze_nm: s.blaze,
    exact_mirrors: s.exact,
    lenses: s.lenses,
    slit_um: s.slit,
    ...Object.fromEntries((Object.keys(PART_KINDS) as PartKey[]).map((k) => [k, s[k]])),
  })
}

/** Apply a warning's fix (Spec overrides) to the inputs. */
export function applyFix(s: Inputs, fix: Partial<Spec>): Inputs {
  const out = { ...s }
  for (const [field, value] of Object.entries(fix)) {
    const key = ({ included_deg: 'angle', blaze_nm: 'blaze', slit_um: 'slit' } as Record<string, string>)[field] ?? field
    ;(out as unknown as Record<string, unknown>)[key] =
      value === null || !(key in LIMITS) ? value : clamp(key as keyof typeof LIMITS, value as number)
  }
  return withParts(out)
}
