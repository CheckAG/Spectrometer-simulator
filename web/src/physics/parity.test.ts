// The TS physics must reproduce the Python core (spectrometer/). Fixtures come
// from web/scripts/make_fixtures.py; regenerate them after changing the Python side.
import { describe, expect, test } from 'vitest'
import fixtures from './fixtures.json'
import { sensorHits, spotAnalysis, trace } from './layout'
import { type Spec, analyze, detectorSignal, lineDip, recommendGrooveDensity, resolutionAcross } from './optics'
import { lensOptions, lightBudget, paraxial } from './parts'

type Num = number | null

/** Equal within a relative/absolute tolerance; null (NaN) only matches NaN. */
function close(actual: number, expected: Num, rel = 1e-9, abs = 1e-9) {
  if (expected === null) return expect(actual, 'expected NaN').toBeNaN()
  expect(Math.abs(actual - expected), `${actual} vs ${expected}`).toBeLessThanOrEqual(abs + rel * Math.abs(expected))
}

describe('catalogue', () => {
  test('lens paraxial values', () => {
    for (const [id, ref] of Object.entries(fixtures.paraxial)) {
      paraxial(id, 587.6).forEach((v, i) => close(v, ref.forward[i], 1e-10, 1e-10))
      paraxial(id, 587.6, true).forEach((v, i) => close(v, ref.reverse[i], 1e-10, 1e-10))
    }
  })
  test('lens order', () => expect(lensOptions()).toEqual(fixtures.lens_options))
})

type Extra = {
  across?: Record<'slit' | 'grating' | 'aberration' | 'total' | 'rld', Num[]>
  spots?: { wavelengths: number[]; exact: boolean; items: Record<string, Num>[] }
  field?: { field_mm: number; items: Record<string, Num>[]; clipped_n: number[] }
  budget?: Record<string, Num[] | Num | boolean | Record<string, number> | null>
}

describe.each(fixtures.cases)('$name', (fx) => {
  const spec = fx.spec as unknown as Spec
  const design = analyze(spec, fx.G)

  test('recommended groove density', () => {
    expect(recommendGrooveDensity(spec).G).toBe(fx.recommended)
  })

  test('design values', () => {
    for (const [key, expected] of Object.entries(fx.design)) {
      const actual = design[key as keyof typeof design]
      if (Array.isArray(expected)) {
        expect((actual as number[]).length, key).toBe(expected.length)
        // Traced blur: float summation order differs slightly from numpy.
        expected.forEach((e, i) => close((actual as number[])[i], e as Num, 1e-6, 1e-9))
      } else if (typeof expected === 'boolean') {
        expect(actual, key).toBe(expected)
      } else {
        close(actual as number, expected as Num, key.includes('aberration') || key === 'resolution' ? 1e-6 : 1e-9)
      }
    }
  })

  test('warnings and fixes', () => {
    expect(design.warnings.map((w) => w.field)).toEqual(fx.warnings.map((w) => w.field))
    expect(design.warnings.map((w) => w.text)).toEqual(fx.warnings.map((w) => w.text))
    expect(design.warnings.map((w) => w.fixes)).toEqual(fx.warnings.map((w) => w.fixes))
  })

  test('detector read-out', () => {
    const [wlPix, signal] = detectorSignal(spec, design, fx.detector.lines)
    const step = fx.detector.step
    fx.detector.wl_pix.forEach((w, i) => close(wlPix[i * step], w as Num, 1e-7, 1e-6))
    fx.detector.signal.forEach((s, i) => close(signal[i * step], s as Num, 1e-6, 1e-9))
    close(lineDip(wlPix, signal, 576.96, 579.07), fx.detector.dip_577 as Num, 1e-6, 1e-9)
  })

  test('traced sensor hits', () => {
    const wls = fx.trace.wavelengths
    for (const mode of ['ideal', 'exact'] as const) {
      const ref = (fx.trace as Record<string, unknown>)[mode] as
        | { mean: Num[]; sensor_pos: number[]; sensor_theta: number }
        | undefined
      if (!ref) continue
      const t = trace(spec, design, wls, undefined, mode === 'exact')
      const sensor = t.elements[t.elements.length - 1]
      close(sensor.pos[0], ref.sensor_pos[0], 1e-7, 1e-7)
      close(sensor.pos[1], ref.sensor_pos[1], 1e-7, 1e-7)
      close(sensor.theta, ref.sensor_theta, 1e-7, 1e-9)
      const hits = sensorHits(t)
      ref.mean.forEach((m, k) => {
        const own = Array.from(hits.slice(k * t.raysPerWl, (k + 1) * t.raysPerWl)).filter(Number.isFinite)
        close(own.length ? own.reduce((a, b) => a + b, 0) / own.length : NaN, m, 1e-7, 1e-7)
      })
    }
  })
})

describe.each(fixtures.cases.filter((c) => 'across' in c))('$name — image quality and light', (fx) => {
  const spec = fx.spec as unknown as Spec
  const design = analyze(spec, fx.G)
  const ex = fx as unknown as Extra & { trace: { wavelengths: number[] } }

  test('resolution across the span', () => {
    const got = resolutionAcross(spec, design, ex.trace.wavelengths)
    for (const k of ['slit', 'grating', 'aberration', 'total', 'rld'] as const)
      ex.across![k].forEach((e, i) => close(got[k][i], e, 1e-6, 1e-9))
  })

  test('spot analysis', () => {
    const got = spotAnalysis(spec, design, ex.spots!.wavelengths, ex.spots!.exact)
    ex.spots!.items.forEach((ref, i) => {
      expect(got[i].n, 'rays').toBe(ref.n)
      for (const k of ['rms_x', 'rms_y', 'rms_r', 'geo', 'airy', 'aberration_nm', 'centroid_mm', 'defocus_mm'] as const)
        close(got[i][k], ref[k], 1e-6, 1e-6)
    })
  })

  test('spots up the slit', () => {
    const { wavelengths, exact } = ex.spots!
    const got = spotAnalysis(spec, design, wavelengths, exact, 6, ex.field!.field_mm, false)
    ex.field!.items.forEach((ref, i) => {
      expect(got[i].n, 'rays').toBe(ref.n)
      for (const k of ['rms_x', 'rms_y', 'geo', 'aberration_nm', 'centroid_mm', 'z_mm'] as const) close(got[i][k], ref[k], 1e-6, 1e-6)
    })
    const clipped = spotAnalysis(spec, design, wavelengths, exact, 6, ex.field!.field_mm)
    expect(clipped.map((x) => x.n)).toEqual(ex.field!.clipped_n)
  })

  test('light budget', () => {
    const got = lightBudget(spec, design, ex.spots!.wavelengths)
    const ref = ex.budget!
    for (const k of ['collimator', 'grating', 'focuser', 'optics', 'sensor'] as const) {
      const r = ref[k] as Num[] | null
      if (r === null) expect(got[k], k).toBeNull()
      else r.forEach((e, i) => close(got[k]![i], e, 1e-9, 1e-12))
    }
    expect(got.sensor_absolute).toBe(ref.sensor_absolute)
    expect(Object.keys(got.geometry)).toEqual(Object.keys(ref.geometry as Record<string, number>))
    for (const [k, v] of Object.entries(ref.geometry as Record<string, number>)) close(got.geometry[k], v, 1e-6, 1e-9)
    close(got.geometric, ref.geometric as number, 1e-6, 1e-9)
  })
})
