/** One design's headline numbers, for swap lists and the stock-part search. */

import { useEffect, useState } from 'react'
import { analyze, designOk, gratingUsed, recommendGrooveDensity, replaceSpec, sensorMm, wlCenter } from './physics/optics'
import { lightBudget } from './physics/parts'
import { type Inputs, toSpec, withParts } from './state'

export interface Metrics {
  res: number // nm
  fill: number // spectrum / sensor
  light: number // fraction detected (or reaching the pixels) at the span centre
  signal: number // light × slit width (µm), or light alone with a fibre feed
  warnings: number
}

/** `trace` false: analytic only (a lower bound on the resolution; ~40× faster). */
export function evaluate(s: Inputs, trace = true): Metrics {
  const spec = replaceSpec(toSpec(withParts(s)), { trace })
  const rec = recommendGrooveDensity(spec) // already analysed at its G (no fixes): reuse it
  const G = gratingUsed(spec) ? rec.G : (s.G ?? rec.G)
  const d = G === rec.G ? rec : analyze(spec, G, false)
  if (!designOk(d)) return { res: NaN, fill: NaN, light: NaN, signal: NaN, warnings: d.warnings.length }
  const b = lightBudget(spec, d, [wlCenter(spec)])
  const light = b.geometric * (b.optics?.[0] ?? 1) * (b.sensor && b.sensor_absolute ? b.sensor[0] : 1)
  // An extended source (lamp) sends light in proportion to the slit width; a fibre's core is the source.
  const signal = light * (spec.fiber ? 1 : d.slit_um)
  return { res: d.resolution, fill: d.spectrum_mm / sensorMm(spec), light, signal, warnings: d.warnings.length }
}

/** Evaluate `variants` one per tick so the page stays responsive; restarts when `key` changes. */
export function useProgressive(key: string, variants: Inputs[]): (Metrics | undefined)[] {
  const [out, setOut] = useState<(Metrics | undefined)[]>([])
  useEffect(() => {
    let i = 0
    let alive = true
    const acc: (Metrics | undefined)[] = []
    setOut([])
    const step = () => {
      if (!alive || i >= variants.length) return
      acc[i] = evaluate(variants[i])
      i++
      setOut([...acc])
      setTimeout(step, 0)
    }
    setTimeout(step, 0)
    return () => {
      alive = false
    }
  }, [key]) // eslint-disable-line react-hooks/exhaustive-deps
  return out
}
