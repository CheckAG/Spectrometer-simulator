/** Image quality (spots, resolution across the span) and the light budget. */

import { Fragment, useMemo } from 'react'
import { wavelengthRgb } from './color'
import { buildComponents, spotAnalysis } from './physics/layout'
import { type Design, type Spec, czernyTurner, interp, resolutionAcross, sensorMm, wlCenter } from './physics/optics'
import { lens, lightBudget, part } from './physics/parts'

const linspace = (a: number, b: number, n: number) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1))
const finite = (v: number[]) => v.filter(Number.isFinite)
const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)} %`

interface Series {
  name: string
  ys: number[]
  color: string
  dash?: string
  width?: number
}

/** Minimal SVG line chart with a legend; y from 0. */
function LineChart({ xs, series, yLabel, yMax, label }: { xs: number[]; series: Series[]; yLabel: string; yMax?: number; label: string }) {
  const W = 640
  const H = 240
  const L = 46
  const B = 28
  const top = yMax ?? Math.max(...series.flatMap((s) => finite(s.ys)), 1e-9) * 1.1
  const x = (v: number) => L + ((v - xs[0]) / (xs[xs.length - 1] - xs[0])) * (W - L - 8)
  const y = (v: number) => H - B - (Math.min(v, top) / top) * (H - B - 8)
  const ticks = linspace(0, top, 5)
  const xt = linspace(xs[0], xs[xs.length - 1], 5)
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - 8} y1={y(t)} y2={y(t)} className="grid" />
            <text x={L - 6} y={y(t) + 4} textAnchor="end" className="tick">{t < 1 ? t.toFixed(2) : t.toFixed(1)}</text>
          </g>
        ))}
        {xt.map((t) => (
          <text key={t} x={x(t)} y={H - 8} textAnchor="middle" className="tick">{t.toFixed(0)} nm</text>
        ))}
        <text x={12} y={H / 2} transform={`rotate(-90 12 ${H / 2})`} textAnchor="middle" className="tick">{yLabel}</text>
        {series.map((s) => (
          <path
            key={s.name}
            d={xs.map((v, i) => (Number.isFinite(s.ys[i]) ? `${i && Number.isFinite(s.ys[i - 1]) ? 'L' : 'M'}${x(v).toFixed(1)} ${y(s.ys[i]).toFixed(1)}` : '')).join('')}
            fill="none"
            stroke={s.color}
            strokeWidth={s.width ?? 1.8}
            strokeDasharray={s.dash}
          />
        ))}
      </svg>
      <figcaption className="legend">
        {series.map((s) => (
          <span key={s.name}>
            <i style={{ background: s.color }} /> {s.name}
          </span>
        ))}
      </figcaption>
    </figure>
  )
}

export function ImageQuality({ spec, design, exact }: { spec: Spec; design: Design; exact: boolean }) {
  const { wls, spots, curve } = useMemo(() => {
    const wls = linspace(spec.wl_min, spec.wl_max, 25)
    const spots = spotAnalysis(spec, design, wls, exact)
    return { wls, spots, curve: resolutionAcross(spec, design, wls, spots.map((s) => s.aberration_nm)) }
  }, [spec, design, exact])
  const shown = spots.filter((_, i) => i % 4 === 0)
  const total = curve.total
  const ok = finite(total)
  const best = total.indexOf(Math.min(...ok))
  const worst = total.indexOf(Math.max(...ok))
  // One scale for every spot: the largest spot or two pixels, whichever is bigger.
  const half = Math.max(spec.pixel_um, ...shown.flatMap((s) => [...s.dx_um, ...s.dz_um].map(Math.abs)), ...shown.map((s) => s.airy)) * 1.1
  const rld = finite(curve.rld)
  return (
    <div className="view">
      <div className="kpis">
        <div className="kpi"><span>Plate scale</span><b>{Math.min(...rld).toFixed(1)}–{Math.max(...rld).toFixed(1)}</b><small>nm/mm, local</small></div>
        <div className="kpi"><span>Best Δλ</span><b>{total[best].toFixed(2)} nm</b><small>at {wls[best].toFixed(0)} nm</small></div>
        <div className="kpi"><span>Worst Δλ</span><b>{total[worst].toFixed(2)} nm</b><small>at {wls[worst].toFixed(0)} nm</small></div>
        <div className="kpi"><span>Airy radius</span><b>{spots[0].airy.toFixed(1)}–{spots[spots.length - 1].airy.toFixed(1)} µm</b><small>diffraction floor</small></div>
      </div>

      <h3>Spot diagrams</h3>
      <div className="spots">
        {shown.map((s, i) => (
          <figure key={s.wl} className="spot">
            <svg viewBox={`${-half} ${-half} ${2 * half} ${2 * half}`} role="img" aria-label={`Spot at ${s.wl.toFixed(0)} nm`}>
              <rect x={-spec.pixel_um / 2} y={-spec.pixel_um / 2} width={spec.pixel_um} height={spec.pixel_um} className="pixel" />
              <circle r={s.rms_r} className="rms" strokeWidth={half / 60} strokeDasharray={`${half / 20} ${half / 30}`} />
              {s.dx_um.map((dx, k) => (
                <circle key={k} cx={dx} cy={-s.dz_um[k]} r={half / 70} fill={wavelengthRgb(s.wl)} />
              ))}
              <circle r={s.airy} className="airy" strokeWidth={half / 80} />
            </svg>
            <figcaption>
              <b style={{ color: wavelengthRgb(s.wl) }}>{s.wl.toFixed(0)} nm</b>
              <span>RMS {s.rms_x.toFixed(1)} µm · Δλ {total[i * 4].toFixed(2)} nm</span>
            </figcaption>
          </figure>
        ))}
      </div>
      <p className="muted small">
        Slit-centre point, {shown[0].n_rays} hexapolar pupil rays per wavelength, traced in 3-D, plotted about the centroid on one scale ({(2 * half).toFixed(0)} µm
        across). Horizontal = dispersion, vertical = along the slit. Dashed ring = RMS radius, white ring = Airy disk, grey square = one {spec.pixel_um} µm pixel.
      </p>

      <h3>Resolution across the span</h3>
      <LineChart
        label="Spectral resolution across the span"
        xs={wls}
        yLabel="Δλ, nm"
        series={[
          { name: 'total', ys: total, color: 'var(--accent)', width: 2.6 },
          { name: 'slit / pixels', ys: curve.slit, color: '#f2b84b' },
          { name: 'grating', ys: curve.grating, color: '#d38bff' },
          { name: 'aberrations', ys: curve.aberration, color: '#4fd6e6' },
          { name: `target ${spec.resolution} nm`, ys: wls.map(() => spec.resolution), color: 'var(--muted)', dash: '5 4' },
        ]}
      />
      <p className="muted small">
        Δλ (FWHM) = slit image ⊕ grating limit ⊕ aberration blur (2.355·RMSx over the local dispersion). Spectrum {design.spectrum_mm.toFixed(2)} mm on a{' '}
        {sensorMm(spec).toFixed(2)} mm sensor.
      </p>
    </div>
  )
}

const BUDGET_COLORS: Record<string, string> = { collimator: '#7fb2ff', grating: '#d38bff', focuser: '#5fd39a', sensor: '#4fd6e6' }

export function LightBudget({ spec, design }: { spec: Spec; design: Design }) {
  const wls = useMemo(() => linspace(spec.wl_min, spec.wl_max, 121), [spec.wl_min, spec.wl_max])
  const b = useMemo(() => lightBudget(spec, design, wls), [spec, design, wls])
  const spectral = (['collimator', 'grating', 'focuser', 'sensor'] as const).filter((k) => b[k] !== null)
  if (!spectral.length && !Object.keys(b.geometry).some((k) => k !== 'grating catches of the beam')) {
    return (
      <div className="view">
        <p className="muted">Pick catalogue parts (lenses or mirrors, grating, sensor, fibre or slit) to see where the light goes. Ideal parts are lossless here.</p>
      </div>
    )
  }
  const sensorCounts = b.sensor !== null && b.sensor_absolute
  const total = wls.map((_, i) => b.geometric * (b.optics?.[i] ?? 1) * (sensorCounts ? b.sensor![i] : 1))
  const c = wlCenter(spec)
  const at = (v: number[]) => interp(c, wls, v)
  // Every loss at the span centre, biggest first (the waterfall).
  const names: Record<string, string> = { collimator: 'collimator', grating: 'grating efficiency', focuser: 'focuser', sensor: 'sensor QE' }
  const losses: [string, number][] = [
    ...spectral.filter((k) => k !== 'sensor' || sensorCounts).map((k) => [names[k], at(b[k]!)] as [string, number]),
    ...Object.entries(b.geometry),
  ].sort((p, q) => p[1] - q[1])
  let running = 1
  return (
    <div className="view">
      <div className="kpis">
        <div className="kpi"><span>Optics throughput</span><b>{b.optics ? pct(at(b.optics)) : '—'}</b><small>lenses/mirrors × grating</small></div>
        <div className="kpi"><span>Geometric factor</span><b>{pct(b.geometric, b.geometric < 0.1 ? 1 : 0)}</b><small>fibre, slit, apertures, pixels</small></div>
        <div className="kpi accent">
          <span>{sensorCounts ? 'Detected per photon in' : 'Reaches the pixels'}</span>
          <b>{pct(at(total), 2)}</b>
          <small>at {c.toFixed(0)} nm{b.sensor !== null && !sensorCounts ? ' (sensor response is relative)' : ''}</small>
        </div>
      </div>
      {losses.length > 0 && losses[0][1] < 0.5 && (
        <p className="callout">
          Biggest loss: <b>{losses[0][0]}</b> passes {pct(losses[0][1], 1)}.
        </p>
      )}

      <h3>Where the light goes at {c.toFixed(0)} nm</h3>
      <div className="waterfall">
        {losses.map(([name, v]) => {
          const before = running
          running *= v
          return (
            <div key={name} className="wf-row">
              <span className="wf-name">{name}</span>
              <span className="wf-bar" title={`passes ${pct(v, 1)}`}>
                <i style={{ width: `${v * 100}%` }} />
              </span>
              <span className="mono" title="running total">
                {pct(before, before < 0.1 ? 2 : 0)} → {pct(running, running < 0.1 ? 2 : 0)}
              </span>
            </div>
          )
        })}
      </div>

      {spectral.length > 0 && (
        <>
          <h3>Across the span</h3>
          <LineChart
            label="Throughput across the span"
            xs={wls}
            yLabel="fraction"
            yMax={1}
            series={[
              ...spectral.map((k) => ({ name: k === 'sensor' && !sensorCounts ? 'sensor (relative)' : names[k], ys: b[k]!, color: BUDGET_COLORS[k] })),
              { name: 'total', ys: total, color: 'var(--accent)', width: 2.6 },
            ]}
          />
        </>
      )}
      <p className="muted small">
        Ideal parts and anything not listed count as lossless; lens glass absorption and cemented interfaces are neglected. Grating curves are digitised (Thorlabs) or
        modelled from the published peak (Edmund).
      </p>
    </div>
  )
}

/** The system as rows, like a lens-design surface table: slit, each lens surface, grating, sensor. */
export function SurfaceTable({ spec, design }: { spec: Spec; design: Design }) {
  const { elements, slit } = useMemo(() => buildComponents(spec, design), [spec, design])
  const ct = czernyTurner(spec)
  const slitMid = [(slit[0][0] + slit[slit.length - 1][0]) / 2, (slit[0][1] + slit[slit.length - 1][1]) / 2]
  const pts = [slitMid, ...elements.map((e) => e.pos)]
  const gap = (i: number) => Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]).toFixed(2)
  type R = [string, string, string, string, string, string]
  const rows: R[] = [['Slit' + (spec.slit_part ? ` ${spec.slit_part}` : spec.fiber ? ` (fibre ${spec.fiber})` : ''), '—', `${gap(0)} to ${ct ? 'M1' : 'F1'}`, 'air', '—', `${design.slit_um.toFixed(1)} µm wide`]]
  const optic = (k: 0 | 2) => {
    const id = k === 0 ? (ct ? spec.mirror1 : spec.lens1) : ct ? spec.mirror2 : spec.lens2
    const name = `${ct ? 'M' : 'F'}${k === 0 ? 1 : 2}`
    const f = k === 0 ? spec.f1 : spec.f2
    const next = k === 0 ? `${gap(1)} to grating` : `${gap(3)} to sensor`
    if (ct) {
      rows.push([`${name}${id ? ` ${id}` : ''}`, (-2 * f).toFixed(2), next, 'mirror', ((elements[k].aperture) / 2).toFixed(2), id ? 'protected silver' : 'ideal sphere'])
    } else if (id && (k === 0 ? spec.lens1 : spec.lens2)) {
      const surf = lens(id).surfaces
      surf.forEach((x, j) =>
        rows.push([`${name} ${id} · ${j + 1}`, x.R === null ? 'flat' : x.R.toFixed(2), j < surf.length - 1 ? x.t.toFixed(2) : next, x.glass ?? 'air', x.semi.toFixed(2), j === 0 && k === 0 ? 'reversed: collimator' : '']),
      )
    } else {
      rows.push([name, '—', next, '—', (elements[k].aperture / 2).toFixed(2), `ideal lens, f ${f.toFixed(2)} mm`])
    }
  }
  optic(0)
  rows.push([`Grating${spec.grating_part ? ` ${spec.grating_part}` : ''}`, 'flat', `${gap(2)} to ${ct ? 'M2' : 'F2'}`, spec.transmissive ? 'glass' : '—', (spec.grating_mm / 2).toFixed(2), `${design.G}/mm, α ${design.alpha.toFixed(2)}°`])
  optic(2)
  rows.push([`Sensor${spec.sensor ? ` ${spec.sensor}` : ''}`, 'flat', '—', '—', (elements[3].aperture / 2).toFixed(2), 'on the traced focus'])
  return (
    <div className="view">
      <div className="table-wrap">
        <table className="results">
          <thead>
            <tr>
              <th>#</th>
              <th>Surface</th>
              <th className="num">Radius (mm)</th>
              <th>Thickness / spacing (mm)</th>
              <th>Glass</th>
              <th className="num">Semi-dia. (mm)</th>
              <th>Note</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td className="muted">{i}</td>
                <td>{r[0]}</td>
                <td className="num mono">{r[1]}</td>
                <td className="mono">{r[2]}</td>
                <td>{r[3]}</td>
                <td className="num mono">{r[4]}</td>
                <td className="muted">{r[5]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        Catalogue lenses: surfaces from the vendors' Zemax files, as listed (the collimator is used reversed). Spacings are centre to centre along the chief ray.
      </p>
    </div>
  )
}

/**
 * Spots for points up the slit (centre, half way, end) × five wavelengths, traced past
 * the pixel row's height so spots that miss a short pixel row still show — and are flagged.
 */
export function SlitSpots({ spec, design, exact }: { spec: Spec; design: Design; exact: boolean }) {
  // Half the source height: the slit part, the fibre core (whichever is shorter), else a 3 mm slit.
  const slitH = spec.slit_part ? part('slits', spec.slit_part).height_mm : null
  const coreH = spec.fiber ? part('fibers', spec.fiber).core_um * 1e-3 : null
  const known = [slitH, coreH].filter((v): v is number => v !== null)
  const half = (known.length ? Math.min(...known) : 3) / 2
  const fields = [0, half / 2, half]
  const wls = linspace(spec.wl_min, spec.wl_max, 5)
  const grid = useMemo(
    () => fields.map((f) => spotAnalysis(spec, design, wls, exact, 6, f, false)),
    [spec, design, exact, half], // eslint-disable-line react-hooks/exhaustive-deps
  )
  const pixelHalf = spec.pixel_height_um ? (spec.pixel_height_um * 1e-3) / 2 : null
  const box = Math.max(spec.pixel_um, ...grid.flat().flatMap((s) => [...s.dx_um, ...s.dz_um].map(Math.abs))) * 1.1
  const edge = grid[2][2]
  return (
    <div className="view">
      <div className="table-wrap">
        <div className="slit-grid" style={{ gridTemplateColumns: `110px repeat(${wls.length}, minmax(96px, 170px))` }}>
          <span />
          {wls.map((wl) => (
            <b key={wl} style={{ color: wavelengthRgb(wl) }}>{wl.toFixed(0)} nm</b>
          ))}
          {grid.map((row, r) => (
            <Fragment key={r}>
              <span className="field-label">
                {r === 0 ? 'slit centre' : `${fields[r].toFixed(fields[r] < 0.1 ? 3 : 2)} mm up`}
                {r === 2 && <small className="muted">{known.length ? (coreH !== null && (slitH === null || coreH < slitH) ? 'fibre edge' : 'slit end') : 'end of a 3 mm slit'}</small>}
              </span>
              {row.map((s) => {
                const off = pixelHalf !== null && Math.abs(s.z_mm) > pixelHalf
                return (
                  <figure key={s.wl} className={`spot ${off ? 'off' : ''}`}>
                    <svg viewBox={`${-box} ${-box} ${2 * box} ${2 * box}`} role="img" aria-label={`Spot at ${s.wl.toFixed(0)} nm, ${fields[r]} mm up the slit`}>
                      <rect x={-spec.pixel_um / 2} y={-spec.pixel_um / 2} width={spec.pixel_um} height={spec.pixel_um} className="pixel" />
                      {s.dx_um.map((dx, k) => (
                        <circle key={k} cx={dx} cy={-s.dz_um[k]} r={box / 70} fill={wavelengthRgb(s.wl)} />
                      ))}
                    </svg>
                    <figcaption>
                      <span>RMSx {s.rms_x.toFixed(1)} µm</span>
                      {off && <span className="bad">{Math.abs(s.z_mm).toFixed(2)} mm off the pixels</span>}
                    </figcaption>
                  </figure>
                )
              })}
            </Fragment>
          ))}
        </div>
      </div>
      <p className="muted small">
        A point on the slit, 127 rays per spot, traced in 3-D; each box is {(2 * box).toFixed(0)} µm across, centred on its spot; grey square = one {spec.pixel_um} µm pixel.
        Points up the slit image {Math.abs(edge.z_mm / half).toFixed(2)}× as far from the pixel row's centre
        {pixelHalf !== null
          ? `, and the pixels are ${spec.pixel_height_um} µm tall: spots marked "off the pixels" are light the sensor never sees.`
          : '. Pick a catalogue sensor to see which spots miss its pixels.'}
        {known.length ? '' : ' No slit or fibre part: a 3 mm tall slit is assumed.'}
      </p>
    </div>
  )
}
