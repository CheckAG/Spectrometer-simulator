/**
 * The selected bench part: what it is, its numbers, its beam footprint, its
 * settings, and the catalogue parts it could be swapped for (each evaluated
 * with the rest of the design as it stands).
 */

import { type ReactNode, useMemo } from 'react'
import { type Metrics, useProgressive } from './evaluate'
import { GROOVE_OPTIONS } from './physics/config'
import { type Design, type Spec, czernyTurner, defaultBlazeWavelength, focuserAperture, gratingUsed, wlCenter } from './physics/optics'
import { gratingEfficiency, lens, lensTransmission, mirrorReflectance, part, sensorQe } from './physics/parts'
import { type Role, ROLE_NAME, partLabel, partOptions, slotKey } from './PartsPanel'
import { Token } from './Panels'
import { type Inputs, type PartKey, LIMITS } from './state'

const rad = (d: number) => (d * Math.PI) / 180
const f = (x: number, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : '—')

function Prop({ k, children, warn }: { k: string; children: ReactNode; warn?: boolean }) {
  return (
    <>
      <dt>{k}</dt>
      <dd className={warn ? 'warn' : ''}>{children}</dd>
    </>
  )
}

/** Beam width against the part's clear aperture (null: ideal, no edge). */
function Footprint({ beam, walk = 0, aperture, label }: { beam: number; walk?: number; aperture: number | null; label: string }) {
  const used = beam + walk
  const ap = aperture ?? used * 1.25
  const clips = aperture !== null && used > aperture
  const tight = aperture !== null && !clips && (aperture - used) / 2 < 2
  return (
    <div className="footprint">
      <div className="fp-head">
        <span>Beam footprint on {label}</span>
        <span className="mono">
          {f(used, 1)}
          {aperture !== null ? ` of ${f(aperture, 1)} mm` : ' mm'}
        </span>
      </div>
      <div className="fp-bar">
        <i className={clips ? 'clip' : tight ? 'tight' : ''} style={{ left: `${Math.max(0, (1 - used / ap) / 2) * 100}%`, width: `${Math.min(1, used / ap) * 100}%` }} />
      </div>
      <small className="muted">
        {walk > 0 ? `${f(beam, 1)} mm beam + ${f(walk, 1)} mm walk across the span. ` : ''}
        {aperture === null ? 'Ideal part: no edge.' : clips ? 'Clips: the span ends lose light.' : tight ? 'Little margin.' : 'All caught.'}
      </small>
    </div>
  )
}

interface Props {
  role: Role
  s: Inputs
  set: (patch: Partial<Inputs>) => void
  spec: Spec
  design: Design
  recommendedG: number
  autoAngle: number
  autoSlit: number
}

export default function Inspector({ role, s, set, spec, design, recommendedG, autoAngle, autoSlit }: Props) {
  const key = slotKey(role, s)
  const id = s[key]
  const c = wlCenter(spec)
  const ct = czernyTurner(spec)
  const alpha = rad(design.alpha)

  // Swap list: ideal / custom, then every catalogue part that fits the slot.
  const options = useMemo(() => [null, ...partOptions(key, s)], [key, s.transmissive])
  const variants = useMemo(() => options.map((o) => ({ ...s, [key]: o })), [options, s, key])
  const metrics = useProgressive(JSON.stringify([key, s]), variants)

  let title: ReactNode = id ?? ({ input: 'Custom slit', collimator: 'Ideal', grating: 'Generic grating', focuser: 'Ideal', sensor: 'Custom sensor' } as const)[role]
  let desc = id ? part(({ lens1: 'lenses', lens2: 'lenses', mirror1: 'mirrors', mirror2: 'mirrors', grating_part: 'gratings', sensor: 'sensors', slit_part: 'slits', fiber: 'fibers' } as const)[key], id).name : ''
  let body: ReactNode = null

  if (role === 'input') {
    const bySlit = Boolean(spec.slit_part || (spec.fiber && s.slit === null))
    const imagePx = (spec.sampling * design.slit_um) / autoSlit
    if (!id && spec.fiber) title = spec.fiber
    if (!desc) desc = spec.fiber ? 'The fibre core is the slit.' : 'Set the width below, or pick a catalogue slit.'
    body = (
      <>
        <dl className="props">
          <Prop k="Width">{f(design.slit_um, 1)} µm</Prop>
          <Prop k="Image width">{f(imagePx, 1)} px</Prop>
          {spec.slit_part && <Prop k="Height">{part('slits', spec.slit_part).height_mm} mm</Prop>}
          {spec.fiber && <Prop k="Fibre core · NA">{part('fibers', spec.fiber).core_um} µm · {part('fibers', spec.fiber).na}</Prop>}
        </dl>
        <label className="field">
          <span>Fibre feed</span>
          <select value={s.fiber ?? ''} onChange={(e) => set({ fiber: e.target.value || null })}>
            <option value="">No fibre (lamp or free-space source)</option>
            {partOptions('fiber', s).map((x) => (
              <option key={x} value={x}>{partLabel('fiber', x)}</option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Slit width <b>{f(design.slit_um, 1)} µm</b></span>
          <input type="range" min={LIMITS.slit[0]} max={Math.max(200, Math.ceil(autoSlit * 4))} value={design.slit_um} disabled={bySlit} onChange={(e) => set({ slit: Number(e.target.value) })} />
          {bySlit ? (
            <small className="muted">set by the {spec.slit_part ? 'slit' : 'fibre core'} · computed would be {f(autoSlit, 1)} µm</small>
          ) : s.slit !== null ? (
            <button className="link" onClick={() => set({ slit: null })}>use computed ({f(autoSlit, 1)} µm)</button>
          ) : (
            <small className="muted">computed for {s.sampling} px</small>
          )}
        </label>
        <label className="field">
          <span>Pixels per resolution element <b>{s.sampling}</b></span>
          <input type="range" min={1} max={10} step={0.5} value={s.sampling} onChange={(e) => set({ sampling: Number(e.target.value) })} />
        </label>
      </>
    )
  } else if (role === 'collimator' || role === 'focuser') {
    const first = role === 'collimator'
    const fv = first ? spec.f1 : spec.f2
    const lensId = ct ? null : id
    const mirrorId = ct ? id : null
    const throughput = lensId ? lensTransmission(lensId, c) : mirrorId ? mirrorReflectance(mirrorId, c) : null
    const diameter = lensId ? lens(lensId).diameter : mirrorId ? part('mirrors', mirrorId).diameter : null
    const beam2 = (spec.beam_mm * Math.cos(rad(design.beta_center))) / Math.cos(alpha)
    const walk = spec.f2 * Math.abs(rad(design.beta_max - design.beta_min))
    if (!id) desc = ct ? 'A perfect mirror of the focal length below.' : 'A perfect lens of the focal length below.'
    body = (
      <>
        <dl className="props">
          <Prop k={lensId ? `Focal length at ${c.toFixed(0)} nm` : 'Focal length'}>{f(fv)} mm</Prop>
          {diameter !== null && <Prop k="Diameter">{diameter} mm</Prop>}
          {first ? <Prop k="Beam">{f(spec.beam_mm, 1)} mm · f/{f(spec.f1 / spec.beam_mm, 1)}</Prop> : <Prop k="Plate scale">{f(design.rld)} nm/mm</Prop>}
          {throughput !== null && <Prop k={`${lensId ? 'Transmission' : 'Reflectance'} at ${c.toFixed(0)} nm`}>{f(throughput, 3)}</Prop>}
        </dl>
        {!first && <Footprint beam={beam2} walk={walk} aperture={focuserAperture(spec)} label={ct ? 'M2' : 'F2'} />}
        {!id && (
          <label className="field">
            <span>{first ? 'f1' : 'f2'} (mm)</span>
            <Token label={first ? 'f1, mm' : 'f2, mm'} value={fv} limit={first ? 'f1' : 'f2'} onChange={(v) => set(first ? { f1: v } : { f2: v })} />
          </label>
        )}
        {first && (
          <label className="field">
            <span>Beam diameter <b>{f(s.beam_mm, 1)} mm</b></span>
            <input type="range" min={LIMITS.beam_mm[0]} max={LIMITS.beam_mm[1]} step={0.1} value={s.beam_mm} disabled={Boolean(spec.fiber)} onChange={(e) => set({ beam_mm: Number(e.target.value) })} />
            {spec.fiber && <small className="muted">set by the fibre's NA</small>}
          </label>
        )}
        {ct && (
          <label className="check">
            <input type="checkbox" checked={s.exact} onChange={(e) => set({ exact: e.target.checked })} /> Real mirrors (trace aberrations)
          </label>
        )}
      </>
    )
  } else if (role === 'grating') {
    const byPart = gratingUsed(spec)
    const blazeAuto = defaultBlazeWavelength(s.wl_min, s.wl_max)
    if (!id) desc = 'Choose grooves and blaze, or a catalogue grating.'
    body = (
      <>
        <dl className="props">
          <Prop k="Grooves · blaze">{design.G}/mm · {f(design.blaze_nm, 0)} nm</Prop>
          <Prop k="Incidence α · included">{f(design.alpha, 1)}° · {f(design.included_deg, 0)}°</Prop>
          {byPart && <Prop k={`Efficiency at ${c.toFixed(0)} nm`}>{f(gratingEfficiency(spec.grating_part!, c, design.included_deg, spec.m), 3)}</Prop>}
          <Prop k="Size">{spec.grating_mm} mm</Prop>
        </dl>
        <Footprint beam={spec.beam_mm / Math.cos(alpha)} aperture={spec.grating_mm} label="the grating" />
        <label className="field">
          <span>Grooves per mm</span>
          <select value={design.G} disabled={byPart} onChange={(e) => set({ G: Number(e.target.value) })}>
            {[...new Set([...GROOVE_OPTIONS, design.G])].sort((a, b) => a - b).map((g) => (
              <option key={g} value={g}>{g}{g === recommendedG ? ' ★ recommended' : ''}</option>
            ))}
          </select>
          {!byPart && s.G !== null && s.G !== recommendedG && <button className="link" onClick={() => set({ G: null })}>use recommended</button>}
        </label>
        <label className="field">
          <span>Included angle <b>{f(design.included_deg, 0)}°</b></span>
          <input type="range" min={0} max={90} value={design.included_deg} onChange={(e) => set({ angle: Number(e.target.value) })} />
          {s.angle !== null ? <button className="link" onClick={() => set({ angle: null })}>use computed ({autoAngle}°)</button> : <small className="muted">computed</small>}
        </label>
        <label className="field">
          <span>Blaze wavelength <b>{f(design.blaze_nm, 0)} nm</b></span>
          <input type="range" disabled={byPart} min={Math.max(100, Math.round(s.wl_min * 0.5))} max={Math.round(s.wl_max * 1.5)} value={Math.round(design.blaze_nm)} onChange={(e) => set({ blaze: Number(e.target.value) })} />
          {!byPart && s.blaze !== null && <button className="link" onClick={() => set({ blaze: null })}>use computed ({blazeAuto.toFixed(0)} nm)</button>}
        </label>
      </>
    )
  } else {
    const qe = spec.sensor ? sensorQe(spec.sensor, c) : null
    if (!id) desc = 'Set the pixels below, or pick a catalogue sensor.'
    body = (
      <>
        <dl className="props">
          <Prop k="Pixels">{spec.n_pixels} × {spec.pixel_um} µm</Prop>
          <Prop k="Spectrum on it" warn={design.spectrum_mm > spec.n_pixels * spec.pixel_um * 1e-3}>
            {f(design.spectrum_mm)} of {f(spec.n_pixels * spec.pixel_um * 1e-3)} mm
          </Prop>
          {spec.pixel_height_um && <Prop k="Pixel height">{spec.pixel_height_um} µm</Prop>}
          {qe && <Prop k={`${qe[1] ? 'QE' : 'Relative response'} at ${c.toFixed(0)} nm`}>{f(qe[0], 3)}</Prop>}
        </dl>
        {!id && (
          <div className="field-row">
            <label className="field">
              <span>Pixels</span>
              <Token label="pixel count" value={s.n_pixels} limit="n_pixels" onChange={(v) => set({ n_pixels: v })} />
            </label>
            <label className="field">
              <span>Pitch (µm)</span>
              <Token label="pixel pitch, µm" value={s.pixel_um} limit="pixel_um" onChange={(v) => set({ pixel_um: v })} digits={1} />
            </label>
          </div>
        )}
      </>
    )
  }

  return (
    <aside className="card inspector" aria-label="Selected part">
      <div className="insp-head">
        <span className="eyebrow">{ROLE_NAME[role](s)}</span>
        <h2 className="mono">{title}</h2>
        <p className="muted">{desc}</p>
      </div>
      {body}
      <SwapList k={key} current={id} options={options} metrics={metrics} target={s.resolution} onPick={(o) => set({ [key]: o })} />
    </aside>
  )
}

function SwapList({ k, current, options, metrics, target, onPick }: { k: PartKey; current: string | null; options: (string | null)[]; metrics: (Metrics | undefined)[]; target: number; onPick: (id: string | null) => void }) {
  return (
    <div className="swap">
      <div className="swap-head">
        <h3>Swap for</h3>
        <span className="muted">nm · fill · light</span>
      </div>
      <div className="swap-list">
        {options.map((o, i) => {
          const m = metrics[i]
          const good = m && m.res <= target && m.fill <= 1
          return (
            <button key={o ?? 'none'} className={o === current ? 'current' : ''} onClick={() => onPick(o)} title={o ? partLabel(k, o) : undefined}>
              <span className="swap-id">
                <b className="mono">{o ?? (k === 'slit_part' ? 'Custom width' : k === 'sensor' ? 'Custom pixels' : k === 'grating_part' ? 'Generic' : 'Ideal')}</b>
                <small>{o ? partLabel(k, o).split(' · ').slice(1).join(' · ') : 'no catalogue part'}</small>
              </span>
              <span className={`mono ${m ? (good ? 'good' : 'bad') : 'muted'}`}>{m ? f(m.res) : '…'}</span>
              <span className="mono">{m && Number.isFinite(m.fill) ? `${(m.fill * 100).toFixed(0)}%` : ''}</span>
              <span className="mono muted">{m && Number.isFinite(m.light) ? `${(m.light * 100).toFixed(m.light < 0.1 ? 2 : 0)}%` : ''}</span>
            </button>
          )
        })}
      </div>
      <small className="muted">Green meets the target and fits the sensor. Light: fraction detected at the span centre.</small>
    </div>
  )
}
