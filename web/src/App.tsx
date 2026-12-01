import { useEffect, useMemo, useRef, useState } from 'react'
import Bench from './Bench'
import { evaluate } from './evaluate'
import Inspector from './Inspector'
import Learn from './Learn'
import Library from './Library'
import { Datasheet, Diagnostics, SpecBar, issueParts } from './Panels'
import { BENCH_ROLES, PartsList, type Role } from './PartsPanel'
import SensorView from './SensorView'
import Splitter from './Splitter'
import StockSearch from './StockSearch'
import { ImageQuality, LightBudget, SlitSpots, SurfaceTable } from './Views'
import { analyze, blazeEfficiency, designOk, gratingUsed, recommendGrooveDensity, replaceSpec, sensorMm } from './physics/optics'
import { lightBudget } from './physics/parts'
import { type Inputs, PART_KINDS, type PartKey, applyFix, clamp, fromQuery, toQuery, toSpec, withParts } from './state'

type View = 'diagnostics' | 'sensor' | 'quality' | 'slit' | 'light' | 'surfaces' | 'search' | 'sheet'
const VIEWS: [View, string][] = [
  ['sensor', 'Sensor read-out'],
  ['quality', 'Image quality'],
  ['slit', 'Spots along the slit'],
  ['light', 'Light budget'],
  ['surfaces', 'Surfaces'],
  ['search', 'Find stock parts'],
  ['sheet', 'Datasheet & parts'],
]

const PANES: [number, number] = [260, 340] // library, inspector (px)

// Streamlit version; it reads the same query keys, so links carry the design across.
const CLASSIC_APP = 'https://checkag-spectral-simulator.streamlit.app/'

export default function App() {
  const [s, setS] = useState<Inputs>(() => fromQuery(window.location.search))
  const [stray, setStray] = useState(false)
  const [hovered, setHovered] = useState<number[]>([])
  const [copied, setCopied] = useState(false)
  const [view, setView] = useState<View>('sensor')
  const [role, setRole] = useState<Role>('focuser')
  const dock = useRef<HTMLElement>(null)
  // Side-pane widths (px), remembered in this browser only.
  const [panes, setPanes] = useState<[number, number]>(() => {
    try {
      const v = JSON.parse(localStorage.getItem('panes') ?? 'null')
      if (Array.isArray(v) && v.length === 2 && v.every(Number.isFinite)) return v as [number, number]
    } catch {
      /* storage blocked: defaults */
    }
    return PANES
  })
  const setPane = (i: 0 | 1, w: number) =>
    setPanes((p) => {
      const next: [number, number] = [...p]
      next[i] = Math.round(Math.min(640, Math.max(200, w)))
      try {
        localStorage.setItem('panes', JSON.stringify(next))
      } catch {
        /* storage blocked: still works for this visit */
      }
      return next
    })
  const set = (patch: Partial<Inputs>) => setS((o) => withParts({ ...o, ...patch }))

  useEffect(() => window.history.replaceState(null, '', `?${toQuery(s)}`), [s])

  const valid = s.wl_min < s.wl_max
  const spec = useMemo(() => toSpec(s), [s])
  const result = useMemo(() => {
    if (!valid) return null
    const recommended = recommendGrooveDensity(spec)
    const G = gratingUsed(spec) ? recommended.G : (s.G ?? recommended.G)
    const design = analyze(spec, G)
    const autoAngle = analyze(replaceSpec(spec, { included_deg: null, exact_mirrors: false }), G, false).included_deg
    const autoSlit = analyze(replaceSpec(spec, { slit_um: null, slit_part: null, fiber: null, trace: false }), G, false).slit_um
    return { recommended, G, design, autoAngle, autoSlit }
  }, [spec, s.G, valid])

  const design = result?.design
  const ok = design ? designOk(design) : false
  const flagged = useMemo(() => {
    if (hovered.length) return new Set(hovered)
    return new Set(design?.warnings.flatMap(issueParts) ?? [])
  }, [hovered, design])

  const exportJson = () => {
    if (!design) return
    const { warnings, ...values } = design
    const blob = new Blob([JSON.stringify({ spec, design: values, warnings: warnings.map((w) => w.text) }, null, 2)], { type: 'application/json' })
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: 'spectrometer-design.json' })
    a.click()
    URL.revokeObjectURL(a.href)
  }
  const copyLink = () =>
    navigator.clipboard.writeText(window.location.href).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    })

  // Relative line strength on the sensor: catalogue throughput where known, else the blaze model.
  const lineWeights = (lines: number[]) => {
    const b = lightBudget(spec, design!, lines)
    const w = lines.map((_, i) => (b.optics?.[i] ?? 1) * (b.sensor?.[i] ?? 1))
    return b.grating ? w : w.map((v, i) => v * blazeEfficiency(lines[i], design!.blaze_nm, spec.m))
  }
  const openView = (v: View) => {
    setView(v)
    dock.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }
  const anyPart = (Object.keys(PART_KINDS) as PartKey[]).some((k) => s[k])
  const now = useMemo(() => (ok ? evaluate(s) : null), [s, ok])
  const fixed1 = Boolean(s.transmissive || s.lenses ? s.lens1 : s.mirror1)
  const fixed2 = Boolean(s.transmissive || s.lenses ? s.lens2 : s.mirror2)

  const res = design?.resolution ?? NaN
  const meets = res <= s.resolution
  const fill = design ? design.spectrum_mm / sensorMm(spec) : NaN

  const warnings = design?.warnings.length ?? 0

  return (
    <div className="page workspace-page">
      <header className="topbar">
        <div className="brand">
          <svg viewBox="0 0 32 32" aria-hidden className="logo">
            <path d="M4 16 L14 16" stroke="currentColor" strokeWidth="2" />
            <path d="M14 10 L14 22" stroke="currentColor" strokeWidth="2.5" />
            <path d="M14 16 L28 8" stroke="#7fb2ff" strokeWidth="2" />
            <path d="M14 16 L28 16" stroke="#5fd39a" strokeWidth="2" />
            <path d="M14 16 L28 24" stroke="#ff6b6b" strokeWidth="2" />
          </svg>
          <span>Spectrometer Designer</span>
        </div>
        <SpecBar s={s} set={set} />
        <nav className="actions">
          {anyPart && now && Number.isFinite(now.light) && (
            <button className="chip-stat" onClick={() => openView('light')} title="Light detected at the span centre — open the light budget">
              light {(now.light * 100).toFixed(now.light < 0.1 ? 2 : 1)} %
            </button>
          )}
          <button className={`chip-stat ${warnings ? 'warn' : 'ok'}`} onClick={() => openView('diagnostics')}>
            {warnings ? `${warnings} warning${warnings > 1 ? 's' : ''}` : 'no warnings'}
          </button>
          <button className="primary" onClick={() => openView('search')}>Find stock parts</button>
          <button onClick={copyLink}>{copied ? 'Link copied ✓' : 'Copy link'}</button>
          <details className="menu">
            <summary>More</summary>
            <div className="menu-items">
              <button onClick={exportJson} disabled={!design}>Export JSON</button>
              <a href={`${CLASSIC_APP}?${toQuery(s)}`} target="_blank" rel="noreferrer" title="The Streamlit version, opened on this same design">
                Classic app
              </a>
              <a href="https://github.com/CheckAG/Spectrometer-simulator" target="_blank" rel="noreferrer">GitHub</a>
            </div>
          </details>
        </nav>
      </header>
      {!valid && <p className="verdict bad">The span must end at a longer wavelength than it starts.</p>}

      {result && design && (
        <>
          <div className="workspace" style={{ '--lib': `${panes[0]}px`, '--insp': `${panes[1]}px` } as React.CSSProperties}>
            <Library s={s} set={set} role={role} onRole={setRole} />
            <Splitter side="left" label="Library width" width={panes[0]} reset={PANES[0]} onWidth={(w) => setPane(0, w)} />
            <section className="bench-card">
              <div className="hud">
                <div className={`hud-main ${ok && meets ? 'good' : 'bad'}`}>
                  <span className="hud-label">resolution</span>
                  <span className="hud-value">
                    {ok ? res.toFixed(3) : '—'}
                    <small> nm</small>
                  </span>
                  <span className="hud-sub">
                    {ok ? (meets ? `meets the ${s.resolution} nm target` : `misses the ${s.resolution} nm target`) : 'no valid geometry'}
                    {design.aberration_nm.length ? ' · real optics traced' : ''}
                  </span>
                </div>
                <div className="hud-stat">
                  <span className="hud-label">sensor fill</span>
                  <span className="hud-value small">{Number.isFinite(fill) ? `${(fill * 100).toFixed(0)} %` : '—'}</span>
                  <span className="meter">
                    <span style={{ width: `${Math.min(fill, 1) * 100}%` }} className={fill > 1 ? 'over' : ''} />
                  </span>
                </div>
                <div className="hud-controls">
                  <label className="check" title="Also trace orders 0 and 2">
                    <input type="checkbox" checked={stray} onChange={(e) => setStray(e.target.checked)} /> stray light
                  </label>
                </div>
              </div>
              {ok ? (
                <Bench
                  spec={spec}
                  design={design}
                  exact={design.aberration_nm.length > 0}
                  stray={stray}
                  highlight={flagged}
                  fixed={[fixed1, fixed2]}
                  selected={role === 'input' ? 4 : BENCH_ROLES.indexOf(role)}
                  onPick={(k) => setRole(BENCH_ROLES[k])}
                  onSlit={() => setRole('input')}
                  onF1={(v) => set({ f1: clamp('f1', v) })}
                  onF2={(v) => set({ f2: clamp('f2', v) })}
                  onAngle={(v) => set({ angle: clamp('angle', v) })}
                />
              ) : (
                <div className="bench-empty">This grating can't diffract the whole span at this angle — see the warnings.</div>
              )}
              <p className="bench-hint">
                Click a part to inspect and swap it · drag the rings on {spec.transmissive || spec.lenses ? 'F1 / F2' : 'M1 / M2'} along the beam · drag the grating dial
                sideways to turn it
              </p>
            </section>
            <Splitter side="right" label="Inspector width" width={panes[1]} reset={PANES[1]} onWidth={(w) => setPane(1, w)} />
            {ok ? (
              <Inspector
                role={role}
                s={s}
                set={set}
                spec={spec}
                design={design}
                recommendedG={result.recommended.G}
                autoAngle={result.autoAngle}
                autoSlit={result.autoSlit}
              />
            ) : (
              <aside className="card inspector">
                <p className="muted">No valid geometry — fix the warnings first.</p>
              </aside>
            )}
          </div>

          <section className="card dock" ref={dock}>
            <div className="chips tabs" role="tablist" aria-label="Analysis">
              <button role="tab" aria-selected={view === 'diagnostics'} onClick={() => setView('diagnostics')} className={warnings ? 'has-warn' : ''}>
                Warnings{warnings ? ` (${warnings})` : ''}
              </button>
              {VIEWS.map(([v, label]) => (
                <button key={v} role="tab" aria-selected={view === v} onClick={() => setView(v)}>
                  {label}
                </button>
              ))}
            </div>
            {view === 'diagnostics' ? (
              <Diagnostics design={design} onFix={(fix) => setS((o) => applyFix(o, fix))} onHover={setHovered} />
            ) : view === 'search' ? (
              now && <StockSearch s={s} set={set} current={now} />
            ) : view === 'sheet' ? (
              <div className="stack">
                <Datasheet spec={spec} design={design} G={result.G} />
                <PartsList spec={spec} />
              </div>
            ) : !ok ? (
              <p className="verdict bad">No valid geometry for this grating — nothing to show.</p>
            ) : view === 'sensor' ? (
              <SensorView spec={spec} design={design} weights={lineWeights} />
            ) : view === 'quality' ? (
              <ImageQuality spec={spec} design={design} exact={design.aberration_nm.length > 0} />
            ) : view === 'slit' ? (
              <SlitSpots spec={spec} design={design} exact={design.aberration_nm.length > 0} />
            ) : view === 'light' ? (
              <LightBudget spec={spec} design={design} />
            ) : (
              <SurfaceTable spec={spec} design={design} />
            )}
          </section>

          <Learn />
        </>
      )}

      <footer className="foot muted">Physics runs entirely in your browser · ported from the Python core and tested against it.</footer>
    </div>
  )
}
