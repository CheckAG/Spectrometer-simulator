/**
 * Find stock parts: try catalogue combinations for the chosen slots, keep
 * those that meet the target and fit the sensor, rank them. Analytic pass
 * first (a lower bound on the resolution, ~40× faster), then the full ray
 * trace for the survivors.
 */

import { useEffect, useRef, useState } from 'react'
import { type Metrics, evaluate } from './evaluate'
import { lens, part } from './physics/parts'
import { type Role, ROLE_NAME, partOptions, slotKey } from './PartsPanel'
import type { Inputs, PartKey } from './state'

const SLOTS: Role[] = ['input', 'collimator', 'grating', 'focuser']
const TOP = 15 // results shown per ranking
const MAX_TRACED = 300 // ray traces per ranking at most; ponytail: main-thread chunks, a Web Worker if searches grow

/** Focal length of a lens or mirror part. */
const focal = (key: PartKey, id: string) => (key.startsWith('lens') ? lens(id).f_nominal : part('mirrors', id).f)

/**
 * Catalogue candidates for a slot: focusing optics within ±50 % of the current focal length;
 * `achromats` drops singlet lenses, whose colour blur the analytic pre-pass can't see.
 */
function candidates(role: Role, s: Inputs, achromats: boolean): string[] {
  const key = slotKey(role, s)
  const all = partOptions(key, s)
  if (role === 'collimator' || role === 'focuser') {
    const fNow = role === 'collimator' ? s.f1 : s.f2
    return all.filter((id) => Math.abs(focal(key, id) / fNow - 1) <= 0.5 && (!achromats || !key.startsWith('lens') || lens(id).kind === 'achromat'))
  }
  return all
}

interface Row {
  patch: Partial<Inputs>
  m: Metrics
}

export default function StockSearch({ s, set, current }: { s: Inputs; set: (p: Partial<Inputs>) => void; current: Metrics }) {
  const [vary, setVary] = useState<Set<Role>>(new Set(SLOTS))
  const [achromats, setAchromats] = useState(true)
  const [rank, setRank] = useState<'signal' | 'res'>('signal')
  const [state, setState] = useState<{ done: number; total: number; rows: Row[]; tried: number; passed: number; traced?: number } | null>(null)
  const [pick, setPick] = useState(0)
  const run = useRef(0)

  const lists = SLOTS.filter((r) => vary.has(r)).map((r) => [slotKey(r, s), candidates(r, s, achromats)] as const)
  const total = lists.reduce((n, [, c]) => n * Math.max(c.length, 1), 1)
  useEffect(() => () => void run.current++, []) // stop on unmount

  const start = () => {
    const me = ++run.current
    // Every combination (cartesian product) as an inputs patch.
    let patches: Partial<Inputs>[] = [{}]
    for (const [key, ids] of lists) patches = patches.flatMap((p) => ids.map((id) => ({ ...p, [key]: id })))
    const passed: Row[] = []
    const rows: Row[] = []
    let i = 0
    setPick(0)
    const analytic = () => {
      if (me !== run.current) return
      const end = Math.min(i + 200, patches.length)
      for (; i < end; i++) {
        const m = evaluate({ ...s, ...patches[i] }, false)
        if (m.res <= s.resolution && m.fill <= 1) passed.push({ patch: patches[i], m })
      }
      setState({ done: i, total: patches.length + 2 * MAX_TRACED, rows: [], tried: i, passed: passed.length }) // the trace pass follows
      if (i < patches.length) return setTimeout(analytic, 0)
      // Best-first: signal does not depend on the trace, and the analytic resolution is a lower
      // bound on the traced one, so walking each ranking in analytic order finds its exact top TOP.
      bySignal = [...passed].sort((x, y) => y.m.signal - x.m.signal)
      byRes = [...passed].sort((x, y) => x.m.res - y.m.res)
      setTimeout(traced, 0)
    }
    let bySignal: Row[] = []
    let byRes: Row[] = []
    let js = 0
    let jr = 0
    let tries = 0
    const seen = new Map<string, Metrics>()
    const trace = (r: Row) => {
      const id = JSON.stringify(r.patch)
      if (!seen.has(id)) {
        tries++
        const m = evaluate({ ...s, ...r.patch })
        seen.set(id, m)
        if (m.res <= s.resolution && m.fill <= 1) rows.push({ patch: r.patch, m })
      }
    }
    const signalDone = () => js >= bySignal.length || js >= MAX_TRACED || rows.filter((r) => r.m.signal >= bySignal[js].m.signal).length >= TOP
    const resDone = () => jr >= byRes.length || jr >= MAX_TRACED || rows.filter((r) => r.m.res <= byRes[jr].m.res).length >= TOP
    const traced = () => {
      if (me !== run.current) return
      for (let k = 0; k < 4; k++) {
        if (!signalDone()) trace(bySignal[js++])
        else if (!resDone()) trace(byRes[jr++])
      }
      const finished = signalDone() && resDone()
      const total = patches.length + 2 * MAX_TRACED
      setState({ done: finished ? total : patches.length + js + jr, total, rows: [...rows], tried: patches.length, passed: rows.length, traced: tries })
      if (!finished) setTimeout(traced, 0)
    }
    analytic()
  }

  const sorted = [...(state?.rows ?? [])].sort((a, b) => (rank === 'signal' ? b.m.signal - a.m.signal : a.m.res - b.m.res)).slice(0, TOP)
  const running = state && state.done < state.total
  const sel = sorted[Math.min(pick, sorted.length - 1)]
  const rel = (a: number, b: number) => `${a >= b ? '+' : ''}${Math.round((a / b - 1) * 100)} %`
  const keys = lists.map(([k]) => k)
  const fiber = Boolean(s.fiber)

  return (
    <div className="search">
      <div className="search-controls">
        <div>
          <h3>Slots to vary</h3>
          {SLOTS.map((r) => {
            const n = candidates(r, s, achromats).length
            return (
              <label key={r} className="check">
                <input
                  type="checkbox"
                  checked={vary.has(r)}
                  onChange={(e) => {
                    const v = new Set(vary)
                    if (e.target.checked) v.add(r)
                    else v.delete(r)
                    setVary(v)
                  }}
                />
                {ROLE_NAME[r](s).split(' · ')[0]} <span className="muted">· {n} parts</span>
              </label>
            )
          })}
          {!s.transmissive && !s.lenses ? null : (
            <label className="check">
              <input type="checkbox" checked={achromats} onChange={(e) => setAchromats(e.target.checked)} /> Achromats only{' '}
              <span className="muted">· singlets blur colour, rarely win</span>
            </label>
          )}
          <small className="muted">Lenses and mirrors within ±50 % of the current focal length. Layout, span, sensor and fibre stay as they are.</small>
        </div>
        <div>
          <h3>Rank by</h3>
          <div className="chips" role="radiogroup" aria-label="Rank by">
            <button role="radio" aria-checked={rank === 'signal'} onClick={() => setRank('signal')}>Most signal</button>
            <button role="radio" aria-checked={rank === 'res'} onClick={() => setRank('res')}>Finest resolution</button>
          </div>
          <small className="muted">
            {fiber
              ? 'Signal = light detected (the fibre core is the source).'
              : 'Signal = light detected × slit width: what an even, extended source such as a lamp gives.'}
          </small>
        </div>
        <div>
          <button className="primary" onClick={start} disabled={!keys.length || Boolean(running)}>
            {running ? 'Searching…' : `Search ${total.toLocaleString()} combinations`}
          </button>
          {state && (
            <div className="progress" aria-label="Search progress">
              <i style={{ width: `${(state.done / state.total) * 100}%` }} />
            </div>
          )}
          {state && (
            <small className="muted">
              {state.tried.toLocaleString()} tried{state.traced ? ` · ${state.traced} ray-traced` : ''} · {state.passed} meet {s.resolution} nm and fit
              {running ? ' so far' : ''}
            </small>
          )}
        </div>
      </div>

      {sorted.length > 0 && (
        <>
          <div className="table-wrap">
            <table className="results">
              <thead>
                <tr>
                  <th>#</th>
                  {keys.map((k) => <th key={k}>{({ lens1: 'F1', lens2: 'F2', mirror1: 'M1', mirror2: 'M2', grating_part: 'Grating', slit_part: 'Slit' } as Record<string, string>)[k]}</th>)}
                  <th className="num">nm</th>
                  <th className="num">fill</th>
                  <th className="num">light</th>
                  <th className="num">signal</th>
                </tr>
              </thead>
              <tbody>
                {sorted.map((r, i) => (
                  <tr key={JSON.stringify(r.patch)} className={i === pick ? 'picked' : ''} onClick={() => setPick(i)}>
                    <td className="muted">
                      <button className="link" onClick={() => setPick(i)} aria-label={`Select result ${i + 1}`}>{i + 1}</button>
                    </td>
                    {keys.map((k) => <td key={k} className="mono">{String(r.patch[k] ?? '')}</td>)}
                    <td className="num mono good">{r.m.res.toFixed(2)}</td>
                    <td className="num mono">{(r.m.fill * 100).toFixed(0)}%</td>
                    <td className="num mono">{(r.m.light * 100).toFixed(2)}%</td>
                    <td className={`num mono ${r.m.signal > current.signal * 1.005 ? 'good' : r.m.signal < current.signal * 0.995 ? 'bad' : ''}`}>
                      {(r.m.signal / current.signal).toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {sel && (
            <div className="apply">
              <span>
                <b>#{Math.min(pick, sorted.length - 1) + 1}</b> vs now: resolution {sel.m.res.toFixed(2)} vs {current.res.toFixed(2)} nm · signal{' '}
                {rel(sel.m.signal, current.signal)}
              </span>
              <button className="primary" onClick={() => set(sel.patch)}>Apply to the bench</button>
            </div>
          )}
          <small className="muted">Signal relative to the design on the bench (1.00). Edmund grating efficiencies are modelled from the published peak, Thorlabs ones digitised.</small>
        </>
      )}
      {state && !running && !sorted.length && <p className="verdict bad">No combination meets {s.resolution} nm and fits the sensor. Vary more slots or relax the target.</p>}
    </div>
  )
}
