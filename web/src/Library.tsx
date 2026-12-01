/** Parts library: every catalogue part by kind, searchable; click one to fit it. */

import { useState } from 'react'
import { catalog, ids, lensOptions } from './physics/parts'
import { type Role, partLabel } from './PartsPanel'
import type { Inputs, PartKey } from './state'

type Cat = 'lenses' | 'mirrors' | 'gratings' | 'slits' | 'fibers' | 'sensors'
const CATS: [Cat, string][] = [
  ['lenses', 'Lenses'],
  ['mirrors', 'Mirrors'],
  ['gratings', 'Gratings'],
  ['slits', 'Slits'],
  ['fibers', 'Fibres'],
  ['sensors', 'Sensors'],
]

/** Where a part of this kind goes, given the layout and the selected role; null + why when it doesn't fit. */
function target(cat: Cat, id: string, s: Inputs, role: Role): [PartKey, Role] | string {
  const ct = !s.transmissive && !s.lenses
  const first = role === 'collimator' // a lens or mirror goes in the collimator slot only when that is selected
  if (cat === 'lenses') return ct ? 'Lens layouts only' : first ? ['lens1', 'collimator'] : ['lens2', 'focuser']
  if (cat === 'mirrors') return !ct ? 'Czerny–Turner only' : first ? ['mirror1', 'collimator'] : ['mirror2', 'focuser']
  if (cat === 'gratings') {
    const type = catalog.gratings.find((g) => g.id === id)!.type
    return type === (s.transmissive ? 'transmissive' : 'reflective') ? ['grating_part', 'grating'] : `${type[0].toUpperCase()}${type.slice(1)} layouts only`
  }
  if (cat === 'slits') return ['slit_part', 'input']
  if (cat === 'fibers') return ['fiber', 'input']
  return ['sensor', 'sensor']
}

const KEY_FOR: Record<Cat, PartKey> = { lenses: 'lens1', mirrors: 'mirror1', gratings: 'grating_part', slits: 'slit_part', fibers: 'fiber', sensors: 'sensor' }

export default function Library({ s, set, role, onRole }: { s: Inputs; set: (p: Partial<Inputs>) => void; role: Role; onRole: (r: Role) => void }) {
  const [cat, setCat] = useState<Cat>('lenses')
  const [q, setQ] = useState('')
  const terms = q.toLowerCase().split(/\s+/).filter(Boolean)
  const all = (c: Cat) => (c === 'lenses' ? lensOptions() : ids(c))
  const match = (c: Cat, id: string) => {
    const text = partLabel(KEY_FOR[c], id).toLowerCase()
    return terms.every((t) => text.includes(t))
  }
  // Searching looks across every kind; otherwise the chosen kind.
  const shown = terms.length ? CATS.flatMap(([c]) => all(c).filter((id) => match(c, id)).map((id) => [c, id] as const)) : all(cat).map((id) => [cat, id] as const)
  const used = new Set(Object.values({ a: s.lens1, b: s.lens2, c: s.mirror1, d: s.mirror2, e: s.grating_part, f: s.sensor, g: s.slit_part, h: s.fiber }).filter(Boolean))

  return (
    <aside className="card library" aria-label="Parts library">
      <h2>Library</h2>
      <label className="field">
        <span className="muted">Search all parts</span>
        <input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="AC254, 600/mm, 100 mm…" />
      </label>
      {!terms.length && (
        <div className="cats" role="group" aria-label="Kind">
          {CATS.map(([c, label]) => (
            <button key={c} aria-pressed={cat === c} onClick={() => setCat(c)}>
              <span>{label}</span>
              <span className="mono muted">{all(c).length}</span>
            </button>
          ))}
        </div>
      )}
      <div className="lib-items">
        {shown.map(([c, id]) => {
          const to = target(c, id, s, role)
          const [, ...rest] = partLabel(KEY_FOR[c], id).split(' · ')
          return (
            <button
              key={`${c}-${id}`}
              className={used.has(id) ? 'in-use' : ''}
              disabled={typeof to === 'string'}
              title={typeof to === 'string' ? to : undefined}
              onClick={() => {
                if (typeof to === 'string') return
                set({ [to[0]]: id })
                onRole(to[1])
              }}
            >
              <b className="mono">{id}</b>
              <small>{typeof to === 'string' ? to : rest.join(' · ')}</small>
            </button>
          )
        })}
        {!shown.length && <p className="muted">No part matches.</p>}
      </div>
      <small className="muted">Click a part to fit it in the selected slot. Data: vendor files, retrieved {catalog.retrieved}.</small>
    </aside>
  )
}
