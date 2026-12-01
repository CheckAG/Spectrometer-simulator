/** Catalogue part pickers (Thorlabs / Edmund / Hamamatsu / Toshiba) and the parts list. */

import { catalog, ids, lens, lensOptions, part } from './physics/parts'
import { type Spec, czernyTurner, gratingUsed, lensesUsed, mirrorsUsed } from './physics/optics'
import { type Inputs, type PartKey, PART_KINDS } from './state'

const g = (v: number) => String(Number(v.toFixed(3)))

/** One-line label for a catalogue part, as in the Streamlit pickers. */
export function partLabel(key: PartKey, id: string): string {
  const kind = PART_KINDS[key]
  if (kind === 'lenses') {
    const p = lens(id)
    return `${id} · ${p.vendor} · ${p.kind} f = ${g(p.f_nominal)} mm`
  }
  const p = part(kind, id) as never as Record<string, never>
  const detail = {
    mirrors: () => `f = ${g(p.f)} mm, Ø${g(p.diameter)} mm, silver`,
    gratings: () => `${p.G}/mm · ${Math.round(p.blaze_nm)} nm blaze · ${g((p.size_mm as number[])[0])} mm`,
    slits: () => `${g(p.width_um)} µm × ${g(p.height_mm)} mm`,
    fibers: () => `Ø${g(p.core_um)} µm core, NA ${p.na}`,
    sensors: () => `${p.n_pixels} × ${g(p.pixel_um)} µm, ${g(p.pixel_height_um)} µm tall`,
  }[kind]()
  return `${id} · ${p.vendor} · ${detail}`
}

/** The bench roles, in light-path order; the Bench numbers its elements 0–3 from the collimator. */
export type Role = 'input' | 'collimator' | 'grating' | 'focuser' | 'sensor'
export const BENCH_ROLES: Role[] = ['collimator', 'grating', 'focuser', 'sensor']

const isCT = (s: Inputs) => !s.transmissive && !s.lenses

/** The catalogue slot a role's part goes in, for this layout. */
export function slotKey(role: Role, s: Inputs): PartKey {
  return ({
    input: 'slit_part',
    collimator: isCT(s) ? 'mirror1' : 'lens1',
    grating: 'grating_part',
    focuser: isCT(s) ? 'mirror2' : 'lens2',
    sensor: 'sensor',
  } as const)[role]
}

export const ROLE_NAME: Record<Role, (s: Inputs) => string> = {
  input: (s) => (s.fiber ? 'Input · fibre and slit' : 'Input · slit'),
  collimator: (s) => (isCT(s) ? 'M1 · collimating mirror' : 'F1 · collimating lens'),
  grating: () => 'Grating',
  focuser: (s) => (isCT(s) ? 'M2 · focusing mirror' : 'F2 · focusing lens'),
  sensor: () => 'Sensor',
}

/** Catalogue ids that fit a slot in this layout. */
export function partOptions(key: PartKey, s: Inputs): string[] {
  if (key === 'lens1' || key === 'lens2') return lensOptions()
  if (key === 'grating_part') return ids('gratings', { type: s.transmissive ? 'transmissive' : 'reflective' })
  return ids(PART_KINDS[key])
}

/** Bill of materials: the catalogue parts this design actually uses. */
export function partsList(spec: Spec): { role: string; key: PartKey; id: string }[] {
  const rows: [string, PartKey, string | null, boolean][] = [
    ['Fibre', 'fiber', spec.fiber, true],
    ['Slit', 'slit_part', spec.slit_part, true],
    ['F1, collimating lens', 'lens1', spec.lens1, lensesUsed(spec)],
    ['M1, collimating mirror', 'mirror1', spec.mirror1, mirrorsUsed(spec)],
    ['Grating', 'grating_part', spec.grating_part, gratingUsed(spec)],
    ['F2, focusing lens', 'lens2', spec.lens2, lensesUsed(spec)],
    ['M2, focusing mirror', 'mirror2', spec.mirror2, mirrorsUsed(spec)],
    ['Sensor', 'sensor', spec.sensor, true],
  ]
  return rows.filter(([, , id, used]) => id && used).map(([role, key, id]) => ({ role, key, id: id! }))
}

export function PartsList({ spec }: { spec: Spec }) {
  const rows = partsList(spec)
  if (!rows.length) return null
  return (
    <section className="card bom">
      <h2>Parts list</h2>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Role</th>
              <th>Part</th>
              <th>Vendor</th>
              <th>Description</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ role, key, id }) => {
              const p = part(PART_KINDS[key], id)
              return (
                <tr key={key}>
                  <td>{role}</td>
                  <td className="mono">
                    <a href={p.url} target="_blank" rel="noreferrer">{id}</a>
                  </td>
                  <td>{p.vendor}</td>
                  <td>{p.name}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        From the vendors' Zemax files, data files, product pages and datasheets, retrieved {catalog.retrieved}; Thorlabs grating and
        sensor curves digitised from their plots.{czernyTurner(spec) ? '' : ' Glass indices: Schott / Ohara Sellmeier data.'}
      </p>
    </section>
  )
}
