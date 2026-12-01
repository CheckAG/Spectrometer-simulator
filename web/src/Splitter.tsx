/** A draggable edge between workspace panes; arrow keys nudge it, double-click resets. */

import { useRef } from 'react'

export default function Splitter({ width, onWidth, side, label, reset }: { width: number; onWidth: (w: number) => void; side: 'left' | 'right'; label: string; reset: number }) {
  const start = useRef<{ x: number; w: number } | null>(null)
  const sign = side === 'left' ? 1 : -1 // dragging right widens a left pane, narrows a right one
  return (
    <div
      className="splitter"
      role="separator"
      aria-orientation="vertical"
      aria-label={label}
      aria-valuenow={Math.round(width)}
      tabIndex={0}
      title={`${label} — drag, or double-click to reset`}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId)
        start.current = { x: e.clientX, w: width }
      }}
      onPointerMove={(e) => start.current && onWidth(start.current.w + sign * (e.clientX - start.current.x))}
      onPointerUp={() => (start.current = null)}
      onPointerCancel={() => (start.current = null)}
      onDoubleClick={() => onWidth(reset)}
      onKeyDown={(e) => {
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          e.preventDefault()
          onWidth(width + (e.key === 'ArrowRight' ? sign : -sign) * 20)
        }
      }}
    />
  )
}
