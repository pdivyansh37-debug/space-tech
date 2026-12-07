import React, { useMemo, useState } from 'react'
import type { BlackoutSimResponse, CorridorPoint } from '../types'

interface CorridorChartProps {
  curve?: CorridorPoint[]
  selectedHorizon: number
  blackoutActive: boolean
  blackoutData: BlackoutSimResponse | null
}

export const CorridorChart: React.FC<CorridorChartProps> = ({
  curve,
  selectedHorizon,
  blackoutActive,
  blackoutData,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  const width = 680
  const height = 250
  const pad = { top: 20, right: 24, bottom: 34, left: 56 }
  const innerW = width - pad.left - pad.right
  const innerH = height - pad.top - pad.bottom

  const points = useMemo(() => {
    if (blackoutActive && blackoutData?.timeline?.length) {
      return blackoutData.timeline.map((pt) => ({
        x: pt.t_minutes,
        base: pt.naive_corridor_m,
        ml: pt.ml_corridor_m,
        label: `${pt.t_minutes}m`,
      }))
    }
    return (curve || []).map((pt) => ({
      x: pt.horizon_hours,
      base: pt.baseline_corridor_m,
      ml: pt.ml_corridor_m,
      label: `${pt.horizon_hours}h`,
    }))
  }, [curve, blackoutActive, blackoutData])

  if (!points.length) {
    return <div className="chart-wrap">Loading trajectory corridor...</div>
  }

  const maxX = Math.max(...points.map((p) => p.x), 1)
  const minX = Math.min(...points.map((p) => p.x), 0)
  const maxY = Math.max(...points.map((p) => p.base), 10) * 1.15

  const xScale = (x: number) => pad.left + ((x - minX) / Math.max(maxX - minX, 1)) * innerW
  const midY = pad.top + innerH / 2
  const halfScale = (v: number) => (v / maxY) * (innerH / 2)

  const baseUpper = points.map((p) => `${xScale(p.x)},${midY - halfScale(p.base)}`).join(' ')
  const baseLower = [...points].reverse().map((p) => `${xScale(p.x)},${midY + halfScale(p.base)}`).join(' ')
  const mlUpper = points.map((p) => `${xScale(p.x)},${midY - halfScale(p.ml)}`).join(' ')
  const mlLower = [...points].reverse().map((p) => `${xScale(p.x)},${midY + halfScale(p.ml)}`).join(' ')

  const activePt = hoverIdx !== null && points[hoverIdx] ? points[hoverIdx] : points[points.length - 1]
  const selX = !blackoutActive ? xScale(selectedHorizon) : null

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[-1, -0.5, 0, 0.5, 1].map((frac) => {
          const y = midY - frac * (innerH / 2)
          const labelVal = Math.round(Math.abs(frac) * maxY)
          return (
            <g key={frac}>
              <line
                x1={pad.left}
                x2={width - pad.right}
                y1={y}
                y2={y}
                stroke={frac === 0 ? '#334155' : '#1e293b'}
                strokeDasharray={frac === 0 ? '4 4' : '2 4'}
              />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#64748b" fontSize="10" fontFamily="monospace">
                {frac === 0 ? '0m' : `${frac > 0 ? '+' : '-'}${labelVal}m`}
              </text>
            </g>
          )
        })}

        <polygon points={`${baseUpper} ${baseLower}`} fill="rgba(245, 158, 11, 0.18)" stroke="rgba(245, 158, 11, 0.65)" strokeWidth="1.5" />
        <polygon points={`${mlUpper} ${mlLower}`} fill="rgba(16, 185, 129, 0.28)" stroke="#10b981" strokeWidth="2" />
        <line x1={pad.left} x2={width - pad.right} y1={midY} y2={midY} stroke="#22d3ee" strokeWidth="1.5" strokeDasharray="5 3" />

        {selX !== null && (
          <line x1={selX} x2={selX} y1={pad.top} y2={height - pad.bottom} stroke="#22d3ee" strokeWidth="1" strokeDasharray="3 3" />
        )}

        {points.map((p, idx) => {
          const cx = xScale(p.x)
          return (
            <g key={idx} onMouseEnter={() => setHoverIdx(idx)} onMouseLeave={() => setHoverIdx(null)} style={{ cursor: 'crosshair' }}>
              <circle cx={cx} cy={midY - halfScale(p.base)} r="3.5" fill="#f59e0b" />
              <circle cx={cx} cy={midY - halfScale(p.ml)} r="3.5" fill="#10b981" />
              <rect x={cx - 12} y={pad.top} width="24" height={innerH} fill="transparent" />
            </g>
          )
        })}

        {points
          .filter((_, i) => i === 0 || i === points.length - 1 || i % Math.max(1, Math.floor(points.length / 5)) === 0)
          .map((p, idx) => (
            <text key={idx} x={xScale(p.x)} y={height - 10} textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">
              {p.label}
            </text>
          ))}
      </svg>

      <div className="telemetry-strip" style={{ marginTop: 8, justifyContent: 'space-between' }}>
        <span>
          Inspecting <strong className="cyan">{activePt.label}</strong>
        </span>
        <span>
          Raw SGP4 Corridor: <strong className="amber">±{activePt.base.toFixed(1)} m</strong>
        </span>
        <span>
          DriftShield ML Corridor: <strong className="emerald">±{activePt.ml.toFixed(1)} m</strong>
        </span>
      </div>
    </div>
  )
}
