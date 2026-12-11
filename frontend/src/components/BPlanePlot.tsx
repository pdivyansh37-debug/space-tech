import React from 'react'
import type { FosterResult } from '../utils/cdmPlanner'

interface BPlanePlotProps {
  foster: FosterResult
  hardBodyRadiusM: number
  missDistanceM: number
}

export const BPlanePlot: React.FC<BPlanePlotProps> = ({ foster, hardBodyRadiusM }) => {
  const size = 280
  const half = size / 2
  const maxExtent = Math.max(
    foster.sigmaMajorM * 2.8,
    foster.bPlaneMissMagM * 1.35,
    hardBodyRadiusM * 2.5,
    80,
  )
  const scale = (half - 26) / maxExtent

  // 95% 2D chi-square scale factor sqrt(5.991) ~ 2.4477
  const rx95 = foster.sigmaMajorM * 2.4477 * scale
  const ry95 = foster.sigmaMinorM * 2.4477 * scale
  const rx1 = foster.sigmaMajorM * scale
  const ry1 = foster.sigmaMinorM * scale

  const missX = half + foster.bPlaneMissM[0] * scale
  const missY = half - foster.bPlaneMissM[1] * scale
  const hbrPx = Math.max(4, hardBodyRadiusM * scale)

  return (
    <div className="chart-wrap" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ maxWidth: '100%' }}>
        <line x1={half} y1={12} x2={half} y2={size - 12} stroke="#1e293b" strokeDasharray="3 3" />
        <line x1={12} y1={half} x2={size - 12} y2={half} stroke="#1e293b" strokeDasharray="3 3" />

        {/* Secondary object covariance centered at miss vector */}
        <g transform={`translate(${missX}, ${missY}) rotate(${-foster.ellipseAngleDeg})`}>
          <ellipse
            cx={0}
            cy={0}
            rx={rx95}
            ry={ry95}
            fill="rgba(245, 158, 11, 0.14)"
            stroke="#f59e0b"
            strokeWidth="1.5"
            strokeDasharray="4 3"
          />
          <ellipse
            cx={0}
            cy={0}
            rx={rx1}
            ry={ry1}
            fill="rgba(34, 211, 238, 0.18)"
            stroke="#22d3ee"
            strokeWidth="1.5"
          />
          <circle cx={0} cy={0} r={3} fill="#f59e0b" />
        </g>

        {/* Primary spacecraft hard-body disk at B-plane origin */}
        <circle
          cx={half}
          cy={half}
          r={hbrPx}
          fill="rgba(244, 63, 94, 0.35)"
          stroke="#f43f5e"
          strokeWidth="2"
        />
        <line x1={half} y1={half} x2={missX} y2={missY} stroke="#94a3b8" strokeWidth="1" strokeDasharray="2 2" />
      </svg>

      <div className="telemetry-strip" style={{ marginTop: 6, justifyContent: 'center' }}>
        <span className="rose">● HBR ({hardBodyRadiusM}m)</span>
        <span className="cyan">◯ 1σ ({foster.sigmaMajorM}×{foster.sigmaMinorM}m)</span>
        <span className="amber">◌ 95% B-Plane</span>
      </div>
    </div>
  )
}
