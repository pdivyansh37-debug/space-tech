import React, { useMemo } from 'react'
import { Cartesian3, Color } from 'cesium'
import { EllipsoidGraphics, Entity, PointGraphics, PolylineGraphics, Viewer } from 'resium'
import type { OrbitPoint } from '../types'

interface OrbitGlobeProps {
  orbitTrack: OrbitPoint[]
  satelliteName: string
  baselineCorridorM: number
  mlCorridorM: number
  blackoutActive: boolean
}

export const OrbitGlobe: React.FC<OrbitGlobeProps> = ({
  orbitTrack,
  satelliteName,
  baselineCorridorM,
  mlCorridorM,
  blackoutActive,
}) => {
  const positions = useMemo(() => {
    if (!orbitTrack.length) return []
    const flat: number[] = []
    for (const pt of orbitTrack) {
      flat.push(pt.lon_deg, pt.lat_deg, pt.alt_km * 1000)
    }
    return Cartesian3.fromDegreesArrayHeights(flat)
  }, [orbitTrack])

  const currentPos = useMemo(() => {
    if (!orbitTrack.length) return Cartesian3.fromDegrees(0, 0, 420000)
    const pt = orbitTrack[0]
    return Cartesian3.fromDegrees(pt.lon_deg, pt.lat_deg, pt.alt_km * 1000)
  }, [orbitTrack])

  // Scale meter-level corridors to visually legible orbital envelopes in 3D Earth view
  const visualScale = 180
  const baseRadius = Math.max(45000, Math.min(650000, baselineCorridorM * visualScale))
  const mlRadius = Math.max(22000, Math.min(baseRadius * 0.72, mlCorridorM * visualScale))

  return (
    <div style={{ height: 340, width: '100%', borderRadius: 10, overflow: 'hidden', border: '1px solid #1e2d45', position: 'relative' }}>
      <Viewer
        full={false}
        style={{ width: '100%', height: '100%' }}
        animation={false}
        timeline={false}
        baseLayerPicker={false}
        geocoder={false}
        homeButton={false}
        sceneModePicker={false}
        navigationHelpButton={false}
        fullscreenButton={false}
        infoBox={false}
        selectionIndicator={false}
      >
        {positions.length > 1 && (
          <Entity name={`${satelliteName} SGP4 Orbit`}>
            <PolylineGraphics
              positions={positions}
              width={2.5}
              material={blackoutActive ? Color.fromCssColorString('#f43f5e') : Color.fromCssColorString('#22d3ee')}
            />
          </Entity>
        )}

        <Entity position={currentPos} name={satelliteName}>
          <PointGraphics
            pixelSize={10}
            color={Color.fromCssColorString('#22d3ee')}
            outlineColor={Color.WHITE}
            outlineWidth={2}
          />
        </Entity>

        {/* Raw SGP4 / Dead-Reckoning Uncertainty Corridor Envelope */}
        <Entity position={currentPos} name="Raw SGP4 Uncertainty Corridor">
          <EllipsoidGraphics
            radii={new Cartesian3(baseRadius * 1.4, baseRadius * 0.85, baseRadius * 0.65)}
            material={Color.fromCssColorString('#f59e0b').withAlpha(0.22)}
            outline
            outlineColor={Color.fromCssColorString('#f59e0b').withAlpha(0.65)}
          />
        </Entity>

        {/* DriftShield ML-Corrected Uncertainty Corridor Envelope */}
        <Entity position={currentPos} name="DriftShield ML Corridor">
          <EllipsoidGraphics
            radii={new Cartesian3(mlRadius * 1.4, mlRadius * 0.85, mlRadius * 0.65)}
            material={Color.fromCssColorString('#10b981').withAlpha(0.42)}
            outline
            outlineColor={Color.fromCssColorString('#10b981').withAlpha(0.9)}
          />
        </Entity>
      </Viewer>

      <div
        style={{
          position: 'absolute',
          bottom: 8,
          left: 10,
          background: 'rgba(7, 11, 18, 0.82)',
          border: '1px solid #1e2d45',
          borderRadius: 6,
          padding: '4px 9px',
          fontSize: '0.7rem',
          fontFamily: 'monospace',
          color: '#94a3b8',
          pointerEvents: 'none',
        }}
      >
        3D Corridor Visual (scaled {visualScale}×): <span style={{ color: '#f59e0b' }}>Amber = Raw SGP4 (±{baselineCorridorM.toFixed(0)}m)</span> ·{' '}
        <span style={{ color: '#10b981' }}>Emerald = ML (±{mlCorridorM.toFixed(0)}m)</span>
      </div>
    </div>
  )
}
