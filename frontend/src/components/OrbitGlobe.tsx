import React, { useMemo, useRef, useState } from 'react'
import { Cartesian3, Color, PolylineDashMaterialProperty, UrlTemplateImageryProvider, Viewer as CesiumViewer } from 'cesium'
import {
  CesiumComponentRef,
  EllipsoidGraphics,
  Entity,
  ImageryLayer,
  PointGraphics,
  PolylineGraphics,
  Viewer,
} from 'resium'
import type { OrbitPoint } from '../types'

interface OrbitGlobeProps {
  orbitTrack: OrbitPoint[]
  satelliteName: string
  baselineCorridorM: number
  mlCorridorM: number
  blackoutActive: boolean
  predictedRadialM?: number
  predictedInTrackM?: number
  predictedCrossTrackM?: number
  horizonHours?: number
}

const DARK_EARTH_IMAGERY = new UrlTemplateImageryProvider({
  url: 'https://basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png',
  credit: 'CartoDB DarkMatter',
})

export const OrbitGlobe: React.FC<OrbitGlobeProps> = ({
  orbitTrack,
  satelliteName,
  baselineCorridorM,
  mlCorridorM,
  blackoutActive,
  predictedRadialM = 0,
  predictedInTrackM = 0,
  predictedCrossTrackM = 0,
  horizonHours = 24,
}) => {
  const viewerRef = useRef<CesiumComponentRef<CesiumViewer>>(null)
  const [zoomed, setZoomed] = useState(false)

  const positions = useMemo(() => {
    if (!orbitTrack.length) return []
    const flat: number[] = []
    for (const pt of orbitTrack) {
      flat.push(pt.lon_deg, pt.lat_deg, pt.alt_km * 1000)
    }
    return Cartesian3.fromDegreesArrayHeights(flat)
  }, [orbitTrack])

  // Diverging Raw SGP4 trajectory: progressively offset along-track, cross-track, and radial
  // (visually scaled so meter-level orbital drift divergence is clearly inspectable in 3D)
  const divergedPositions = useMemo(() => {
    if (orbitTrack.length < 2) return []
    const visualDriftScale = 160
    const degPerMeter = 1 / 111320
    const flat: number[] = []
    const n = orbitTrack.length - 1
    for (let i = 0; i < orbitTrack.length; i++) {
      const pt = orbitTrack[i]
      const frac = i / Math.max(n, 1)
      // Quadratic growth along forecast arc
      const growth = frac * frac
      const nextPt = orbitTrack[Math.min(i + 1, n)]
      const prevPt = orbitTrack[Math.max(i - 1, 0)]
      const dLon = nextPt.lon_deg - prevPt.lon_deg
      const dLat = nextPt.lat_deg - prevPt.lat_deg
      const norm = Math.hypot(dLon, dLat) || 1
      const uLon = dLon / norm
      const uLat = dLat / norm
      // Cross-track normal in lat/lon plane
      const cLon = -uLat
      const cLat = uLon

      const inTrackOffsetDeg = (predictedInTrackM * visualDriftScale * growth) * degPerMeter
      const crossTrackOffsetDeg = (predictedCrossTrackM * visualDriftScale * growth) * degPerMeter
      const radialOffsetM = predictedRadialM * visualDriftScale * growth

      const lon = pt.lon_deg + uLon * inTrackOffsetDeg + cLon * crossTrackOffsetDeg
      const lat = Math.max(-89.5, Math.min(89.5, pt.lat_deg + uLat * inTrackOffsetDeg + cLat * crossTrackOffsetDeg))
      const altM = pt.alt_km * 1000 + radialOffsetM
      flat.push(lon, lat, altM)
    }
    return Cartesian3.fromDegreesArrayHeights(flat)
  }, [orbitTrack, predictedRadialM, predictedInTrackM, predictedCrossTrackM])

  // Leading 28% of orbit track for 3D corridor envelope visualization
  const corridorSegment = useMemo(() => {
    if (orbitTrack.length < 4) return []
    const count = Math.max(4, Math.floor(orbitTrack.length * 0.28))
    const flat: number[] = []
    for (let i = 0; i < count; i++) {
      const pt = orbitTrack[i]
      flat.push(pt.lon_deg, pt.lat_deg, pt.alt_km * 1000)
    }
    return Cartesian3.fromDegreesArrayHeights(flat)
  }, [orbitTrack])

  const currentPos = useMemo(() => {
    if (!orbitTrack.length) return Cartesian3.fromDegrees(0, 0, 420000)
    const pt = orbitTrack[0]
    return Cartesian3.fromDegrees(pt.lon_deg, pt.lat_deg, pt.alt_km * 1000)
  }, [orbitTrack])

  const visualScale = 320
  const baseRadius = Math.max(95000, Math.min(820000, baselineCorridorM * visualScale))
  const mlRadius = Math.max(42000, Math.min(baseRadius * 0.62, mlCorridorM * visualScale))

  const handleToggleCamera = () => {
    const viewer = viewerRef.current?.cesiumElement
    if (!viewer || !orbitTrack.length) return
    const pt = orbitTrack[0]
    if (!zoomed) {
      viewer.camera.flyTo({
        destination: Cartesian3.fromDegrees(pt.lon_deg, pt.lat_deg, pt.alt_km * 1000 + 2400000),
        duration: 1.1,
      })
      setZoomed(true)
    } else {
      viewer.camera.flyTo({
        destination: Cartesian3.fromDegrees(pt.lon_deg, pt.lat_deg * 0.5, 16500000),
        duration: 1.1,
      })
      setZoomed(false)
    }
  }

  return (
    <div style={{ height: 360, width: '100%', borderRadius: 10, overflow: 'hidden', border: '1px solid #1e2d45', position: 'relative' }}>
      <Viewer
        ref={viewerRef}
        full={false}
        style={{ width: '100%', height: '100%' }}
        baseLayer={false}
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
        <ImageryLayer imageryProvider={DARK_EARTH_IMAGERY} />

        {/* ML-Corrected Nominal Orbit Track */}
        {positions.length > 1 && (
          <Entity name={`${satelliteName} ML-Corrected Orbit`}>
            <PolylineGraphics
              positions={positions}
              width={2.5}
              material={blackoutActive ? Color.fromCssColorString('#f43f5e') : Color.fromCssColorString('#22d3ee')}
            />
          </Entity>
        )}

        {/* Diverged Raw SGP4 Trajectory (dashed amber) */}
        {divergedPositions.length > 1 && (
          <Entity name={`${satelliteName} Uncompensated Raw SGP4 Track`}>
            <PolylineGraphics
              positions={divergedPositions}
              width={2.5}
              material={
                new PolylineDashMaterialProperty({
                  color: Color.fromCssColorString('#f59e0b').withAlpha(0.9),
                  dashLength: 16,
                })
              }
            />
          </Entity>
        )}

        {corridorSegment.length > 1 && (
          <Entity name="Raw SGP4 Corridor Arc">
            <PolylineGraphics
              positions={corridorSegment}
              width={18}
              material={Color.fromCssColorString('#f59e0b').withAlpha(0.24)}
            />
          </Entity>
        )}

        {corridorSegment.length > 1 && (
          <Entity name="DriftShield ML Corridor Arc">
            <PolylineGraphics
              positions={corridorSegment}
              width={7}
              material={Color.fromCssColorString('#10b981').withAlpha(0.85)}
            />
          </Entity>
        )}

        <Entity position={currentPos} name={satelliteName}>
          <PointGraphics
            pixelSize={11}
            color={Color.fromCssColorString('#22d3ee')}
            outlineColor={Color.WHITE}
            outlineWidth={2}
          />
        </Entity>

        <Entity position={currentPos} name="Raw SGP4 Uncertainty Ellipsoid">
          <EllipsoidGraphics
            radii={new Cartesian3(baseRadius * 1.5, baseRadius * 0.9, baseRadius * 0.7)}
            material={Color.fromCssColorString('#f59e0b').withAlpha(0.24)}
            outline
            outlineColor={Color.fromCssColorString('#f59e0b').withAlpha(0.75)}
          />
        </Entity>

        <Entity position={currentPos} name="DriftShield ML Ellipsoid">
          <EllipsoidGraphics
            radii={new Cartesian3(mlRadius * 1.5, mlRadius * 0.9, mlRadius * 0.7)}
            material={Color.fromCssColorString('#10b981').withAlpha(0.5)}
            outline
            outlineColor={Color.fromCssColorString('#10b981').withAlpha(0.95)}
          />
        </Entity>
      </Viewer>

      <div
        style={{
          position: 'absolute',
          top: 10,
          left: 10,
          background: 'rgba(7, 11, 18, 0.86)',
          border: '1px solid #1e2d45',
          borderRadius: 6,
          padding: '4px 9px',
          fontSize: '0.7rem',
          fontFamily: 'monospace',
          color: '#cbd5e1',
          pointerEvents: 'none',
          zIndex: 5,
        }}
      >
        {horizonHours}h Divergence: <span style={{ color: '#f59e0b' }}>ΔI={predictedInTrackM.toFixed(1)}m</span> ·{' '}
        <span style={{ color: '#22d3ee' }}>ΔR={predictedRadialM.toFixed(1)}m</span>
      </div>

      <button
        onClick={handleToggleCamera}
        style={{
          position: 'absolute',
          top: 10,
          right: 10,
          background: 'rgba(13, 20, 32, 0.88)',
          border: '1px solid #1e2d45',
          color: '#22d3ee',
          borderRadius: 6,
          padding: '5px 10px',
          fontSize: '0.72rem',
          fontFamily: 'monospace',
          cursor: 'pointer',
          zIndex: 5,
        }}
      >
        {zoomed ? '⌖ Full Orbit View' : '⊕ Zoom to Corridor'}
      </button>

      <div
        style={{
          position: 'absolute',
          bottom: 8,
          left: 10,
          background: 'rgba(7, 11, 18, 0.88)',
          border: '1px solid #1e2d45',
          borderRadius: 6,
          padding: '5px 10px',
          fontSize: '0.72rem',
          fontFamily: 'monospace',
          color: '#94a3b8',
          pointerEvents: 'none',
          zIndex: 5,
        }}
      >
        3D Corridor ({visualScale}×): <span style={{ color: '#f59e0b' }}>Dashed/Amber = Raw SGP4 (±{baselineCorridorM.toFixed(0)}m)</span> ·{' '}
        <span style={{ color: '#10b981' }}>Emerald = ML (±{mlCorridorM.toFixed(0)}m)</span>
      </div>
    </div>
  )
}
