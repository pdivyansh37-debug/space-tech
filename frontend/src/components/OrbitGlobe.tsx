import React, { useMemo, useRef, useState } from 'react'
import { Cartesian3, Color, UrlTemplateImageryProvider, Viewer as CesiumViewer } from 'cesium'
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

  // Leading 25% of orbit track for 3D corridor envelope visualization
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

        {positions.length > 1 && (
          <Entity name={`${satelliteName} SGP4 Orbit`}>
            <PolylineGraphics
              positions={positions}
              width={2.5}
              material={blackoutActive ? Color.fromCssColorString('#f43f5e') : Color.fromCssColorString('#22d3ee')}
            />
          </Entity>
        )}

        {/* Raw SGP4 / Dead-Reckoning Wide Corridor Halo along forecast arc */}
        {corridorSegment.length > 1 && (
          <Entity name="Raw SGP4 Corridor Arc">
            <PolylineGraphics
              positions={corridorSegment}
              width={18}
              material={Color.fromCssColorString('#f59e0b').withAlpha(0.28)}
            />
          </Entity>
        )}

        {/* DriftShield ML-Corrected Tight Corridor along forecast arc */}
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
        3D Corridor ({visualScale}×): <span style={{ color: '#f59e0b' }}>Amber = Raw SGP4 (±{baselineCorridorM.toFixed(0)}m)</span> ·{' '}
        <span style={{ color: '#10b981' }}>Emerald = ML (±{mlCorridorM.toFixed(0)}m)</span>
      </div>
    </div>
  )
}
