import React, { useEffect, useMemo, useRef, useState } from 'react'
import { BPlanePlot } from './components/BPlanePlot'
import { CorridorChart } from './components/CorridorChart'
import { OrbitGlobe } from './components/OrbitGlobe'
import type { BlackoutSimResponse, EvaluationSummary, OrbitPoint, PredictDriftResponse, SatelliteInfo } from './types'
import { optimizeAvoidanceManeuverClient, SAMPLE_CDMS, type ManeuverPlanResult } from './utils/cdmPlanner'
import {
  exportGoogleEarthKml,
  fetchLiveCelesTrakTle,
  fetchLiveNoaaWeather,
  propagateTleClientSide,
} from './utils/spaceLive'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000'
const PREFER_STATIC =
  typeof window !== 'undefined' &&
  window.location.protocol === 'https:' &&
  !import.meta.env.VITE_API_BASE
const HORIZON_PRESETS = [6, 12, 24, 48, 72]
const BLACKOUT_DURATIONS = [15, 60, 180, 360]

class GlobeErrorBoundary extends React.Component<{ children: React.ReactNode }, { hasError: boolean }> {
  constructor(props: { children: React.ReactNode }) {
    super(props)
    this.state = { hasError: false }
  }
  static getDerivedStateFromError() {
    return { hasError: true }
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="chart-wrap" style={{ padding: 20, textAlign: 'center', color: '#94a3b8' }}>
          3D CesiumJS Globe unavailable in this browser WebGL context — analytical B-plane &amp; trade tables remain active.
        </div>
      )
    }
    return this.props.children
  }
}

interface DemoSnapshot {
  satellites: SatelliteInfo[]
  evaluation_summary: EvaluationSummary
  predictions: Record<string, PredictDriftResponse>
  blackouts: Record<string, BlackoutSimResponse>
}

function eciToApproxGeodeticTrack(rEciM: [number, number, number], vEciMS: [number, number, number]): OrbitPoint[] {
  const rKm = [rEciM[0] / 1000, rEciM[1] / 1000, rEciM[2] / 1000]
  const vKmS = [vEciMS[0] / 1000, vEciMS[1] / 1000, vEciMS[2] / 1000]
  const rMag = Math.hypot(rKm[0], rKm[1], rKm[2]) || 6800
  const vMag = Math.hypot(vKmS[0], vKmS[1], vKmS[2]) || 7.6
  const uR = [rKm[0] / rMag, rKm[1] / rMag, rKm[2] / rMag]
  const uV = [vKmS[0] / vMag, vKmS[1] / vMag, vKmS[2] / vMag]
  const pts: OrbitPoint[] = []
  for (let i = 0; i <= 48; i++) {
    const theta = (i / 48) * 2 * Math.PI
    const c = Math.cos(theta)
    const s = Math.sin(theta)
    const x = rMag * (c * uR[0] + s * uV[0])
    const y = rMag * (c * uR[1] + s * uV[1])
    const z = rMag * (c * uR[2] + s * uV[2])
    const lat = (Math.atan2(z, Math.hypot(x, y)) * 180) / Math.PI
    const lon = (Math.atan2(y, x) * 180) / Math.PI
    pts.push({ t_hours: Number(((i / 48) * 1.5).toFixed(2)), lat_deg: lat, lon_deg: lon, alt_km: rMag - 6378.137 })
  }
  return pts
}

export default function App() {
  const [activeTab, setActiveTab] = useState<'cdm' | 'tle'>('cdm')

  // --- Pivot A: CCSDS CDM & Delta-V Maneuver Planner State ---
  const [selectedSampleIdx, setSelectedSampleIdx] = useState<number>(0)
  const [cdmText, setCdmText] = useState<string>(SAMPLE_CDMS[0].content)
  const [showCdmEditor, setShowCdmEditor] = useState<boolean>(false)
  const [hardBodyRadiusM, setHardBodyRadiusM] = useState<number>(20)
  const [pcTarget, setPcTarget] = useState<number>(1e-4)
  const [spacecraftMassKg, setSpacecraftMassKg] = useState<number>(450)
  const [ispS, setIspS] = useState<number>(220)
  const [cdmError, setCdmError] = useState<string | null>(null)

  const planResult: ManeuverPlanResult | null = useMemo(() => {
    try {
      setCdmError(null)
      return optimizeAvoidanceManeuverClient(cdmText, hardBodyRadiusM, pcTarget, spacecraftMassKg, ispS)
    } catch (err) {
      setCdmError((err as Error).message)
      return null
    }
  }, [cdmText, hardBodyRadiusM, pcTarget, spacecraftMassKg, ispS])

  const cdmOrbitTrack = useMemo(() => {
    if (!planResult) return []
    return eciToApproxGeodeticTrack(planResult.event.object1.rEciM, planResult.event.object1.vEciMS)
  }, [planResult])

  const handleCdmFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result === 'string') setCdmText(reader.result)
    }
    reader.readAsText(file)
  }

  // --- Secondary Tab: Live CelesTrak / TLE & Blackout State ---
  const [satellites, setSatellites] = useState<SatelliteInfo[]>([])
  const [selectedNorad, setSelectedNorad] = useState<number>(25544)
  const [horizonHours, setHorizonHours] = useState<number>(24)
  const [blackoutActive, setBlackoutActive] = useState<boolean>(false)
  const [blackoutMinutes, setBlackoutMinutes] = useState<number>(60)
  const [driftData, setDriftData] = useState<PredictDriftResponse | null>(null)
  const [blackoutData, setBlackoutData] = useState<BlackoutSimResponse | null>(null)
  const [customNoradInput, setCustomNoradInput] = useState<string>('44804')
  const [customTleSpec, setCustomTleSpec] = useState<{ name: string; noradId: number; tle1: string; tle2: string; source: string } | null>(null)
  const [liveWeather, setLiveWeather] = useState<{ f107: number; kp: number; source: string }>({ f107: 152, kp: 2.33, source: 'fallback_nominal' })
  const [fetchingLive, setFetchingLive] = useState<boolean>(false)
  const [tleError, setTleError] = useState<string | null>(null)
  const snapshotRef = useRef<DemoSnapshot | null>(null)

  const loadSnapshot = async (): Promise<DemoSnapshot> => {
    if (snapshotRef.current) return snapshotRef.current
    const resp = await fetch(`${import.meta.env.BASE_URL}demo-snapshot.json`)
    if (!resp.ok) throw new Error('Failed to load demo snapshot')
    const snap: DemoSnapshot = await resp.json()
    snapshotRef.current = snap
    return snap
  }

  useEffect(() => {
    const fallback = async () => {
      const snap = await loadSnapshot()
      setSatellites(snap.satellites)
      if (snap.satellites.length) setSelectedNorad(snap.satellites[0].norad_id)
    }
    if (PREFER_STATIC) {
      void fallback()
      void fetchLiveNoaaWeather().then(setLiveWeather)
      return
    }
    fetch(`${API_BASE}/satellites`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`API ${r.status}`))))
      .then((d) => {
        setSatellites(d.satellites || [])
        if (d.satellites?.length) setSelectedNorad(d.satellites[0].norad_id)
      })
      .catch(() => void fallback())
  }, [])

  useEffect(() => {
    if (activeTab !== 'tle') return
    if (customTleSpec && snapshotRef.current) {
      try {
        setDriftData(
          propagateTleClientSide(
            customTleSpec.name,
            customTleSpec.noradId,
            customTleSpec.tle1,
            customTleSpec.tle2,
            horizonHours,
            liveWeather.f107,
            liveWeather.kp,
            customTleSpec.source,
            snapshotRef.current.evaluation_summary,
          ),
        )
        setTleError(null)
      } catch (err) {
        setTleError((err as Error).message)
      }
      return
    }
    void loadSnapshot().then((snap) => {
      const base = snap.predictions[String(selectedNorad)]
      if (base) setDriftData(base)
      if (blackoutActive && snap.blackouts[`${selectedNorad}_${blackoutMinutes}`]) {
        setBlackoutData(snap.blackouts[`${selectedNorad}_${blackoutMinutes}`])
      }
    })
  }, [activeTab, selectedNorad, horizonHours, blackoutActive, blackoutMinutes, customTleSpec, liveWeather])

  const handleFetchCelesTrak = async () => {
    const id = Number(customNoradInput.trim())
    if (!Number.isFinite(id) || id <= 0) {
      setTleError('Enter a valid NORAD ID (e.g., 25544, 44804, 48274).')
      return
    }
    setFetchingLive(true)
    setTleError(null)
    try {
      const [tle, sw] = await Promise.all([fetchLiveCelesTrakTle(id), fetchLiveNoaaWeather()])
      setLiveWeather(sw)
      setCustomTleSpec({ name: tle.name, noradId: id, tle1: tle.tle1, tle2: tle.tle2, source: 'celestrak_live' })
    } catch (err) {
      setTleError(`CelesTrak fetch failed: ${(err as Error).message}`)
    } finally {
      setFetchingLive(false)
    }
  }

  return (
    <div className="dashboard">
      <header className="header">
        <div className="brand">
          <div className="brand-dot" />
          <div>
            <h1>DRIFTSHIELD // CCSDS CDM &amp; Δv MANEUVER PLANNER</h1>
            <div className="brand-sub">Foster 2D Polar Quadrature • Clohessy-Wiltshire Phasing • Tsiolkovsky Propellant Optimization</div>
          </div>
        </div>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
          <button className={`preset-btn ${activeTab === 'cdm' ? 'active' : ''}`} onClick={() => setActiveTab('cdm')}>
            CCSDS CDM &amp; Δv Planner
          </button>
          <button className={`preset-btn ${activeTab === 'tle' ? 'active' : ''}`} onClick={() => setActiveTab('tle')}>
            Live CelesTrak / KML
          </button>
          <a
            href={`${import.meta.env.BASE_URL}formula.pdf`}
            target="_blank"
            rel="noreferrer"
            className="action-btn emerald-btn"
            style={{ textDecoration: 'none' }}
          >
            Download formula.pdf
          </a>
        </div>
      </header>

      {activeTab === 'cdm' ? (
        <>
          {cdmError && <div className="error-banner">{cdmError}</div>}

          <section className="controls-bar">
            <div className="control-group">
              <div className="control-label">
                <span>CCSDS 508.0-B-1 Conjunction Data Message</span>
                <span className="cyan">{planResult?.messageId ?? '—'}</span>
              </div>
              <select
                value={selectedSampleIdx}
                onChange={(e) => {
                  const idx = Number(e.target.value)
                  setSelectedSampleIdx(idx)
                  setCdmText(SAMPLE_CDMS[idx].content)
                }}
              >
                {SAMPLE_CDMS.map((s, idx) => (
                  <option key={s.filename} value={idx}>
                    {s.label}
                  </option>
                ))}
              </select>
              <div className="input-row">
                <label className="action-btn primary" style={{ cursor: 'pointer' }}>
                  Upload .cdm File
                  <input type="file" accept=".cdm,.txt" onChange={handleCdmFileUpload} style={{ display: 'none' }} />
                </label>
                <button className="action-btn" onClick={() => setShowCdmEditor((v) => !v)}>
                  {showCdmEditor ? 'Hide Raw KVN' : 'Edit Raw KVN'}
                </button>
              </div>
            </div>

            <div className="control-group">
              <div className="control-label">
                <span>Spacecraft &amp; Propulsion Parameters</span>
              </div>
              <div className="conjunction-inputs">
                <label>
                  Mass m₀ (kg)
                  <input
                    type="number"
                    className="text-input"
                    value={spacecraftMassKg}
                    onChange={(e) => setSpacecraftMassKg(Math.max(10, Number(e.target.value)))}
                  />
                </label>
                <label>
                  Isp (s)
                  <input
                    type="number"
                    className="text-input"
                    value={ispS}
                    onChange={(e) => setIspS(Math.max(20, Number(e.target.value)))}
                  />
                </label>
              </div>
            </div>

            <div className="control-group">
              <div className="control-label">
                <span>Collision Safety Thresholds</span>
              </div>
              <div className="conjunction-inputs">
                <label>
                  Hard-Body Radius (m)
                  <input
                    type="number"
                    className="text-input"
                    value={hardBodyRadiusM}
                    onChange={(e) => setHardBodyRadiusM(Math.max(2, Number(e.target.value)))}
                  />
                </label>
                <label>
                  Target Pc
                  <select value={pcTarget} onChange={(e) => setPcTarget(Number(e.target.value))}>
                    <option value={1e-4}>1.0e-4 (Standard)</option>
                    <option value={1e-5}>1.0e-5 (Crewed / Strict)</option>
                    <option value={1e-6}>1.0e-6 (Ultra-Safe)</option>
                  </select>
                </label>
              </div>
            </div>
          </section>

          {showCdmEditor && (
            <section className="user-input-bar">
              <textarea
                rows={10}
                className="text-input"
                style={{ width: '100%', resize: 'vertical' }}
                value={cdmText}
                onChange={(e) => setCdmText(e.target.value)}
              />
            </section>
          )}

          {planResult && (
            <>
              <section className="kpi-grid">
                <div className="kpi-card">
                  <div className="kpi-title">Foster 2D Collision Prob (Pc)</div>
                  <div className={`kpi-value ${planResult.maneuverRequired ? 'rose' : 'emerald'}`}>
                    {planResult.baseline.pc.toExponential(2)}
                  </div>
                  <div className="kpi-sub">
                    {planResult.maneuverRequired ? 'ALERT: Exceeds Target Pc' : 'SAFE: Below Target Pc'} (dM={planResult.baseline.mahalanobisSigma}σ)
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-title">Recommended Optimal Burn</div>
                  <div className="kpi-value cyan">{planResult.recommendedBurn.requiredDvMS} m/s</div>
                  <div className="kpi-sub">
                    {planResult.recommendedBurn.burnDirection} @ {planResult.recommendedBurn.leadHours}h pre-TCA
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-title">Propellant Mass (Tsiolkovsky)</div>
                  <div className="kpi-value emerald">{planResult.recommendedBurn.propellantKg} kg</div>
                  <div className="kpi-sub">
                    Saves {planResult.recommendedBurn.propellantSavingsVs1hPct}% vs 1h emergency burn
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-title">Post-Burn Miss &amp; Pc</div>
                  <div className="kpi-value emerald">{planResult.recommendedBurn.postBurnMissM} m</div>
                  <div className="kpi-sub">
                    Post-Burn Pc: {planResult.recommendedBurn.postBurnPc.toExponential(2)}
                  </div>
                </div>
              </section>

              <section className="main-grid">
                <div className="panel">
                  <div className="panel-header">
                    <div className="panel-title">CesiumJS 3D Encounter Geometry</div>
                    <span className="brand-sub">
                      {planResult.object1Name} vs {planResult.object2Name}
                    </span>
                  </div>
                  <GlobeErrorBoundary>
                    <OrbitGlobe
                      orbitTrack={cdmOrbitTrack}
                      satelliteName={planResult.object1Name}
                      baselineCorridorM={planResult.baseline.sigmaMajorM * 2.45}
                      mlCorridorM={planResult.baseline.sigmaMinorM * 2.45}
                      blackoutActive={planResult.maneuverRequired}
                      predictedRadialM={planResult.event.relPosRtnM[0]}
                      predictedInTrackM={planResult.event.relPosRtnM[1]}
                      predictedCrossTrackM={planResult.event.relPosRtnM[2]}
                      horizonHours={planResult.recommendedBurn.leadHours}
                    />
                  </GlobeErrorBoundary>
                </div>

                <div className="panel">
                  <div className="panel-header">
                    <div className="panel-title">2D Encounter B-Plane &amp; Δv Lead-Time Trade</div>
                    <span className="brand-sub">TCA: {planResult.tcaUtc}</span>
                  </div>

                  <BPlanePlot
                    foster={planResult.baseline}
                    hardBodyRadiusM={hardBodyRadiusM}
                    missDistanceM={planResult.missDistanceM}
                  />

                  <table>
                    <thead>
                      <tr>
                        <th>Lead Time</th>
                        <th>Δv (m/s)</th>
                        <th>Direction</th>
                        <th>Fuel (kg)</th>
                        <th>Post-Burn Pc</th>
                      </tr>
                    </thead>
                    <tbody>
                      {planResult.tradeCurve.map((row) => (
                        <tr key={row.leadHours}>
                          <td>{row.leadHours}h</td>
                          <td className="cyan">{row.requiredDvMS}</td>
                          <td>{row.burnDirection}</td>
                          <td className="emerald">{row.propellantKg}</td>
                          <td>{row.postBurnPc.toExponential(1)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </>
          )}
        </>
      ) : (
        <>
          {tleError && <div className="error-banner">{tleError}</div>}
          <section className="user-input-bar">
            <div className="input-row">
              <span className="control-label" style={{ minWidth: 155 }}>Live CelesTrak NORAD</span>
              <input
                type="text"
                className="text-input"
                value={customNoradInput}
                onChange={(e) => setCustomNoradInput(e.target.value)}
                placeholder="NORAD ID (e.g. 25544, 44804, 48274)"
              />
              <button className="action-btn primary" onClick={handleFetchCelesTrak} disabled={fetchingLive}>
                {fetchingLive ? 'Fetching...' : 'Fetch Live NORAD'}
              </button>
              <select
                value={selectedNorad}
                onChange={(e) => {
                  setCustomTleSpec(null)
                  setSelectedNorad(Number(e.target.value))
                }}
              >
                {satellites.map((s) => (
                  <option key={s.norad_id} value={s.norad_id}>
                    {s.name}
                  </option>
                ))}
              </select>
              <button
                className="action-btn emerald-btn"
                disabled={!driftData?.orbit_track?.length}
                onClick={() =>
                  driftData &&
                  exportGoogleEarthKml(
                    driftData.satellite.name,
                    driftData.orbit_track,
                    driftData.prediction.baseline_corridor_m,
                    driftData.prediction.ml_corridor_m,
                  )
                }
              >
                Export Google Earth (.kml)
              </button>
            </div>
            <div className="preset-row" style={{ alignItems: 'center' }}>
              <span className="control-label">Horizon: {horizonHours}h</span>
              {HORIZON_PRESETS.map((h) => (
                <button key={h} className={`preset-btn ${horizonHours === h ? 'active' : ''}`} onClick={() => setHorizonHours(h)}>
                  {h}h
                </button>
              ))}
              <button className={`toggle-btn ${blackoutActive ? 'active' : ''}`} onClick={() => setBlackoutActive((v) => !v)}>
                {blackoutActive ? '● Blackout ON' : '○ Blackout OFF'}
              </button>
              {BLACKOUT_DURATIONS.map((m) => (
                <button
                  key={m}
                  className={`preset-btn ${blackoutMinutes === m ? 'active' : ''}`}
                  onClick={() => setBlackoutMinutes(m)}
                  disabled={!blackoutActive}
                >
                  {m}m
                </button>
              ))}
            </div>
          </section>

          {driftData && (
            <section className="main-grid">
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-title">CesiumJS 3D Orbit ({driftData.satellite.name})</div>
                  <span className="brand-sub">ALT {driftData.satellite.alt_km} km • INC {driftData.satellite.inc_deg}°</span>
                </div>
                <GlobeErrorBoundary>
                  <OrbitGlobe
                    orbitTrack={driftData.orbit_track}
                    satelliteName={driftData.satellite.name}
                    baselineCorridorM={driftData.prediction.baseline_corridor_m}
                    mlCorridorM={driftData.prediction.ml_corridor_m}
                    blackoutActive={blackoutActive}
                    predictedRadialM={driftData.prediction.predicted_radial_m}
                    predictedInTrackM={driftData.prediction.predicted_in_track_m}
                    predictedCrossTrackM={driftData.prediction.predicted_cross_track_m}
                    horizonHours={horizonHours}
                  />
                </GlobeErrorBoundary>
              </div>
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-title">Propagation Corridor Curve</div>
                </div>
                <CorridorChart
                  curve={driftData.corridor_curve}
                  selectedHorizon={horizonHours}
                  blackoutActive={blackoutActive}
                  blackoutData={blackoutData}
                />
              </div>
            </section>
          )}
        </>
      )}
    </div>
  )
}
