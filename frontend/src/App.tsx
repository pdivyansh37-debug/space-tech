import React, { useEffect, useRef, useState } from 'react'
import { CorridorChart } from './components/CorridorChart'
import { OrbitGlobe } from './components/OrbitGlobe'
import type { BlackoutSimResponse, EvaluationSummary, PredictDriftResponse, SatelliteInfo } from './types'
import {
  computeUserConjunctionPc,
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

class GlobeErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean }
> {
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
          3D CesiumJS Globe unavailable in this browser WebGL context — analytical corridor &amp; RMSE metrics remain active below.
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

function interpolatePrediction(base: PredictDriftResponse, horizonHours: number): PredictDriftResponse {
  const curve = base.corridor_curve
  if (!curve.length) return base
  const sorted = [...curve].sort((a, b) => a.horizon_hours - b.horizon_hours)
  let lo = sorted[0]
  let hi = sorted[sorted.length - 1]
  for (let i = 0; i < sorted.length - 1; i++) {
    if (horizonHours >= sorted[i].horizon_hours && horizonHours <= sorted[i + 1].horizon_hours) {
      lo = sorted[i]
      hi = sorted[i + 1]
      break
    }
  }
  const span = Math.max(hi.horizon_hours - lo.horizon_hours, 1e-6)
  const t = Math.max(0, Math.min(1, (horizonHours - lo.horizon_hours) / span))
  const lerp = (a: number, b: number) => Number((a + (b - a) * t).toFixed(2))
  const baseCorr = lerp(lo.baseline_corridor_m, hi.baseline_corridor_m)
  const mlCorr = lerp(lo.ml_corridor_m, hi.ml_corridor_m)

  return {
    ...base,
    horizon_hours: horizonHours,
    prediction: {
      ...base.prediction,
      predicted_radial_m: lerp(lo.predicted_radial_m, hi.predicted_radial_m),
      predicted_in_track_m: lerp(lo.predicted_in_track_m, hi.predicted_in_track_m),
      predicted_cross_track_m: lerp(lo.predicted_cross_track_m, hi.predicted_cross_track_m),
      predicted_magnitude_m: lerp(lo.predicted_magnitude_m, hi.predicted_magnitude_m),
      lstm_magnitude_m: lerp(lo.lstm_magnitude_m, hi.lstm_magnitude_m),
      baseline_corridor_m: baseCorr,
      ml_corridor_m: mlCorr,
      corridor_shrinkage_pct: Number((((baseCorr - mlCorr) / Math.max(baseCorr, 1)) * 100).toFixed(2)),
    },
  }
}

export default function App() {
  const [satellites, setSatellites] = useState<SatelliteInfo[]>([])
  const [selectedNorad, setSelectedNorad] = useState<number>(25544)
  const [horizonHours, setHorizonHours] = useState<number>(24)
  const [blackoutActive, setBlackoutActive] = useState<boolean>(false)
  const [blackoutMinutes, setBlackoutMinutes] = useState<number>(60)

  const [driftData, setDriftData] = useState<PredictDriftResponse | null>(null)
  const [blackoutData, setBlackoutData] = useState<BlackoutSimResponse | null>(null)
  const [staticMode, setStaticMode] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const snapshotRef = useRef<DemoSnapshot | null>(null)

  // Real user inputs: Live CelesTrak NORAD lookup, Custom TLE paste, & Conjunction Pc calculator
  const [customNoradInput, setCustomNoradInput] = useState<string>('44804')
  const [showTlePaste, setShowTlePaste] = useState<boolean>(false)
  const [tleInput1, setTleInput1] = useState<string>('')
  const [tleInput2, setTleInput2] = useState<string>('')
  const [customTleSpec, setCustomTleSpec] = useState<{ name: string; noradId: number; tle1: string; tle2: string; source: string } | null>(null)
  const [liveWeather, setLiveWeather] = useState<{ f107: number; kp: number; source: string }>({ f107: 152.0, kp: 2.33, source: 'fallback_nominal' })
  const [fetchingLive, setFetchingLive] = useState<boolean>(false)
  const [missDistanceM, setMissDistanceM] = useState<number>(480)
  const [hardBodyRadiusM, setHardBodyRadiusM] = useState<number>(20)

  const loadSnapshot = async (): Promise<DemoSnapshot> => {
    if (snapshotRef.current) return snapshotRef.current
    const resp = await fetch(`${import.meta.env.BASE_URL}demo-snapshot.json`)
    if (!resp.ok) throw new Error('Failed to load offline demo snapshot')
    const snap: DemoSnapshot = await resp.json()
    snapshotRef.current = snap
    return snap
  }

  useEffect(() => {
    const fallbackToSnapshot = async () => {
      try {
        const snap = await loadSnapshot()
        setSatellites(snap.satellites)
        if (snap.satellites.length) setSelectedNorad(snap.satellites[0].norad_id)
        setStaticMode(true)
        setError(null)
      } catch (err) {
        setError(`Unable to reach DriftShield API or demo snapshot: ${(err as Error).message}`)
      }
    }

    if (PREFER_STATIC) {
      void fallbackToSnapshot()
      void fetchLiveNoaaWeather().then(setLiveWeather)
      return
    }

    fetch(`${API_BASE}/satellites`)
      .then((r) => {
        if (!r.ok) throw new Error(`API ${r.status}`)
        return r.json()
      })
      .then((data) => {
        const list: SatelliteInfo[] = data.satellites || []
        setSatellites(list)
        if (list.length) setSelectedNorad(list[0].norad_id)
        setStaticMode(false)
        setError(null)
      })
      .catch(() => void fallbackToSnapshot())
  }, [])

  useEffect(() => {
    if (customTleSpec && driftData?.evaluation_summary) {
      try {
        const res = propagateTleClientSide(
          customTleSpec.name,
          customTleSpec.noradId,
          customTleSpec.tle1,
          customTleSpec.tle2,
          horizonHours,
          liveWeather.f107,
          liveWeather.kp,
          customTleSpec.source,
          driftData.evaluation_summary,
        )
        setDriftData(res)
        setError(null)
      } catch (err) {
        setError((err as Error).message)
      }
      return
    }
    if (!selectedNorad) return
    if (staticMode && snapshotRef.current) {
      const base = snapshotRef.current.predictions[String(selectedNorad)]
      if (base) setDriftData(interpolatePrediction(base, horizonHours))
      return
    }
    fetch(`${API_BASE}/predict-drift`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ norad_id: Number(selectedNorad), horizon_hours: Number(horizonHours) }),
    })
      .then((r) => {
        if (!r.ok) throw new Error(`Predict error ${r.status}`)
        return r.json()
      })
      .then((data: PredictDriftResponse) => {
        setDriftData(data)
        setError(null)
      })
      .catch(async () => {
        const snap = await loadSnapshot()
        const base = snap.predictions[String(selectedNorad)]
        if (base) {
          setStaticMode(true)
          setDriftData(interpolatePrediction(base, horizonHours))
        }
      })
  }, [selectedNorad, horizonHours, staticMode, customTleSpec, liveWeather])

  const handleFetchCelesTrak = async () => {
    const id = Number(customNoradInput.trim())
    if (!Number.isFinite(id) || id <= 0) {
      setError('Enter a valid NORAD catalog ID (e.g., 25544, 44804, 48274).')
      return
    }
    setFetchingLive(true)
    setError(null)
    try {
      const [tle, sw] = await Promise.all([fetchLiveCelesTrakTle(id), fetchLiveNoaaWeather()])
      setLiveWeather(sw)
      setCustomTleSpec({ name: tle.name, noradId: id, tle1: tle.tle1, tle2: tle.tle2, source: 'celestrak_live_browser' })
    } catch (err) {
      setError(`Live CelesTrak fetch failed: ${(err as Error).message}. You can paste a 2-line TLE directly below.`)
    } finally {
      setFetchingLive(false)
    }
  }

  const handlePropagateCustomTle = () => {
    if (!tleInput1.trim().startsWith('1 ') || !tleInput2.trim().startsWith('2 ')) {
      setError('Please paste valid Line 1 (starts with "1 ") and Line 2 (starts with "2 ") TLE strings.')
      return
    }
    const parsedId = Number(tleInput1.trim().slice(2, 7)) || 99999
    setCustomTleSpec({
      name: `CUSTOM-${parsedId}`,
      noradId: parsedId,
      tle1: tleInput1.trim(),
      tle2: tleInput2.trim(),
      source: 'user_custom_tle',
    })
    setShowTlePaste(false)
    setError(null)
  }

  useEffect(() => {
    if (!blackoutActive || !selectedNorad) return
    if (staticMode && snapshotRef.current) {
      const key = `${selectedNorad}_${blackoutMinutes}`
      if (snapshotRef.current.blackouts[key]) setBlackoutData(snapshotRef.current.blackouts[key])
      return
    }
    fetch(`${API_BASE}/blackout-sim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ norad_id: Number(selectedNorad), duration_minutes: Number(blackoutMinutes) }),
    })
      .then((r) => {
        if (!r.ok) throw new Error(`Blackout sim error ${r.status}`)
        return r.json()
      })
      .then((data: BlackoutSimResponse) => setBlackoutData(data))
      .catch(async () => {
        const snap = await loadSnapshot()
        const key = `${selectedNorad}_${blackoutMinutes}`
        if (snap.blackouts[key]) {
          setStaticMode(true)
          setBlackoutData(snap.blackouts[key])
        }
      })
  }, [blackoutActive, blackoutMinutes, selectedNorad, staticMode])

  const satInfo = driftData?.satellite || satellites.find((s) => s.norad_id === Number(selectedNorad))
  const pred = driftData?.prediction
  const models = driftData?.evaluation_summary?.models
  const byHorizon = driftData?.evaluation_summary?.by_horizon || []

  const activeBaseCorridor = blackoutActive && blackoutData ? blackoutData.summary.final_naive_corridor_m : pred?.baseline_corridor_m ?? 400
  const activeMlCorridor = blackoutActive && blackoutData ? blackoutData.summary.final_ml_corridor_m : pred?.ml_corridor_m ?? 160

  return (
    <div className="dashboard">
      <header className="header">
        <div className="brand">
          <div className="brand-dot" />
          <div>
            <h1>DRIFTSHIELD // ORBITAL EPHEMERIS CORRECTION</h1>
            <div className="brand-sub">SIH25176 &amp; SIH26168 • CesiumJS 3D Orbit + XGBoost &amp; PyTorch LSTM Corridor Shrinkage</div>
          </div>
        </div>
        <div className={`status-pill ${blackoutActive ? 'warn' : ''}`}>
          {blackoutActive
            ? `GNSS BLACKOUT SIM ACTIVE (${blackoutMinutes}m)`
            : staticMode
            ? 'STATIC DEMO SNAPSHOT (GITHUB PAGES)'
            : 'LIVE FASTAPI + ML CORRECTION'}
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}

      {/* Real User Input Bar: Live CelesTrak NORAD Lookup, Custom TLE, Google Earth KML */}
      <section className="user-input-bar">
        <div className="input-row">
          <span className="control-label" style={{ minWidth: 165 }}>Live Space Input (CelesTrak)</span>
          <input
            type="text"
            className="text-input"
            value={customNoradInput}
            onChange={(e) => setCustomNoradInput(e.target.value)}
            placeholder="NORAD ID (e.g. 44804 Cartosat-3, 48274 Tiangong)"
          />
          <button className="action-btn primary" onClick={handleFetchCelesTrak} disabled={fetchingLive}>
            {fetchingLive ? 'Fetching...' : 'Fetch Live NORAD'}
          </button>
          <button className="action-btn" onClick={() => setShowTlePaste((v) => !v)}>
            {showTlePaste ? 'Close TLE Input' : 'Paste Custom TLE'}
          </button>
          <button
            className="action-btn emerald-btn"
            disabled={!driftData?.orbit_track?.length}
            onClick={() =>
              driftData &&
              exportGoogleEarthKml(
                satInfo?.name || 'Spacecraft',
                driftData.orbit_track,
                activeBaseCorridor,
                activeMlCorridor,
              )
            }
          >
            Export Google Earth (.kml)
          </button>
        </div>

        {showTlePaste && (
          <div className="tle-paste-box">
            <input
              type="text"
              className="text-input"
              value={tleInput1}
              onChange={(e) => setTleInput1(e.target.value)}
              placeholder="1 25544U 98067A   ..."
            />
            <input
              type="text"
              className="text-input"
              value={tleInput2}
              onChange={(e) => setTleInput2(e.target.value)}
              placeholder="2 25544  51.6416 ..."
            />
            <button className="action-btn primary" onClick={handlePropagateCustomTle}>
              Propagate Custom TLE
            </button>
          </div>
        )}
      </section>

      <section className="controls-bar">
        <div className="control-group">
          <div className="control-label">
            <span>Tracked LEO Spacecraft</span>
            <span className="cyan">NORAD {selectedNorad}</span>
          </div>
          <select
            value={selectedNorad}
            onChange={(e) => {
              setCustomTleSpec(null)
              setSelectedNorad(Number(e.target.value))
            }}
          >
            {satellites.map((s) => (
              <option key={s.norad_id} value={s.norad_id}>
                {s.name} — {s.regime}
              </option>
            ))}
          </select>
          {satInfo && (
            <div className="telemetry-strip">
              <span className="telemetry-chip">ALT {satInfo.alt_km} km</span>
              <span className="telemetry-chip">INC {satInfo.inc_deg}°</span>
              <span className="telemetry-chip">B* {Number(satInfo.bstar).toExponential(2)}</span>
              <span className="telemetry-chip">F10.7 {satInfo.f107_flux ?? 152} | Kp {satInfo.kp_index ?? 2.3}</span>
              <span className="telemetry-chip">{satInfo.tle_source}</span>
            </div>
          )}
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Prediction Horizon</span>
            <span className="horizon-val">{horizonHours}h</span>
          </div>
          <div className="slider-row">
            <input
              type="range"
              min="6"
              max="72"
              step="1"
              value={horizonHours}
              onChange={(e) => setHorizonHours(Number(e.target.value))}
            />
          </div>
          <div className="preset-row">
            {HORIZON_PRESETS.map((h) => (
              <button
                key={h}
                className={`preset-btn ${horizonHours === h ? 'active' : ''}`}
                onClick={() => setHorizonHours(h)}
              >
                {h}h
              </button>
            ))}
          </div>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>GNSS / Ground Outage Mode</span>
          </div>
          <div className="blackout-row">
            <button
              className={`toggle-btn ${blackoutActive ? 'active' : ''}`}
              onClick={() => setBlackoutActive((v) => !v)}
            >
              {blackoutActive ? '● Blackout ON' : '○ Blackout OFF'}
            </button>
            <div className="preset-row">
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
          </div>
        </div>
      </section>

      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-title">{blackoutActive ? 'Naive Dead-Reckoning Drift' : 'Predicted SGP4 Drift (XGB / LSTM)'}</div>
          <div className="kpi-value amber">
            {blackoutActive && blackoutData
              ? `${blackoutData.summary.final_naive_drift_m.toFixed(1)} m`
              : pred
              ? `${pred.predicted_magnitude_m.toFixed(1)} m`
              : '—'}
          </div>
          <div className="kpi-sub">
            {blackoutActive
              ? `Outage RMSE: ${blackoutData?.summary.rmse_naive_m ?? '—'} m`
              : `LSTM: ${pred?.lstm_magnitude_m ?? '—'} m | R:${pred?.predicted_radial_m ?? '—'} I:${pred?.predicted_in_track_m ?? '—'}`}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-title">{blackoutActive ? 'ML-Assisted Outage Drift' : 'Raw SGP4 95% Corridor'}</div>
          <div className={`kpi-value ${blackoutActive ? 'emerald' : 'amber'}`}>
            {blackoutActive && blackoutData
              ? `${blackoutData.summary.final_ml_drift_m.toFixed(1)} m`
              : pred
              ? `±${pred.baseline_corridor_m.toFixed(1)} m`
              : '—'}
          </div>
          <div className="kpi-sub">
            {blackoutActive
              ? `ML RMSE: ${blackoutData?.summary.rmse_ml_m ?? '—'} m (-${blackoutData?.summary.rmse_reduction_pct ?? 0}%)`
              : 'Uncompensated SGP4 uncertainty'}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-title">DriftShield ML Corridor</div>
          <div className="kpi-value emerald">±{activeMlCorridor.toFixed(1)} m</div>
          <div className="kpi-sub">95% confidence envelope</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-title">Corridor &amp; Pc Shrinkage</div>
          <div className="kpi-value cyan">
            {blackoutActive && blackoutData
              ? `${blackoutData.summary.corridor_shrinkage_pct.toFixed(1)}%`
              : pred
              ? `${pred.corridor_shrinkage_pct.toFixed(1)}%`
              : '—'}
          </div>
          <div className="kpi-sub">
            {driftData?.evaluation_summary?.conjunction_analysis
              ? `3×3 Cov Vol: -${driftData.evaluation_summary.conjunction_analysis.cov_volume_reduction_pct}% | Pc Δ: -${driftData.evaluation_summary.conjunction_analysis.pc_false_alarm_reduction_pct}%`
              : `XGB Test RMSE: -${models?.xgboost.rmse_reduction_pct ?? '—'}%`}
          </div>
        </div>
      </section>

      <section className="main-grid">
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">CesiumJS 3D Orbit &amp; Uncertainty Corridor</div>
            <span className="brand-sub">{satInfo?.name ?? 'Spacecraft'}</span>
          </div>
          <GlobeErrorBoundary>
            <OrbitGlobe
              orbitTrack={driftData?.orbit_track || []}
              satelliteName={satInfo?.name || 'Spacecraft'}
              baselineCorridorM={activeBaseCorridor}
              mlCorridorM={activeMlCorridor}
              blackoutActive={blackoutActive}
              predictedRadialM={pred?.predicted_radial_m ?? 0}
              predictedInTrackM={pred?.predicted_in_track_m ?? 0}
              predictedCrossTrackM={pred?.predicted_cross_track_m ?? 0}
              horizonHours={horizonHours}
            />
          </GlobeErrorBoundary>
          <CorridorChart
            curve={driftData?.corridor_curve}
            selectedHorizon={horizonHours}
            blackoutActive={blackoutActive}
            blackoutData={blackoutData}
          />
        </div>

        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">Model Benchmark: Raw SGP4 vs. XGBoost vs. PyTorch LSTM</div>
            <span className="brand-sub">
              {driftData?.evaluation_summary?.conformal_calibration
                ? `Conformal 95% Coverage: ${driftData.evaluation_summary.conformal_calibration.empirical_coverage_95_pct}%`
                : 'Strict Chronological Test Split'}
            </span>
          </div>

          {models && (
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>R RMSE</th>
                  <th>I RMSE</th>
                  <th>C RMSE</th>
                  <th>Total RMSE</th>
                  <th>MAE</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Raw SGP4</td>
                  <td>{models.raw_sgp4.radial_rmse_m}m</td>
                  <td>{models.raw_sgp4.in_track_rmse_m}m</td>
                  <td>{models.raw_sgp4.cross_track_rmse_m}m</td>
                  <td className="amber">{models.raw_sgp4.total_rmse_m}m</td>
                  <td>{models.raw_sgp4.total_mae_m}m</td>
                </tr>
                <tr>
                  <td>XGBoost</td>
                  <td>{models.xgboost.radial_rmse_m}m</td>
                  <td>{models.xgboost.in_track_rmse_m}m</td>
                  <td>{models.xgboost.cross_track_rmse_m}m</td>
                  <td className="emerald">{models.xgboost.total_rmse_m}m</td>
                  <td>{models.xgboost.total_mae_m}m</td>
                </tr>
                <tr>
                  <td>PyTorch LSTM</td>
                  <td>{models.pytorch_lstm.radial_rmse_m}m</td>
                  <td>{models.pytorch_lstm.in_track_rmse_m}m</td>
                  <td>{models.pytorch_lstm.cross_track_rmse_m}m</td>
                  <td className="cyan">{models.pytorch_lstm.total_rmse_m}m</td>
                  <td>{models.pytorch_lstm.total_mae_m}m</td>
                </tr>
              </tbody>
            </table>
          )}

          {models && (
            <div className="ric-bars" style={{ marginTop: 6 }}>
              {[
                { label: 'Radial (R)', base: models.raw_sgp4.radial_rmse_m, ml: models.xgboost.radial_rmse_m },
                { label: 'In-Track (I)', base: models.raw_sgp4.in_track_rmse_m, ml: models.xgboost.in_track_rmse_m },
                { label: 'Cross-Track', base: models.raw_sgp4.cross_track_rmse_m, ml: models.xgboost.cross_track_rmse_m },
              ].map((item) => {
                const maxVal = Math.max(models.raw_sgp4.in_track_rmse_m, 1)
                return (
                  <div className="ric-bar-row" key={item.label}>
                    <span>{item.label}</span>
                    <div className="bar-track">
                      <div className="bar-fill-base" style={{ width: `${Math.max(4, (item.base / maxVal) * 100)}%` }} />
                      <div className="bar-fill-ml" style={{ width: `${Math.max(3, (item.ml / maxVal) * 100)}%` }} />
                    </div>
                    <span>
                      <span className="amber">{item.base}</span> / <span className="emerald">{item.ml}m</span>
                    </span>
                  </div>
                )
              })}
            </div>
          )}

          <div className="panel-header" style={{ marginTop: 8 }}>
            <div className="panel-title">Interactive Conjunction Burn Decision (User Input)</div>
            <span className="brand-sub">Threshold: Pc ≥ 1.0e-4</span>
          </div>

          <div className="conjunction-box">
            <div className="conjunction-inputs">
              <label>
                Miss Distance (m)
                <input
                  type="number"
                  className="text-input"
                  min={20}
                  max={10000}
                  value={missDistanceM}
                  onChange={(e) => setMissDistanceM(Math.max(20, Number(e.target.value)))}
                />
              </label>
              <label>
                Combined Radius (m)
                <input
                  type="number"
                  className="text-input"
                  min={2}
                  max={200}
                  value={hardBodyRadiusM}
                  onChange={(e) => setHardBodyRadiusM(Math.max(2, Number(e.target.value)))}
                />
              </label>
            </div>
            {(() => {
              const res = computeUserConjunctionPc(missDistanceM, hardBodyRadiusM, activeBaseCorridor, activeMlCorridor)
              return (
                <div className="conjunction-result">
                  <div>
                    Raw SGP4 Pc: <strong className="amber">{res.pcBase.toExponential(2)}</strong>{' '}
                    <span className={res.baseAlert ? 'rose' : 'emerald'}>
                      ({res.baseAlert ? 'ALERT: BURN' : 'SAFE'})
                    </span>
                  </div>
                  <div>
                    DriftShield ML Pc: <strong className="emerald">{res.pcMl.toExponential(2)}</strong>{' '}
                    <span className={res.mlAlert ? 'rose' : 'emerald'}>
                      ({res.mlAlert ? 'ALERT: BURN' : 'SAFE — NO BURN'})
                    </span>
                  </div>
                </div>
              )
            })()}
          </div>

          <div className="panel-header" style={{ marginTop: 8 }}>
            <div className="panel-title">RIC RMSE by Forecast Horizon</div>
          </div>

          <table>
            <thead>
              <tr>
                <th>Horizon</th>
                <th>Raw SGP4</th>
                <th>XGBoost</th>
                <th>LSTM</th>
                <th>Corridor Δ</th>
              </tr>
            </thead>
            <tbody>
              {byHorizon.map((row) => (
                <tr key={row.horizon_hours}>
                  <td>{row.horizon_hours}h</td>
                  <td className="amber">{row.baseline_total_rmse_m.toFixed(1)}m</td>
                  <td className="emerald">{row.xgb_total_rmse_m.toFixed(1)}m</td>
                  <td className="cyan">{row.lstm_total_rmse_m.toFixed(1)}m</td>
                  <td className="cyan">-{row.corridor_shrinkage_pct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
