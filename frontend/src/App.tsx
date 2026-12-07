import React, { useEffect, useState } from 'react'
import { CorridorChart } from './components/CorridorChart'
import { OrbitGlobe } from './components/OrbitGlobe'
import type { BlackoutSimResponse, PredictDriftResponse, SatelliteInfo } from './types'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000'
const HORIZON_PRESETS = [6, 12, 24, 48, 72]
const BLACKOUT_DURATIONS = [15, 60, 180, 360]

export default function App() {
  const [satellites, setSatellites] = useState<SatelliteInfo[]>([])
  const [selectedNorad, setSelectedNorad] = useState<number>(25544)
  const [horizonHours, setHorizonHours] = useState<number>(24)
  const [blackoutActive, setBlackoutActive] = useState<boolean>(false)
  const [blackoutMinutes, setBlackoutMinutes] = useState<number>(60)

  const [driftData, setDriftData] = useState<PredictDriftResponse | null>(null)
  const [blackoutData, setBlackoutData] = useState<BlackoutSimResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetch(`${API_BASE}/satellites`)
      .then((r) => {
        if (!r.ok) throw new Error(`API ${r.status}`)
        return r.json()
      })
      .then((data) => {
        const list: SatelliteInfo[] = data.satellites || []
        setSatellites(list)
        if (list.length) setSelectedNorad(list[0].norad_id)
        setError(null)
      })
      .catch((err: Error) => setError(`Unable to reach DriftShield API (${API_BASE}): ${err.message}`))
  }, [])

  useEffect(() => {
    if (!selectedNorad) return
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
      .catch((err: Error) => setError(err.message))
  }, [selectedNorad, horizonHours])

  useEffect(() => {
    if (!blackoutActive || !selectedNorad) return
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
      .catch((err: Error) => setError(err.message))
  }, [blackoutActive, blackoutMinutes, selectedNorad])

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
          {blackoutActive ? `GNSS BLACKOUT SIM ACTIVE (${blackoutMinutes}m)` : 'NOMINAL TRACKING + ML CORRECTION'}
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <section className="controls-bar">
        <div className="control-group">
          <div className="control-label">
            <span>Tracked LEO Spacecraft</span>
            <span className="cyan">NORAD {selectedNorad}</span>
          </div>
          <select value={selectedNorad} onChange={(e) => setSelectedNorad(Number(e.target.value))}>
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
          <div className="kpi-title">Corridor Shrinkage</div>
          <div className="kpi-value cyan">
            {blackoutActive && blackoutData
              ? `${blackoutData.summary.corridor_shrinkage_pct.toFixed(1)}%`
              : pred
              ? `${pred.corridor_shrinkage_pct.toFixed(1)}%`
              : '—'}
          </div>
          <div className="kpi-sub">
            XGB Test RMSE: -{models?.xgboost.rmse_reduction_pct ?? '—'}% | LSTM: -{models?.pytorch_lstm.rmse_reduction_pct ?? '—'}%
          </div>
        </div>
      </section>

      <section className="main-grid">
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">CesiumJS 3D Orbit &amp; Uncertainty Corridor</div>
            <span className="brand-sub">{satInfo?.name ?? 'Spacecraft'}</span>
          </div>
          <OrbitGlobe
            orbitTrack={driftData?.orbit_track || []}
            satelliteName={satInfo?.name || 'Spacecraft'}
            baselineCorridorM={activeBaseCorridor}
            mlCorridorM={activeMlCorridor}
            blackoutActive={blackoutActive}
          />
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
            <span className="brand-sub">Strict Chronological Test Split</span>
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
