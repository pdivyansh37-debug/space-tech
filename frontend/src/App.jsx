import React, { useEffect, useMemo, useState } from 'react'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000'
const HORIZON_PRESETS = [6, 12, 24, 48, 72]
const BLACKOUT_DURATIONS = [15, 60, 180]

function CorridorChart({ curve, selectedHorizon, blackoutActive, blackoutData }) {
  const [hoverIdx, setHoverIdx] = useState(null)

  const width = 680
  const height = 270
  const pad = { top: 20, right: 24, bottom: 36, left: 56 }
  const innerW = width - pad.left - pad.right
  const innerH = height - pad.top - pad.bottom

  const points = useMemo(() => {
    if (blackoutActive && blackoutData?.timeline?.length) {
      return blackoutData.timeline.map((pt) => ({
        x: pt.t_minutes,
        base: pt.naive_corridor_m,
        ml: pt.ml_corridor_m,
        centerBase: pt.naive_drift_m,
        centerMl: pt.ml_corrected_drift_m,
        label: `${pt.t_minutes}m`,
      }))
    }
    return (curve || []).map((pt) => ({
      x: pt.horizon_hours,
      base: pt.baseline_corridor_m,
      ml: pt.ml_corridor_m,
      centerBase: pt.predicted_magnitude_m,
      centerMl: pt.ml_corridor_m * 0.45,
      label: `${pt.horizon_hours}h`,
    }))
  }, [curve, blackoutActive, blackoutData])

  if (!points.length) {
    return <div className="chart-wrap">Loading trajectory corridor...</div>
  }

  const maxX = Math.max(...points.map((p) => p.x), 1)
  const minX = Math.min(...points.map((p) => p.x), 0)
  const maxY = Math.max(...points.map((p) => p.base), 10) * 1.15

  const xScale = (x) => pad.left + ((x - minX) / Math.max(maxX - minX, 1)) * innerW
  // Centerline at mid-height; corridors extend +- around centerline
  const midY = pad.top + innerH / 2
  const halfScale = (v) => (v / maxY) * (innerH / 2)

  const baseUpper = points.map((p) => `${xScale(p.x)},${midY - halfScale(p.base)}`).join(' ')
  const baseLower = [...points].reverse().map((p) => `${xScale(p.x)},${midY + halfScale(p.base)}`).join(' ')
  const mlUpper = points.map((p) => `${xScale(p.x)},${midY - halfScale(p.ml)}`).join(' ')
  const mlLower = [...points].reverse().map((p) => `${xScale(p.x)},${midY + halfScale(p.ml)}`).join(' ')

  const activePt = hoverIdx !== null && points[hoverIdx] ? points[hoverIdx] : points[points.length - 1]
  const selX = !blackoutActive ? xScale(selectedHorizon) : null

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {/* Horizontal grid */}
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

        {/* Baseline SGP4 Uncertainty Corridor */}
        <polygon points={`${baseUpper} ${baseLower}`} fill="rgba(245, 158, 11, 0.18)" stroke="rgba(245, 158, 11, 0.65)" strokeWidth="1.5" />

        {/* DriftShield ML-Corrected Uncertainty Corridor */}
        <polygon points={`${mlUpper} ${mlLower}`} fill="rgba(16, 185, 129, 0.28)" stroke="#10b981" strokeWidth="2" />

        {/* Nominal Reference Centerline */}
        <line x1={pad.left} x2={width - pad.right} y1={midY} y2={midY} stroke="#22d3ee" strokeWidth="1.5" strokeDasharray="5 3" />

        {/* Selected horizon marker */}
        {selX !== null && (
          <line x1={selX} x2={selX} y1={pad.top} y2={height - pad.bottom} stroke="#22d3ee" strokeWidth="1" strokeDasharray="3 3" />
        )}

        {/* Interactive hover targets */}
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

        {/* X-axis ticks */}
        {points.filter((_, i) => i === 0 || i === points.length - 1 || i % Math.max(1, Math.floor(points.length / 5)) === 0).map((p, idx) => (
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
          Baseline Corridor: <strong className="amber">±{activePt.base.toFixed(1)} m</strong>
        </span>
        <span>
          DriftShield Corridor: <strong className="emerald">±{activePt.ml.toFixed(1)} m</strong>
        </span>
      </div>
    </div>
  )
}

export default function App() {
  const [satellites, setSatellites] = useState([])
  const [selectedNorad, setSelectedNorad] = useState(25544)
  const [horizonHours, setHorizonHours] = useState(24)
  const [blackoutActive, setBlackoutActive] = useState(false)
  const [blackoutMinutes, setBlackoutMinutes] = useState(60)

  const [driftData, setDriftData] = useState(null)
  const [blackoutData, setBlackoutData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch(`${API_BASE}/satellites`)
      .then((r) => {
        if (!r.ok) throw new Error(`API ${r.status}`)
        return r.json()
      })
      .then((data) => {
        setSatellites(data.satellites || [])
        if (data.satellites?.length) {
          setSelectedNorad(data.satellites[0].norad_id)
        }
        setError(null)
      })
      .catch((err) => setError(`Unable to reach DriftShield API (${API_BASE}): ${err.message}`))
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
      .then((data) => {
        setDriftData(data)
        setError(null)
      })
      .catch((err) => setError(err.message))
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
      .then((data) => setBlackoutData(data))
      .catch((err) => setError(err.message))
  }, [blackoutActive, blackoutMinutes, selectedNorad])

  const satInfo = driftData?.satellite || satellites.find((s) => s.norad_id === Number(selectedNorad))
  const pred = driftData?.prediction
  const overall = driftData?.evaluation_metrics?.overall
  const byHorizon = driftData?.evaluation_metrics?.by_horizon || []

  const maxRicRmse = overall
    ? Math.max(overall.baseline_radial_rmse_m, overall.baseline_in_track_rmse_m, overall.baseline_cross_track_rmse_m, 1)
    : 1

  return (
    <div className="dashboard">
      <header className="header">
        <div className="brand">
          <div className="brand-dot" />
          <div>
            <h1>DRIFTSHIELD // ORBITAL EPHEMERIS CORRECTION</h1>
            <div className="brand-sub">SIH25176 &amp; SIH26168 • SGP4 + ML RIC Uncertainty Corridor Shrinkage</div>
          </div>
        </div>
        <div className={`status-pill ${blackoutActive ? 'warn' : ''}`}>
          {blackoutActive ? `GNSS BLACKOUT SIM ACTIVE (${blackoutMinutes}m)` : 'NOMINAL TRACKING + ML CORRECTION'}
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}

      {/* Controls Bar */}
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
              <span className="telemetry-chip">ALT {satInfo.altitude_km} km</span>
              <span className="telemetry-chip">INC {satInfo.inclination_deg}°</span>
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

      {/* KPI Strip */}
      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-title">
            {blackoutActive ? 'Naive Dead-Reckoning Drift' : 'Predicted 3D SGP4 Drift'}
          </div>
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
              : `R: ${pred?.predicted_radial_m ?? '—'} | I: ${pred?.predicted_in_track_m ?? '—'} | C: ${pred?.predicted_cross_track_m ?? '—'} m`}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-title">
            {blackoutActive ? 'ML-Assisted Outage Drift' : 'Baseline 95% Corridor'}
          </div>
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
              : 'Unassisted SGP4 uncertainty'}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-title">DriftShield ML Corridor</div>
          <div className="kpi-value emerald">
            {blackoutActive && blackoutData
              ? `±${blackoutData.summary.final_ml_corridor_m.toFixed(1)} m`
              : pred
              ? `±${pred.ml_corridor_m.toFixed(1)} m`
              : '—'}
          </div>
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
            Held-out Overall RMSE: -{overall?.rmse_reduction_pct ?? '—'}%
          </div>
        </div>
      </section>

      {/* Main Content: Trajectory Corridor + Side-by-Side RIC RMSE */}
      <section className="main-grid">
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              {blackoutActive
                ? `GNSS Blackout Trajectory Corridor (0–${blackoutMinutes} min)`
                : `Orbital Uncertainty Corridor Envelope (6h–72h)`}
            </div>
            <div className="legend">
              <div className="legend-item">
                <span className="swatch" style={{ background: '#f59e0b' }} />
                {blackoutActive ? 'Naive Dead-Reckoning' : 'Baseline SGP4'}
              </div>
              <div className="legend-item">
                <span className="swatch" style={{ background: '#10b981' }} />
                DriftShield ML
              </div>
            </div>
          </div>

          <CorridorChart
            curve={driftData?.corridor_curve}
            selectedHorizon={horizonHours}
            blackoutActive={blackoutActive}
            blackoutData={blackoutData}
          />
        </div>

        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">Side-by-Side RIC RMSE Comparison</div>
            <span className="brand-sub">Held-Out Future Epochs</span>
          </div>

          {overall && (
            <div className="ric-bars">
              {[
                { label: 'Radial (R)', base: overall.baseline_radial_rmse_m, ml: overall.ml_radial_rmse_m },
                { label: 'In-Track (I)', base: overall.baseline_in_track_rmse_m, ml: overall.ml_in_track_rmse_m },
                { label: 'Cross-Track', base: overall.baseline_cross_track_rmse_m, ml: overall.ml_cross_track_rmse_m },
              ].map((item) => (
                <div className="ric-bar-row" key={item.label}>
                  <span>{item.label}</span>
                  <div className="bar-track">
                    <div className="bar-fill-base" style={{ width: `${(item.base / maxRicRmse) * 100}%` }} />
                    <div className="bar-fill-ml" style={{ width: `${(item.ml / maxRicRmse) * 100}%` }} />
                  </div>
                  <span>
                    <span className="amber">{item.base}</span> / <span className="emerald">{item.ml}m</span>
                  </span>
                </div>
              ))}
            </div>
          )}

          <table>
            <thead>
              <tr>
                <th>Horizon</th>
                <th>Base RMSE</th>
                <th>ML RMSE</th>
                <th>RMSE Δ</th>
                <th>Corridor Δ</th>
              </tr>
            </thead>
            <tbody>
              {byHorizon.map((row) => (
                <tr key={row.horizon_hours}>
                  <td>{row.horizon_hours}h</td>
                  <td className="amber">{row.baseline_total_rmse_m.toFixed(1)} m</td>
                  <td className="emerald">{row.ml_total_rmse_m.toFixed(1)} m</td>
                  <td className="cyan">-{row.rmse_reduction_pct.toFixed(1)}%</td>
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
