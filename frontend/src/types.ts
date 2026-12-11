export interface SatelliteInfo {
  norad_id: number
  name: string
  regime: string
  station_keeping?: boolean
  tle_source: string
  epoch_utc: string
  alt_km: number
  inc_deg: number
  ecc: number
  bstar: number
  mean_motion?: number
  recent_drift_24h_m?: number
  f107_flux?: number
  kp_index?: number
}

export interface OrbitPoint {
  t_hours: number
  lat_deg: number
  lon_deg: number
  alt_km: number
}

export interface CorridorPoint {
  horizon_hours: number
  predicted_radial_m: number
  predicted_in_track_m: number
  predicted_cross_track_m: number
  predicted_magnitude_m: number
  lstm_magnitude_m: number
  baseline_corridor_m: number
  ml_corridor_m: number
  corridor_shrinkage_pct: number
}

export interface ModelMetrics {
  radial_rmse_m: number
  in_track_rmse_m: number
  cross_track_rmse_m: number
  total_rmse_m: number
  radial_mae_m: number
  in_track_mae_m: number
  cross_track_mae_m: number
  total_mae_m: number
  corridor_95_m: number
  rmse_reduction_pct?: number
  corridor_shrinkage_pct?: number
}

export interface HorizonBenchmark {
  horizon_hours: number
  baseline_total_rmse_m: number
  xgb_total_rmse_m: number
  lstm_total_rmse_m: number
  xgb_rmse_reduction_pct: number
  lstm_rmse_reduction_pct: number
  baseline_corridor_95_m: number
  xgb_corridor_95_m: number
  corridor_shrinkage_pct: number
}

export interface ConjunctionAnalysis {
  miss_distance_m: number
  hard_body_radius_m: number
  ric_sigma_base_m: number[]
  ric_sigma_ml_m: number[]
  cov_volume_reduction_pct: number
  pc_baseline: number
  pc_ml: number
  pc_false_alarm_reduction_pct: number
}

export interface EvaluationSummary {
  train_samples: number
  val_samples: number
  test_samples: number
  models: {
    raw_sgp4: ModelMetrics
    xgboost: ModelMetrics
    pytorch_lstm: ModelMetrics
  }
  conjunction_analysis?: ConjunctionAnalysis
  conformal_calibration?: {
    target_coverage_pct: number
    conformal_delta_m: number
    empirical_coverage_95_pct: number
  }
  by_horizon: HorizonBenchmark[]
}

export interface PredictDriftResponse {
  satellite: SatelliteInfo
  horizon_hours: number
  prediction: {
    predicted_radial_m: number
    predicted_in_track_m: number
    predicted_cross_track_m: number
    predicted_magnitude_m: number
    lstm_magnitude_m: number
    lower_bound_m: number
    upper_bound_m: number
    baseline_corridor_m: number
    ml_corridor_m: number
    corridor_shrinkage_pct: number
  }
  corridor_curve: CorridorPoint[]
  orbit_track: OrbitPoint[]
  evaluation_summary: EvaluationSummary
}

export interface BlackoutTimelinePoint {
  t_minutes: number
  naive_drift_m: number
  ml_corrected_drift_m: number
  naive_corridor_m: number
  ml_corridor_m: number
}

export interface BlackoutSimResponse {
  norad_id: number
  satellite_name: string
  duration_minutes: number
  ml_predicted_bias_m: number
  summary: {
    final_naive_drift_m: number
    final_ml_drift_m: number
    rmse_naive_m: number
    rmse_ml_m: number
    rmse_reduction_pct: number
    final_naive_corridor_m: number
    final_ml_corridor_m: number
    corridor_shrinkage_pct: number
  }
  timeline: BlackoutTimelinePoint[]
}
