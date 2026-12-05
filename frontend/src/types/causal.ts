export type NodeKind = "exogenous" | "telemetry" | "event" | "symptom" | "target";

export interface NodeMetadata {
  id: string;
  label: string;
  unit: string;
  kind: NodeKind;
  actionable: boolean;
  min_val: number;
  max_val: number;
  baseline_mean: number;
  baseline_std: number;
  current_value: number;
  healthy_value: number;
  description: string;
  tier: number;
}

export interface CausalEdge {
  source: string;
  target: string;
  weight: number;
  raw_slope: number;
  p_value: number;
  lag: number;
  granger_f: number | null;
  partial_corr: number;
  raw_corr: number;
  confidence: number;
  ci_low: number;
  ci_high: number;
  method: string;
  explanation: string;
  is_direct_to_target: boolean;
}

export interface CorrelationEdge {
  source: string;
  target: string;
  corr: number;
  p_value: number;
  is_spurious: boolean;
}

export interface PrunedEdgeLog {
  source: string;
  target: string;
  raw_corr: number;
  partial_corr: number;
  p_value: number;
  conditioning_set: string[];
  reason: string;
  category: "spurious_confounder" | "indirect_mediated" | "reverse_causality" | "insignificant";
}

export interface StructuralEquation {
  node: string;
  parents: string[];
  intercept: number;
  coefficients: Record<string, number>;
  r2_score: number;
  residual_std: number;
  formula_str: string;
  nonlinear_r2: number | null;
}

export interface BaselineVsCausalItem {
  feature: string;
  label: string;
  actionable: boolean;
  naive_corr: number;
  ml_importance: number;
  causal_ate: number;
  max_mitigation_pts: number;
  is_causal_driver: boolean;
  trap_warning: string | null;
}

export interface PipelineStepTrace {
  step_number: number;
  id: string;
  title: string;
  plain_summary: string;
  math_detail: string;
  metrics: Record<string, any>;
  highlights: string[];
}

export interface EventRecord {
  timestamp: string;
  step_index: number;
  event_type: string;
  severity: "info" | "warning" | "critical";
  target_node: string | null;
  magnitude: number;
  description: string;
}

export interface GroundTruthMetrics {
  precision: number;
  recall: number;
  f1: number;
  shd: number;
  true_edges_found: string[];
  missed_edges: string[];
  extra_edges: string[];
}

export interface OracleVerification {
  scenario_id?: string;
  cases_tested: number;
  cases_succeeded: number;
  success_rate_pct: number;
  oracle_mean_baseline_prob: number;
  oracle_mean_post_prob: number;
  oracle_mean_trap_delta_pts: number;
  summary: string;
  single_case_baseline_prob?: number;
  single_case_post_prob?: number;
  single_case_drop_pts?: number;
}

export interface DatasetOverview {
  dataset_id: string;
  name: string;
  subtitle: string;
  kind: "simulation" | "benchmark" | "real" | "custom";
  rows: number;
  feature_count: number;
  event_count: number;
  missing_cells: number;
  missing_pct: number;
  imputation_summary: string;
  target_node: string;
  failure_rate: number;
  baseline_incident_index: number;
  current_failure_prob: number;
  ml_baseline_metrics: Record<string, number>;
  stationarity: Record<string, { adf_stat: number; p_value: number; is_stationary: boolean; note: string }>;
  ground_truth_eval: GroundTruthMetrics | null;
  oracle_verification?: OracleVerification | null;
}

export interface RootCauseAttribution {
  node_id: string;
  label: string;
  unit: string;
  kind: string;
  observed_value: number;
  healthy_value: number;
  blame_pts: number;
  share_pct: number;
  naive_corr: number;
  is_trap: boolean;
}

export interface DoseResponsePoint {
  x_val: number;
  risk_pct: number;
  delta_pts: number;
}

export interface StructuralDriftNode {
  node_id: string;
  label: string;
  unit: string;
  actual: number;
  expected: number;
  residual_std: number;
  z_score: number;
  status: "nominal" | "elevated" | "drift";
}

export interface StructuralHealthSummary {
  overall_status: "nominal" | "elevated" | "drift";
  max_z_score: number;
  summary: string;
  nodes: StructuralDriftNode[];
}

export interface NaiveMLKnockout {
  node_id: string;
  label: string;
  unit: string;
  current_value: number;
  naive_recommended_value: number;
  pct_change: number;
  naive_corr: number;
  naive_predicted_prob: number;
  actual_causal_prob: number;
  oracle_post_prob?: number | null;
  summary: string;
}

export interface FullAnalysisResponse {
  overview: DatasetOverview;
  nodes: NodeMetadata[];
  causal_edges: CausalEdge[];
  correlation_edges: CorrelationEdge[];
  pruned_edges: PrunedEdgeLog[];
  structural_equations: StructuralEquation[];
  baseline_vs_causal: BaselineVsCausalItem[];
  pipeline_trace: PipelineStepTrace[];
  telemetry_sample: Record<string, any>[];
  events: EventRecord[];
  incident_state: Record<string, number>;
  healthy_state: Record<string, number>;
  root_cause_attribution?: RootCauseAttribution[];
  sensitivity_curves?: Record<string, DoseResponsePoint[]>;
  structural_health?: StructuralHealthSummary | null;
}

export interface NodeInterventionDelta {
  node_id: string;
  label: string;
  unit: string;
  before: number;
  after: number;
  delta: number;
  pct_change: number;
  ci_low: number;
  ci_high: number;
  is_intervened: boolean;
  wave_depth: number;
}

export interface TrajectoryPoint {
  t: number;
  label: string;
  unmitigated_risk: number;
  counterfactual_risk: number;
  ci_low: number;
  ci_high: number;
}

export interface InterventionResponse {
  dataset_id: string;
  baseline_index: number;
  interventions: Record<string, number>;
  severed_edges: string[][];
  active_causal_paths: string[][];
  node_deltas: NodeInterventionDelta[];
  baseline_failure_prob: number;
  post_failure_prob: number;
  risk_reduction_abs: number;
  risk_reduction_rel_pct: number;
  ci_low: number;
  ci_high: number;
  trajectory: TrajectoryPoint[];
  narrative: string;
  oracle_baseline_prob?: number | null;
  oracle_post_failure_prob?: number | null;
}

export interface ActionChange {
  node_id: string;
  label: string;
  unit: string;
  current_value: number;
  recommended_value: number;
  delta: number;
  pct_change: number;
  cost_score: number;
}

export interface InterventionPlan {
  plan_name: string;
  strategy_tag: string;
  changes: ActionChange[];
  baseline_failure_prob: number;
  post_failure_prob: number;
  risk_reduction_abs: number;
  risk_reduction_rel_pct: number;
  ci_low: number;
  ci_high: number;
  total_effort_pct: number;
  explanation: string;
}

export interface TrapComparison {
  node_id: string;
  label: string;
  naive_corr: number;
  ml_importance: number;
  attempted_pct_change: number;
  predicted_risk_change_pts: number;
  why_ineffective: string;
}

export interface RecommendationResponse {
  dataset_id: string;
  baseline_index: number;
  target_risk: number;
  baseline_failure_prob: number;
  headline: string;
  primary_plan: InterventionPlan;
  pareto_alternatives: InterventionPlan[];
  ineffective_traps: TrapComparison[];
  optimization_trace: string[];
  oracle_verification?: OracleVerification | null;
  naive_ml_knockout?: NaiveMLKnockout | null;
}

export interface PresetItem {
  id: string;
  name: string;
  kind: "simulation" | "benchmark" | "real";
  badge: string;
  tagline: string;
  nodes: number;
  has_ground_truth: boolean;
}

export interface TierMetricStats {
  precision_mean: number;
  precision_std: number;
  recall_mean: number;
  recall_std: number;
  f1_mean: number;
  f1_std: number;
  shd_mean: number;
  shd_std: number;
}

export interface ScenarioBenchmark {
  name: string;
  with_tiers: TierMetricStats;
  without_tiers: TierMetricStats;
  oracle_validation: OracleVerification;
}

export interface BenchmarkResponse {
  seeds: number[];
  scenarios: Record<string, ScenarioBenchmark>;
  illustrative_trajectory_note?: string;
}

export interface AnalysisOptions {
  alpha: number;
  max_lag: number;
  use_nonlinear: boolean;
  n_bootstrap: number;
  respect_domain_tiers: boolean;
}

export interface CustomDatasetInspectResponse {
  upload_id: string;
  filename: string;
  rows: number;
  columns: {
    name: string;
    dtype: string;
    is_numeric: boolean;
    unique_count: number;
    missing_count: number;
    sample_values: (string | number | null)[];
  }[];
  preview_rows: Record<string, any>[];
  suggested_target: string | null;
  suggested_timestamp: string | null;
  suggested_events: string[];
}

export interface StreamTickResponse {
  dataset_id: string;
  tick_step: number;
  regime_shifted: boolean;
  new_points: Record<string, any>[];
  new_events: EventRecord[];
  updated_edges: CausalEdge[];
  emerging_edge_keys: string[];
  weakened_edge_keys: string[];
  latest_failure_prob: number;
  alert_message: string | null;
  structural_health?: StructuralHealthSummary | null;
}
