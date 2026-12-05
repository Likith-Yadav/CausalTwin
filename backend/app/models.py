from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class NodeMetadata(BaseModel):
    id: str
    label: str
    unit: str = ""
    kind: Literal["exogenous", "telemetry", "event", "symptom", "target"]
    actionable: bool = False
    min_val: float
    max_val: float
    baseline_mean: float
    baseline_std: float
    current_value: float
    healthy_value: float
    description: str = ""
    tier: int = 1


class CausalEdge(BaseModel):
    source: str
    target: str
    weight: float  # Standardized beta (-1..1+)
    raw_slope: float  # Structural coefficient in native units
    p_value: float
    lag: int = 0
    granger_f: Optional[float] = None
    partial_corr: float
    raw_corr: float
    confidence: float  # 0..1 bootstrap / statistical stability
    ci_low: float
    ci_high: float
    method: str
    explanation: str
    is_direct_to_target: bool = False


class CorrelationEdge(BaseModel):
    source: str
    target: str
    corr: float
    p_value: float
    is_spurious: bool


class PrunedEdgeLog(BaseModel):
    source: str
    target: str
    raw_corr: float
    partial_corr: float
    p_value: float
    conditioning_set: list[str]
    reason: str
    category: Literal[
        "spurious_confounder",
        "indirect_mediated",
        "reverse_causality",
        "insignificant",
    ]


class StructuralEquation(BaseModel):
    node: str
    parents: list[str]
    intercept: float
    coefficients: dict[str, float]
    r2_score: float
    residual_std: float
    formula_str: str
    nonlinear_r2: Optional[float] = None


class BaselineVsCausalItem(BaseModel):
    feature: str
    label: str
    actionable: bool
    naive_corr: float
    ml_importance: float
    causal_ate: float
    max_mitigation_pts: float
    is_causal_driver: bool
    trap_warning: Optional[str] = None


class RootCauseAttribution(BaseModel):
    node_id: str
    label: str
    unit: str = ""
    kind: str
    observed_value: float
    healthy_value: float
    blame_pts: float
    share_pct: float
    naive_corr: float = 0.0
    is_trap: bool = False


class DoseResponsePoint(BaseModel):
    x_val: float
    risk_pct: float
    delta_pts: float


class StructuralDriftNode(BaseModel):
    node_id: str
    label: str
    unit: str = ""
    actual: float
    expected: float
    residual_std: float
    z_score: float
    status: Literal["nominal", "elevated", "drift"]


class StructuralHealthSummary(BaseModel):
    overall_status: Literal["nominal", "elevated", "drift"]
    max_z_score: float
    summary: str
    nodes: list[StructuralDriftNode] = Field(default_factory=list)


class NaiveMLKnockout(BaseModel):
    node_id: str
    label: str
    unit: str = ""
    current_value: float
    naive_recommended_value: float
    pct_change: float
    naive_corr: float
    naive_predicted_prob: float
    actual_causal_prob: float
    oracle_post_prob: Optional[float] = None
    summary: str


class PipelineStepTrace(BaseModel):
    step_number: int
    id: str
    title: str
    plain_summary: str
    math_detail: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    highlights: list[str] = Field(default_factory=list)


class EventRecord(BaseModel):
    timestamp: str
    step_index: int
    event_type: str
    severity: Literal["info", "warning", "critical"]
    target_node: Optional[str] = None
    magnitude: float = 1.0
    description: str


class GroundTruthMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    shd: int
    true_edges_found: list[str]
    missed_edges: list[str]
    extra_edges: list[str]


class DatasetOverview(BaseModel):
    dataset_id: str
    name: str
    subtitle: str
    kind: Literal["simulation", "benchmark", "real", "custom"]
    rows: int
    feature_count: int
    event_count: int
    missing_cells: int
    missing_pct: float
    imputation_summary: str
    target_node: str
    failure_rate: float
    baseline_incident_index: int
    current_failure_prob: float
    ml_baseline_metrics: dict[str, float]
    stationarity: dict[str, dict[str, Any]]
    ground_truth_eval: Optional[GroundTruthMetrics] = None
    oracle_verification: Optional[dict[str, Any]] = None


class FullAnalysisResponse(BaseModel):
    overview: DatasetOverview
    nodes: list[NodeMetadata]
    causal_edges: list[CausalEdge]
    correlation_edges: list[CorrelationEdge]
    pruned_edges: list[PrunedEdgeLog]
    structural_equations: list[StructuralEquation]
    baseline_vs_causal: list[BaselineVsCausalItem]
    pipeline_trace: list[PipelineStepTrace]
    telemetry_sample: list[dict[str, Any]]
    events: list[EventRecord]
    incident_state: dict[str, float]
    healthy_state: dict[str, float]
    root_cause_attribution: list[RootCauseAttribution] = Field(default_factory=list)
    sensitivity_curves: dict[str, list[DoseResponsePoint]] = Field(default_factory=dict)
    structural_health: Optional[StructuralHealthSummary] = None


class ScenarioConfigRequest(BaseModel):
    scenario_id: Literal["cnc_turbine", "cloud_k8s", "ev_battery"]
    n_steps: int = Field(default=600, ge=200, le=2000)
    noise_level: float = Field(default=1.0, ge=0.2, le=2.5)
    confounder_strength: float = Field(default=1.0, ge=0.0, le=2.5)
    inject_regime_shift: bool = False
    seed: int = 42


class AnalysisOptions(BaseModel):
    alpha: float = Field(default=0.05, ge=0.001, le=0.2)
    max_lag: int = Field(default=2, ge=1, le=5)
    use_nonlinear: bool = True
    n_bootstrap: int = Field(default=25, ge=10, le=100)
    respect_domain_tiers: bool = True


class NodeInterventionDelta(BaseModel):
    node_id: str
    label: str
    unit: str
    before: float
    after: float
    delta: float
    pct_change: float
    ci_low: float
    ci_high: float
    is_intervened: bool
    wave_depth: int


class TrajectoryPoint(BaseModel):
    t: int
    label: str
    unmitigated_risk: float
    counterfactual_risk: float
    ci_low: float
    ci_high: float


class InterventionRequest(BaseModel):
    dataset_id: str
    interventions: dict[str, float]
    baseline_index: Optional[int] = None
    horizon: int = Field(default=24, ge=6, le=60)


class InterventionResponse(BaseModel):
    dataset_id: str
    baseline_index: int
    interventions: dict[str, float]
    severed_edges: list[list[str]]
    active_causal_paths: list[list[str]]
    node_deltas: list[NodeInterventionDelta]
    baseline_failure_prob: float
    post_failure_prob: float
    risk_reduction_abs: float
    risk_reduction_rel_pct: float
    ci_low: float
    ci_high: float
    trajectory: list[TrajectoryPoint]
    narrative: str
    oracle_baseline_prob: Optional[float] = None
    oracle_post_failure_prob: Optional[float] = None


class ActionChange(BaseModel):
    node_id: str
    label: str
    unit: str
    current_value: float
    recommended_value: float
    delta: float
    pct_change: float
    cost_score: float


class InterventionPlan(BaseModel):
    plan_name: str
    strategy_tag: str
    changes: list[ActionChange]
    baseline_failure_prob: float
    post_failure_prob: float
    risk_reduction_abs: float
    risk_reduction_rel_pct: float
    ci_low: float
    ci_high: float
    total_effort_pct: float
    explanation: str


class TrapComparison(BaseModel):
    node_id: str
    label: str
    naive_corr: float
    ml_importance: float
    attempted_pct_change: float
    predicted_risk_change_pts: float
    why_ineffective: str


class RecommendationRequest(BaseModel):
    dataset_id: str
    target_risk: float = Field(default=0.15, ge=0.02, le=0.5)
    baseline_index: Optional[int] = None
    locked_nodes: list[str] = Field(default_factory=list)
    custom_bounds: Optional[dict[str, list[float]]] = None


class RecommendationResponse(BaseModel):
    dataset_id: str
    baseline_index: int
    target_risk: float
    baseline_failure_prob: float
    headline: str
    primary_plan: InterventionPlan
    pareto_alternatives: list[InterventionPlan]
    ineffective_traps: list[TrapComparison]
    optimization_trace: list[str]
    oracle_verification: Optional[dict[str, Any]] = None
    naive_ml_knockout: Optional[NaiveMLKnockout] = None


class CustomDatasetInspectResponse(BaseModel):
    upload_id: str
    filename: str
    rows: int
    columns: list[dict[str, Any]]
    preview_rows: list[dict[str, Any]]
    suggested_target: Optional[str] = None
    suggested_timestamp: Optional[str] = None
    suggested_events: list[str] = Field(default_factory=list)


class CustomDatasetRunRequest(BaseModel):
    upload_id: str
    name: str = "Custom Uploaded System"
    timestamp_col: Optional[str] = None
    target_col: str
    feature_cols: list[str]
    event_cols: list[str] = Field(default_factory=list)
    actionable_cols: list[str] = Field(default_factory=list)
    exogenous_cols: list[str] = Field(default_factory=list)
    target_threshold: Optional[float] = None
    options: AnalysisOptions = Field(default_factory=AnalysisOptions)


class StreamTickResponse(BaseModel):
    dataset_id: str
    tick_step: int
    regime_shifted: bool
    new_points: list[dict[str, Any]]
    new_events: list[EventRecord]
    updated_edges: list[CausalEdge]
    emerging_edge_keys: list[str]
    weakened_edge_keys: list[str]
    latest_failure_prob: float
    alert_message: Optional[str] = None
    structural_health: Optional[StructuralHealthSummary] = None
