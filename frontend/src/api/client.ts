import type {
  AnalysisOptions,
  BenchmarkResponse,
  CustomDatasetInspectResponse,
  DoseResponsePoint,
  FullAnalysisResponse,
  InterventionResponse,
  PresetItem,
  RecommendationResponse,
  RootCauseAttribution,
  StreamTickResponse,
  StructuralHealthSummary,
} from "../types/causal";

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      msg = body.detail || msg;
    } catch {
      // ignore non-json error
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export async function fetchPresets(): Promise<PresetItem[]> {
  return apiJson<PresetItem[]>("/api/presets");
}

export async function fetchBenchmarks(): Promise<BenchmarkResponse> {
  return apiJson<BenchmarkResponse>("/api/benchmarks");
}

export async function loadPreset(params: {
  preset_id: string;
  n_steps?: number;
  noise_level?: number;
  confounder_strength?: number;
  inject_regime_shift?: boolean;
  seed?: number;
  options?: AnalysisOptions;
}): Promise<FullAnalysisResponse> {
  return apiJson<FullAnalysisResponse>("/api/datasets/load-preset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export async function reanalyzeDataset(
  dataset_id: string,
  options: AnalysisOptions
): Promise<FullAnalysisResponse> {
  return apiJson<FullAnalysisResponse>(`/api/datasets/${encodeURIComponent(dataset_id)}/reanalyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(options),
  });
}

export async function fetchStateAtStep(
  dataset_id: string,
  step_index: number
): Promise<{
  dataset_id: string;
  step_index: number;
  timestamp: string;
  state: Record<string, number>;
  failure_prob: number;
  root_cause_attribution?: RootCauseAttribution[];
  sensitivity_curves?: Record<string, DoseResponsePoint[]>;
  structural_health?: StructuralHealthSummary | null;
}> {
  return apiJson(`/api/datasets/${encodeURIComponent(dataset_id)}/state/${step_index}`);
}

export async function simulateIntervention(params: {
  dataset_id: string;
  interventions: Record<string, number>;
  baseline_index?: number;
  horizon?: number;
}): Promise<InterventionResponse> {
  return apiJson<InterventionResponse>("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export async function recommendInterventions(params: {
  dataset_id: string;
  target_risk?: number;
  baseline_index?: number;
  locked_nodes?: string[];
}): Promise<RecommendationResponse> {
  return apiJson<RecommendationResponse>("/api/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export async function inspectUploadedFile(file: File): Promise<CustomDatasetInspectResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return apiJson<CustomDatasetInspectResponse>("/api/datasets/inspect-upload", {
    method: "POST",
    body: formData,
  });
}

export async function runCustomDataset(params: {
  upload_id: string;
  name: string;
  timestamp_col: string | null;
  target_col: string;
  feature_cols: string[];
  event_cols: string[];
  actionable_cols: string[];
  exogenous_cols: string[];
  options: AnalysisOptions;
}): Promise<FullAnalysisResponse> {
  return apiJson<FullAnalysisResponse>("/api/datasets/run-custom", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export async function advanceStreamTick(
  dataset_id: string,
  trigger_regime_shift = false
): Promise<StreamTickResponse> {
  return apiJson<StreamTickResponse>(
    `/api/stream/${encodeURIComponent(dataset_id)}/tick?batch_size=12&trigger_regime_shift=${trigger_regime_shift}`,
    { method: "POST" }
  );
}
