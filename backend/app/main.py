from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.data.loader import build_custom_bundle, inspect_uploaded_file, load_real_ai4i2020
from app.data.scenarios import get_scenario
from app.engine.baseline_ml import compute_naive_ml_knockout
from app.engine.optimizer import recommend_minimal_interventions
from app.engine.oracle import oracle_simulate_do
from app.engine.pipeline import advance_stream_tick, get_session, run_full_pipeline
from app.engine.simulator import (
    compute_dose_response_curves,
    compute_incident_attribution,
    simulate_do_intervention,
)
from app.models import (
    AnalysisOptions,
    CustomDatasetInspectResponse,
    CustomDatasetRunRequest,
    FullAnalysisResponse,
    InterventionRequest,
    InterventionResponse,
    RecommendationRequest,
    RecommendationResponse,
    StreamTickResponse,
)

_fastapi_kwargs: dict[str, Any] = {
    "title": "CausalTwin AI Engine",
    "description": "Glass-Box Causal Digital Twin for Root-Cause Discovery, Do-Calculus Simulation & Minimal Intervention",
    "version": "1.0.0",
}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    _fastapi_kwargs["telemetry"] = {"tracing": False, "metrics": False, "logs": False}

app = FastAPI(**_fastapi_kwargs)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoadPresetRequest(BaseModel):
    preset_id: str = "cnc_turbine"
    n_steps: int = Field(default=600, ge=200, le=2000)
    noise_level: float = Field(default=1.0, ge=0.2, le=2.5)
    confounder_strength: float = Field(default=1.0, ge=0.0, le=2.5)
    inject_regime_shift: bool = False
    seed: int = 42
    options: AnalysisOptions = Field(default_factory=AnalysisOptions)


@app.get("/api/health")
@app.head("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "CausalTwin-v1"}


@app.get("/api/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    bench_path = Path(__file__).resolve().parent / "data" / "benchmarks.json"
    if bench_path.exists():
        data = json.loads(bench_path.read_text(encoding="utf-8"))
    else:
        data = {"seeds": [], "scenarios": {}}
    data["illustrative_trajectory_note"] = (
        "Risk-over-time horizon plots (t+0..t+24) render an illustrative exponential relaxation curve "
        "toward counterfactual equilibrium rather than learned multi-step autoregressive dynamics."
    )
    return data


@app.get("/api/presets")
def list_presets() -> list[dict[str, Any]]:
    return [
        {
            "id": "cnc_turbine",
            "name": "CNC Industrial Turbine Twin",
            "kind": "simulation",
            "badge": "Simulation Twin",
            "tagline": "Coolant valve clog events, thermal inertia & power/alarm correlation traps",
            "nodes": 9,
            "has_ground_truth": True,
        },
        {
            "id": "cloud_k8s",
            "name": "Cloud Kubernetes Cascade Twin",
            "kind": "simulation",
            "badge": "Simulation Twin",
            "tagline": "DB pool starvation, canary deploy memory leaks & log throughput traps",
            "nodes": 10,
            "has_ground_truth": True,
        },
        {
            "id": "ev_battery",
            "name": "EV Battery Thermal Twin",
            "kind": "simulation",
            "badge": "Simulation Twin",
            "tagline": "Fast-charge thermal stress, chiller cavitation & BMS ripple traps",
            "nodes": 8,
            "has_ground_truth": True,
        },
        {
            "id": "real_ai4i2020",
            "name": "UCI AI4I 2020 Public Benchmark",
            "kind": "benchmark",
            "badge": "Public Benchmark (10k rows)",
            "tagline": "Public synthetic predictive maintenance benchmark (Air/Process Temp, RPM, Torque, Tool Wear)",
            "nodes": 7,
            "has_ground_truth": False,
        },
    ]


@app.post("/api/datasets/load-preset", response_model=FullAnalysisResponse)
def load_preset(req: LoadPresetRequest) -> FullAnalysisResponse:
    try:
        if req.preset_id in {"real_ai4i2020", "ai4i2020_benchmark"}:
            bundle = load_real_ai4i2020()
        else:
            bundle = get_scenario(
                scenario_id=req.preset_id,
                n_steps=req.n_steps,
                noise_level=req.noise_level,
                confounder_strength=req.confounder_strength,
                inject_regime_shift=req.inject_regime_shift,
                seed=req.seed,
            )
        session = run_full_pipeline(bundle, req.options)
        return session.analysis
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/{dataset_id}/reanalyze", response_model=FullAnalysisResponse)
def reanalyze_dataset(dataset_id: str, options: AnalysisOptions) -> FullAnalysisResponse:
    try:
        prev = get_session(dataset_id)
        session = run_full_pipeline(prev.bundle, options)
        return session.analysis
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/state/{step_index}")
def get_state_at_step(dataset_id: str, step_index: int) -> dict[str, Any]:
    try:
        session = get_session(dataset_id)
        df = session.bundle.df
        idx = max(0, min(len(df) - 1, step_index))
        row = df.iloc[idx]
        state_vals = {c: float(row[c]) for c in session.scm.cols}
        prob = session.scm.predict_target_prob(state_vals)
        state_vals[session.bundle.target_node] = round(prob, 4)
        attribution = compute_incident_attribution(
            scm=session.scm,
            observed_state=state_vals,
            healthy_state=session.analysis.healthy_state,
            baseline_vs_causal=session.analysis.baseline_vs_causal,
        )
        curves = compute_dose_response_curves(
            scm=session.scm,
            observed_state=state_vals,
            n_points=15,
        )
        return {
            "dataset_id": dataset_id,
            "step_index": idx,
            "timestamp": str(row["timestamp"]),
            "state": state_vals,
            "failure_prob": round(prob, 4),
            "root_cause_attribution": [a.model_dump() for a in attribution],
            "sensitivity_curves": {k: [p.model_dump() for p in v] for k, v in curves.items()},
            "structural_health": session.scm.compute_structural_drift(state_vals).model_dump(),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/datasets/inspect-upload", response_model=CustomDatasetInspectResponse)
async def inspect_upload(file: UploadFile = File(...)) -> CustomDatasetInspectResponse:
    try:
        raw_bytes = await file.read()
        return inspect_uploaded_file(file.filename or "dataset.csv", raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse uploaded file: {exc}") from exc


@app.post("/api/datasets/run-custom", response_model=FullAnalysisResponse)
def run_custom_dataset(req: CustomDatasetRunRequest) -> FullAnalysisResponse:
    try:
        bundle = build_custom_bundle(req)
        session = run_full_pipeline(bundle, req.options)
        return session.analysis
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/simulate", response_model=InterventionResponse)
def simulate_intervention(req: InterventionRequest) -> InterventionResponse:
    try:
        session = get_session(req.dataset_id)
        df = session.bundle.df
        b_idx = (
            req.baseline_index
            if req.baseline_index is not None and 0 <= req.baseline_index < len(df)
            else session.analysis.overview.baseline_incident_index
        )
        row = df.iloc[b_idx]
        obs_state = {c: float(row[c]) for c in session.scm.cols}
        resp = simulate_do_intervention(
            dataset_id=req.dataset_id,
            scm=session.scm,
            causal_edges=session.analysis.causal_edges,
            observed_state=obs_state,
            interventions=req.interventions,
            baseline_index=b_idx,
            horizon=req.horizon,
        )
        sc_id = (session.bundle.scenario_config or {}).get("scenario_id")
        if sc_id in {"cnc_turbine", "cloud_k8s", "ev_battery"}:
            o_base, o_post = oracle_simulate_do(sc_id, obs_state, resp.interventions)
            resp.oracle_baseline_prob = o_base
            resp.oracle_post_failure_prob = o_post
        return resp
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/recommend", response_model=RecommendationResponse)
def recommend_interventions(req: RecommendationRequest) -> RecommendationResponse:
    try:
        session = get_session(req.dataset_id)
        df = session.bundle.df
        b_idx = (
            req.baseline_index
            if req.baseline_index is not None and 0 <= req.baseline_index < len(df)
            else session.analysis.overview.baseline_incident_index
        )
        row = df.iloc[b_idx]
        obs_state = {c: float(row[c]) for c in session.scm.cols}
        rec = recommend_minimal_interventions(
            dataset_id=req.dataset_id,
            scm=session.scm,
            observed_state=obs_state,
            baseline_vs_causal=session.analysis.baseline_vs_causal,
            baseline_index=b_idx,
            target_risk=req.target_risk,
            locked_nodes=req.locked_nodes,
            custom_bounds=req.custom_bounds,
        )
        sc_id = (session.bundle.scenario_config or {}).get("scenario_id")
        has_oracle = sc_id in {"cnc_turbine", "cloud_k8s", "ev_battery"}
        if has_oracle:
            plan_iv = {c.node_id: c.recommended_value for c in rec.primary_plan.changes}
            o_base, o_post = oracle_simulate_do(sc_id, obs_state, plan_iv)
            batch_ov = session.analysis.overview.oracle_verification or {}
            rec.oracle_verification = {
                **batch_ov,
                "single_case_baseline_prob": o_base,
                "single_case_post_prob": o_post,
                "single_case_drop_pts": round((o_base - o_post) * 100.0, 1),
            }
        rec.naive_ml_knockout = compute_naive_ml_knockout(
            df=df,
            target_col=session.bundle.target_node,
            scm=session.scm,
            observed_state=obs_state,
            baseline_vs_causal=session.analysis.baseline_vs_causal,
            baseline_prob=rec.baseline_failure_prob,
            target_risk=req.target_risk,
            oracle_eval_fn=(lambda o, iv: oracle_simulate_do(sc_id, o, iv)) if has_oracle else None,
        )
        return rec
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/stream/{dataset_id}/tick", response_model=StreamTickResponse)
def stream_tick(
    dataset_id: str,
    batch_size: int = Query(default=12, ge=4, le=40),
    trigger_regime_shift: bool = Query(default=False),
) -> StreamTickResponse:
    try:
        return advance_stream_tick(
            dataset_id=dataset_id,
            batch_size=batch_size,
            trigger_regime_shift=trigger_regime_shift,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Optionally serve built frontend + SPA route fallback when frontend/dist exists
_DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _DIST_DIR.exists():
    _ASSETS_DIR = _DIST_DIR / "assets"
    if _ASSETS_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> Any:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = _DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_DIST_DIR / "index.html"))
