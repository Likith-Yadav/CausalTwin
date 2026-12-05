from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

# Ensure backend directory is importable
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.data.loader import load_real_ai4i2020
from app.data.scenarios import get_scenario
from app.engine.optimizer import recommend_minimal_interventions
from app.engine.oracle import oracle_simulate_do
from app.engine.pipeline import advance_stream_tick, run_full_pipeline
from app.engine.simulator import simulate_do_intervention
from app.main import app


def test_cnc_turbine_separates_correlation_traps_from_causes():
    bundle = get_scenario("cnc_turbine", n_steps=600, noise_level=1.0, confounder_strength=1.2, seed=42)
    session = run_full_pipeline(bundle)
    analysis = session.analysis

    # Check Ground-Truth recovery accuracy
    gt = analysis.overview.ground_truth_eval
    assert gt is not None
    assert gt.precision >= 0.70, f"Low causal precision: {gt}"
    assert gt.recall >= 0.65, f"Low causal recall: {gt}"

    # Verify Oracle simulator batch validation succeeds
    ov = analysis.overview.oracle_verification
    assert ov is not None
    assert ov["cases_succeeded"] >= 8
    assert ov["oracle_mean_trap_delta_pts"] == 0.0

    # Verify Power_Draw & Alarm_Rate were identified as traps / non-causal
    by_feat = {b.feature: b for b in analysis.baseline_vs_causal}
    assert abs(by_feat["Power_Draw"].naive_corr) > 0.25
    assert abs(by_feat["Power_Draw"].causal_ate) < 0.02, f"Power_Draw should have ~0 ATE: {by_feat['Power_Draw']}"
    assert abs(by_feat["Alarm_Rate"].causal_ate) < 0.02, f"Alarm_Rate should have ~0 ATE: {by_feat['Alarm_Rate']}"

    # Verify true root drivers (Coolant_Flow, Spindle_Load) have strong causal ATE
    assert abs(by_feat["Coolant_Flow"].causal_ate) >= 0.04 or abs(by_feat["Spindle_Load"].causal_ate) >= 0.04

    # Verify Do-Calculus invariance on Power_Draw vs Coolant_Flow
    inc_idx = analysis.overview.baseline_incident_index
    row = bundle.df.iloc[inc_idx]
    obs = {c: float(row[c]) for c in session.scm.cols}

    sim_trap = simulate_do_intervention(
        "cnc_turbine", session.scm, analysis.causal_edges, obs, {"Power_Draw": 15.0}, inc_idx
    )
    assert abs(sim_trap.risk_reduction_abs) < 0.02

    sim_cool = simulate_do_intervention(
        "cnc_turbine", session.scm, analysis.causal_edges, obs, {"Coolant_Flow": 72.0}, inc_idx
    )
    assert sim_cool.risk_reduction_abs > 0.15, f"Expected major failure drop from Coolant_Flow: {sim_cool}"

    # Verify Minimal Intervention Recommender against true Oracle simulator
    rec = recommend_minimal_interventions(
        "cnc_turbine", session.scm, obs, analysis.baseline_vs_causal, inc_idx, target_risk=0.20
    )
    assert rec.primary_plan.post_failure_prob < rec.baseline_failure_prob
    assert len(rec.ineffective_traps) >= 1
    plan_iv = {c.node_id: c.recommended_value for c in rec.primary_plan.changes}
    o_base, o_post = oracle_simulate_do("cnc_turbine", obs, plan_iv)
    assert o_post < o_base - 0.50


def test_cloud_k8s_and_ev_battery_pipelines():
    for scen in ["cloud_k8s", "ev_battery"]:
        bundle = get_scenario(scen, n_steps=500, seed=7)
        session = run_full_pipeline(bundle)
        gt = session.analysis.overview.ground_truth_eval
        assert gt is not None and gt.f1 >= 0.65, f"{scen} F1 too low: {gt}"
        assert len(session.analysis.pipeline_trace) == 6


def test_ai4i2020_benchmark_dataset_runs_cleanly():
    bundle = load_real_ai4i2020()
    session = run_full_pipeline(bundle)
    analysis = session.analysis
    assert analysis.overview.rows == 10000
    assert analysis.overview.kind == "benchmark"
    assert len(analysis.causal_edges) >= 4
    assert analysis.overview.ml_baseline_metrics["roc_auc"] > 0.80

    inc_idx = analysis.overview.baseline_incident_index
    obs = {c: float(bundle.df.iloc[inc_idx][c]) for c in session.scm.cols}
    rec = recommend_minimal_interventions(
        "real_ai4i2020", session.scm, obs, analysis.baseline_vs_causal, inc_idx, target_risk=0.25
    )
    assert rec.primary_plan.post_failure_prob <= rec.baseline_failure_prob


def test_live_streaming_and_regime_shift():
    bundle = get_scenario("cnc_turbine", n_steps=400, seed=99)
    session = run_full_pipeline(bundle)
    prev_rows = session.analysis.overview.rows
    tick = advance_stream_tick("cnc_turbine", batch_size=10, trigger_regime_shift=True)
    assert tick.regime_shifted is True
    assert len(tick.new_points) == 10
    assert len(tick.new_events) >= 1
    assert tick.structural_health is not None
    assert tick.structural_health.max_z_score >= 2.0
    assert session.analysis.overview.rows == prev_rows + 10


def test_fastapi_endpoints_and_custom_csv_upload():
    client = TestClient(app)

    r = client.get("/api/health")
    assert r.status_code == 200
    assert client.head("/api/health").status_code == 200

    r_bench = client.get("/api/benchmarks")
    assert r_bench.status_code == 200
    assert "cnc_turbine" in r_bench.json()["scenarios"]

    r_load = client.post("/api/datasets/load-preset", json={"preset_id": "cnc_turbine", "n_steps": 400})
    assert r_load.status_code == 200
    data = r_load.json()
    assert data["overview"]["dataset_id"] == "cnc_turbine"
    attrs = {a["node_id"]: a for a in data["root_cause_attribution"]}
    assert attrs["Power_Draw"]["blame_pts"] == 0.0 and attrs["Power_Draw"]["is_trap"] is True
    assert any(not a["is_trap"] and a["blame_pts"] > 5.0 for a in data["root_cause_attribution"])
    curves = data["sensitivity_curves"]
    assert "Spindle_Load" in curves and "Power_Draw" in curves
    p_risks = [pt["risk_pct"] for pt in curves["Power_Draw"]]
    s_risks = [pt["risk_pct"] for pt in curves["Spindle_Load"]]
    assert (max(p_risks) - min(p_risks)) < 1.0
    assert (max(s_risks) - min(s_risks)) > 20.0
    assert data["structural_health"] is not None
    assert len(data["structural_health"]["nodes"]) >= 1

    r_sim = client.post(
        "/api/simulate",
        json={"dataset_id": "cnc_turbine", "interventions": {"Coolant_Flow": 68.0}, "horizon": 16},
    )
    assert r_sim.status_code == 200
    sim_json = r_sim.json()
    assert len(sim_json["trajectory"]) == 17
    assert sim_json["oracle_post_failure_prob"] is not None

    r_rec = client.post(
        "/api/recommend",
        json={"dataset_id": "cnc_turbine", "target_risk": 0.2},
    )
    assert r_rec.status_code == 200
    rec_json = r_rec.json()
    assert "predicted to reduce failure probability" in rec_json["headline"]
    assert rec_json["oracle_verification"] is not None
    ko = rec_json["naive_ml_knockout"]
    assert ko is not None
    assert ko["node_id"] in {"Power_Draw", "Alarm_Rate"}
    assert ko["naive_predicted_prob"] < 0.45
    assert ko["actual_causal_prob"] >= 0.85
    assert ko["oracle_post_prob"] is not None and ko["oracle_post_prob"] >= 0.85

    # Custom CSV upload flow
    csv_lines = ["timestamp,sensor_a,sensor_b,event_flag,fail"]
    for i in range(120):
        ev = "SPIKE" if i in (20, 50, 75, 100) else "NONE"
        a = 10.0 + (i % 15) * 1.1 + (9.0 if ev == "SPIKE" else 0.0)
        b = 1.4 * a + ((i * 7) % 11) * 1.2
        fail = 1 if (0.8 * a + 0.9 * b) > 48.0 else 0
        csv_lines.append(f"2026-12-01T00:{i%60:02d}:00,{a:.2f},{b:.2f},{ev},{fail}")
    csv_bytes = "\n".join(csv_lines).encode("utf-8")

    r_insp = client.post(
        "/api/datasets/inspect-upload",
        files={"file": ("custom_test.csv", csv_bytes, "text/csv")},
    )
    assert r_insp.status_code == 200
    up_id = r_insp.json()["upload_id"]

    r_run = client.post(
        "/api/datasets/run-custom",
        json={
            "upload_id": up_id,
            "name": "Custom Unit Test System",
            "timestamp_col": "timestamp",
            "target_col": "fail",
            "feature_cols": ["sensor_a", "sensor_b"],
            "event_cols": ["event_flag"],
            "actionable_cols": ["sensor_a"],
        },
    )
    assert r_run.status_code == 200
    custom_res = r_run.json()
    assert custom_res["overview"]["kind"] == "custom"
    assert len(custom_res["causal_edges"]) >= 2
