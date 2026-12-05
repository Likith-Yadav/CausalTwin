from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from app.data.loader import check_stationarity, preprocess_telemetry_and_events
from app.data.scenarios import TwinDatasetBundle
from app.engine.baseline_ml import compute_naive_baseline
from app.engine.causal_discovery import discover_causal_graph
from app.engine.oracle import evaluate_oracle_fix_rate
from app.engine.scm import StructuralCausalModel
from app.engine.simulator import compute_dose_response_curves, compute_incident_attribution
from app.models import (
    AnalysisOptions,
    BaselineVsCausalItem,
    CausalEdge,
    CorrelationEdge,
    DatasetOverview,
    EventRecord,
    FullAnalysisResponse,
    GroundTruthMetrics,
    PipelineStepTrace,
    StreamTickResponse,
)


@dataclass
class TwinSessionState:
    bundle: TwinDatasetBundle
    options: AnalysisOptions
    scm: StructuralCausalModel
    analysis: FullAnalysisResponse
    tick_counter: int = 0


_SESSION_STORE: dict[str, TwinSessionState] = {}


def get_session(dataset_id: str) -> TwinSessionState:
    if dataset_id not in _SESSION_STORE:
        raise KeyError(f"Dataset session '{dataset_id}' not initialized.")
    return _SESSION_STORE[dataset_id]


def _evaluate_against_ground_truth(
    discovered_edges: list[CausalEdge],
    ground_truth_edges: list[tuple[str, str]] | None,
) -> GroundTruthMetrics | None:
    if not ground_truth_edges:
        return None
    disc_set = {(e.source, e.target) for e in discovered_edges}
    gt_set = set(ground_truth_edges)
    tp = disc_set & gt_set
    fp = disc_set - gt_set
    fn = gt_set - disc_set

    prec = len(tp) / max(1, len(disc_set))
    rec = len(tp) / max(1, len(gt_set))
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    shd = len(fp) + len(fn)

    return GroundTruthMetrics(
        precision=round(prec, 3),
        recall=round(rec, 3),
        f1=round(f1, 3),
        shd=int(shd),
        true_edges_found=sorted([f"{u} → {v}" for u, v in tp]),
        missed_edges=sorted([f"{u} → {v}" for u, v in fn]),
        extra_edges=sorted([f"{u} → {v}" for u, v in fp]),
    )


def run_full_pipeline(
    bundle: TwinDatasetBundle,
    options: AnalysisOptions | None = None,
) -> TwinSessionState:
    """
    Execute the end-to-end Glass-Box CausalTwin pipeline and cache session state.
    """
    opts = options or AnalysisOptions()
    feature_cols = [c for c in bundle.node_meta.keys() if c != bundle.target_node and c in bundle.df.columns]
    target_node = bundle.target_node

    # 1. Preprocess & audit missingness
    df_clean, miss_cells, miss_pct, imp_summary = preprocess_telemetry_and_events(
        bundle.df, feature_cols, target_node
    )
    bundle.df = df_clean

    # 2. Stationarity audit (ADF)
    stationarity = check_stationarity(df_clean, feature_cols)
    stationary_cnt = sum(1 for v in stationarity.values() if v.get("is_stationary"))

    # 3. Naive Correlation & Traditional ML Baseline
    baseline = compute_naive_baseline(df_clean, feature_cols, target_node)

    # 4. Hybrid Temporal Granger + PC Conditional Independence Discovery
    disc = discover_causal_graph(
        df=df_clean,
        node_meta=bundle.node_meta,
        target_node=target_node,
        alpha=opts.alpha,
        max_lag=opts.max_lag,
        use_nonlinear=opts.use_nonlinear,
        respect_domain_tiers=opts.respect_domain_tiers,
        n_bootstrap=opts.n_bootstrap,
    )

    causal_edges: list[CausalEdge] = disc["causal_edges"]
    causal_pairs = {(e.source, e.target) for e in causal_edges} | {(e.target, e.source) for e in causal_edges}

    corr_edges: list[CorrelationEdge] = []
    for ce in baseline["corr_edges"]:
        is_spur = (ce.source, ce.target) not in causal_pairs
        corr_edges.append(
            CorrelationEdge(
                source=ce.source,
                target=ce.target,
                corr=ce.corr,
                p_value=ce.p_value,
                is_spurious=is_spur,
            )
        )

    # 5. Structural Causal Model (SCM) + Backdoor ATE
    scm = StructuralCausalModel(
        df=df_clean,
        node_meta=bundle.node_meta,
        dag=disc["dag"],
        cols=disc["cols"],
        target_node=target_node,
        use_nonlinear=opts.use_nonlinear,
        n_bootstrap=opts.n_bootstrap,
    )

    t_idx = scm.idx_map[target_node]
    ancestors = {scm.cols[i] for i in nx.ancestors(scm.dag, t_idx)}

    baseline_vs_causal: list[BaselineVsCausalItem] = []
    for col in feature_cols:
        meta = bundle.node_meta[col]
        naive_corr = float(baseline["corr_with_target"].get(col, 0.0))
        ml_imp = float(baseline["ml_importance"].get(col, 0.0))
        is_driver = col in ancestors
        ate, max_pts = scm.compute_population_ate(col) if is_driver else (0.0, 0.0)

        trap_warn = None
        if meta.kind == "symptom" or (meta.actionable and abs(naive_corr) >= 0.20 and abs(ate) < 0.025):
            trap_warn = (
                f"Correlation Trap: {meta.label} has correlation r={naive_corr:+.2f} with failure, "
                f"yet Pearl do-calculus reveals causal ATE={ate:+.3f} (non-actionable symptom/confounded proxy)."
            )

        baseline_vs_causal.append(
            BaselineVsCausalItem(
                feature=col,
                label=meta.label,
                actionable=meta.actionable,
                naive_corr=naive_corr,
                ml_importance=ml_imp,
                causal_ate=ate,
                max_mitigation_pts=max_pts,
                is_causal_driver=is_driver and abs(ate) >= 0.01,
                trap_warning=trap_warn,
            )
        )

    baseline_vs_causal.sort(key=lambda x: (-abs(x.causal_ate), -abs(x.naive_corr)))

    # Identify baseline incident snapshot (high-risk state to demonstrate mitigation)
    cfg_inc = (bundle.scenario_config or {}).get("baseline_incident_index")
    if cfg_inc is not None and 0 <= int(cfg_inc) < len(df_clean):
        inc_idx = int(cfg_inc)
    else:
        fail_rows = df_clean.index[df_clean[target_node] == 1].tolist()
        inc_idx = int(fail_rows[-1]) if fail_rows else len(df_clean) - 1

    incident_row = df_clean.iloc[inc_idx]
    incident_state = {c: float(incident_row[c]) for c in disc["cols"]}
    current_fail_prob = scm.predict_target_prob(incident_state)
    incident_state[target_node] = round(current_fail_prob, 4)

    # Refresh node_meta current_value from actual incident snapshot
    for col in disc["cols"]:
        if col in bundle.node_meta:
            bundle.node_meta[col].current_value = (
                round(current_fail_prob, 4) if col == target_node else round(float(incident_state[col]), 3)
            )

    healthy_df = df_clean[df_clean[target_node] == 0]
    if healthy_df.empty:
        healthy_df = df_clean
    healthy_state = {
        c: (0.02 if c == target_node else round(float(healthy_df[c].median()), 3))
        for c in disc["cols"]
    }

    # Build lightweight telemetry sample (~220 points) with modeled risk trace
    n_total = len(df_clean)
    stride = max(1, n_total // 220)
    sample_indices = sorted(set(list(range(0, n_total, stride)) + [inc_idx]))
    telemetry_sample: list[dict[str, Any]] = []
    for idx in sample_indices:
        row = df_clean.iloc[idx]
        state_i = {c: float(row[c]) for c in disc["cols"]}
        p_risk = scm.predict_target_prob(state_i)
        rec = {"step_index": int(idx), "timestamp": str(row["timestamp"]), "Failure_Risk_Pct": round(p_risk * 100.0, 2)}
        for col in disc["cols"]:
            rec[col] = round(float(row[col]), 3)
        telemetry_sample.append(rec)

    gt_eval = _evaluate_against_ground_truth(causal_edges, bundle.ground_truth_edges)
    oracle_eval = None
    if bundle.kind == "simulation" and (bundle.scenario_config or {}).get("scenario_id"):
        oracle_eval = evaluate_oracle_fix_rate(
            bundle=bundle,
            scm=scm,
            baseline_vs_causal=baseline_vs_causal,
            target_risk=0.20,
            max_cases=10,
        )

    # 6. Construct Glass-Box White-Box Execution Trace
    spurious_cnt = len([p for p in disc["pruned_edges"] if p.category == "spurious_confounder"])
    mediated_cnt = len([p for p in disc["pruned_edges"] if p.category == "indirect_mediated"])
    top_trap = next((b for b in baseline_vs_causal if b.trap_warning), None)
    top_driver = next((b for b in baseline_vs_causal if b.is_causal_driver and b.actionable), None)

    pipeline_trace = [
        PipelineStepTrace(
            step_number=1,
            id="ingestion",
            title="Heterogeneous Telemetry & Event Alignment",
            plain_summary=(
                f"Ingested {n_total:,} sequential observations across {len(feature_cols)} signals and "
                f"{len(bundle.events)} discrete system events. Asynchronous events were converted into aligned "
                f"causal hazard decay series so mechanical/software shocks join continuous sensors in one unified matrix."
            ),
            math_detail="Event_k(t) = max_{t_e <= t} mag(e) * exp(-(t - t_e) / tau_decay); linear + median missingness imputation.",
            metrics={
                "rows": n_total,
                "features": len(feature_cols),
                "events": len(bundle.events),
                "missing_cells": miss_cells,
            },
            highlights=[imp_summary],
        ),
        PipelineStepTrace(
            step_number=2,
            id="stationarity",
            title="Stationarity & Distribution Audit",
            plain_summary=(
                f"Ran Augmented Dickey-Fuller (ADF) unit-root tests on every numeric channel ({stationary_cnt}/{len(feature_cols)} stationary at p<0.05) "
                f"and standardized features for scale-invariant partial correlation & temporal Granger screening."
            ),
            math_detail="ADF: Delta y_t = alpha + gamma * y_{t-1} + sum beta_j * Delta y_{t-j} + eps_t; z_i = (x_i - mu_i) / sigma_i.",
            metrics={"stationary_channels": stationary_cnt, "total_channels": len(feature_cols)},
            highlights=[
                f"{k}: p={v['p_value']} ({'Stationary' if v['is_stationary'] else 'Trend/Non-stationary'})"
                for k, v in list(stationarity.items())[:5]
            ],
        ),
        PipelineStepTrace(
            step_number=3,
            id="baseline_ml",
            title="Naive Correlation & Traditional ML Baseline",
            plain_summary=(
                f"Trained a chronological split RandomForest + LogisticRegression failure classifier (Test ROC-AUC = {baseline['ml_metrics']['roc_auc']:.3f}). "
                f"Crucially, traditional ML & Pearson correlation cannot separate true root causes from downstream symptoms or shared confounders."
            ),
            math_detail="Split 75%/25% BEFORE StandardScaler fit; Permutation Importance = drop in test ROC-AUC under column shuffle.",
            metrics=baseline["ml_metrics"],
            highlights=(
                [top_trap.trap_warning] if top_trap else ["Evaluated feature correlations vs. permutation importances."]
            ),
        ),
        PipelineStepTrace(
            step_number=4,
            id="causal_discovery",
            title="Granger + PC Conditional Independence Discovery",
            plain_summary=(
                f"Combined lagged Granger F-tests (max_lag={opts.max_lag}) with PC partial-correlation conditioning "
                f"(alpha={opts.alpha}, min |r|={disc['min_r_thresh']}) and DirectLiNGAM residual asymmetry. "
                f"Pruned {spurious_cnt} confounded correlation traps and {mediated_cnt} indirect shortcuts into a {len(causal_edges)}-edge DAG."
            ),
            math_detail="Fisher Z: z = 0.5 * ln((1+|r_{XY|S}|)/(1-|r_{XY|S}|)) * sqrt(N - |S| - 3); DAG guaranteed via cycle checks.",
            metrics={
                "discovered_edges": len(causal_edges),
                "spurious_pruned": spurious_cnt,
                "mediated_pruned": mediated_cnt,
                "granger_links": len(disc["granger_stats"]),
            },
            highlights=[p.reason for p in disc["pruned_edges"][:3]] or ["No spurious correlation edges exceeded pruning threshold."],
        ),
        PipelineStepTrace(
            step_number=5,
            id="scm_ate",
            title="Structural Causal Model & Backdoor ATE",
            plain_summary=(
                f"Fitted structural equations X_v = f_v(Pa(v)) + eps_v for every node plus a calibrated failure risk head "
                f"with {opts.n_bootstrap} bootstrap replicas. Computed true Average Treatment Effects via Pearl Backdoor do-calculus."
            ),
            math_detail="ATE(X) = E[P(Y=1 | do(X = x + 0.5*sigma)) - P(Y=1 | do(X = x - 0.5*sigma))].",
            metrics={
                "equations_fitted": len(scm.structural_equations),
                "bootstrap_replicas": len(scm.bootstrap_replicas),
                "top_driver": top_driver.feature if top_driver else "None",
                "top_driver_ate": top_driver.causal_ate if top_driver else 0.0,
            },
            highlights=[eq.formula_str for eq in scm.structural_equations[:3]],
        ),
        PipelineStepTrace(
            step_number=6,
            id="counterfactual_opt",
            title="Do-Calculus Simulator & Minimal Intervention Search",
            plain_summary=(
                f"On any failing state (currently P(Failure)={current_fail_prob*100:.1f}%), CausalTwin runs Abduction -> Graph Surgery -> Prediction "
                f"to simulate what-if interventions and solves bounded L1 minimization for the smallest action that restores safe operation."
            ),
            math_detail="min ||(x' - x_obs)/sigma||_1  s.t.  P(Failure | do(X = x')) <= tau_target, x' in [min, max].",
            metrics={
                "incident_index": inc_idx,
                "incident_failure_prob_pct": round(current_fail_prob * 100.0, 2),
                "ground_truth_f1": gt_eval.f1 if gt_eval else None,
            },
            highlights=[
                f"Topological execution order: {' → '.join(disc['topo_order'])}",
                f"Ground-truth DAG recovery F1: {gt_eval.f1:.2f} (Precision {gt_eval.precision:.2f}, Recall {gt_eval.recall:.2f})"
                if gt_eval
                else "Ready for real-time what-if simulation & minimal intervention optimization.",
            ],
        ),
    ]

    overview = DatasetOverview(
        dataset_id=bundle.dataset_id,
        name=bundle.name,
        subtitle=bundle.subtitle,
        kind=bundle.kind,  # type: ignore[arg-type]
        rows=n_total,
        feature_count=len(feature_cols),
        event_count=len(bundle.events),
        missing_cells=miss_cells,
        missing_pct=miss_pct,
        imputation_summary=imp_summary,
        target_node=target_node,
        failure_rate=round(float(df_clean[target_node].mean()), 4),
        baseline_incident_index=inc_idx,
        current_failure_prob=round(current_fail_prob, 4),
        ml_baseline_metrics=baseline["ml_metrics"],
        stationarity=stationarity,
        ground_truth_eval=gt_eval,
        oracle_verification=oracle_eval,
    )

    root_cause_attribution = compute_incident_attribution(
        scm=scm,
        observed_state=incident_state,
        healthy_state=healthy_state,
        baseline_vs_causal=baseline_vs_causal,
    )
    sensitivity_curves = compute_dose_response_curves(
        scm=scm,
        observed_state=incident_state,
        n_points=15,
    )
    structural_health = scm.compute_structural_drift(incident_state)

    analysis = FullAnalysisResponse(
        overview=overview,
        nodes=[bundle.node_meta[c] for c in disc["cols"] if c in bundle.node_meta],
        causal_edges=causal_edges,
        correlation_edges=corr_edges,
        pruned_edges=disc["pruned_edges"],
        structural_equations=scm.structural_equations,
        baseline_vs_causal=baseline_vs_causal,
        pipeline_trace=pipeline_trace,
        telemetry_sample=telemetry_sample,
        events=bundle.events,
        incident_state=incident_state,
        healthy_state=healthy_state,
        root_cause_attribution=root_cause_attribution,
        sensitivity_curves=sensitivity_curves,
        structural_health=structural_health,
    )

    state = TwinSessionState(
        bundle=bundle,
        options=opts,
        scm=scm,
        analysis=analysis,
        tick_counter=0,
    )
    _SESSION_STORE[bundle.dataset_id] = state
    return state


def advance_stream_tick(
    dataset_id: str,
    batch_size: int = 12,
    trigger_regime_shift: bool = False,
) -> StreamTickResponse:
    """
    Append live streaming telemetry + event shock to an active twin session,
    re-discover rolling causal weights, and report newly emerged / strengthened edges.
    """
    state = get_session(dataset_id)
    bundle = state.bundle
    df = bundle.df
    prev_edges = {(e.source, e.target): e.weight for e in state.analysis.causal_edges}

    state.tick_counter += 1
    rng = np.random.default_rng(1000 + state.tick_counter * 17)
    cols = [c for c in bundle.node_meta.keys() if c != bundle.target_node and c in df.columns]
    last_ts = pd.to_datetime(df["timestamp"].iloc[-1])

    new_rows: list[dict[str, Any]] = []
    new_events: list[EventRecord] = []
    start_idx = len(df)

    # Generate realistic incremental telemetry continuing from last row
    last_vals = {c: float(df[c].iloc[-1]) for c in cols}
    shift_note = None

    if trigger_regime_shift:
        event_nodes = [c for c in cols if bundle.node_meta[c].kind == "event"]
        ev_node = event_nodes[0] if event_nodes else cols[0]
        shift_note = f"LIVE REGIME SHIFT: Acute shock injected on {bundle.node_meta[ev_node].label}!"
        new_events.append(
            EventRecord(
                timestamp=(last_ts + timedelta(minutes=2)).isoformat(),
                step_index=start_idx,
                event_type="LIVE_REGIME_ANOMALY",
                severity="critical",
                target_node=ev_node,
                magnitude=1.4,
                description=shift_note,
            )
        )

    pre_shock_scm = state.scm
    shocked_intermediate = False
    for b in range(batch_size):
        row_dict: dict[str, Any] = {
            "timestamp": (last_ts + timedelta(minutes=2 * (b + 1))).isoformat()
        }
        # Propagate using fitted SCM + drift/shock for transparent physical continuation
        cur_state = dict(last_vals)
        for col in state.scm.topo_order:
            if col == bundle.target_node:
                continue
            meta = bundle.node_meta[col]
            mech = state.scm.mechanisms.get(col)
            if mech and mech.parents:
                base_pred = state.scm.predict_mechanism(col, cur_state)
                noise = float(rng.normal(0, max(0.02, mech.residual_std * 0.75)))
                if trigger_regime_shift and b >= batch_size - 3 and not meta.actionable and meta.kind == "telemetry" and not shocked_intermediate:
                    shocked_intermediate = True
                    val = base_pred + max(0.35, mech.residual_std * 3.6) + float(rng.normal(0, max(0.02, mech.residual_std * 0.25)))
                else:
                    val = 0.25 * cur_state[col] + 0.75 * base_pred + noise
            else:
                shock = 0.0
                if trigger_regime_shift and meta.kind == "event":
                    shock = 1.25 * float(np.exp(-b / 10.0))
                elif trigger_regime_shift and b < 6 and meta.actionable and b == 0:
                    shock = 0.0
                drift = 0.15 * (meta.baseline_mean - cur_state[col])
                noise = float(rng.normal(0, max(0.01, meta.baseline_std * 0.22)))
                val = cur_state[col] + drift + noise + (shock - cur_state[col] * 0.4 if shock > 0 else 0.0)
            val = float(np.clip(val, meta.min_val, meta.max_val))
            cur_state[col] = val
            row_dict[col] = round(val, 3)

        if b >= batch_size - 3:
            shocked_intermediate = False

        p_fail = state.scm.predict_target_prob(cur_state)
        row_dict[bundle.target_node] = int(rng.random() < p_fail)
        last_vals = cur_state
        new_rows.append(row_dict)

    new_df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    bundle.df = new_df
    bundle.events.extend(new_events)

    # Re-run rolling causal discovery on latest window (continuous update!)
    window_df = new_df.iloc[-min(len(new_df), 600) :].reset_index(drop=True)
    disc_upd = discover_causal_graph(
        df=window_df,
        node_meta=bundle.node_meta,
        target_node=bundle.target_node,
        alpha=state.options.alpha,
        max_lag=state.options.max_lag,
        use_nonlinear=state.options.use_nonlinear,
        respect_domain_tiers=state.options.respect_domain_tiers,
        n_bootstrap=15,
    )
    updated_edges: list[CausalEdge] = disc_upd["causal_edges"]
    new_edge_map = {(e.source, e.target): e.weight for e in updated_edges}

    emerging: list[str] = []
    weakened: list[str] = []
    for k, w_new in new_edge_map.items():
        if k not in prev_edges or abs(w_new) - abs(prev_edges[k]) > 0.08:
            emerging.append(f"{k[0]}->{k[1]}")
    for k, w_old in prev_edges.items():
        if k not in new_edge_map or abs(w_old) - abs(new_edge_map.get(k, 0.0)) > 0.08:
            weakened.append(f"{k[0]}->{k[1]}")

    # Refresh cached SCM & analysis with latest state
    state.scm = StructuralCausalModel(
        df=window_df,
        node_meta=bundle.node_meta,
        dag=disc_upd["dag"],
        cols=disc_upd["cols"],
        target_node=bundle.target_node,
        use_nonlinear=state.options.use_nonlinear,
        n_bootstrap=15,
    )
    state.analysis.causal_edges = updated_edges
    state.analysis.pruned_edges = disc_upd["pruned_edges"]
    state.analysis.overview.rows = len(new_df)
    state.analysis.overview.event_count = len(bundle.events)

    latest_state = {c: float(new_df[c].iloc[-1]) for c in disc_upd["cols"]}
    latest_prob = state.scm.predict_target_prob(latest_state)
    state.analysis.overview.current_failure_prob = round(latest_prob, 4)
    structural_health = pre_shock_scm.compute_structural_drift(latest_state)
    state.analysis.structural_health = structural_health

    new_points: list[dict[str, Any]] = []
    for offset, r in enumerate(new_rows):
        pt_state = {c: float(r.get(c, 0.0)) for c in disc_upd["cols"]}
        pr = state.scm.predict_target_prob(pt_state)
        pt = dict(r)
        pt["step_index"] = start_idx + offset
        pt["Failure_Risk_Pct"] = round(pr * 100.0, 2)
        new_points.append(pt)

    return StreamTickResponse(
        dataset_id=dataset_id,
        tick_step=state.tick_counter,
        regime_shifted=trigger_regime_shift,
        new_points=new_points,
        new_events=new_events,
        updated_edges=updated_edges,
        emerging_edge_keys=emerging,
        weakened_edge_keys=weakened,
        latest_failure_prob=round(latest_prob, 4),
        alert_message=shift_note,
        structural_health=structural_health,
    )
