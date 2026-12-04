from __future__ import annotations

import networkx as nx
import numpy as np

from app.engine.scm import StructuralCausalModel
from app.models import (
    BaselineVsCausalItem,
    CausalEdge,
    DoseResponsePoint,
    InterventionResponse,
    NodeInterventionDelta,
    RootCauseAttribution,
    TrajectoryPoint,
)


def simulate_do_intervention(
    dataset_id: str,
    scm: StructuralCausalModel,
    causal_edges: list[CausalEdge],
    observed_state: dict[str, float],
    interventions: dict[str, float],
    baseline_index: int,
    horizon: int = 24,
) -> InterventionResponse:
    """
    Execute interactive Pearl Do-Calculus simulation (do(X = x)):
      1. Perform graph surgery: sever all incoming edges into intervened nodes.
      2. Compute topological wave depth from intervened nodes to downstream effects.
      3. Run counterfactual inference (Abduction -> Action -> Prediction) + bootstrap CI.
      4. Roll out a multi-step temporal comparison trajectory (unmitigated vs counterfactual).
    """
    clean_interventions = {
        k: float(v)
        for k, v in interventions.items()
        if k in scm.node_meta and k != scm.target_node
    }

    baseline_prob = scm.predict_target_prob(observed_state)
    cf_state, post_prob, ci_low, ci_high = scm.counterfactual_state(
        observed_state, clean_interventions, compute_ci=True
    )

    # Identify severed edges (incoming edges into any intervened node)
    severed_edges = [
        [e.source, e.target]
        for e in causal_edges
        if e.target in clean_interventions
    ]

    # Build mutilated DiGraph for path tracing & wave depth
    mutilated_G = scm.dag.copy()
    for node_id in clean_interventions:
        n_idx = scm.idx_map[node_id]
        for pred in list(mutilated_G.predecessors(n_idx)):
            mutilated_G.remove_edge(pred, n_idx)

    # Shortest topological wave depth from any intervened node
    wave_depths: dict[str, int] = {c: -1 for c in scm.cols}
    for node_id in clean_interventions:
        n_idx = scm.idx_map[node_id]
        lengths = nx.single_source_shortest_path_length(mutilated_G, n_idx)
        for dst_idx, d in lengths.items():
            dst_name = scm.cols[dst_idx]
            if wave_depths[dst_name] == -1 or d < wave_depths[dst_name]:
                wave_depths[dst_name] = int(d)

    # Active causal paths from intervened nodes to target_node
    t_idx = scm.idx_map[scm.target_node]
    active_paths: list[list[str]] = []
    for node_id in clean_interventions:
        s_idx = scm.idx_map[node_id]
        if nx.has_path(mutilated_G, s_idx, t_idx):
            for path in nx.all_simple_paths(mutilated_G, s_idx, t_idx, cutoff=6):
                active_paths.append([scm.cols[i] for i in path])

    # Build per-node deltas
    node_deltas: list[NodeInterventionDelta] = []
    for col in scm.cols:
        meta = scm.node_meta[col]
        before = baseline_prob if col == scm.target_node else float(observed_state[col])
        after = post_prob if col == scm.target_node else float(cf_state[col])
        delta = after - before
        denom = abs(before) if abs(before) > 1e-6 else max(1.0, meta.baseline_std)
        pct_change = (delta / denom) * 100.0
        half_band = (ci_high - ci_low) / 2.0 if col == scm.target_node else abs(delta) * 0.12

        node_deltas.append(
            NodeInterventionDelta(
                node_id=col,
                label=meta.label,
                unit=meta.unit,
                before=round(before, 4),
                after=round(after, 4),
                delta=round(delta, 4),
                pct_change=round(pct_change, 2),
                ci_low=round(max(meta.min_val, after - half_band), 4),
                ci_high=round(min(meta.max_val, after + half_band), 4),
                is_intervened=(col in clean_interventions),
                wave_depth=wave_depths.get(col, -1),
            )
        )

    risk_reduction_abs = baseline_prob - post_prob
    risk_reduction_rel = (risk_reduction_abs / max(1e-6, baseline_prob)) * 100.0

    # Multi-step illustrative relaxation curve (hand-written exponential relaxation toward
    # counterfactual equilibrium, NOT learned multi-step autoregressive dynamics).
    trajectory: list[TrajectoryPoint] = []
    tau = max(3.5, horizon / 4.2)
    half_ci_lo = max(0.01, post_prob - ci_low)
    half_ci_hi = max(0.01, ci_high - post_prob)

    for step in range(horizon + 1):
        # Unmitigated system tends to stay critical or escalate slightly due to thermal/queue accumulation
        unmit = float(np.clip(baseline_prob + (1.0 - baseline_prob) * 0.12 * (1.0 - np.exp(-step / 8.0)), 0.01, 0.995))
        alpha_relax = 1.0 - np.exp(-step / tau)
        cf_t = float(np.clip(baseline_prob + alpha_relax * (post_prob - baseline_prob), 0.005, 0.995))
        band_scale = alpha_relax
        trajectory.append(
            TrajectoryPoint(
                t=step,
                label=f"t+{step}",
                unmitigated_risk=round(unmit * 100.0, 2),
                counterfactual_risk=round(cf_t * 100.0, 2),
                ci_low=round(max(0.1, (cf_t - band_scale * half_ci_lo) * 100.0), 2),
                ci_high=round(min(99.9, (cf_t + band_scale * half_ci_hi) * 100.0), 2),
            )
        )

    # Clear natural-language summary
    if not clean_interventions:
        narrative = (
            f"No intervention applied yet. Current {scm.node_meta[scm.target_node].label} probability "
            f"is {baseline_prob * 100:.1f}%. Adjust an actionable lever to observe Pearl graph surgery."
        )
    else:
        int_desc = ", ".join(
            f"do({scm.node_meta[k].label}={v:.2f} {scm.node_meta[k].unit})".strip()
            for k, v in clean_interventions.items()
        )
        if abs(risk_reduction_abs) < 0.015:
            narrative = (
                f"Applying {int_desc} severed {len(severed_edges)} incoming causal edge(s), "
                f"but produced negligible impact on {scm.node_meta[scm.target_node].label} "
                f"({baseline_prob*100:.1f}% → {post_prob*100:.1f}%, Δ={-risk_reduction_abs*100:+.1f} pts). "
                f"This indicates a non-causal symptom or blocked/confounded variable!"
            )
        else:
            verb = "reduces" if risk_reduction_abs > 0 else "increases"
            narrative = (
                f"Graph surgery {int_desc} severs {len(severed_edges)} upstream edge(s) and propagates along "
                f"{len(active_paths)} active causal path(s), which {verb} failure risk from "
                f"{baseline_prob*100:.1f}% to {post_prob*100:.1f}% "
                f"(95% CI [{ci_low*100:.1f}%, {ci_high*100:.1f}%])."
            )

    return InterventionResponse(
        dataset_id=dataset_id,
        baseline_index=baseline_index,
        interventions=clean_interventions,
        severed_edges=severed_edges,
        active_causal_paths=active_paths,
        node_deltas=node_deltas,
        baseline_failure_prob=round(baseline_prob, 4),
        post_failure_prob=round(post_prob, 4),
        risk_reduction_abs=round(risk_reduction_abs, 4),
        risk_reduction_rel_pct=round(risk_reduction_rel, 2),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        trajectory=trajectory,
        narrative=narrative,
    )


def compute_incident_attribution(
    scm: StructuralCausalModel,
    observed_state: dict[str, float],
    healthy_state: dict[str, float],
    baseline_vs_causal: list[BaselineVsCausalItem],
) -> list[RootCauseAttribution]:
    """
    Decompose *why* failure probability is elevated at the incident snapshot by
    counterfactually restoring each upstream driver/event/trap to its healthy median.
    Non-causal traps yield 0.0 pts blame under Pearl do-calculus graph surgery.
    """
    base_prob = scm.predict_target_prob(observed_state)
    bvc_map = {b.feature: b for b in baseline_vs_causal}
    t_idx = scm.idx_map[scm.target_node]

    candidates: list[tuple[str, float, bool, float]] = []
    for col in scm.cols:
        if col == scm.target_node:
            continue
        meta = scm.node_meta[col]
        bvc = bvc_map.get(col)
        is_trap = meta.kind == "symptom" or bool(bvc and bvc.trap_warning)
        has_parents = len(list(scm.dag.predecessors(scm.idx_map[col]))) > 0
        is_upstream = meta.actionable or meta.kind in ("exogenous", "event") or not has_parents
        if not is_upstream and not is_trap:
            continue

        target_val = float(healthy_state.get(col, meta.healthy_value))
        if col in observed_state and col in scm.node_meta:
            _, post_prob, _, _ = scm.counterfactual_state(
                observed_state, {col: target_val}, compute_ci=False
            )
            drop_pts = max(0.0, (base_prob - post_prob) * 100.0)
        else:
            drop_pts = 0.0

        c_idx = scm.idx_map[col]
        if is_trap or not nx.has_path(scm.dag, c_idx, t_idx):
            drop_pts = 0.0

        naive_r = round(float(bvc.naive_corr), 2) if bvc else 0.0
        candidates.append((col, round(drop_pts, 1), is_trap, naive_r))

    total_blame = sum(c[1] for c in candidates if not c[2])
    out: list[RootCauseAttribution] = []
    for col, blame_pts, is_trap, naive_r in candidates:
        meta = scm.node_meta[col]
        share = round((blame_pts / total_blame) * 100.0, 1) if (total_blame > 1e-6 and not is_trap) else 0.0
        out.append(
            RootCauseAttribution(
                node_id=col,
                label=meta.label,
                unit=meta.unit,
                kind=meta.kind,
                observed_value=round(float(observed_state.get(col, meta.current_value)), 2),
                healthy_value=round(float(healthy_state.get(col, meta.healthy_value)), 2),
                blame_pts=blame_pts,
                share_pct=share,
                naive_corr=naive_r,
                is_trap=is_trap,
            )
        )

    out.sort(key=lambda item: (item.is_trap, -item.blame_pts, -abs(item.naive_corr)))
    return out


def compute_dose_response_curves(
    scm: StructuralCausalModel,
    observed_state: dict[str, float],
    n_points: int = 15,
) -> dict[str, list[DoseResponsePoint]]:
    """
    Sweep each actionable node across [min_val, max_val] using do(X = x) surgery so
    the UI can contrast flat correlation trap curves against steep causal levers.
    """
    base_prob = scm.predict_target_prob(observed_state)
    curves: dict[str, list[DoseResponsePoint]] = {}
    for col, meta in scm.node_meta.items():
        if col == scm.target_node or not meta.actionable:
            continue
        if meta.max_val <= meta.min_val:
            continue
        pts: list[DoseResponsePoint] = []
        for x_val in np.linspace(meta.min_val, meta.max_val, n_points):
            xv = float(x_val)
            _, post_prob, _, _ = scm.counterfactual_state(observed_state, {col: xv}, compute_ci=False)
            pts.append(
                DoseResponsePoint(
                    x_val=round(xv, 2),
                    risk_pct=round(post_prob * 100.0, 1),
                    delta_pts=round((post_prob - base_prob) * 100.0, 1),
                )
            )
        curves[col] = pts
    return curves
