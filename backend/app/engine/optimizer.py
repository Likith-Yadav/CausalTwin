from __future__ import annotations

from itertools import combinations
from typing import Any

import networkx as nx
import numpy as np
from scipy.optimize import minimize

from app.engine.scm import StructuralCausalModel
from app.models import (
    ActionChange,
    BaselineVsCausalItem,
    InterventionPlan,
    RecommendationResponse,
    TrapComparison,
)


def _build_plan_object(
    plan_name: str,
    strategy_tag: str,
    scm: StructuralCausalModel,
    observed_state: dict[str, float],
    interventions: dict[str, float],
    baseline_prob: float,
    compute_ci: bool = True,
) -> InterventionPlan:
    _, post_prob, ci_lo, ci_hi = scm.counterfactual_state(
        observed_state, interventions, compute_ci=compute_ci
    )
    changes: list[ActionChange] = []
    effort_sum = 0.0

    for node_id, new_val in interventions.items():
        meta = scm.node_meta[node_id]
        cur_val = float(observed_state[node_id])
        delta = new_val - cur_val
        denom = abs(cur_val) if abs(cur_val) > 1e-6 else max(1.0, meta.baseline_std)
        pct = (delta / denom) * 100.0
        cost = abs(delta) / max(1e-6, meta.baseline_std)
        effort_sum += abs(pct)
        changes.append(
            ActionChange(
                node_id=node_id,
                label=meta.label,
                unit=meta.unit,
                current_value=round(cur_val, 3),
                recommended_value=round(new_val, 3),
                delta=round(delta, 3),
                pct_change=round(pct, 1),
                cost_score=round(cost, 3),
            )
        )

    changes.sort(key=lambda c: -abs(c.cost_score))
    red_abs = baseline_prob - post_prob
    red_rel = (red_abs / max(1e-6, baseline_prob)) * 100.0

    change_phrases = [
        f"{'Increase' if c.delta > 0 else 'Reduce'} {c.label} by {abs(c.pct_change):.1f}% ({c.current_value:.1f} → {c.recommended_value:.1f} {c.unit})".strip()
        for c in changes
    ]
    explanation = (
        "; ".join(change_phrases)
        + f" reduces predicted {scm.node_meta[scm.target_node].label} probability from "
        f"{baseline_prob*100:.1f}% to {post_prob*100:.1f}% (-{red_abs*100:.1f} pts)."
    )

    return InterventionPlan(
        plan_name=plan_name,
        strategy_tag=strategy_tag,
        changes=changes,
        baseline_failure_prob=round(baseline_prob, 4),
        post_failure_prob=round(post_prob, 4),
        risk_reduction_abs=round(red_abs, 4),
        risk_reduction_rel_pct=round(red_rel, 2),
        ci_low=round(ci_lo, 4),
        ci_high=round(ci_hi, 4),
        total_effort_pct=round(effort_sum, 1),
        explanation=explanation,
    )


def recommend_minimal_interventions(
    dataset_id: str,
    scm: StructuralCausalModel,
    observed_state: dict[str, float],
    baseline_vs_causal: list[BaselineVsCausalItem],
    baseline_index: int,
    target_risk: float = 0.15,
    locked_nodes: list[str] | None = None,
    custom_bounds: dict[str, list[float]] | None = None,
    include_alternatives: bool = True,
    grid_points: int = 65,
    compute_plan_ci: bool = True,
) -> RecommendationResponse:
    """
    Solve for the smallest counterfactual intervention(s) capable of mitigating failure:
      min ||(x' - x_obs) / sigma||_1   s.t.  P(Failure | do(X = x')) <= target_risk
    Generates:
      1. Primary minimal intervention plan (smallest 1-lever fix if feasible, else minimal 2-lever)
      2. Pareto frontier alternatives (Single-Lever Minimal, Balanced Dual-Lever, Max Safety Margin)
      3. Contrastive proof against non-causal correlated traps!
    """
    locked = set(locked_nodes or [])
    t_idx = scm.idx_map[scm.target_node]
    baseline_prob = scm.predict_target_prob(observed_state)

    # Identify actionable ancestors of target_node (skip pure symptoms unless no ancestors exist)
    ancestors = {
        scm.cols[i]
        for i in nx.ancestors(scm.dag, t_idx)
    }
    actionable_candidates = [
        col
        for col in scm.cols
        if col != scm.target_node
        and col not in locked
        and scm.node_meta[col].actionable
        and col in ancestors
    ]
    if not actionable_candidates:
        actionable_candidates = [
            col
            for col in scm.cols
            if col != scm.target_node and col not in locked and scm.node_meta[col].actionable
        ]

    bounds_map: dict[str, tuple[float, float]] = {}
    for col in actionable_candidates:
        meta = scm.node_meta[col]
        lo, hi = meta.min_val, meta.max_val
        if custom_bounds and col in custom_bounds and len(custom_bounds[col]) == 2:
            lo = max(lo, float(custom_bounds[col][0]))
            hi = min(hi, float(custom_bounds[col][1]))
        bounds_map[col] = (lo, hi)

    trace: list[str] = [
        f"Baseline incident #{baseline_index}: P({scm.target_node}=1) = {baseline_prob*100:.1f}%, target risk ≤ {target_risk*100:.1f}%.",
        f"Evaluated {len(actionable_candidates)} actionable causal ancestors: {', '.join(actionable_candidates) or 'None'}.",
    ]

    # Step 1: Exact 1-Knob Minimal Search for every actionable candidate
    single_feasible: list[tuple[float, str, float, float]] = []  # (norm_cost, node, best_val, post_prob)
    single_best_any: list[tuple[float, float, str, float]] = []  # (post_prob, norm_cost, node, best_val)

    for col in actionable_candidates:
        lo, hi = bounds_map[col]
        obs_v = float(observed_state[col])
        std_v = max(1e-6, scm.node_meta[col].baseline_std)

        # Evaluate dense grid + exact threshold crossing refinement
        grid = np.linspace(lo, hi, max(11, int(grid_points)))
        probs = np.array(
            [scm.counterfactual_state(observed_state, {col: float(g)}, compute_ci=False)[1] for g in grid]
        )
        min_idx = int(np.argmin(probs))
        best_p = float(probs[min_idx])
        best_v = float(grid[min_idx])
        best_cost = abs(best_v - obs_v) / std_v
        single_best_any.append((best_p, best_cost, col, best_v))

        # Check all grid points meeting target_risk and pick closest to obs_v
        ok_idxs = np.where(probs <= target_risk)[0]
        if len(ok_idxs) > 0:
            costs = np.abs(grid[ok_idxs] - obs_v) / std_v
            chosen = ok_idxs[int(np.argmin(costs))]
            chosen_v = float(grid[chosen])

            # Refine between chosen and adjacent grid step closer to obs_v
            step_dir = -1 if chosen_v > obs_v else 1
            neighbor_idx = int(np.clip(chosen + step_dir, 0, len(grid) - 1))
            a, b = min(chosen_v, float(grid[neighbor_idx])), max(chosen_v, float(grid[neighbor_idx]))
            fine_steps = 11 if not include_alternatives else 25
            for fine_v in np.linspace(a, b, fine_steps):
                _, pf, _, _ = scm.counterfactual_state(observed_state, {col: float(fine_v)}, compute_ci=False)
                if pf <= target_risk:
                    c_fine = abs(float(fine_v) - obs_v) / std_v
                    if c_fine < best_cost or probs[chosen] > target_risk or c_fine < abs(chosen_v - obs_v) / std_v:
                        chosen_v = float(fine_v)
                        best_p = float(pf)

            norm_cost = abs(chosen_v - obs_v) / std_v
            # Skip near-zero noise changes unless baseline already below target
            if baseline_prob <= target_risk or abs(chosen_v - obs_v) > 1e-4:
                single_feasible.append((norm_cost, col, chosen_v, best_p))
                trace.append(
                    f"1-Knob feasible: {col} {obs_v:.2f} → {chosen_v:.2f} "
                    f"(cost={norm_cost:.2f}σ, risk={best_p*100:.1f}%)."
                )

    single_feasible.sort(key=lambda x: x[0])
    single_best_any.sort(key=lambda x: (x[0], x[1]))

    # Step 2: 2-Knob Constrained Minimal L1 Optimization across top 3 actionable ancestors
    ate_lookup = {b.feature: abs(b.causal_ate) for b in baseline_vs_causal}
    top_knobs = sorted(actionable_candidates, key=lambda c: -ate_lookup.get(c, 0.0))[:3]

    dual_plans: list[tuple[float, dict[str, float], float]] = []
    if include_alternatives or not single_feasible:
        for u, v in combinations(top_knobs, 2):
            lo_u, hi_u = bounds_map[u]
            lo_v, hi_v = bounds_map[v]
            obs_u, obs_v = float(observed_state[u]), float(observed_state[v])
            std_u = max(1e-6, scm.node_meta[u].baseline_std)
            std_v = max(1e-6, scm.node_meta[v].baseline_std)

            def obj(vec: np.ndarray) -> float:
                val_u = float(np.clip(vec[0], lo_u, hi_u))
                val_v = float(np.clip(vec[1], lo_v, hi_v))
                _, p_cf, _, _ = scm.counterfactual_state(
                    observed_state, {u: val_u, v: val_v}, compute_ci=False
                )
                l1_cost = abs(val_u - obs_u) / std_u + abs(val_v - obs_v) / std_v
                penalty = 120.0 * max(0.0, p_cf - target_risk) ** 2 + (8.0 if p_cf > target_risk else 0.0)
                return float(l1_cost + penalty)

            # Start from slightly shifted toward healthy medians
            x0 = np.array(
                [
                    0.5 * obs_u + 0.5 * scm.node_meta[u].healthy_value,
                    0.5 * obs_v + 0.5 * scm.node_meta[v].healthy_value,
                ]
            )
            res = minimize(
                obj,
                x0=x0,
                method="Powell",
                bounds=[(lo_u, hi_u), (lo_v, hi_v)],
                options={"maxiter": 45, "ftol": 1e-3},
            )
            cand_u = float(np.clip(res.x[0], lo_u, hi_u))
            cand_v = float(np.clip(res.x[1], lo_v, hi_v))
            _, p_dual, _, _ = scm.counterfactual_state(
                observed_state, {u: cand_u, v: cand_v}, compute_ci=False
            )
            cost_dual = abs(cand_u - obs_u) / std_u + abs(cand_v - obs_v) / std_v
            if p_dual <= target_risk + 0.03 and abs(cand_u - obs_u) > 1e-3 and abs(cand_v - obs_v) > 1e-3:
                dual_plans.append((cost_dual, {u: cand_u, v: cand_v}, p_dual))

        dual_plans.sort(key=lambda x: (x[2] > target_risk, x[0]))

    # Assemble Primary Plan + Pareto Alternatives
    alternatives: list[InterventionPlan] = []
    if single_feasible:
        _, p_node, p_val, _ = single_feasible[0]
        primary_plan = _build_plan_object(
            "Minimal Single-Parameter Fix",
            "OPTIMAL MINIMAL L1",
            scm,
            observed_state,
            {p_node: p_val},
            baseline_prob,
            compute_ci=compute_plan_ci,
        )
        # Add second best 1-knob if distinct
        if include_alternatives and len(single_feasible) > 1:
            _, s_node, s_val, _ = single_feasible[1]
            alternatives.append(
                _build_plan_object(
                    f"Alternative Lever ({scm.node_meta[s_node].label})",
                    "SINGLE-LEVER ALT",
                    scm,
                    observed_state,
                    {s_node: s_val},
                    baseline_prob,
                    compute_ci=False,
                )
            )
    elif dual_plans:
        _, best_dual_dict, _ = dual_plans[0]
        primary_plan = _build_plan_object(
            "Minimal Joint Intervention",
            "OPTIMAL MULTI-LEVER",
            scm,
            observed_state,
            best_dual_dict,
            baseline_prob,
            compute_ci=compute_plan_ci,
        )
    elif single_best_any:
        _, _, p_node, p_val = single_best_any[0]
        primary_plan = _build_plan_object(
            "Best Achievable Single Mitigation",
            "BEST FEASIBLE",
            scm,
            observed_state,
            {p_node: p_val},
            baseline_prob,
            compute_ci=compute_plan_ci,
        )
    else:
        primary_plan = _build_plan_object(
            "No Actionable Lever Available",
            "UNCONTROLLABLE",
            scm,
            observed_state,
            {},
            baseline_prob,
            compute_ci=compute_plan_ci,
        )

    if include_alternatives and dual_plans:
        best_dual_dict = dual_plans[0][1]
        if set(best_dual_dict.keys()) != set(c.node_id for c in primary_plan.changes):
            alternatives.append(
                _build_plan_object(
                    "Balanced Dual-Knob Mitigation",
                    "LOW STRESS SPLIT",
                    scm,
                    observed_state,
                    best_dual_dict,
                    baseline_prob,
                    compute_ci=False,
                )
            )

    # Add Max-Safety plan using top 2 knobs shifted toward healthy regime
    if include_alternatives and len(top_knobs) >= 2:
        safety_dict = {}
        for k in top_knobs[:2]:
            lo, hi = bounds_map[k]
            safety_dict[k] = float(np.clip(scm.node_meta[k].healthy_value, lo, hi))
        if safety_dict != {c.node_id: c.recommended_value for c in primary_plan.changes}:
            alternatives.append(
                _build_plan_object(
                    "Maximum Safety Envelope",
                    "HIGH MARGIN",
                    scm,
                    observed_state,
                    safety_dict,
                    baseline_prob,
                    compute_ci=False,
                )
            )

    # Step 3: Contrastive Proof against Correlated Non-Causal Traps
    # Only include actionable variables (operators can actually adjust them) and prioritize
    # nodes classified as correlation traps/symptoms (`kind == "symptom"`).
    ineffective_traps: list[TrapComparison] = []
    trap_candidates = sorted(
        [
            b
            for b in baseline_vs_causal
            if b.feature not in {c.node_id for c in primary_plan.changes}
            and scm.node_meta[b.feature].actionable
            and (
                scm.node_meta[b.feature].kind == "symptom"
                or (abs(b.naive_corr) >= 0.22 and abs(b.causal_ate) < 0.03)
            )
        ],
        key=lambda b: (
            0 if scm.node_meta[b.feature].kind == "symptom" else 1,
            -abs(b.naive_corr),
        ),
    )

    for b in trap_candidates:
        if len(ineffective_traps) >= 3:
            break
        meta = scm.node_meta[b.feature]
        cur_v = float(observed_state[b.feature])
        # Simulate aggressive -25% or shift to healthy_value
        test_v = float(np.clip(meta.healthy_value, meta.min_val, meta.max_val))
        if abs(test_v - cur_v) < 1e-3:
            test_v = float(np.clip(cur_v * 0.75, meta.min_val, meta.max_val))
        _, trap_prob, _, _ = scm.counterfactual_state(observed_state, {b.feature: test_v}, compute_ci=False)
        delta_pts = (trap_prob - baseline_prob) * 100.0
        # Only report genuinely ineffective traps (skip true root drivers that achieve major mitigation!)
        if abs(delta_pts) >= 3.0:
            continue
        pct_shift = ((test_v - cur_v) / max(1e-6, abs(cur_v))) * 100.0
        ineffective_traps.append(
            TrapComparison(
                node_id=b.feature,
                label=meta.label,
                naive_corr=b.naive_corr,
                ml_importance=b.ml_importance,
                attempted_pct_change=round(pct_shift, 1),
                predicted_risk_change_pts=round(delta_pts, 2),
                why_ineffective=(
                    f"Despite strong correlation (r={b.naive_corr:+.2f}) and ML importance ({b.ml_importance*100:.1f}%), "
                    f"{meta.label} has no causal path into {scm.node_meta[scm.target_node].label} after graph surgery — "
                    f"it is confounded or downstream."
                ),
            )
        )

    # Headline matching SNH-AI-01 prompt verbatim style
    if primary_plan.changes:
        c0 = primary_plan.changes[0]
        dir_w = "Increasing" if c0.delta > 0 else "Reducing"
        if len(primary_plan.changes) > 1:
            c1 = primary_plan.changes[1]
            dir_w1 = "increasing" if c1.delta > 0 else "reducing"
            action_phrase = f"{dir_w} {c0.label} by {abs(c0.pct_change):.1f}% and {dir_w1} {c1.label} by {abs(c1.pct_change):.1f}%"
        else:
            action_phrase = f"{dir_w} {c0.label} by {abs(c0.pct_change):.1f}% ({c0.current_value:.1f} → {c0.recommended_value:.1f} {c0.unit})".strip()

        if ineffective_traps:
            t0 = ineffective_traps[0]
            trap_phrase = (
                f", while changing correlated {t0.label} by {t0.attempted_pct_change:+.1f}% "
                f"produces negligible improvement ({t0.predicted_risk_change_pts:+.1f} pts)."
            )
        else:
            trap_phrase = "."

        headline = (
            f"{action_phrase} is predicted to reduce failure probability from "
            f"{baseline_prob*100:.1f}% to {primary_plan.post_failure_prob*100:.1f}% "
            f"(-{primary_plan.risk_reduction_abs*100:.1f} pts){trap_phrase}"
        )
    else:
        headline = primary_plan.explanation

    return RecommendationResponse(
        dataset_id=dataset_id,
        baseline_index=baseline_index,
        target_risk=target_risk,
        baseline_failure_prob=round(baseline_prob, 4),
        headline=headline,
        primary_plan=primary_plan,
        pareto_alternatives=alternatives,
        ineffective_traps=ineffective_traps,
        optimization_trace=trace,
    )
