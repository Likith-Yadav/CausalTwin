from __future__ import annotations

from itertools import combinations
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from app.models import CausalEdge, NodeMetadata, PrunedEdgeLog


def _partial_correlation(Z: np.ndarray, i: int, j: int, cond_indices: list[int]) -> tuple[float, float]:
    """
    Compute exact partial correlation between columns i and j conditioned on cond_indices
    via OLS residualization, plus Fisher's z-test two-sided p-value.
    Z should be standardized (mean 0, std 1).
    """
    n = Z.shape[0]
    xi = Z[:, i]
    xj = Z[:, j]

    if not cond_indices:
        r = float(np.clip(np.dot(xi, xj) / max(1, n), -0.9999, 0.9999))
    else:
        C = Z[:, cond_indices]
        # Solve least squares residuals with tiny ridge stabilization for collinearity
        ridge = 1e-6 * np.eye(C.shape[1])
        beta_i = np.linalg.solve(C.T @ C + ridge, C.T @ xi)
        beta_j = np.linalg.solve(C.T @ C + ridge, C.T @ xj)
        ri = xi - C @ beta_i
        rj = xj - C @ beta_j
        denom = float(np.linalg.norm(ri) * np.linalg.norm(rj))
        if denom < 1e-12:
            return 0.0, 1.0
        r = float(np.clip(np.dot(ri, rj) / denom, -0.9999, 0.9999))

    dof = max(3, n - len(cond_indices) - 3)
    z_stat = 0.5 * np.log((1.0 + abs(r)) / max(1e-12, 1.0 - abs(r))) * np.sqrt(dof)
    pval = float(2.0 * stats.norm.sf(z_stat))
    return r, pval


def _nonlinear_residual_corr(Z: np.ndarray, i: int, j: int, cond_indices: list[int]) -> float:
    """
    Capture quadratic/threshold nonlinear coupling (e.g., Torque*RPM or thermal runaway thresholds)
    after linear conditioning on cond_indices.
    """
    if not cond_indices:
        xi = Z[:, i]
        xj = Z[:, j]
        # Check correlation with quadratic interaction against target
        r_lin = abs(float(np.corrcoef(xi, xj)[0, 1]))
        r_sq = abs(float(np.corrcoef(xi ** 2, xj)[0, 1])) if np.std(xi ** 2) > 1e-8 else 0.0
        return max(r_lin, r_sq)

    C = Z[:, cond_indices]
    # Expand conditioning basis with squares to avoid false nonlinear leakage
    C_aug = np.hstack([C, C ** 2])
    ridge = 1e-5 * np.eye(C_aug.shape[1])
    beta_i = np.linalg.solve(C_aug.T @ C_aug + ridge, C_aug.T @ Z[:, i])
    beta_j = np.linalg.solve(C_aug.T @ C_aug + ridge, C_aug.T @ Z[:, j])
    ri = Z[:, i] - C_aug @ beta_i
    rj = Z[:, j] - C_aug @ beta_j
    denom = float(np.linalg.norm(ri) * np.linalg.norm(rj))
    if denom < 1e-12:
        return 0.0
    r_res_lin = abs(float(np.dot(ri, rj) / denom))
    # Also test squared residual dependency (captures symmetric U-shape/threshold)
    ri_sq = ri ** 2 - np.mean(ri ** 2)
    denom_sq = float(np.linalg.norm(ri_sq) * np.linalg.norm(rj))
    r_res_sq = abs(float(np.dot(ri_sq, rj) / denom_sq)) if denom_sq > 1e-12 else 0.0
    return max(r_res_lin, 0.85 * r_res_sq)


def _granger_f_test(x: np.ndarray, y: np.ndarray, max_lag: int = 2) -> tuple[float, float]:
    """
    Test whether past lags of x improve prediction of y_t beyond past lags of y alone.
    Returns (F_stat, p_value).
    """
    n = len(y)
    if n <= max_lag + 12 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0, 1.0

    Y_target = y[max_lag:]
    # Restricted model: [1, y_{t-1}, ..., y_{t-L}]
    y_lags = [y[max_lag - k : n - k] for k in range(1, max_lag + 1)]
    X_rest = np.column_stack([np.ones(len(Y_target))] + y_lags)

    # Unrestricted model: [1, y_lags, x_{t-1}, ..., x_{t-L}]
    x_lags = [x[max_lag - k : n - k] for k in range(1, max_lag + 1)]
    X_unrest = np.column_stack([X_rest] + x_lags)

    try:
        b_rest, _, _, _ = np.linalg.lstsq(X_rest, Y_target, rcond=None)
        b_unrest, _, _, _ = np.linalg.lstsq(X_unrest, Y_target, rcond=None)
        rss_rest = float(np.sum((Y_target - X_rest @ b_rest) ** 2))
        rss_unrest = float(np.sum((Y_target - X_unrest @ b_unrest) ** 2))
        df_num = max_lag
        df_den = max(1, len(Y_target) - X_unrest.shape[1])
        if rss_unrest <= 1e-12 or rss_rest <= rss_unrest:
            return 0.0, 1.0
        f_stat = ((rss_rest - rss_unrest) / df_num) / (rss_unrest / df_den)
        pval = float(stats.f.sf(f_stat, df_num, df_den))
        return float(f_stat), pval
    except Exception:
        return 0.0, 1.0


def _lingam_direction_score(x: np.ndarray, y: np.ndarray) -> float:
    """
    DirectLiNGAM-inspired non-Gaussian residual asymmetry:
    If x -> y linearly with non-Gaussian noise, residual e_{y|x} is less dependent on x
    than residual e_{x|y} is on y (checked via squared correlation / cumulant asymmetry).
    Positive return => x -> y is favored over y -> x.
    """
    x_s = (x - np.mean(x)) / (np.std(x) + 1e-9)
    y_s = (y - np.mean(y)) / (np.std(y) + 1e-9)
    beta_xy = float(np.dot(x_s, y_s) / max(1e-9, np.dot(x_s, x_s)))
    beta_yx = float(np.dot(y_s, x_s) / max(1e-9, np.dot(y_s, y_s)))
    res_xy = y_s - beta_xy * x_s
    res_yx = x_s - beta_yx * y_s

    # Measure higher-order dependence (proxy for mutual info via tanh & quadratic correlation)
    dep_xy = abs(float(np.corrcoef(np.tanh(x_s), res_xy ** 2)[0, 1])) + abs(float(np.corrcoef(x_s ** 2, res_xy)[0, 1]))
    dep_yx = abs(float(np.corrcoef(np.tanh(y_s), res_yx ** 2)[0, 1])) + abs(float(np.corrcoef(y_s ** 2, res_yx)[0, 1]))
    return float(dep_yx - dep_xy)


def discover_causal_graph(
    df: pd.DataFrame,
    node_meta: dict[str, NodeMetadata],
    target_node: str,
    alpha: float = 0.05,
    max_lag: int = 2,
    use_nonlinear: bool = True,
    respect_domain_tiers: bool = True,
    n_bootstrap: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Hybrid Glass-Box Causal Discovery Pipeline:
      1. Compute Temporal Granger F-statistics across all ordered node pairs.
      2. Run PC-style skeleton discovery via exact Fisher-Z partial correlation testing
         (conditioning sets of size 0, 1, 2, plus full non-descendant adjustment set).
      3. Log every pruned correlation edge with exact conditioning set & drop in |r|.
      4. Orient edges via Domain Tiers (if enabled) -> Collider V-structures ->
         Temporal Granger Asymmetry -> Non-Gaussian Residual Asymmetry.
      5. Enforce strict DAG acyclicity & compute bootstrap edge confidence scores.
    """
    cols = [c for c in node_meta.keys() if c in df.columns]
    if target_node in cols:
        cols = [c for c in cols if c != target_node] + [target_node]

    p = len(cols)
    idx_map = {c: idx for idx, c in enumerate(cols)}

    raw_mat = df[cols].astype(float).values
    means = raw_mat.mean(axis=0)
    stds = np.where(raw_mat.std(axis=0) < 1e-9, 1.0, raw_mat.std(axis=0))
    Z = (raw_mat - means) / stds
    n = Z.shape[0]

    # Minimum practical partial correlation effect size so huge N (e.g. 10,000 rows) doesn't over-connect noise
    min_r_thresh = max(0.035, min(0.065, 1.5 / np.sqrt(max(30, n))))

    # Step 1: Granger F-statistics
    granger_stats: dict[tuple[int, int], tuple[float, float]] = {}
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            f_val, p_val = _granger_f_test(Z[:, i], Z[:, j], max_lag=max_lag)
            granger_stats[(i, j)] = (f_val, p_val)

    # Identify likely temporal descendants via strong Granger asymmetry so we avoid conditioning on descendants
    temporal_descendants: dict[int, set[int]] = {i: set() for i in range(p)}
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            f_ij, p_ij = granger_stats[(i, j)]
            f_ji, _ = granger_stats[(j, i)]
            if p_ij < 0.005 and f_ij > max(6.0, f_ji * 1.8):
                temporal_descendants[i].add(j)

    # Step 2: PC Skeleton Discovery with transparent separating sets
    adj: dict[int, set[int]] = {i: set(range(p)) - {i} for i in range(p)}
    sepsets: dict[tuple[int, int], list[int]] = {}
    marginal_corr: dict[tuple[int, int], float] = {}
    edge_best_p: dict[tuple[int, int], float] = {}
    edge_best_r: dict[tuple[int, int], float] = {}
    pruned_logs: list[PrunedEdgeLog] = []

    for i in range(p):
        for j in range(i + 1, p):
            r0, p0 = _partial_correlation(Z, i, j, [])
            marginal_corr[(i, j)] = r0
            marginal_corr[(j, i)] = r0
            edge_best_r[(i, j)] = r0
            edge_best_p[(i, j)] = p0

    # Iteratively test conditioning set sizes k = 0, 1, 2
    for cond_size in [0, 1, 2]:
        for i in range(p):
            for j in range(i + 1, p):
                if j not in adj[i]:
                    continue

                # Use live adjacency so two collinear parents do not mutually erase each other
                # Never condition on target_node when testing two feature variables (prevents collider bias)
                candidates_ij = (adj[i] | adj[j]) - {i, j}
                if cols[i] != target_node and cols[j] != target_node:
                    candidates_ij = {c for c in candidates_ij if cols[c] != target_node}
                # Exclude ONLY common descendants (colliders i -> c <- j), NEVER mediators (i -> c -> j)!
                candidates_ij -= (temporal_descendants[i] & temporal_descendants[j])
                if respect_domain_tiers:
                    max_tier_ij = max(node_meta[cols[i]].tier, node_meta[cols[j]].tier)
                    candidates_ij = {
                        c for c in candidates_ij if node_meta[cols[c]].tier <= max_tier_ij
                    }

                if len(candidates_ij) < cond_size:
                    continue

                removed = False
                best_r, best_p = edge_best_r[(i, j)], edge_best_p[(i, j)]
                for subset in combinations(sorted(candidates_ij), cond_size):
                    r_part, p_part = _partial_correlation(Z, i, j, list(subset))

                    # Check nonlinear dependency if linear partial corr is weak and one endpoint is target
                    r_eff = abs(r_part)
                    if use_nonlinear and (cols[j] == target_node or cols[i] == target_node):
                        r_nl = _nonlinear_residual_corr(Z, i, j, list(subset))
                        r_eff = max(r_eff, 0.9 * r_nl)

                    # Only allow temporal Granger rescue at marginal screening (cond_size == 0)
                    f_ij, p_ij = granger_stats[(i, j)]
                    f_ji, p_ji = granger_stats[(j, i)]
                    temporal_rescue = (cond_size == 0) and (p_ij < 0.005 or p_ji < 0.005) and max(f_ij, f_ji) > 6.0

                    # Keep worst-case (smallest |r|) partial corr across valid conditioning sets
                    if r_eff < abs(best_r):
                        best_r = r_part
                        best_p = p_part

                    is_independent = (p_part > alpha or r_eff < min_r_thresh) and not temporal_rescue
                    if is_independent:
                        adj[i].discard(j)
                        adj[j].discard(i)
                        sepsets[(i, j)] = list(subset)
                        sepsets[(j, i)] = list(subset)

                        r_raw = marginal_corr[(i, j)]
                        if abs(r_raw) >= 0.16:
                            cond_names = [cols[c] for c in subset]
                            if not cond_names:
                                cat = "insignificant"
                                reason = (
                                    f"Raw correlation (r={r_raw:+.2f}, p={p_part:.3f}) fell below "
                                    f"significance/effect threshold (|r|<{min_r_thresh:.2f})."
                                )
                            else:
                                cond_tiers = [node_meta[nm].tier for nm in cond_names]
                                min_ep_tier = min(node_meta[cols[i]].tier, node_meta[cols[j]].tier)
                                if min(cond_tiers) <= min_ep_tier:
                                    cat = "spurious_confounder"
                                    reason = (
                                        f"Spurious confounded correlation: marginal |r|={abs(r_raw):.2f}, "
                                        f"but conditioning on {', '.join(cond_names)} collapses partial correlation "
                                        f"to r={r_part:+.2f} (p={p_part:.3f})."
                                    )
                                else:
                                    cat = "indirect_mediated"
                                    reason = (
                                        f"Indirect mediated link: effect flows strictly through {', '.join(cond_names)} "
                                        f"(marginal r={r_raw:+.2f} drops to partial r={r_part:+.2f}, p={p_part:.3f})."
                                    )
                            pruned_logs.append(
                                PrunedEdgeLog(
                                    source=cols[i],
                                    target=cols[j],
                                    raw_corr=round(r_raw, 4),
                                    partial_corr=round(r_part, 4),
                                    p_value=round(p_part, 4),
                                    conditioning_set=cond_names,
                                    reason=reason,
                                    category=cat,
                                )
                            )
                        removed = True
                        break

                if not removed:
                    edge_best_r[(i, j)] = best_r
                    edge_best_p[(i, j)] = best_p

    # Target-specific Markov Blanket refinement using regularized LogisticRegression (avoids MLE separation warnings)
    if target_node in idx_map:
        t_idx = idx_map[target_node]
        y_raw = df[target_node].astype(float).values
        is_binary_target = set(np.unique(y_raw)).issubset({0.0, 1.0}) and len(np.unique(y_raw)) == 2

        if is_binary_target:
            from sklearn.linear_model import LogisticRegression

            cand_parents = sorted(adj[t_idx])
            if len(cand_parents) >= 2:
                try:
                    X_cand = Z[:, cand_parents]
                    lr = LogisticRegression(C=1.5, max_iter=500, random_state=seed).fit(X_cand, y_raw.astype(int))
                    probs = np.clip(lr.predict_proba(X_cand)[:, 1], 1e-4, 1.0 - 1e-4)
                    # Fisher information matrix diagonal for approximate Wald SE under L2 ridge
                    W = probs * (1.0 - probs)
                    X_design = np.column_stack([np.ones(len(y_raw)), X_cand])
                    cov_inv = (X_design.T * W) @ X_design + (1.0 / 1.5) * np.eye(X_design.shape[1])
                    cov = np.linalg.inv(cov_inv)
                    ses = np.sqrt(np.maximum(1e-9, np.diag(cov)[1:]))
                    coefs = lr.coef_[0]
                    z_stats = np.abs(coefs / ses)
                    pvals_cand = 2.0 * stats.norm.sf(z_stats)

                    for pos, u in enumerate(cand_parents):
                        pval_u = float(pvals_cand[pos])
                        z_u = float(z_stats[pos])
                        if pval_u > max(alpha, 0.08) and z_u < 1.75 and len(adj[t_idx]) > 1:
                            adj[t_idx].discard(u)
                            adj[u].discard(t_idx)
                            r_raw = marginal_corr[(u, t_idx)]
                            if abs(r_raw) >= 0.16:
                                other_names = [cols[o] for o in cand_parents if o != u]
                                pruned_logs.append(
                                    PrunedEdgeLog(
                                        source=cols[u],
                                        target=target_node,
                                        raw_corr=round(r_raw, 4),
                                        partial_corr=round(float(edge_best_r.get((min(u, t_idx), max(u, t_idx)), 0.0)), 4),
                                        p_value=round(pval_u, 4),
                                        conditioning_set=other_names[:3],
                                        reason=(
                                            f"Multivariate causal test on {target_node} eliminates {cols[u]}: "
                                            f"marginal r={r_raw:+.2f} becomes non-significant (Wald p={pval_u:.3f}) "
                                            f"given {', '.join(other_names[:3])}."
                                        ),
                                        category="spurious_confounder",
                                    )
                                )
                except Exception:
                    pass
        else:
            nbrs = sorted(adj[t_idx])
            for u in list(nbrs):
                others = [v for v in adj[t_idx] if v != u]
                if len(others) >= 2:
                    r_full, p_full = _partial_correlation(Z, u, t_idx, others)
                    if (p_full > alpha or abs(r_full) < min_r_thresh) and len(adj[t_idx]) > 1:
                        adj[t_idx].discard(u)
                        adj[u].discard(t_idx)
                        r_raw = marginal_corr[(u, t_idx)]
                        if abs(r_raw) >= 0.16:
                            cond_names = [cols[c] for c in others]
                            pruned_logs.append(
                                PrunedEdgeLog(
                                    source=cols[u],
                                    target=target_node,
                                    raw_corr=round(r_raw, 4),
                                    partial_corr=round(r_full, 4),
                                    p_value=round(p_full, 4),
                                    conditioning_set=cond_names,
                                    reason=(
                                        f"Confounded/mediated by causal parents ({', '.join(cond_names)}): "
                                        f"marginal r={r_raw:+.2f} collapses to partial r={r_full:+.2f} (p={p_full:.3f})."
                                    ),
                                    category="spurious_confounder",
                                )
                            )

    # Step 3: Orientation into a strict DAG
    directed_edges: set[tuple[int, int]] = set()
    undirected_pairs: list[tuple[int, int]] = []

    for i in range(p):
        for j in range(i + 1, p):
            if j in adj[i]:
                undirected_pairs.append((i, j))

    # Helper scores for orientation
    # 3a. V-structure collider votes: i - k - j with i not adj j and k not in sepset(i,j) => i -> k <- j
    collider_votes: dict[tuple[int, int], int] = {}
    for k in range(p):
        nbrs_k = sorted(adj[k])
        for a_idx in range(len(nbrs_k)):
            for b_idx in range(a_idx + 1, len(nbrs_k)):
                u, v = nbrs_k[a_idx], nbrs_k[b_idx]
                if v not in adj[u]:
                    sep = sepsets.get((min(u, v), max(u, v)), [])
                    if k not in sep:
                        collider_votes[(u, k)] = collider_votes.get((u, k), 0) + 1
                        collider_votes[(v, k)] = collider_votes.get((v, k), 0) + 1

    # Score every undirected edge (i, j) to pick direction u -> v
    scored_edges: list[tuple[float, int, int, str]] = []
    for i, j in undirected_pairs:
        tier_i = node_meta[cols[i]].tier
        tier_j = node_meta[cols[j]].tier
        f_ij, p_ij = granger_stats[(i, j)]
        f_ji, p_ji = granger_stats[(j, i)]
        lingam_score = _lingam_direction_score(Z[:, i], Z[:, j])
        cv_ij = collider_votes.get((i, j), 0) - collider_votes.get((j, i), 0)

        # Priority 1: Target node is strictly a sink
        if cols[j] == target_node:
            src, dst = i, j
            method = "PC-FisherZ + Target Sink"
            score = 100.0
        elif cols[i] == target_node:
            src, dst = j, i
            method = "PC-FisherZ + Target Sink"
            score = 100.0
        # Priority 2: Domain/Physical tiers (if enabled)
        elif respect_domain_tiers and tier_i != tier_j:
            src, dst = (i, j) if tier_i < tier_j else (j, i)
            method = "PC-FisherZ + Tier Prior + Granger"
            score = 50.0 + abs(tier_i - tier_j)
        # Priority 3: Collider orientation
        elif cv_ij != 0:
            src, dst = (i, j) if cv_ij > 0 else (j, i)
            method = "PC-FisherZ + V-Structure"
            score = 20.0 + abs(cv_ij)
        # Priority 4: Temporal Granger precedence
        elif abs(f_ij - f_ji) > 2.0 and min(p_ij, p_ji) < 0.05:
            src, dst = (i, j) if f_ij > f_ji else (j, i)
            method = "Granger-F + PC-FisherZ"
            score = 10.0 + abs(f_ij - f_ji)
        # Priority 5: DirectLiNGAM non-Gaussian residual asymmetry
        else:
            src, dst = (i, j) if lingam_score >= 0 else (j, i)
            method = "PC-FisherZ + LiNGAM Asymmetry"
            score = 1.0 + abs(lingam_score)

        scored_edges.append((score, src, dst, method))

    # Add edges to NetworkX DiGraph in descending confidence order, flipping/preventing cycles
    G = nx.DiGraph()
    G.add_nodes_from(range(p))
    scored_edges.sort(key=lambda x: x[0], reverse=True)

    edge_methods: dict[tuple[int, int], str] = {}
    for _, src, dst, method in scored_edges:
        G.add_edge(src, dst)
        if nx.is_directed_acyclic_graph(G):
            directed_edges.add((src, dst))
            edge_methods[(src, dst)] = method
        else:
            G.remove_edge(src, dst)
            G.add_edge(dst, src)
            if nx.is_directed_acyclic_graph(G):
                directed_edges.add((dst, src))
                edge_methods[(dst, src)] = method + " (DAG Acyclicity)"
            else:
                G.remove_edge(dst, src)

    # Step 3.5: Lag-Augmented Parent Refinement (PCMCI-style)
    # Controls for autocorrelation (v_{t-1}) and lagged mediators (Pa_{t-1}) so indirect shortcuts
    # across lagged thermal/queue dynamics & autocorrelated root variables are cleanly eliminated.
    for v in range(p):
        if cols[v] == target_node:
            continue
        parents_v = sorted([u for u, ch in directed_edges if ch == v])
        if not parents_v:
            continue

        # Build lag-1 aligned matrices (rows 1..n-1)
        y_curr = Z[1:, v]
        y_prev = Z[:-1, v]
        to_remove: list[int] = []

        for u in list(parents_v):
            other_pars = [par for par in parents_v if par != u and par not in to_remove]
            # Restricted design: y_{t-1} + other_pars at t and t-1
            rest_cols = [y_prev]
            for par in other_pars:
                rest_cols.append(Z[1:, par])
                rest_cols.append(Z[:-1, par])
            X_rest = np.column_stack(rest_cols)

            # Unrestricted design adds u_t and u_{t-1}
            X_full = np.column_stack([X_rest, Z[1:, u], Z[:-1, u]])

            b_rest, _, _, _ = np.linalg.lstsq(X_rest, y_curr, rcond=None)
            b_full, _, _, _ = np.linalg.lstsq(X_full, y_curr, rcond=None)
            rss_r = float(np.sum((y_curr - X_rest @ b_rest) ** 2))
            rss_f = float(np.sum((y_curr - X_full @ b_full) ** 2))

            df_num = 2
            df_den = max(1, len(y_curr) - X_full.shape[1])
            if rss_f > 1e-12 and rss_r > rss_f:
                f_val = ((rss_r - rss_f) / df_num) / (rss_f / df_den)
                p_val = float(stats.f.sf(f_val, df_num, df_den))
            else:
                f_val, p_val = 0.0, 1.0

            eff_sum = abs(float(b_full[-2])) + abs(float(b_full[-1]))
            # Partial R^2 contribution of u given y_{t-1} and other parents
            part_r2 = max(0.0, (rss_r - rss_f) / max(1e-9, rss_r))

            if p_val > alpha or (eff_sum < 0.095 and part_r2 < 0.018):
                to_remove.append(u)
                directed_edges.discard((u, v))
                if G.has_edge(u, v):
                    G.remove_edge(u, v)
                r_raw = marginal_corr[(u, v)]
                if abs(r_raw) >= 0.14:
                    cond_names = [cols[o] for o in other_pars[:3]] + [f"{cols[v]}(t-1)"]
                    pruned_logs.append(
                        PrunedEdgeLog(
                            source=cols[u],
                            target=cols[v],
                            raw_corr=round(r_raw, 4),
                            partial_corr=round(float(np.sqrt(part_r2)), 4),
                            p_value=round(p_val, 4),
                            conditioning_set=cond_names,
                            reason=(
                                f"Lag-augmented PCMCI pruning: controlling for lagged state & parents "
                                f"({', '.join(cond_names)}) reduces partial R² to {part_r2:.3f} (p={p_val:.3f})."
                            ),
                            category="indirect_mediated" if other_pars else "spurious_confounder",
                        )
                    )

    # Step 4: Bootstrap confidence & structural standardized effect sizes
    rng = np.random.default_rng(seed)
    boot_counts: dict[tuple[int, int], int] = {e: 0 for e in directed_edges}
    boot_weights: dict[tuple[int, int], list[float]] = {e: [] for e in directed_edges}

    for _ in range(n_bootstrap):
        b_idx = rng.integers(0, n, size=n)
        Zb = Z[b_idx]
        for u, v in directed_edges:
            parents_v = [par for par, ch in directed_edges if ch == v]
            if not parents_v:
                continue
            X_p = Zb[:, parents_v]
            ridge = 1e-3 * np.eye(len(parents_v))
            betas = np.linalg.solve(X_p.T @ X_p + ridge, X_p.T @ Zb[:, v])
            pos = parents_v.index(u)
            b_uv = float(betas[pos])
            boot_weights[(u, v)].append(b_uv)
            if abs(b_uv) > 0.03:
                boot_counts[(u, v)] += 1

    # Fit full-sample structural standardized betas & raw slopes
    causal_edges: list[CausalEdge] = []
    for v in range(p):
        parents_v = sorted([u for u, ch in directed_edges if ch == v])
        if not parents_v:
            continue
        X_std = Z[:, parents_v]
        y_std = Z[:, v]
        ridge_s = 1e-4 * np.eye(len(parents_v))
        betas_std = np.linalg.solve(X_std.T @ X_std + ridge_s, X_std.T @ y_std)

        # Native unit OLS slope
        X_raw = np.column_stack([np.ones(n), raw_mat[:, parents_v]])
        b_raw, _, _, _ = np.linalg.lstsq(X_raw, raw_mat[:, v], rcond=None)

        for idx_p, u in enumerate(parents_v):
            w = float(betas_std[idx_p])
            raw_slope = float(b_raw[idx_p + 1])
            pair_key = (min(u, v), max(u, v))
            r_raw = marginal_corr[(u, v)]
            r_part = edge_best_r.get(pair_key, r_raw)
            pval = edge_best_p.get(pair_key, 0.01)
            f_uv, p_gr = granger_stats[(u, v)]
            lag = 1 if (p_gr < 0.05 and f_uv > 3.5) else 0

            bw = boot_weights[(u, v)]
            ci_lo = float(np.percentile(bw, 5)) if bw else w
            ci_hi = float(np.percentile(bw, 95)) if bw else w
            # Confidence combines bootstrap sign stability & statistical significance
            sign_stab = np.mean([1.0 if np.sign(x) == np.sign(w) and abs(x) > 0.025 else 0.0 for x in bw]) if bw else 0.8
            conf = float(np.clip(0.65 * sign_stab + 0.35 * (1.0 - min(1.0, pval * 4.0)), 0.15, 0.99))

            direction_word = "increases" if w >= 0 else "reduces"
            src_name, dst_name = cols[u], cols[v]
            causal_edges.append(
                CausalEdge(
                    source=src_name,
                    target=dst_name,
                    weight=round(w, 4),
                    raw_slope=round(raw_slope, 4),
                    p_value=round(float(pval), 6),
                    lag=lag,
                    granger_f=round(f_uv, 2) if f_uv > 0.5 else None,
                    partial_corr=round(float(r_part), 4),
                    raw_corr=round(float(r_raw), 4),
                    confidence=round(conf, 3),
                    ci_low=round(ci_lo, 4),
                    ci_high=round(ci_hi, 4),
                    method=edge_methods[(u, v)],
                    explanation=(
                        f"{node_meta[src_name].label} directly {direction_word} {node_meta[dst_name].label} "
                        f"(β={w:+.2f}, partial r={r_part:+.2f}, p={pval:.4f}, "
                        f"{'lagged ' if lag else ''}confidence {conf*100:.0f}%)."
                    ),
                    is_direct_to_target=(dst_name == target_node),
                )
            )

    causal_edges.sort(key=lambda e: (not e.is_direct_to_target, -abs(e.weight)))
    pruned_logs.sort(key=lambda l: -abs(l.raw_corr))

    return {
        "cols": cols,
        "causal_edges": causal_edges,
        "pruned_edges": pruned_logs,
        "dag": G,
        "topo_order": [cols[idx] for idx in nx.topological_sort(G)],
        "granger_stats": {f"{cols[u]}->{cols[v]}": round(f, 2) for (u, v), (f, p) in granger_stats.items() if p < 0.05},
        "min_r_thresh": round(min_r_thresh, 4),
    }
