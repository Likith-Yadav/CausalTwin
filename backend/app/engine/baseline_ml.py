from __future__ import annotations

from typing import Any, Callable
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from app.models import BaselineVsCausalItem, CorrelationEdge, NaiveMLKnockout


def compute_naive_baseline(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    is_temporal: bool = True,
) -> dict[str, Any]:
    """
    Train traditional ML baseline (StandardScaler + RandomForest & LogisticRegression)
    using strict split-before-fit ordering to expose why correlation/ML feature importance
    diverges from true causal intervention effects.
    """
    X = df[feature_cols].astype(float).values
    y = df[target_col].astype(int).values
    n = len(df)

    # Strict chronological split for time-series (or stratified fallback if one split lacks positives)
    split_idx = int(n * 0.75)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        # Stratified fallback if chronological tail/head happens to have single class
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        if len(pos_idx) >= 4 and len(neg_idx) >= 4:
            p_cut = max(1, int(len(pos_idx) * 0.75))
            n_cut = max(1, int(len(neg_idx) * 0.75))
            tr_idx = np.concatenate([pos_idx[:p_cut], neg_idx[:n_cut]])
            te_idx = np.concatenate([pos_idx[p_cut:], neg_idx[n_cut:]])
            X_train, X_test = X[tr_idx], X[te_idx]
            y_train, y_test = y[tr_idx], y[te_idx]

    # Fit scaler strictly on training split only (prevents data leakage)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    ml_metrics: dict[str, float] = {
        "train_rows": float(len(X_train)),
        "test_rows": float(len(X_test)),
        "roc_auc": 0.5,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "accuracy": float(np.mean(y_test == 0)),
    }

    perm_imp = {c: 0.0 for c in feature_cols}

    if len(np.unique(y_train)) >= 2 and len(np.unique(y_test)) >= 2:
        rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=6,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        rf.fit(X_train_s, y_train)
        probs = rf.predict_proba(X_test_s)[:, 1]
        preds = (probs >= 0.5).astype(int)

        ml_metrics["roc_auc"] = round(float(roc_auc_score(y_test, probs)), 4)
        ml_metrics["f1"] = round(float(f1_score(y_test, preds, zero_division=0)), 4)
        ml_metrics["precision"] = round(float(precision_score(y_test, preds, zero_division=0)), 4)
        ml_metrics["recall"] = round(float(recall_score(y_test, preds, zero_division=0)), 4)
        ml_metrics["accuracy"] = round(float(accuracy_score(y_test, preds)), 4)

        # Also fit LogisticRegression for linear baseline comparison
        lr = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
        lr.fit(X_train_s, y_train)
        lr_probs = lr.predict_proba(X_test_s)[:, 1]
        ml_metrics["logreg_roc_auc"] = round(float(roc_auc_score(y_test, lr_probs)), 4)

        # Compute held-out permutation importance (normalized 0..1)
        perm = permutation_importance(
            rf, X_test_s, y_test, n_repeats=8, random_state=42, scoring="roc_auc"
        )
        raw_imp = np.maximum(0.0, perm.importances_mean)
        # Blend RF gini + permutation importance for stability on imbalanced tails
        blended = 0.65 * raw_imp + 0.35 * rf.feature_importances_
        total = float(blended.sum())
        if total > 1e-9:
            blended = blended / total
        for idx, col in enumerate(feature_cols):
            perm_imp[col] = round(float(blended[idx]), 4)

    # Marginal Pearson correlations with target
    corr_with_target: dict[str, float] = {}
    corr_pvals: dict[str, float] = {}
    for col in feature_cols:
        s = df[col].astype(float).values
        t_arr = df[target_col].astype(float).values
        if np.std(s) < 1e-9 or np.std(t_arr) < 1e-9:
            corr_with_target[col] = 0.0
            corr_pvals[col] = 1.0
        else:
            r, p = stats.pearsonr(s, t_arr)
            corr_with_target[col] = round(float(r), 4)
            corr_pvals[col] = float(p)

    # Full pairwise correlation matrix for "Correlation Graph" comparison view
    all_cols = feature_cols + [target_col]
    corr_matrix = df[all_cols].astype(float).corr().fillna(0.0)
    corr_edges: list[CorrelationEdge] = []
    n_obs = len(df)
    for i, u in enumerate(all_cols):
        for j in range(i + 1, len(all_cols)):
            v = all_cols[j]
            r = float(corr_matrix.loc[u, v])
            if abs(r) >= 0.22:
                # Two-sided t-test for correlation p-value
                t_stat = r * np.sqrt(max(1, n_obs - 2) / max(1e-9, 1.0 - r * r))
                pval = float(2.0 * stats.t.sf(abs(t_stat), df=max(1, n_obs - 2)))
                corr_edges.append(
                    CorrelationEdge(
                        source=u,
                        target=v,
                        corr=round(r, 4),
                        p_value=round(pval, 6),
                        is_spurious=False,  # Tagged later after causal DAG comparison
                    )
                )

    return {
        "ml_metrics": ml_metrics,
        "ml_importance": perm_imp,
        "corr_with_target": corr_with_target,
        "corr_pvals": corr_pvals,
        "corr_edges": corr_edges,
    }


def compute_naive_ml_knockout(
    df: pd.DataFrame,
    target_col: str,
    scm: Any,
    observed_state: dict[str, float],
    baseline_vs_causal: list[BaselineVsCausalItem],
    baseline_prob: float,
    target_risk: float = 0.15,
    oracle_eval_fn: Callable[[dict[str, float], dict[str, float]], tuple[float, float]] | None = None,
) -> NaiveMLKnockout | None:
    """
    Simulate what a standard correlational ML / SHAP counterfactual recommender suggests
    (intervening on the highest-correlating actionable symptom/trap), then test that
    naive advice under true do-calculus graph surgery and ground-truth physics oracle.
    """
    if target_col not in df.columns or len(np.unique(df[target_col].astype(int).values)) < 2:
        return None

    trap_candidates = [
        b
        for b in baseline_vs_causal
        if b.feature in observed_state
        and b.feature in scm.node_meta
        and scm.node_meta[b.feature].actionable
        and (
            scm.node_meta[b.feature].kind == "symptom"
            or b.trap_warning is not None
            or (abs(b.naive_corr) >= 0.20 and abs(b.causal_ate) < 0.03)
        )
    ]
    if not trap_candidates:
        return None

    trap_candidates.sort(
        key=lambda b: (
            0 if scm.node_meta[b.feature].kind == "symptom" else 1,
            -abs(b.naive_corr),
            -b.ml_importance,
        )
    )
    chosen = trap_candidates[0]
    col = chosen.feature
    meta = scm.node_meta[col]
    if meta.max_val <= meta.min_val:
        return None

    x_tr = df[[col]].astype(float).values
    y_tr = df[target_col].astype(int).values
    sc = StandardScaler().fit(x_tr)
    lr = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42).fit(sc.transform(x_tr), y_tr)

    cur_v = float(observed_state[col])
    grid = np.linspace(meta.min_val, meta.max_val, 35)
    grid_probs = lr.predict_proba(sc.transform(grid.reshape(-1, 1)))[:, 1]

    # Pick minimal-effort move on naive classifier that clears target_risk (else lowest naive prob)
    feasible_idx = [
        i for i, p in enumerate(grid_probs)
        if p <= max(target_risk, 0.18) and abs(float(grid[i]) - cur_v) >= 0.05 * max(1.0, abs(cur_v))
    ]
    if feasible_idx:
        best_i = min(feasible_idx, key=lambda i: abs(float(grid[i]) - cur_v))
    else:
        best_i = int(np.argmin(grid_probs))

    naive_val = float(grid[best_i])
    naive_pred = float(np.clip(grid_probs[best_i], 0.01, 0.99))

    # Ground truth evaluation: apply Naive ML's recommended value in Pearl do-calculus + Oracle
    _, actual_causal_prob, _, _ = scm.counterfactual_state(observed_state, {col: naive_val}, compute_ci=False)
    oracle_post: float | None = None
    if oracle_eval_fn is not None:
        _, o_post = oracle_eval_fn(observed_state, {col: naive_val})
        oracle_post = round(float(o_post), 4)

    pct_change = ((naive_val - cur_v) / max(1e-6, abs(cur_v))) * 100.0
    oracle_str = (
        f" and True Simulator confirms {oracle_post * 100:.1f}% failure!"
        if oracle_post is not None
        else " — actual causal failure risk barely moves."
    )
    summary = (
        f"Naive correlational ML (r={chosen.naive_corr:+.2f}) prescribes moving {meta.label} by "
        f"{pct_change:+.1f}% ({cur_v:.1f} → {naive_val:.1f} {meta.unit}), claiming {naive_pred * 100:.1f}% risk. "
        f"Under Pearl do(X) surgery, risk remains {actual_causal_prob * 100:.1f}%{oracle_str}"
    ).strip()

    return NaiveMLKnockout(
        node_id=col,
        label=meta.label,
        unit=meta.unit,
        current_value=round(cur_v, 3),
        naive_recommended_value=round(naive_val, 3),
        pct_change=round(pct_change, 1),
        naive_corr=round(float(chosen.naive_corr), 2),
        naive_predicted_prob=round(naive_pred, 4),
        actual_causal_prob=round(float(actual_causal_prob), 4),
        oracle_post_prob=oracle_post,
        summary=summary,
    )
