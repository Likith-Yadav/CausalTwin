from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from app.models import CorrelationEdge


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
