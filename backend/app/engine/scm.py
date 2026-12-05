from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from app.models import NodeMetadata, StructuralDriftNode, StructuralEquation, StructuralHealthSummary


@dataclass
class NodeMechanism:
    node: str
    parents: list[str]
    ridge: Ridge | None
    nonlinear: GradientBoostingRegressor | None
    blend_nonlinear: float
    intercept: float
    coefficients: dict[str, float]
    r2_score: float
    nonlinear_r2: float | None
    residual_std: float


@dataclass
class TargetRiskHead:
    node: str
    parents: list[str]
    scaler: StandardScaler
    poly: PolynomialFeatures
    logreg: LogisticRegression
    gb_clf: GradientBoostingClassifier | None
    blend_gb: float
    base_rate: float


@dataclass
class BootstrapSCMReplica:
    node_betas: dict[str, tuple[list[str], float, np.ndarray]]
    target_scaler: StandardScaler
    target_logreg: LogisticRegression


class StructuralCausalModel:
    """
    Fitted Structural Causal Model supporting:
      - Pearl's 3-step Counterfactual Inference (Abduction -> Graph Surgery -> Prediction)
      - Backdoor Average Treatment Effect (ATE) estimation via do-calculus
      - Bootstrap uncertainty intervals over interventions
    """

    def __init__(
        self,
        df: pd.DataFrame,
        node_meta: dict[str, NodeMetadata],
        dag: nx.DiGraph,
        cols: list[str],
        target_node: str,
        use_nonlinear: bool = True,
        n_bootstrap: int = 25,
        seed: int = 42,
    ) -> None:
        self.df = df
        self.node_meta = node_meta
        self.dag = dag
        self.cols = cols
        self.idx_map = {c: i for i, c in enumerate(cols)}
        self.target_node = target_node
        self.use_nonlinear = use_nonlinear
        self.topo_order = [cols[i] for i in nx.topological_sort(dag)]

        self.mechanisms: dict[str, NodeMechanism] = {}
        self.structural_equations: list[StructuralEquation] = []
        self.target_head: TargetRiskHead | None = None
        self.bootstrap_replicas: list[BootstrapSCMReplica] = []

        self._fit(n_bootstrap=n_bootstrap, seed=seed)

    def _fit(self, n_bootstrap: int, seed: int) -> None:
        n = len(self.df)
        for node in self.topo_order:
            n_idx = self.idx_map[node]
            parent_idxs = sorted(list(self.dag.predecessors(n_idx)))
            parents = [self.cols[p] for p in parent_idxs]

            if node == self.target_node:
                self._fit_target_head(parents)
                continue

            y = self.df[node].astype(float).values
            if not parents:
                std_y = float(np.std(y))
                self.mechanisms[node] = NodeMechanism(
                    node=node,
                    parents=[],
                    ridge=None,
                    nonlinear=None,
                    blend_nonlinear=0.0,
                    intercept=float(np.mean(y)),
                    coefficients={},
                    r2_score=0.0,
                    nonlinear_r2=None,
                    residual_std=std_y,
                )
                continue

            X = self.df[parents].astype(float).values
            ridge = Ridge(alpha=1e-2)
            ridge.fit(X, y)
            y_lin = ridge.predict(X)
            r2_lin = max(0.0, float(r2_score(y, y_lin)))
            res_std = float(np.std(y - y_lin))

            nl_model: GradientBoostingRegressor | None = None
            nl_r2: float | None = None
            blend = 0.0
            if self.use_nonlinear and n >= 80:
                nl_model = GradientBoostingRegressor(
                    n_estimators=45, max_depth=3, learning_rate=0.08, subsample=0.85, random_state=seed
                )
                nl_model.fit(X, y)
                y_nl = nl_model.predict(X)
                nl_r2 = max(0.0, float(r2_score(y, y_nl)))
                if nl_r2 - r2_lin > 0.04:
                    blend = 0.55

            coefs = {p: round(float(c), 4) for p, c in zip(parents, ridge.coef_)}
            intercept = float(ridge.intercept_)

            terms = [f"{intercept:.2f}"]
            for p, c in coefs.items():
                sign = "+" if c >= 0 else "-"
                terms.append(f"{sign} {abs(c):.3f}*{p}")
            formula = f"{node} = " + " ".join(terms)

            self.mechanisms[node] = NodeMechanism(
                node=node,
                parents=parents,
                ridge=ridge,
                nonlinear=nl_model,
                blend_nonlinear=blend,
                intercept=intercept,
                coefficients=coefs,
                r2_score=round(r2_lin, 4),
                nonlinear_r2=round(nl_r2, 4) if nl_r2 is not None else None,
                residual_std=round(res_std, 4),
            )
            self.structural_equations.append(
                StructuralEquation(
                    node=node,
                    parents=parents,
                    intercept=round(intercept, 4),
                    coefficients=coefs,
                    r2_score=round(r2_lin, 4),
                    residual_std=round(res_std, 4),
                    formula_str=formula,
                    nonlinear_r2=round(nl_r2, 4) if nl_r2 is not None else None,
                )
            )

        # Fit bootstrap SCM replicas for counterfactual confidence intervals
        rng = np.random.default_rng(seed)
        n_rep = min(20, max(8, n_bootstrap))
        y_target = self.df[self.target_node].astype(int).values
        t_parents = self.target_head.parents if self.target_head else []

        for _ in range(n_rep):
            b_idx = rng.integers(0, n, size=n)
            df_b = self.df.iloc[b_idx]
            node_betas: dict[str, tuple[list[str], float, np.ndarray]] = {}
            for node, mech in self.mechanisms.items():
                if not mech.parents:
                    continue
                Xb = df_b[mech.parents].astype(float).values
                yb = df_b[node].astype(float).values
                rg = Ridge(alpha=1e-2).fit(Xb, yb)
                node_betas[node] = (mech.parents, float(rg.intercept_), rg.coef_.copy())

            if t_parents and len(np.unique(df_b[self.target_node].values)) >= 2:
                Xt = df_b[t_parents].astype(float).values
                yt = df_b[self.target_node].astype(int).values
                sc = StandardScaler().fit(Xt)
                lr = LogisticRegression(max_iter=400, C=2.0).fit(sc.transform(Xt), yt)
                self.bootstrap_replicas.append(
                    BootstrapSCMReplica(node_betas=node_betas, target_scaler=sc, target_logreg=lr)
                )

    def _fit_target_head(self, parents: list[str]) -> None:
        y = self.df[self.target_node].astype(int).values
        base_rate = float(np.mean(y))
        if not parents:
            # Fallback to all non-target nodes if DAG isolated target
            parents = [c for c in self.cols if c != self.target_node][:2]

        X = self.df[parents].astype(float).values
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        poly = PolynomialFeatures(degree=2 if len(parents) <= 5 else 1, include_bias=False)
        Xp = poly.fit_transform(Xs)

        logreg = LogisticRegression(max_iter=500, C=1.5, random_state=42)
        gb_clf: GradientBoostingClassifier | None = None
        blend_gb = 0.0

        if len(np.unique(y)) >= 2:
            logreg.fit(Xp, y)
            if self.use_nonlinear:
                gb_clf = GradientBoostingClassifier(
                    n_estimators=45, max_depth=2, learning_rate=0.08, subsample=0.85, random_state=42
                )
                gb_clf.fit(Xs, y)
                blend_gb = 0.35

            # Extract readable linear approximation for structural equation display
            lin_lr = LogisticRegression(max_iter=400, C=1.5, random_state=42).fit(Xs, y)
            coefs = {p: round(float(c), 4) for p, c in zip(parents, lin_lr.coef_[0])}
            intercept = float(lin_lr.intercept_[0])
            terms = [f"{intercept:.2f}"] + [
                f"{'+' if c >= 0 else '-'} {abs(c):.3f}*z({p})" for p, c in coefs.items()
            ]
            formula = f"logit(P({self.target_node}=1)) = " + " ".join(terms)
            probs = logreg.predict_proba(Xp)[:, 1]
            pseudo_r2 = max(0.0, float(1.0 - np.var(y - probs) / max(1e-9, np.var(y))))
        else:
            coefs = {p: 0.0 for p in parents}
            intercept = -3.0
            formula = f"P({self.target_node}=1) = {base_rate:.3f}"
            pseudo_r2 = 0.0

        self.target_head = TargetRiskHead(
            node=self.target_node,
            parents=parents,
            scaler=scaler,
            poly=poly,
            logreg=logreg,
            gb_clf=gb_clf,
            blend_gb=blend_gb,
            base_rate=base_rate,
        )
        self.structural_equations.append(
            StructuralEquation(
                node=self.target_node,
                parents=parents,
                intercept=round(intercept, 4),
                coefficients=coefs,
                r2_score=round(pseudo_r2, 4),
                residual_std=0.0,
                formula_str=formula,
                nonlinear_r2=None,
            )
        )

    def predict_mechanism(self, node: str, state: dict[str, float]) -> float:
        mech = self.mechanisms[node]
        if not mech.parents or mech.ridge is None:
            return mech.intercept
        x_vec = np.array([[state[p] for p in mech.parents]], dtype=float)
        y_lin = float(mech.ridge.predict(x_vec)[0])
        if mech.nonlinear is not None and mech.blend_nonlinear > 0:
            y_nl = float(mech.nonlinear.predict(x_vec)[0])
            return (1.0 - mech.blend_nonlinear) * y_lin + mech.blend_nonlinear * y_nl
        return y_lin

    def predict_target_prob(self, state: dict[str, float]) -> float:
        head = self.target_head
        if head is None:
            return 0.0
        if not hasattr(head.logreg, "classes_") or len(head.logreg.classes_) < 2:
            return head.base_rate
        x_vec = np.array([[state[p] for p in head.parents]], dtype=float)
        xs = head.scaler.transform(x_vec)
        xp = head.poly.transform(xs)
        p_lr = float(head.logreg.predict_proba(xp)[0, 1])
        if head.gb_clf is not None and head.blend_gb > 0:
            p_gb = float(head.gb_clf.predict_proba(xs)[0, 1])
            return float(np.clip((1.0 - head.blend_gb) * p_lr + head.blend_gb * p_gb, 0.001, 0.999))
        return float(np.clip(p_lr, 0.001, 0.999))

    def counterfactual_state(
        self,
        observed_state: dict[str, float],
        interventions: dict[str, float],
        compute_ci: bool = True,
    ) -> tuple[dict[str, float], float, float, float]:
        """
        Execute Pearl's 3-step Counterfactual Algorithm on observed_state:
          1. Abduction: compute latent noise eps_v = obs_v - f_v(obs_Pa(v))
          2. Action: clamp v = interventions[v] (severing incoming arrows)
          3. Prediction: propagate in topological order to all descendants & target_node
        Returns (cf_state, prob, ci_low, ci_high).
        """
        # Step 1: Abduction on observed state
        abduced_noise: dict[str, float] = {}
        for node in self.topo_order:
            if node == self.target_node:
                continue
            mech = self.mechanisms[node]
            if mech.parents:
                abduced_noise[node] = observed_state[node] - self.predict_mechanism(node, observed_state)
            else:
                abduced_noise[node] = 0.0

        # Step 2 & 3: Action + Forward Topological Propagation
        cf = dict(observed_state)
        for node in self.topo_order:
            if node == self.target_node:
                continue
            if node in interventions:
                meta = self.node_meta[node]
                cf[node] = float(np.clip(interventions[node], meta.min_val, meta.max_val))
            else:
                mech = self.mechanisms[node]
                if mech.parents:
                    pred = self.predict_mechanism(node, cf) + abduced_noise[node]
                    meta = self.node_meta[node]
                    cf[node] = float(np.clip(pred, meta.min_val, meta.max_val))

        cf_prob = self.predict_target_prob(cf)
        cf[self.target_node] = cf_prob

        # Bootstrap uncertainty band across replicas (skipped during fast inner search loops)
        rep_probs: list[float] = []
        if compute_ci:
            for rep in self.bootstrap_replicas:
                cf_r = dict(observed_state)
                for node in self.topo_order:
                    if node == self.target_node:
                        continue
                    if node in interventions:
                        meta = self.node_meta[node]
                        cf_r[node] = float(np.clip(interventions[node], meta.min_val, meta.max_val))
                    elif node in rep.node_betas:
                        pars, inter, coef = rep.node_betas[node]
                        obs_pred = inter + float(np.dot([observed_state[p] for p in pars], coef))
                        eps_r = observed_state[node] - obs_pred
                        new_pred = inter + float(np.dot([cf_r[p] for p in pars], coef)) + eps_r
                        meta = self.node_meta[node]
                        cf_r[node] = float(np.clip(new_pred, meta.min_val, meta.max_val))
                t_pars = self.target_head.parents if self.target_head else []
                if t_pars:
                    xr = np.array([[cf_r[p] for p in t_pars]], dtype=float)
                    pr = float(rep.target_logreg.predict_proba(rep.target_scaler.transform(xr))[0, 1])
                    rep_probs.append(float(np.clip(pr, 0.001, 0.999)))

        if rep_probs:
            # Center bootstrap spread around main cf_prob so CI tracks structural uncertainty smoothly
            half_lo = max(0.01, float(np.median(rep_probs) - np.percentile(rep_probs, 10)))
            half_hi = max(0.01, float(np.percentile(rep_probs, 90) - np.median(rep_probs)))
            ci_low = float(np.clip(cf_prob - half_lo, 0.001, cf_prob))
            ci_high = float(np.clip(cf_prob + half_hi, cf_prob, 0.999))
        else:
            ci_low = float(max(0.001, cf_prob - 0.035))
            ci_high = float(min(0.999, cf_prob + 0.035))

        return cf, cf_prob, ci_low, ci_high

    def compute_population_ate(self, feature: str, sample_rows: int = 32) -> tuple[float, float]:
        """
        Estimate Average Treatment Effect (ATE) of do(feature = +0.5 SD) vs do(feature = -0.5 SD)
        averaged across representative system states.
        """
        meta = self.node_meta[feature]
        std = max(1e-6, meta.baseline_std)
        n = len(self.df)
        step = max(1, n // sample_rows)
        sub = self.df.iloc[::step]

        diffs: list[float] = []
        for _, row in sub.iterrows():
            obs = {c: float(row[c]) for c in self.cols}
            val_hi = float(np.clip(obs[feature] + 0.5 * std, meta.min_val, meta.max_val))
            val_lo = float(np.clip(obs[feature] - 0.5 * std, meta.min_val, meta.max_val))
            _, p_hi, _, _ = self.counterfactual_state(obs, {feature: val_hi}, compute_ci=False)
            _, p_lo, _, _ = self.counterfactual_state(obs, {feature: val_lo}, compute_ci=False)
            diffs.append(p_hi - p_lo)

        ate = float(np.mean(diffs)) if diffs else 0.0
        return round(ate, 4), round(abs(ate) * 100.0, 2)

    def compute_structural_drift(self, state: dict[str, float]) -> StructuralHealthSummary:
        """Audit live observations against learned structural equations X_v = f(Pa(v)) via residual z-scores."""
        drift_nodes: list[StructuralDriftNode] = []
        for node in self.topo_order:
            if node == self.target_node or node not in state:
                continue
            mech = self.mechanisms.get(node)
            if not mech or not mech.parents:
                continue
            actual = float(state[node])
            expected = float(self.predict_mechanism(node, state))
            meta = self.node_meta[node]
            denom = max(1e-3, mech.residual_std, 0.04 * max(1e-3, meta.baseline_std))
            z = float(abs(actual - expected) / denom)
            status = "drift" if z >= 3.0 else "elevated" if z >= 2.0 else "nominal"
            drift_nodes.append(
                StructuralDriftNode(
                    node_id=node,
                    label=meta.label,
                    unit=meta.unit,
                    actual=round(actual, 2),
                    expected=round(expected, 2),
                    residual_std=round(denom, 3),
                    z_score=round(z, 2),
                    status=status,
                )
            )

        drift_nodes.sort(key=lambda d: -d.z_score)
        top = drift_nodes[:5]
        max_z = top[0].z_score if top else 0.0
        overall = "drift" if max_z >= 3.0 else "elevated" if max_z >= 2.0 else "nominal"
        if overall == "nominal":
            summary = f"All {len(drift_nodes)} structural mechanisms match learned physics (max |z| = {max_z:.2f}σ)."
        else:
            lead = top[0]
            summary = (
                f"Residual spike (+{lead.z_score:.1f}σ) on {lead.label}: observed {lead.actual:.1f} vs "
                f"expected {lead.expected:.1f} {lead.unit}."
            ).strip()

        return StructuralHealthSummary(
            overall_status=overall,
            max_z_score=round(max_z, 2),
            summary=summary,
            nodes=top,
        )
