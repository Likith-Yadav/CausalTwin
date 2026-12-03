# CausalTwin — Complete Architecture, Mathematics & Step-by-Step Guide

> **Challenge**: SNH-AI-01 — *CausalTwin: AI That Discovers Why a System Is Failing*  
> **Design Philosophy**: **Glass-Box Causal AI** — zero hidden magic; every statistical test, pruned link, structural equation, counterfactual ripple, and minimal intervention optimization step is inspectable both in code and live in the UI (`4. Inside CausalTwin`).

---

## 1. Why Traditional ML Fails (The Correlation Trap)

Suppose a CNC turbine experiences overheating failures. A conventional ML model (Random Forest / Logistic Regression / Gradient Boosting) learns $P(\text{Failure} \mid X_1, \dots, X_p)$ by minimizing observational prediction error.

That works for **prediction**, but fails catastrophically for **intervention**:
1. **Confounding ($A \leftarrow C \to B$)**: `Spindle_Load` drives both `Power_Draw` and `Bearing_Temp` $\to$ `Failure`. Because `Power_Draw` moves in lockstep with `Spindle_Load`, traditional ML assigns high feature importance to `Power_Draw`. Yet clamping `Power_Draw` (without changing `Spindle_Load`) produces **0% change** in failure probability.
2. **Downstream Symptoms ($X \to \text{Failure}, X \to \text{Alarm\_Rate}$)**: High `Acoustic_Vibration` triggers `Alarm_Rate`. Traditional ML sees `Alarm_Rate` is strongly correlated with `Failure`. Muting or throttling alarms hides the warning without preventing the mechanical breakdown.

**CausalTwin** solves this using **Pearl's Structural Causal Model (SCM)** framework combined with **temporal Granger causality** and **conditional independence testing**.

---

## 2. End-to-End 6-Stage Pipeline (`backend/app/engine/`)

### Stage 1: Heterogeneous Time-Series & Event Ingestion (`app/data/loader.py`)
Real systems emit both continuous sensor telemetry $X(t)$ and asynchronous discrete events $e = (t_e, \text{type}, \text{mag})$.
- **Event-to-Hazard Alignment**: Each discrete event stream is transformed into a continuous exponentially decaying hazard channel aligned to the telemetry timestamps:
  $$\text{Event}_k(t) = \max_{t_e \le t} \text{mag}(e) \cdot \exp\!\left(-\frac{t - t_e}{\tau_{\text{decay}}}\right)$$
- **Missingness Audit & Imputation**: Counts missing cells across every feature and target column, drops rows missing the target label, and fills feature gaps via chronological linear interpolation + median fallback (logging exact imputed counts in `DatasetOverview.imputation_summary`).

### Stage 2: Stationarity & Scale Audit (`check_stationarity`)
- Runs an **Augmented Dickey-Fuller (ADF)** unit-root test (`statsmodels.tsa.stattools.adfuller`) on each numeric series to flag stationary vs. trending channels ($p < 0.05$).
- Standardizes features ($z_i = (x_i - \mu_i)/\sigma_i$) for scale-invariant partial correlation and Granger screening.

### Stage 3: Naive Correlation & Traditional ML Baseline (`app/engine/baseline_ml.py`)
To make the contrast unmistakable, CausalTwin first builds an honest traditional ML baseline:
- **Strict Split-Before-Fit**: Chronological 75% train / 25% test split (with stratified fallback if a split lacks positive failures) *before* fitting `StandardScaler`.
- Trains both `RandomForestClassifier` (balanced class weights) and `LogisticRegression`, reporting held-out Test ROC-AUC, F1, Precision, Recall, and Permutation Importance.
- Extracts the full pairwise Pearson correlation graph so the UI can overlay spurious correlation edges directly against the causal DAG.

### Stage 4: Hybrid Temporal + Constraint-Based Causal Discovery (`app/engine/causal_discovery.py`)
1. **Lag-Screened Granger F-Test**: For every ordered pair $(X, Y)$, tests whether past lags $X_{t-1\dots t-L}$ reduce residual sum of squares of $Y_t$ beyond $Y_{t-1\dots t-L}$ alone:
   $$F = \frac{(\text{RSS}_{\text{restricted}} - \text{RSS}_{\text{full}}) / L}{\text{RSS}_{\text{full}} / (N - 2L - 1)}$$
2. **PC Conditional Independence Pruning (Fisher's $z$-Transform)**:
   Tests $X \perp Y \mid S$ for conditioning sets $S$ of size $0, 1, 2$ via OLS residualization:
   $$z = \frac{1}{2}\ln\!\left(\frac{1 + |r_{XY \mid S}|}{1 - |r_{XY \mid S}|}\right)\sqrt{N - |S| - 3}$$
   Whenever an edge with substantial raw correlation ($|r| \ge 0.16$) vanishes after conditioning on $S$ ($p > \alpha$ or $|r_{XY\mid S}| < r_{\min}$), CausalTwin removes it and writes a **Spurious Edge Forensic Log** entry explaining *which* confounder or mediator eliminated it.
3. **Target Markov Blanket Refinement**: On binary failure targets, runs regularized L2 logistic Fisher-information Wald tests across candidate parents to avoid separation instability and eliminate remaining confounded proxies.
4. **DAG Orientation & Acyclicity**:
   Orients edges using:
   - Terminal sink rule (target failure cannot cause upstream sensors)
   - Physical domain tiers (when enabled; e.g., exogenous/events $\to$ controls $\to$ physical states $\to$ failure)
   - Collider V-structures ($u - k - v$ with $u \perp v$ and $k \notin \text{sepset}(u, v) \implies u \to k \leftarrow v$)
   - Temporal Granger asymmetry ($F_{u\to v} > F_{v\to u}$)
   - DirectLiNGAM-inspired non-Gaussian residual independence asymmetry
   - Strict DAG cycle prevention via `networkx.is_directed_acyclic_graph`.
5. **PCMCI-Style Lag-Augmented Parent Pruning**: Controls for $Y_{t-1}$ and lagged parents $Pa(Y)_{t-1}$ so indirect lagged shortcuts ($A \to B \to C$) and independent autocorrelated drifts are cleanly pruned.
6. **Bootstrap Stability**: Resamples the dataset (`n_bootstrap`) to compute edge confidence scores and 90% edge weight confidence intervals.

### Stage 5: Structural Causal Model & Pearl Backdoor ATE (`app/engine/scm.py`)
For each non-target node $X_v$ with parents $Pa(v)$:
- Fits an interpretable Ridge linear structural equation $X_v = \beta_0 + \beta^\top X_{Pa(v)} + \varepsilon_v$ (and blends a `GradientBoostingRegressor` if nonlinear $R^2$ improves fit by $> 0.04$).
- Fits a calibrated failure probability head $P(Y = 1 \mid X_{Pa(Y)})$ blending degree-2 Polynomial Logistic Regression + Gradient Boosting.
- Computes each feature's **Average Treatment Effect (ATE)** via Pearl do-calculus:
  $$\text{ATE}(X) = \mathbb{E}\big[P(Y=1 \mid do(X = x + 0.5\sigma)) - P(Y=1 \mid do(X = x - 0.5\sigma))\big]$$
- Fits an ensemble of bootstrap SCM replicas to produce 95% counterfactual uncertainty intervals.

### Stage 6: Pearl Counterfactual Simulation & Minimal Intervention Optimizer (`simulator.py` & `optimizer.py`)
#### What-If Counterfactual Simulator (`do(X = x')`)
Follows Pearl's 3-step algorithm from any chosen failing incident state $x^{\text{obs}}$:
1. **Abduction**: Compute latent exogenous noise $\hat{\varepsilon}_v = x_v^{\text{obs}} - \hat{f}_v(x_{Pa(v)}^{\text{obs}})$ for every node.
2. **Action (Graph Surgery)**: Sever all incoming causal edges into intervened node(s) $I$ and clamp $x_k \leftarrow x_k^{\text{do}}$.
3. **Prediction**: Propagate values forward in topological order through descendants down to $P(\text{Failure} \mid do(X))$ and roll out a multi-step relaxation trajectory with bootstrap uncertainty bounds.

#### Minimal Intervention Optimizer
Solves the bounded minimum-effort counterfactual problem over actionable causal ancestors:
$$\min_{x'} \sum_{i \in \mathcal{A}} \frac{|x'_i - x_i^{\text{obs}}|}{\sigma_i} \quad \text{s.t.} \quad P(\text{Failure} \mid do(X = x')) \le \tau_{\text{target}}, \quad x'_i \in [\min_i, \max_i]$$
- Searches exact 1-parameter threshold crossings via dense grid + interval refinement.
- Solves 2-parameter joint L1 optimizations via bounded Powell search (`scipy.optimize.minimize`) for Pareto trade-off plans.
- Generates **Contrastive Trap Proofs** demonstrating quantitatively why changing high-correlation non-causal proxies yields $\approx 0$ risk reduction.

---

## 3. Supported Data Sources & Validation

| Source | Type | Highlights |
|---|---|---|
| `cnc_turbine` | Simulation Twin (Oracle Validated) | Coolant valve clog events, thermal lag, `Power_Draw` confounder & `Alarm_Rate` symptom traps (8-seed F1 **0.91 ± 0.06** with priors / **0.73 ± 0.12** without; Oracle fixes **10/10**) |
| `cloud_k8s` | Simulation Twin (Oracle Validated) | DB connection pool starvation, deploy memory leak events, `Log_Bytes_MBps` trap (8-seed F1 **0.76 ± 0.04** with priors / **0.70 ± 0.10** without) |
| `ev_battery` | Simulation Twin (Oracle Validated) | Fast-charge thermal stress, chiller cavitation events, `BMS_Ripple_mV` trap (8-seed F1 **0.81 ± 0.02** with priors / **0.56 ± 0.06** without; Oracle fixes **9/10**) |
| `real_ai4i2020` | Public Benchmark Dataset | 10,000-row UCI AI4I 2020 synthetic Predictive Maintenance benchmark (CC BY 4.0) with tool-reset event extraction & zero target-leakage |
| Custom Upload | User CSV / JSON | Upload any time-series CSV or `{ telemetry, events }` JSON, map target/timestamp/events/actionable knobs, and run full discovery |

---

## 4. Independent Oracle Validation, Priors & Modeling Disclosures
- **Oracle Validation (`backend/app/engine/oracle.py`)**: Evaluates recommended `do(X = x')` plans inside the exact ground-truth simulator equations (independent of discovered surrogates) and logs multi-incident fix success rates (`10/10` CNC, `9/10` EV) alongside `0.0 pts` trap effects.
- **Physical Domain Tiers Ablation (`respect_domain_tiers`)**: Domain ordering priors meaningfully prevent cyclic/symptom-to-cause reversals (`benchmarks.json` stores measured 8-seed `mean ± std` comparisons with priors ON vs. OFF).
- **Illustrative Trajectory Horizon (`t+0..t+24`)**: The multi-step risk rollout chart renders an illustrative exponential relaxation curve toward the SCM's counterfactual equilibrium rather than learned multi-step autoregressive dynamics.

---

## 5. Live Streaming & Continuous Causal Updating (`advance_stream_tick`)
The system supports continuous operation: when **Stream** or **Shock** is activated on a simulation twin, new telemetry batches and acute fault events stream in, rolling-window causal discovery re-evaluates edge weights, and newly emerged or strengthened causal pathways are highlighted immediately on both the 2D and 3D graphs.
