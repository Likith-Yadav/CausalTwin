# CausalTwin — Complete System Handbook, Math Reference & Demo Guide

> **Challenge**: **SNH-AI-01 — *CausalTwin: AI That Discovers Why a System Is Failing*** (SNH'26 · Track 1: Artificial Intelligence)  
> **Core Principle**: **Glass-Box Causal AI** — Move from passive correlation (*"what fails"*) to active causal intervention (*"why it fails & what smallest action prevents it"*), with every formula, test, pruned edge, and counterfactual ripple fully inspectable.

---

## Table of Contents
1. [The Problem We Are Solving](#1-the-problem-we-are-solving)
2. [How CausalTwin Solves It (System Architecture)](#2-how-causaltwin-solves-it-system-architecture)
3. [Complete Mathematical Engine (6-Stage White-Box Pipeline)](#3-complete-mathematical-engine-6-stage-white-box-pipeline)
4. [All Built-In Twin Simulations, Public Benchmark & Custom Upload](#4-all-built-in-twin-simulations-public-benchmark--custom-upload)
5. [Complete Website Guide (Every Screen, Node, Edge, Trap & Control)](#5-complete-website-guide-every-screen-node-edge-trap--control)
6. [How to Use CausalTwin & Find the Minimal Fix](#6-how-to-use-causaltwin--find-the-minimal-fix)
7. [3-Minute Hackathon Demonstration Script & Judge Q&A](#7-3-minute-hackathon-demonstration-script--judge-qa)
8. [Running, API Endpoints & Verification](#8-running-api-endpoints--verification)

---

## 1. The Problem We Are Solving

Traditional machine learning models (Random Forests, Gradient Boosting, Logistic Regression, Neural Nets) estimate conditional associations:

$$P(\text{Failure} \mid X_1, X_2, \dots, X_p)$$

While great for forecasting *whether* a failure will occur, observational ML fails when an operator asks: **"Which control lever should I change, and by how much, to prevent this failure?"**

### Two Classic Traps That Fool Traditional ML
1. **Confounder Trap ($A \leftarrow C \to B$)**:
   In a CNC turbine, `Spindle_Load` and `Ambient_Temp` simultaneously raise `Power_Draw` and drive `Bearing_Temp` $\to$ `Failure`. Because `Power_Draw` moves tightly with `Failure` (Pearson $r \approx +0.58$), traditional ML assigns it high importance. Yet artificially reducing or clamping `Power_Draw` without changing `Spindle_Load` produces **0.0 percentage-point reduction** in failure risk.
2. **Downstream Symptom Trap ($X \to \text{Failure}$ and $X \to \text{Symptom}$)**:
   High `Acoustic_Vibration` causes both `Failure` and high `Alarm_Rate` ($r \approx +0.55$ with failure). Silencing or lowering `Alarm_Rate` hides the warning without fixing the physical vibration or overheating.

**Challenge SNH-AI-01 Requirements Solved by CausalTwin**:
- Ingest heterogeneous **time-series telemetry** and **discrete event logs**.
- Discover causal relationships and separate **correlation** from **intervention-based causality**.
- Simulate **"what-if" interventions** ($do(X = x)$) and propagate downstream effects.
- Recommend the **smallest intervention** capable of mitigating failure, with **confidence intervals** and **explanations**, across both **simulated twins** and **public benchmark / custom datasets**.

---

## 2. How CausalTwin Solves It (System Architecture)

```
  [Time-Series Telemetry + Asynchronous Events (Simulation / AI4I 2020 / Custom CSV-JSON)]
                                         │
                                         ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ 1. Heterogeneous Alignment, Missingness Audit & ADF Stationarity Check    │
  │ 2. Chronological Traditional ML Baseline (RandomForest + LogReg + Corr)   │
  │ 3. Hybrid Causal Discovery (Granger F + PC Fisher-Z + LiNGAM + PCMCI)     │
  │ 4. Structural Causal Model (Ridge/GBR Mechanisms + Poly-Logit/GBR Risk)   │
  │ 5. Pearl Do-Calculus Simulator (Abduction → Graph Surgery → Prediction)   │
  │ 6. Bounded L1 Minimal Intervention Optimizer + Contrastive Trap Proofs    │
  └────────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
            FastAPI Backend (port 8000) ◄──► Interactive React + SVG UI
```

### Key Codebase Files
- [`backend/app/data/scenarios.py`](backend/app/data/scenarios.py): Three dynamic Digital Twin generators (`cnc_turbine`, `cloud_k8s`, `ev_battery`) with known ground-truth DAGs + live streaming tick generation.
- [`backend/app/data/loader.py`](backend/app/data/loader.py): Real UCI AI4I 2020 loader (`real_ai4i2020`), custom CSV/JSON inspector & mapper, event-to-hazard conversion, missingness handler, ADF stationarity audit.
- [`backend/app/engine/baseline_ml.py`](backend/app/engine/baseline_ml.py): Chronological split ML baseline & pairwise Pearson correlation graph.
- [`backend/app/engine/causal_discovery.py`](backend/app/engine/causal_discovery.py): Hybrid Granger + PC + LiNGAM + PCMCI discovery, bootstrap confidence, and Spurious Edge Forensic Log.
- [`backend/app/engine/scm.py`](backend/app/engine/scm.py): Structural Causal Model fitting, Pearl Backdoor Population ATE, and bootstrap counterfactual ensemble.
- [`backend/app/engine/simulator.py`](backend/app/engine/simulator.py): Graph surgery (`do(X=x)`), wave-depth tracking, counterfactual deltas, and multi-step trajectory rollout.
- [`backend/app/engine/optimizer.py`](backend/app/engine/optimizer.py): Minimal L1 1-knob & 2-knob intervention solver, Pareto alternatives, and contrastive trap proofs.
- [`backend/app/engine/pipeline.py`](backend/app/engine/pipeline.py): Master 6-stage orchestrator, white-box trace builder, and live streaming update handler.
- [`frontend/src/components/`](frontend/src/App.tsx): React + TypeScript + Tailwind UI (`HeaderBar`, `TwinWorkspace`, `CausalGraphCanvas`, `TwinSidebar`, `DataStudio`, `WhiteBoxPipeline`, `DemoGuideModal`).

---

## 3. Complete Mathematical Engine (6-Stage White-Box Pipeline)

### Stage 1: Heterogeneous Ingestion & Event Alignment
Discrete asynchronous system events (e.g., `COOLANT_VALVE_CLOG`, `DEPLOY_MEMORY_LEAK`, `THERMAL_LOOP_CAVITATION`, or user-mapped categorical event columns) are aligned onto the time-series index via exponential hazard decay:

$$\text{Event}_k(t) = \max_{t_e \le t} \; \text{magnitude}(e) \cdot \exp\!\left(-\frac{t - t_e}{\tau_{\text{decay}}}\right)$$

Missingness is audited explicitly: rows missing the target outcome are dropped, while missing numeric telemetry cells are filled using chronological linear interpolation followed by median fallback (`preprocess_telemetry_and_events`).

### Stage 2: Stationarity & Standardization
- Each numeric channel is tested using the **Augmented Dickey-Fuller (ADF)** unit-root test (`adfuller(..., autolag="AIC")`):
  $$\Delta y_t = \alpha + \gamma y_{t-1} + \sum_{j=1}^{p} \beta_j \Delta y_{t-j} + \varepsilon_t$$
  Channels with $p < 0.05$ are flagged `STATIONARY`; slower seasonal/drifting channels are flagged `TREND`.
- All features are standardized ($z_i = (x_i - \mu_i)/\sigma_i$) prior to partial correlation and Granger testing.

### Stage 3: Naive Correlation & Traditional ML Baseline
To expose traditional ML blind spots honestly without data leakage:
1. Data is split **chronologically (75% train / 25% test)** *before* fitting `StandardScaler` (with stratified fallback only if either split lacks both classes).
2. Trains a balanced `RandomForestClassifier` (120 trees, `max_depth=6`) and a balanced `LogisticRegression`, reporting held-out Test ROC-AUC, F1, Precision, Recall, and Accuracy.
3. Computes held-out **Permutation Importance** (blended 65% permutation drop in test ROC-AUC + 35% Gini importance).
4. Builds the **Raw Pairwise Correlation Graph** for all pairs with $|r| \ge 0.22$ using Pearson's $r$ and two-sided $t$-test $p$-values.

### Stage 4: Hybrid Temporal + Constraint-Based Causal Discovery
1. **Lagged Temporal Granger F-Test**:
   For every ordered pair $(X, Y)$ up to `max_lag` ($L$, default $2$), compares restricted autoregression ($Y_t \sim Y_{t-1\dots t-L}$) against unrestricted regression adding $X_{t-1\dots t-L}$:
   $$F = \frac{(\text{RSS}_{\text{rest}} - \text{RSS}_{\text{unrest}}) / L}{\text{RSS}_{\text{unrest}} / (N - 2L - 1)}$$
2. **PC Skeleton Discovery via Fisher's $z$-Test of Partial Correlation**:
   For conditioning sets $S$ of size $0, 1, 2$ (excluding common temporal descendants / colliders and excluding the target node when testing feature pairs to prevent Berkson's bias):
   - Computes exact OLS residual partial correlation $r_{XY \mid S}$ (plus quadratic residual nonlinear screening $\text{corr}(r_i^2, r_j)$ when enabled for target links).
   - Evaluates Fisher's $z$-statistic:
     $$z = \frac{1}{2} \ln\!\left(\frac{1 + |r_{XY \mid S}|}{1 - |r_{XY \mid S}|}\right) \sqrt{N - |S| - 3}$$
   - Prunes the edge if $p > \alpha$ (default $\alpha = 0.05$) or $|r_{\text{eff}}| < r_{\min}$, where $r_{\min} = \max\!\left(0.035,\; \min\!\left(0.065,\; \frac{1.5}{\sqrt{N}}\right)\right)$.
   - Every pruned edge with $|r_{\text{raw}}| \ge 0.16$ is logged in `PrunedEdgeLog` categorized as `spurious_confounder`, `indirect_mediated`, or `insignificant`.
3. **Target Markov Blanket Refinement**:
   When the target outcome is binary (`0`/`1`), fits a regularized L2 `LogisticRegression` ($C = 1.5$) across candidate target parents and computes Fisher-information diagonal Wald $z$-statistics to eliminate remaining confounded proxies cleanly without MLE separation failures.
4. **5-Priority DAG Orientation & Acyclicity Enforcement**:
   Edges are oriented strictly into a DAG (`nx.is_directed_acyclic_graph`) in descending confidence order:
   1. Target node is strictly a terminal sink.
   2. Physical/domain tiers (when enabled: Exogenous/Event $\to$ Controls $\to$ Intermediate States $\to$ Downstream Indicators/Symptoms $\to$ Target).
   3. Collider V-structures ($u - k - v$ with $u \perp v$ and $k \notin \text{sepset}(u,v) \implies u \to k \leftarrow v$).
   4. Temporal Granger asymmetry ($F_{u\to v} > F_{v\to u}$).
   5. DirectLiNGAM-inspired non-Gaussian residual independence asymmetry.
5. **PCMCI-Style Lag-Augmented Parent Pruning**:
   For each non-target node $v$ with candidate parents $Pa(v)$, tests the joint $F$-statistic of $[u_t, u_{t-1}]$ predicting $v_t$ while controlling for $v_{t-1}$ and $[Pa(v)_t, Pa(v)_{t-1}] \setminus \{u\}$. This removes indirect lagged shortcuts and independent autocorrelated drift.
6. **Bootstrap Stability**:
   Resamples $N$ rows `n_bootstrap` times (default $25$), fitting parent Ridge regressions to produce edge confidence scores (`0.15`–`0.99`) and 5th–95th percentile weight intervals.

### Stage 5: Structural Causal Model (SCM) & Backdoor ATE
- **Node Mechanisms**: Each node $X_v$ with parents $Pa(v)$ fits an interpretable Ridge equation:
  $$X_v = \beta_0 + \sum_{u \in Pa(v)} \beta_u X_u + \varepsilon_v$$
  If `use_nonlinear=True` ($N \ge 80$) and a `GradientBoostingRegressor` improves $R^2$ by $> 0.04$, predictions smoothly blend $0.45 \cdot \hat{f}_{\text{Ridge}} + 0.55 \cdot \hat{f}_{\text{GBR}}$.
- **Target Failure Head**: Models $P(Y = 1 \mid X_{Pa(Y)})$ by blending degree-2 `PolynomialFeatures` + `LogisticRegression` (65%) with `GradientBoostingClassifier` (35%), giving both smooth out-of-distribution extrapolation under strong interventions and nonlinear threshold fidelity.
- **Population Backdoor ATE**: Estimates each feature's true causal effect across representative states:
  $$\text{ATE}(X) = \mathbb{E}\big[P(Y=1 \mid do(X = x + 0.5\sigma_X)) - P(Y=1 \mid do(X = x - 0.5\sigma_X))\big]$$

### Stage 6: Pearl Counterfactual Simulation & Minimal Intervention Search
#### Counterfactual Inference (`do(X = x')`)
Given an observed failing snapshot $x^{\text{obs}}$:
1. **Abduction**: Recover each node's exogenous latent residual $\hat{\varepsilon}_v = x_v^{\text{obs}} - \hat{f}_v(x_{Pa(v)}^{\text{obs}})$.
2. **Action (Graph Surgery)**: Sever all incoming causal edges into intervened node(s) $I$ and clamp $x_k \leftarrow \text{clip}(x_k^{\text{do}}, \min_k, \max_k)$.
3. **Prediction**: Propagate forward in topological order through descendants:
   $$x_v^{\text{cf}} = \text{clip}\!\left(\hat{f}_v(x_{Pa(v)}^{\text{cf}}) + \hat{\varepsilon}_v,\; \min_v,\; \max_v\right)$$
   and evaluate $P(Y = 1 \mid x_{Pa(Y)}^{\text{cf}})$ plus 20 bootstrap SCM replicas for 10th–90th percentile counterfactual uncertainty bands and a multi-step horizon trajectory ($t+0 \dots t+H$).

#### Minimal Intervention Optimization
Searches over unlocked actionable causal ancestors $\mathcal{A}$ of the target node to solve:
$$\min_{x'} \sum_{i \in \mathcal{A}} \frac{|x'_i - x_i^{\text{obs}}|}{\sigma_i} \quad \text{s.t.} \quad P(\text{Failure} \mid do(X = x')) \le \tau_{\text{target}}, \quad x'_i \in [\min_i, \max_i]$$
- Sweeps a 65-point grid + 25-point boundary refinement for every single-lever fix.
- Solves bounded Powell optimization (`scipy.optimize.minimize`) across top causal pairs for 2-lever Pareto alternatives.
- Generates **Ineffective Trap Comparisons** by applying interventions to high-correlation non-causal/symptom variables and verifying $| \Delta \text{Risk} | < 3.0\text{ pts}$.

---

## 4. All Built-In Twin Simulations, Public Benchmark & Custom Upload

| Dataset ID | Type | Rows & Nodes | Causal Story & Traps | Measured Multi-Seed & Oracle Metrics |
|---|---|---|---|---|
| `cnc_turbine` | Simulation Twin (Ground-Truth Known) | 600 rows, 9 nodes, 14 events | `Event_Valve_Clog` drops `Coolant_Flow`; `Spindle_Load` + `Coolant_Flow` + `Ambient_Temp` drive `Bearing_Temp` $\to$ `Acoustic_Vibration` $\to$ `Failure`. **Traps**: `Power_Draw` (confounded) and `Alarm_Rate` (symptom). | 8-seed Precision **0.97 ± 0.06**, Recall **0.86 ± 0.08**, F1 **0.91 ± 0.06** with domain tiers (**0.73 ± 0.12** without); **Oracle: 10/10 incidents solved (97.6% → 7.7%)**, trap Δ = **0.0 pts**. |
| `cloud_k8s` | Simulation Twin (Ground-Truth Known) | 600 rows, 10 nodes, 12 events | `Traffic_RPS`, `DB_Pool_Size`, `Cache_Hit_Ratio`, and `Event_Memory_Leak` drive `Heap_Memory_Pct`, `CPU_Util`, `DB_Pool_Wait_ms`, and `P99_Latency_ms` $\to$ `Service_Failure`. **Trap**: `Log_Bytes_MBps`. | 8-seed F1 **0.76 ± 0.04** with tiers (**0.70 ± 0.10** without); **Oracle: 81.8% → 51.1%** (-30.7 pts), trap Δ = **0.0 pts**. |
| `ev_battery` | Simulation Twin (Ground-Truth Known) | 600 rows, 8 nodes, 6 events | `Event_Pump_Fault` lowers `Cooling_Fan_RPM`; `Charge_Current_C` + `Ambient_Temp` + `Cooling_Fan_RPM` drive `Cell_Temp` $\to$ `Voltage_Drift_mV` $\to$ `Thermal_Failure`. **Trap**: `BMS_Ripple_mV`. | 8-seed F1 **0.81 ± 0.02** with tiers (**0.56 ± 0.06** without); **Oracle: 9/10 incidents solved (74.0% → 10.9%)**, trap Δ = **0.0 pts**. |
| `real_ai4i2020` | Public Benchmark Dataset (UCI AI4I 2020) | 10,000 rows, 7 nodes, 140 events | Synthetic predictive maintenance benchmark (`Quality_Tier`, `Air_Temp_K`, `Rotational_Speed_rpm`, `Torque_Nm`, `Tool_Wear_min`, `Process_Temp_K`, `Machine_Failure`). Excludes leaky sub-flags (`TWF/HDF/PWF/OSF/RNF`) from predictors and extracts tool resets + failure modes as events. | ML AUC **~0.974**, 6 discovered causal edges; reducing `Tool_Wear_min` reduces failure risk cleanly under counterfactual inspection. |
| Custom CSV/JSON | User Upload | Any $\ge 30$ rows | Supports flat CSVs or JSON (`{ telemetry, events }` or record arrays). Auto-detects target, timestamp, numeric features, and categorical event streams. | Interactive column mapping with `KNOB` (actionable) vs `OBS` (read-only) toggles. |

---

## 5. Complete Website Guide (Clean Routes, 3D Explorer & Presenter Mode)

### Clean Application Routes & Top Header Bar
- **Routes**: `/` (Landing Page), `/twin` (`Twin Workspace`), `/charts` (`Charts & Traps`), `/data` (`Data & Upload`), `/how-it-works` (`How It Works`), and `/presenter` (starts **Presenter Mode** automatically).
- **Dataset Dropdown**: Switch instantly among the 3 Twin Simulations, `UCI AI4I 2020 Public Benchmark`, or your uploaded dataset.
- **`Upload` & `Presenter Mode` Buttons**: Jump directly to CSV/JSON mapping or trigger step-by-step live demo narration.

### `/twin`: Twin Workspace
- **Permanent Top Risk Banner**: Always displays Incident Risk (`95.0%`) alongside either active `do(X)` outcome or recommended `Minimal Fix` (`15.0%`) + True Simulator Oracle validation badge.
- **2D & Interactive 3D Graph Explorer**:
  - Toggle **`2D`** vs. **`3D Explorer`** (WebGL 360° orbit, zoom, pan, Z-axis trap separation, causal pulse particles, `✂ CUT` surgery rings).
  - Opens at **100% node brightness** (no initial dimming until hovered or clicked).
  - **3 Mode Pills**: **`Causal Graph`**, **`Pruned edges (N)`**, and **`Raw Correlation`**.
  - **Toolbar Controls**: `Weights`, `Stream` & `Shock` (live rolling updates on simulation twins), `Find Minimal Fix`, and `Reset`.
- **Contextual Sidebar (3 Focused Inner Tabs)**:
  1. **`Inspect & Act`**: Shows full system root drivers when nothing is selected, or structural formulas + inline `do(X)` slider upon clicking any 2D/3D node.
  2. **`Minimal Fix`**: Target risk slider, lever lock chips, Optimal Plan + Oracle True simulator check, Pareto alternatives, and Trap Test button.
  3. **`Pruned edges (N)`**: Separate **`Correlation traps (2)`** summary banner right above the Naive ML vs. Causal ATE comparison and clickable pruned edges log.
- **Bottom Counterfactual Strip**: Shows Before $\to$ After Risk, CI bounds, and an **Illustrative Relaxation Curve (Exponential)** clearly disclosed as illustrative relaxation rather than learned dynamics.

### `/charts`, `/data` & `/how-it-works`
- **`Charts & Traps` (`/charts`)**: Recharts Edge Discovery Donut, Naive ML vs. Causal ATE comparison, Mechanism $R^2$ fit, and Node Taxonomy Donut.
- **`Data & Upload` (`/data`)**: Interactive Recharts timeline (click any point to change the active Incident Snapshot), simulation & causal hyperparameters, and custom CSV/JSON uploader.
- **`How It Works` (`/how-it-works`)**: Live 6-stage white-box trace, **8-Seed Tier Ablation & Oracle Validation table**, Complete Structural Equations ($R^2$), and ADF stationarity audit.

---

## 6. How to Use CausalTwin & Find the Minimal Fix

1. Open `/` and click **`Open Interactive Workbench`** (or click **`Presenter Mode`** for a guided walkthrough).
2. Switch **`Raw Correlation`** → **`Causal Graph`** (or **`3D Explorer`**) to isolate true causes from spurious proxies.
3. Open **`Pruned edges`** (inspect the separate **`Correlation traps`** callout), then go to **`Minimal Fix`** and test clicking a trap button (`do(Power Draw)` → risk remains ~95%).
4. Click **`Find Minimal Fix`** and **`Apply to Causal Graph`** to watch risk drop **95.0% → 15.0%** with Oracle validation, then lock **`Spindle Load`** to watch mitigation pivot to **`Coolant Flow`**.

---

## 7. Running Cross-Platform, API Endpoints & Verification

- **Cross-Platform Unified Launch (Windows/macOS/Linux)**: `python start.py` (or `./start.sh` / `.\start.ps1`) → open `http://127.0.0.1:8000`
- **Development Mode**: `python start.py --dev` (`http://localhost:5173` + `http://127.0.0.1:8000`)
- **Run Verification & Benchmarks**:
  - `python backend/scripts/run_benchmarks.py`
  - `pytest backend/tests/test_engine.py -v`
- **REST API Endpoints**:
  - `GET /api/health`, `GET /api/presets`, `GET /api/benchmarks`
  - `POST /api/datasets/load-preset`, `POST /api/datasets/{id}/reanalyze`, `GET /api/datasets/{id}/state/{step}`
  - `POST /api/datasets/inspect-upload`, `POST /api/datasets/run-custom`
  - `POST /api/simulate`, `POST /api/recommend`, `POST /api/stream/{id}/tick`
