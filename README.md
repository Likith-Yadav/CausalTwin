# CausalTwin — AI That Discovers Why a System Is Failing

> **SNH'26 · Track 1 (Artificial Intelligence) · Challenge `SNH-AI-01`**  
> A **Glass-Box 2D & 3D Causal Digital Twin** that separates correlation traps from true causes, executes live **Pearl Do-Calculus Graph Surgery**, computes the **smallest intervention** to prevent system failures, and independently validates fixes against ground-truth simulator dynamics.

---

## What Problem Does CausalTwin Solve?

Standard ML models (`RandomForest`, `GradientBoosting`, `LogisticRegression`) predict *when* a failure is likely by learning correlations. However, correlation cannot distinguish between:
- **True Root Causes**: Turning `Coolant_Flow` up or lowering `Spindle_Load` physically cools bearings and prevents failure.
- **Confounded Proxies ("Correlation Traps")**: `Power_Draw` rises alongside `Spindle_Load`, giving high correlation ($r = +0.58$), yet changing `Power_Draw` alone produces **0.0 pts** improvement in failure risk.
- **Downstream Symptoms**: `Alarm_Rate` spikes after vibration increases ($r = +0.55$), yet muting alarms hides symptoms without fixing the system.

**CausalTwin** builds an end-to-end Structural Causal Model (SCM) from heterogeneous time-series telemetry and discrete event logs, proves *why* each link exists or was pruned, lets you explore the DAG in **2D or interactive WebGL 3D**, test `do(X = x)` interventions, and solve for the **minimal effort fix**.

---

## Quick Start (Cross-Platform)

### 1. Cross-Platform Unified Launch (`http://127.0.0.1:8000`)
```bash
python start.py          # Windows / macOS / Linux (auto-builds frontend/dist if missing)
# or: ./start.sh         # macOS / Linux
# or: .\start.ps1        # Windows PowerShell
```

### 2. Development Mode (Vite Hot-Reload + FastAPI Reload)
```bash
python start.py --dev
# UI:  http://localhost:5173
# API: http://127.0.0.1:8000
```

### 3. Reproducible Multi-Seed Benchmarks & Verification Suite
```bash
python backend/scripts/run_benchmarks.py              # 8-seed tier ablation + oracle check
pytest backend/tests/test_engine.py -v                # End-to-end backend & API tests
```

---

## How It Works (6-Stage White-Box Engine)

1. **Heterogeneous Ingestion & Event Alignment** ([`loader.py`](backend/app/data/loader.py)): Converts asynchronous discrete system events into aligned causal hazard decay signals ($E_k(t) = \max_{t_e \le t} \text{mag}(e)e^{-(t-t_e)/\tau}$), audits missing values, and imputes gaps via linear interpolation + median fallback.
2. **Stationarity & Standardization**: Runs Augmented Dickey-Fuller (`adfuller`) tests on every channel ($p < 0.05$) and $z$-standardizes features.
3. **Traditional ML & Correlation Baseline** ([`baseline_ml.py`](backend/app/engine/baseline_ml.py)): Applies a strict chronological 75%/25% train/test split *before* fitting `StandardScaler`, trains `RandomForestClassifier` + `LogisticRegression`, and extracts permutation importances + pairwise Pearson correlations ($|r| \ge 0.22$).
4. **Hybrid Causal Discovery** ([`causal_discovery.py`](backend/app/engine/causal_discovery.py)): Combines lagged **Granger F-tests**, **PC Fisher-Z partial correlation pruning**, target L2 logistic Wald tests, **DirectLiNGAM-style residual asymmetry**, and **PCMCI-style lag-augmented parent pruning** into a bootstrap-scored DAG—logging every eliminated trap in the **Pruned Edges Forensic Log**.
5. **Structural Causal Model & Backdoor ATE** ([`scm.py`](backend/app/engine/scm.py)): Fits interpretable Ridge (plus optional GBR nonlinear blend) equations per node and a degree-2 Polynomial Logistic + GBR failure risk head, estimating Population Average Treatment Effects ($\text{ATE}$) via Pearl do-calculus.
6. **Pearl Counterfactual Simulator, Minimal Fix & Oracle Validation** ([`simulator.py`](backend/app/engine/simulator.py), [`optimizer.py`](backend/app/engine/optimizer.py), [`oracle.py`](backend/app/engine/oracle.py)): Executes **Abduction → Graph Surgery (`✂ CUT`) → Topological Prediction** with bootstrap CIs, minimizes $\sum_i |x'_i - x_i^{\text{obs}}| / \sigma_i$, and validates recommended `do(X)` fixes independently in the true simulator equations. Note: the *t+0..t+24* trajectory plot renders an **illustrative exponential relaxation curve** toward counterfactual equilibrium, not learned temporal dynamics.

---

## Measured Multi-Seed Benchmarks, Benchmarks & Custom Data

Across 8 random seeds (`[7, 13, 21, 33, 42, 77, 99, 123]`):

- **`cnc_turbine`** *(Simulation Twin)*: Precision **0.97 ± 0.06**, Recall **0.86 ± 0.08**, F1 **0.91 ± 0.06** with domain tiers (**0.73 ± 0.12** without tiers); Oracle validation: **10/10** failing incidents prevented (**97.6% → 7.7%**, trap effect **0.0 pts**).
- **`ev_battery`** *(Simulation Twin)*: F1 **0.81 ± 0.02** with tiers (**0.56 ± 0.06** without tiers); Oracle validation: **9/10** failing incidents prevented (**74.0% → 10.9%**, trap effect **0.0 pts**).
- **`cloud_k8s`** *(Simulation Twin)*: F1 **0.76 ± 0.04** with tiers (**0.70 ± 0.10** without tiers); Oracle validation: **81.8% → 51.1%** (-30.7 pts; trap effect **0.0 pts**).
- **`real_ai4i2020`** *(Public Benchmark Dataset)*: 10,000 synthetic predictive maintenance cycles from UCI AI4I 2020 (`backend/app/data/real/ai4i2020.csv`), excluding derived failure sub-flags (`TWF/HDF/PWF/OSF/RNF`) from predictors to guarantee zero leakage.
- **Custom CSV / JSON Upload**: Upload any CSV or JSON (`{ telemetry, events }`), map target, timestamp, events, and actionable `KNOB` vs `OBS` flags directly inside **`Data & Upload`** (`/data`).

---

## Website Guide (Clean Routes, 3D Explorer & Presenter Mode)

- **`/` — Landing Page**: Scroll-animated (`framer-motion`), self-hosted typography showcase with an interactive 3-mode **Counterfactual Failure Simulator**, live Recharts previews, measured multi-seed tier ablation table, and 1-click **`Presenter Mode`**.
- **`/twin` — `Twin Workspace`**:
  - **3-Act Diagnostic Risk Banner**: Opens on the unmitigated Incident Risk with interactive diagnosis stages (`1 · Spot Traps → 2 · Trace Causes → 3 · Apply Minimal Fix`), then reveals `After do(X) Surgery` reduction and True Simulator Oracle verification once solved.
  - **Full-Height 2D & 3D Causal Graph Explorer**: Toggle `2D` | `3D Explorer` (WebGL 360° orbit, zoom, pan, Z-axis trap separation, causal pulse particles, `✂ CUT` surgery rings). Switch `Causal Graph`, `Pruned edges (N)`, and `Raw Correlation` modes at **100% full node brightness** on open.
  - **Right-Docked Counterfactual Outcome & Contextual Sidebar**: Single-screen zero-scroll layout pairing the live **Counterfactual Risk Projection (95% CI)** chart with `Inspect & Act`, `Minimal Fix` (lever locks, Pareto plans, `Oracle` proof), and `Pruned edges (N)` tabs.
- **`/charts` — `Charts & Traps`**: Recharts Edge Discovery Donut, Naive ML vs. Causal ATE grouped bar chart, Structural Mechanism $R^2$ fidelity chart, and System Node Taxonomy donut.
- **`/data` — `Data & Upload`**: Interactive Recharts timeline (scrub incident snapshot), generator & discovery hyperparameter controls, and CSV/JSON upload mapper.
- **`/how-it-works` — `How It Works`**: Visual 6-stage interactive stepper, toggleable formulas, visual node rule cards, multi-seed domain-tier ablation proof, and stationarity audit.
- **First-Visit Interactive Tour (`Guide`) & `/presenter` (`Presenter Mode`)**: On first entry into `/twin`, an interactive spotlight tour explains each area step-by-step (*What it is* and *What it's used for*), replayable anytime via `Guide`. **`Presenter Mode`** provides a scenario-aware 3-minute guided pitch synced dynamically to the active dataset (`CNC`, `Cloud K8s`, `EV Battery`, `AI4I 2020`, or custom CSV).

---

## Complete Documentation & PDF Handbook
- **3-Minute Pitch & Exact Demo Flow**: [`docs/PITCH_SCRIPT.md`](docs/PITCH_SCRIPT.md)
- **Full Markdown Handbook**: [`docs/COMPLETE_GUIDE.md`](docs/COMPLETE_GUIDE.md)
- **Architecture & Math Reference**: [`docs/ARCHITECTURE_AND_MATH.md`](docs/ARCHITECTURE_AND_MATH.md)
- **PDF Handbook**: [`docs/CausalTwin_Complete_Guide.pdf`](docs/CausalTwin_Complete_Guide.pdf)
