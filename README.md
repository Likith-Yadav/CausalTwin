<div align="center">

# CausalTwin — AI That Discovers Why a System Is Failing

**SNH'26 · Track 1 (Artificial Intelligence) · Challenge `SNH-AI-01`**  
*By G N Likith Yadav*

An **Interventional Structural Causal Model (SCM) & Interactive 2D/3D Digital Twin** that separates correlation traps from true root causes, executes live **Pearl `do(X)` Graph Surgery**, solves for the **minimal counterfactual fix**, audits its own physics for regime drift, and verifies every intervention against independent ground-truth simulators.

[![Demo Video](https://img.shields.io/badge/%E2%96%B6%EF%B8%8F_Watch_Demo_Video_(4:45)-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/EDKf3E4turc)
[![Track](https://img.shields.io/badge/SNH'26-Track_1:_AI-6366F1?style=for-the-badge)](https://github.com/Likith-Yadav/CausalTwin)
[![Stack](https://img.shields.io/badge/Stack-FastAPI_%7C_React_%7C_WebGL_3D-10B981?style=for-the-badge)](https://github.com/Likith-Yadav/CausalTwin)

[What It Solves](#what-problem-does-causaltwin-solve) · [Visual Showcase](#visual-showcase) · [Core Innovations](#core-innovations) · [Quick Start](#quick-start-cross-platform) · [6-Stage Engine](#how-it-works-6-stage-white-box-engine) · [Benchmarks](#measured-multi-seed-benchmarks--custom-data)

<br />

<img src="docs/screenshots/hero-landing.png" alt="CausalTwin Landing Page and Live Counterfactual Failure Simulator" width="100%" />

</div>

---

## What Problem Does CausalTwin Solve?

Standard ML models (`RandomForest`, `GradientBoosting`, `LogisticRegression`) predict *when* a failure is likely by learning correlations. However, passive correlation cannot distinguish between:

- **True Root Causes**: Turning `Coolant_Flow` up or lowering `Spindle_Load` physically cools bearings and cuts failure risk from **95.0% → 15.0%**.
- **Confounded Proxies ("Correlation Traps")**: `Power_Draw` rises alongside `Spindle_Load`, giving high correlation ($r = +0.58$), yet changing `Power_Draw` alone produces **0.0 pts** real-world improvement (**98.7%** failure in true simulator physics).
- **Downstream Symptoms**: `Alarm_Rate` spikes after vibration increases ($r = +0.55$), yet muting alarms hides symptoms without fixing the system.

**CausalTwin** builds a white-box Structural Causal Model (SCM) from heterogeneous telemetry and discrete event logs, proves *why* each edge exists or was pruned, lets operators inspect the system in **2D or interactive WebGL 3D**, run `do(X = x)` surgery, and generate verified **Incident SOPs**.

---

## Visual Showcase

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/holoreactor-3d-dark.png" alt="3D WebGL Holo-Reactor with Blame Towers and Shockwave Wavefront" width="100%" />
      <p align="center"><b>3D WebGL Holo-Reactor (Dark Mode)</b><br />Glowing floor towers scale by causal blame (zero-point traps drop flat) with hop-by-hop <i>Shockwave</i> wavefront tracing.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/ghost-twin-light.png" alt="Light Mode 3D Counterfactual Ghost Twin Diff" width="100%" />
      <p align="center"><b>Light Mode + Counterfactual Ghost Twin</b><br />Compares the Crimson pre-fix ghost core against the mitigated Emerald twin after verified <code>do(X)</code> surgery.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/trap-surgery-proof.png" alt="Pearl do(X) Surgery Cutting Correlation Trap Links" width="100%" />
      <p align="center"><b>Pearl <code>do(X)</code> Graph Surgery (Trap Proof)</b><br />Intervening on <code>Power Draw (Trap)</code> severs incoming links (<code>✂ CUT</code>) and exposes a flat <b>0.0pt Flat Trap</b> dose-response curve.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/minimal-fix-knockout.png" alt="Naive ML vs CausalTwin Red-Team Knockout and Oracle Verification" width="100%" />
      <p align="center"><b>Naive ML vs. CausalTwin Knockout + Minimal Fix</b><br />Proves correlational ML fails at <b>98.7%</b> real risk while CausalTwin drops risk <b>95% → 15%</b> (<b>Oracle 10/10</b> solved).</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/physics-drift-radar.png" alt="Self-Auditing SCM Physics Drift Radar at +4.2 sigma" width="100%" />
      <p align="center"><b>Self-Auditing SCM Physics Drift Radar</b><br />Detects residual shifts in real time (<b>Drift +4.2σ</b> on Bearing Temp) when an acute shock regime shift is injected.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/whitebox-benchmarks.png" alt="White-Box Structural Equations and 8-Seed Benchmarks" width="100%" />
      <p align="center"><b>Glass-Box Structural Equations & 8-Seed Benchmarks</b><br />Exposes exact learned equations, $R^2$ fidelity scores, permutation-free ATE, and honest saturation limits.</p>
    </td>
  </tr>
</table>

---

## Core Innovations

1. **Naive ML vs. CausalTwin Red-Team Knockout** — Side-by-side counterfactual simulator test exposing what passive ML recommends (`Power_Draw`, claiming **9.7%** risk while true simulator physics remains at **98.7%**) vs. CausalTwin `do(X)` (**1.2%** true failure risk), plus 1-click **`Test Naive Fix on Graph`** and **`Export Incident SOP (.md)`**.
2. **Self-Auditing SCM Physics Drift Radar** — Continuously audits every structural equation residual ($|z|$-score) across live telemetry streams (`Nominal 1.0σ–1.1σ`), flashing **`Drift +4.2σ`** if an acute shock breaks learned mechanism physics.
3. **Interactive 3D WebGL Holo-Reactor** — Converts DAG topology into an analytical 3D tool with **Blame Floor Towers**, animated **Shockwave** causal latency pulses, **Counterfactual Ghost Twin** state diffs, **Explode Z** layer separation, and full **Dark / Light Theme** parity.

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
3. **Traditional ML & Correlation Baseline** ([`baseline_ml.py`](backend/app/engine/baseline_ml.py)): Applies a strict chronological 75%/25% train/test split *before* fitting `StandardScaler`, trains `RandomForestClassifier` + `LogisticRegression`, extracts pairwise Pearson correlations ($|r| \ge 0.22$), and builds the **Naive ML Knockout** red-team comparison.
4. **Hybrid Causal Discovery** ([`causal_discovery.py`](backend/app/engine/causal_discovery.py)): Combines lagged **Granger F-tests**, **PC Fisher-Z partial correlation pruning**, target L2 logistic Wald tests, **DirectLiNGAM-style residual asymmetry**, and **PCMCI-style lag-augmented parent pruning** into a bootstrap-scored DAG—logging every eliminated trap in the **Pruned Edges Forensic Log**.
5. **Structural Causal Model, Drift Audit & Backdoor ATE** ([`scm.py`](backend/app/engine/scm.py)): Fits interpretable Ridge (plus optional GBR nonlinear blend) equations per node and a calibrated failure risk head, estimating Population Average Treatment Effects ($\text{ATE}$) via Pearl do-calculus and monitoring mechanism residuals via **`compute_structural_drift`**.
6. **Pearl Counterfactual Simulator, Minimal Fix & Oracle Validation** ([`simulator.py`](backend/app/engine/simulator.py), [`optimizer.py`](backend/app/engine/optimizer.py), [`oracle.py`](backend/app/engine/oracle.py)): Executes **Abduction → Graph Surgery (`✂ CUT`) → Topological Prediction** with bootstrap CIs, minimizes $\sum_i |x'_i - x_i^{\text{obs}}| / \sigma_i$, and validates recommended `do(X)` fixes independently in the true simulator equations. Note: the *t+0..t+24* trajectory plot renders an **illustrative exponential relaxation curve** toward counterfactual equilibrium, not learned temporal dynamics.

---

## Measured Multi-Seed Benchmarks & Custom Data

Across 8 random seeds (`[7, 13, 21, 33, 42, 77, 99, 123]`):

| Scenario | Domain / Source | DAG F1 (Tiers On) | F1 (No Tiers) | Oracle Counterfactual Proof |
| :--- | :--- | :---: | :---: | :--- |
| **`cnc_turbine`** | Simulation Twin | **0.91 ± 0.06** | 0.73 ± 0.12 | **10/10** solved (`97.6% → 7.7%`, trap `0.0 pts`) |
| **`ev_battery`** | Simulation Twin | **0.81 ± 0.02** | 0.56 ± 0.06 | **9/10** solved (`74.0% → 10.9%`, trap `0.0 pts`) |
| **`cloud_k8s`** | Simulation Twin (AIOps) | **0.76 ± 0.04** | 0.70 ± 0.10 | Honest saturation floor (`81.8% → 51.1%`, `-30.7 pts`) |
| **`real_ai4i2020`** | UCI AI4I 2020 (`10,000` cycles) | Real Milling DAG | — | Excludes `TWF/HDF/PWF/OSF/RNF` sub-flags (`60.1% → 15.0%`) |
| **Custom CSV / JSON** | User Telemetry Upload | Live DAG in seconds | — | Map target, timestamp, events & `KNOB`/`OBS` flags in `/data` |

---

## Website Guide (Clean Routes, 3D Explorer & Presenter Mode)

- **`/` — Landing Page**: Scroll-animated (`framer-motion`) showcase with an interactive 3-mode **Counterfactual Failure Simulator**, live Recharts previews, multi-seed tier ablation table, and 1-click **`Presenter Mode`**.
- **`/twin` — `Twin Workspace`**:
  - **3-Act Diagnostic Risk Banner**: Interactive stages (`1 · Spot Traps → 2 · Trace Causes → 3 · Apply Minimal Fix`), then reveals `After do(X) Surgery` reduction and True Simulator Oracle verification.
  - **2D Map & 3D WebGL Holo-Reactor**: Toggle `2D Map` | `3D Depth` (`Explode Z`, `Shockwave`, Blame Towers, Ghost Twin diff, `Full Screen`, 360° orbit), `Animate Pruning`, `Stream`, `Shock`, and Dark/Light Mode.
  - **Contextual Sidebar**: `Inspect & Act` (Blame attribution, **SCM Physics Drift Radar**, interactive `do(X)` slider + dose-response curve), `Minimal Fix` (lever locks, Pareto alternatives, **Naive ML Knockout**, `Export Incident SOP (.md)`), and `Pruned (N)` Forensic Log.
- **`/charts` — `Charts & Traps`**: Recharts Edge Discovery Donut, Naive ML vs. Causal ATE grouped bar chart, Structural Mechanism $R^2$ fidelity chart, and System Node Taxonomy donut.
- **`/data` — `Data & Upload`**: Interactive telemetry timeline (jump directly to discrete shock events), hyperparameter controls, and custom CSV/JSON upload mapper.
- **`/how-it-works` — `How It Works`**: Interactive 6-stage white-box stepper, structural formulas, multi-seed ablation proof, and stationarity audit.

---

## Complete Documentation & PDF Handbook
- **3-Minute Pitch & Exact Demo Flow**: [`docs/PITCH_SCRIPT.md`](docs/PITCH_SCRIPT.md)
- **Full Markdown Handbook**: [`docs/COMPLETE_GUIDE.md`](docs/COMPLETE_GUIDE.md)
- **Architecture & Math Reference**: [`docs/ARCHITECTURE_AND_MATH.md`](docs/ARCHITECTURE_AND_MATH.md)
- **PDF Handbook**: [`docs/CausalTwin_Complete_Guide.pdf`](docs/CausalTwin_Complete_Guide.pdf)
