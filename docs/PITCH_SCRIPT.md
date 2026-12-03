# CausalTwin — 3-Minute Hackathon Pitch & Judge Q&A Cheat Sheet

## 30-Second Hook
> "Every predictive maintenance or AIOps ML model can alert operators that failure probability is 95%. None of them can tell you *which variable actually caused it* versus which meter is a correlated symptom. **CausalTwin** discovers the Structural Causal Model from telemetry and event logs, exposes correlation traps mathematically, lets you orbit causal pathways in interactive 3D, performs Pearl `do(X)` graph surgery, solves for the smallest stabilizing fix (e.g., 95% → 15%), and independently validates recommended fixes against the true ground-truth simulator."

---

## Live Demo Flow (~3 Minutes, Exact UI Buttons & Routes)

0. **Start in 1 Click**: Use the landing page (`/`) or click **`Presenter Mode`** (`/presenter`) in the header to step through the exact live beats automatically.
1. **Landing Page (`/`) → Open Interactive Workbench**:
   - Click **`Open Interactive Workbench`** (loads `Twin Workspace` on `/twin`).
   - Show the **Permanent Top Risk Banner** at the top of the workspace (`Incident Risk: 95.0%` + `Optimal Minimal Fix: 15.0%`) while the entire graph opens at **100% brightness** with no dimmed nodes.
2. **Normal ML vs. Causal Truth (`Raw Correlation` → `Causal Graph`)**:
   - Click **`Raw Correlation`** on the graph toolbar: *"This is what normal ML sees—a dense web where `Power Draw` ($r=+0.58$) and `Alarm Rate` look just as dangerous as `Bearing Temp`."*
   - Click **`Causal Graph`** (and optionally **`Explore in 3D` / `3D Explorer`** to orbit around the Z-axis trap separation): *"CausalTwin conditions on shared causes (`Spindle Load`) and eliminates spurious links."*
3. **Pruned Edges & Correlation Traps (`Pruned edges (19)` sidebar tab)**:
   - Open the **`Pruned edges`** sidebar tab (and note the separate **`Correlation traps (2)`** callout right above the ML vs. Causal table).
   - Point out that **`Power Draw`** and **`Alarm Rate`** carry high naive correlation ($r \approx +0.55\text{–}0.58$) and high ML permutation importance, yet **Causal ATE $\approx 0.0\text{ pts}$**.
   - Click any pruned row (e.g. `Power_Draw — Failure`) to isolate its collapsed partial correlation in the **`Pruned edges`** graph view.
4. **Trap Failure Proof → `Minimal Fix` → `Apply to Causal Graph` (`95% → 15%`)**:
   - Switch to the **`Minimal Fix`** sidebar tab.
   - First click **`Click to test do(Power Draw = ...)`** under *Prove Why Traps Fail*: incoming links to `Power Draw` sever (`✂ CUT`), yet `Bearing Temp` stays hot and failure risk stays ~**95%** (`+0.0 pts`).
   - Next click **`Find Minimal Fix`** and **`Apply to Causal Graph`** (or **`Apply Minimal Fix`** in the top banner): risk drops **95.0% → 15.0%** with a 95% bootstrap confidence interval and an **Oracle True** check in the independent simulator equations!
   - Lock **`Spindle Load`** using the lever lock chips to prove the constrained optimizer pivots smoothly to **`Coolant Flow`**.
5. **Live Updating (`Stream` / `Shock`) & Other Datasets (`Data & Upload` `/data`)**:
   - Click **`Shock`** or **`Stream`** on the toolbar to watch rolling-window causal weights update live.
   - Switch the top dataset dropdown to **`UCI AI4I 2020 Public Benchmark`** (10,000 milling cycles) or open **`Data & Upload`** (`/data`) to show interactive incident timeline scrubbing and custom CSV/JSON mapping.
6. **Transparent White-Box Proof (`How It Works` `/how-it-works`)**:
   - Open **`How It Works`** to show the 6 clickable math steps, complete Structural Equations ($R^2$), ADF stationarity audit, **8-seed ablation table** (comparing engineering domain tiers ON vs. OFF), and **Oracle Simulator Fix Rate** (`10/10` CNC, `9/10` EV).

---

## Honest Modeling Notes & Anticipated Judge Questions

- **Q: Are your accuracy numbers cherry-picked from one seed?**
  - **A**: No. On the Landing Page and in `How It Works` (`/how-it-works`), we report **mean ± std across 8 random seeds** (`[7, 13, 21, 33, 42, 77, 99, 123]`):
    - `cnc_turbine`: **F1 0.91 ± 0.06** (Precision 0.97 ± 0.06, Recall 0.86 ± 0.08) with tier priors → **0.73 ± 0.12** without priors.
    - `ev_battery`: **F1 0.81 ± 0.02** with priors → **0.56 ± 0.06** without priors.
    - `cloud_k8s`: **F1 0.76 ± 0.04** with priors → **0.70 ± 0.10** without priors.
- **Q: How do you prove recommended fixes actually work in reality, not just on your surrogate equations?**
  - **A**: Every recommendation on a simulated twin (`oracle.py`) is tested directly by injecting `do(X = x')` back into the **independent true data-generating simulator equations**. Across 10 failing incidents per scenario: **10/10** prevent failure on `cnc_turbine` (mean true risk **97.6% → 7.7%**), **9/10** prevent failure on `ev_battery` (**74.0% → 10.9%**), and `cloud_k8s` averages **81.8% → 51.1%** (-30.7 pts), while trap interventions yield **0.0 pts** true effect in every scenario.
- **Q: Is the risk-over-time horizon chart (`t+0..t+24`) a learned temporal simulator?**
  - **A**: No—we label it directly in the UI as an **Illustrative Relaxation Curve (Exponential)**. The post-intervention equilibrium risk and bootstrap CI are inferred from the fitted SCM, while the `t+0..t+24` curve illustrates exponential relaxation toward that steady state.
- **Q: Is UCI AI4I 2020 real factory telemetry?**
  - **A**: UCI AI4I 2020 is a **public synthetic predictive maintenance benchmark dataset** (10,000 cycles, CC BY 4.0) modeling physical milling heat, torque, speed, and tool-wear failure modes. We exclude derived failure sub-flags (`TWF/HDF/PWF/OSF/RNF`) from model inputs so there is zero target leakage.
