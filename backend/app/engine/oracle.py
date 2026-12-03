from __future__ import annotations

from typing import Any
import numpy as np

from app.data.scenarios import TwinDatasetBundle, _sigmoid
from app.engine.optimizer import recommend_minimal_interventions
from app.engine.scm import StructuralCausalModel
from app.models import BaselineVsCausalItem


def oracle_simulate_do(
    scenario_id: str,
    observed_state: dict[str, float],
    interventions: dict[str, float],
    confounder_strength: float = 1.0,
) -> tuple[float, float]:
    """
    Evaluate any do(X = x') intervention directly against the true ground-truth
    Structural Causal Model equations from scenarios.py (independent of the
    discovered/fitted surrogate SCM).

    Uses Pearl Abduction -> Action -> Prediction on the true equations:
      1. Recover step noise/oscillation terms consistent with `observed_state`.
      2. Clamp intervened variables (`do(X = x')`) within scenario bounds.
      3. Propagate exact structural effects topologically down to Failure logit.

    Returns `(oracle_baseline_prob, oracle_post_prob)`.
    """
    obs = {k: float(v) for k, v in observed_state.items()}
    iv = {k: float(v) for k, v in interventions.items()}

    if scenario_id == "cnc_turbine":
        def _logit(load: float, bt: float, vib: float) -> float:
            return float(-3.1 + 0.14 * (bt - 71.0) + 0.08 * (load - 68.0) + 1.05 * (vib - 3.2))

        base_prob = float(_sigmoid(_logit(obs["Spindle_Load"], obs["Bearing_Temp"], obs["Acoustic_Vibration"])))
        if not iv:
            return round(base_prob, 4), round(base_prob, 4)

        amb = obs["Ambient_Temp"]
        clog = float(np.clip(iv.get("Event_Valve_Clog", obs["Event_Valve_Clog"]), 0.0, 1.5))
        load = float(np.clip(iv.get("Spindle_Load", obs["Spindle_Load"]), 25.0, 98.0))

        cool_base_det = -0.60 * (amb - 27.0) - 18.0 * obs["Event_Valve_Clog"]
        cool_new_det = -0.60 * (amb - 27.0) - 18.0 * clog
        cool = float(np.clip(iv["Coolant_Flow"], 18.0, 80.0)) if "Coolant_Flow" in iv else float(
            np.clip(obs["Coolant_Flow"] + (cool_new_det - cool_base_det), 18.0, 80.0)
        )

        # Steady-state structural effect of Load (0.35 + 0.35 = 0.70) and Coolant (-0.45 - 0.55 = -1.00)
        bt = float(np.clip(iv["Bearing_Temp"], 35.0, 130.0)) if "Bearing_Temp" in iv else float(
            np.clip(
                obs["Bearing_Temp"] + 0.70 * (load - obs["Spindle_Load"]) - 1.00 * (cool - obs["Coolant_Flow"]),
                35.0,
                130.0,
            )
        )

        vib_base_det = 1.7 + 0.12 * max(obs["Bearing_Temp"] - 54.0, 0.0)
        vib_new_det = 1.7 + 0.12 * max(bt - 54.0, 0.0)
        vib = float(np.clip(iv["Acoustic_Vibration"], 0.4, 12.0)) if "Acoustic_Vibration" in iv else float(
            np.clip(obs["Acoustic_Vibration"] + (vib_new_det - vib_base_det), 0.4, 12.0)
        )

        # Power_Draw & Alarm_Rate are traps/downstream symptoms and have zero structural effect on Failure.
        post_prob = float(_sigmoid(_logit(load, bt, vib)))
        return round(base_prob, 4), round(post_prob, 4)

    if scenario_id == "cloud_k8s":
        def _logit_k8s(wait: float, heap: float, lat: float) -> float:
            return float(-3.1 + 0.032 * (wait - 72.0) + 0.095 * (heap - 62.0) + 0.018 * (lat - 195.0))

        base_prob = float(_sigmoid(_logit_k8s(obs["DB_Pool_Wait_ms"], obs["Heap_Memory_Pct"], obs["P99_Latency_ms"])))
        if not iv:
            return round(base_prob, 4), round(base_prob, 4)

        leak = float(np.clip(iv.get("Event_Memory_Leak", obs["Event_Memory_Leak"]), 0.0, 1.4))
        pool = float(np.clip(iv.get("DB_Pool_Size", obs["DB_Pool_Size"]), 16.0, 128.0))
        cache = float(np.clip(iv.get("Cache_Hit_Ratio", obs["Cache_Hit_Ratio"]), 40.0, 98.0))

        heap = float(np.clip(iv["Heap_Memory_Pct"], 20.0, 99.0)) if "Heap_Memory_Pct" in iv else float(
            np.clip(obs["Heap_Memory_Pct"] + 34.0 * (leak - obs["Event_Memory_Leak"]), 20.0, 99.0)
        )
        cpu = float(np.clip(iv["CPU_Util"], 12.0, 98.0)) if "CPU_Util" in iv else float(
            np.clip(obs["CPU_Util"] - 0.45 * (cache - obs["Cache_Hit_Ratio"]), 12.0, 98.0)
        )
        wait = float(np.clip(iv["DB_Pool_Wait_ms"], 4.0, 380.0)) if "DB_Pool_Wait_ms" in iv else float(
            np.clip(
                obs["DB_Pool_Wait_ms"]
                - 1.85 * (pool - obs["DB_Pool_Size"])
                - 1.35 * (cache - obs["Cache_Hit_Ratio"]),
                4.0,
                380.0,
            )
        )

        lat_base_det = (
            48.0
            + 1.35 * obs["DB_Pool_Wait_ms"]
            + 2.3 * max(obs["Heap_Memory_Pct"] - 52.0, 0.0)
            + 1.15 * max(obs["CPU_Util"] - 48.0, 0.0)
        )
        lat_new_det = 48.0 + 1.35 * wait + 2.3 * max(heap - 52.0, 0.0) + 1.15 * max(cpu - 48.0, 0.0)
        lat = float(np.clip(iv["P99_Latency_ms"], 25.0, 950.0)) if "P99_Latency_ms" in iv else float(
            np.clip(obs["P99_Latency_ms"] + (lat_new_det - lat_base_det), 25.0, 950.0)
        )

        # Log_Bytes_MBps is a trap downstream of CPU_Util and does not cause Service_Failure.
        post_prob = float(_sigmoid(_logit_k8s(wait, heap, lat)))
        return round(base_prob, 4), round(post_prob, 4)

    if scenario_id == "ev_battery":
        def _logit_ev(cell: float, drift: float, cur: float) -> float:
            return float(-3.0 + 0.18 * (cell - 45.0) + 0.055 * (drift - 42.0) + 1.1 * (cur - 2.6))

        base_prob = float(_sigmoid(_logit_ev(obs["Cell_Temp"], obs["Voltage_Drift_mV"], obs["Charge_Current_C"])))
        if not iv:
            return round(base_prob, 4), round(base_prob, 4)

        fault = float(np.clip(iv.get("Event_Pump_Fault", obs["Event_Pump_Fault"]), 0.0, 1.2))
        cur = float(np.clip(iv.get("Charge_Current_C", obs["Charge_Current_C"]), 0.5, 4.2))
        fan = float(np.clip(iv["Cooling_Fan_RPM"], 900.0, 4500.0)) if "Cooling_Fan_RPM" in iv else float(
            np.clip(obs["Cooling_Fan_RPM"] - 780.0 * (fault - obs["Event_Pump_Fault"]), 900.0, 4500.0)
        )
        cell = float(np.clip(iv["Cell_Temp"], 22.0, 85.0)) if "Cell_Temp" in iv else float(
            np.clip(
                obs["Cell_Temp"]
                + 6.2 * (cur - obs["Charge_Current_C"])
                - 0.0075 * (fan - obs["Cooling_Fan_RPM"]),
                22.0,
                85.0,
            )
        )

        drift_base_det = 18.0 + 1.8 * max(obs["Cell_Temp"] - 40.0, 0.0) + 5.5 * obs["Charge_Current_C"]
        drift_new_det = 18.0 + 1.8 * max(cell - 40.0, 0.0) + 5.5 * cur
        drift = float(np.clip(iv["Voltage_Drift_mV"], 5.0, 140.0)) if "Voltage_Drift_mV" in iv else float(
            np.clip(obs["Voltage_Drift_mV"] + (drift_new_det - drift_base_det), 5.0, 140.0)
        )

        # BMS_Ripple_mV is a trap confounded by Charge_Current_C & Ambient_Temp.
        post_prob = float(_sigmoid(_logit_ev(cell, drift, cur)))
        return round(base_prob, 4), round(post_prob, 4)

    raise ValueError(f"No oracle equations defined for scenario '{scenario_id}'")


def evaluate_oracle_fix_rate(
    bundle: TwinDatasetBundle,
    scm: StructuralCausalModel,
    baseline_vs_causal: list[BaselineVsCausalItem],
    target_risk: float = 0.20,
    max_cases: int = 10,
) -> dict[str, Any] | None:
    """
    Validate CausalTwin's recommended minimal fixes against the TRUE ground-truth
    simulator across up to `max_cases` failing incidents spread across the run.
    """
    cfg = bundle.scenario_config or {}
    scenario_id = cfg.get("scenario_id")
    if scenario_id not in {"cnc_turbine", "cloud_k8s", "ev_battery"}:
        return None

    df = bundle.df
    records: list[dict[str, float]] = [
        {c: float(v) for c, v in row.items()}
        for row in df[scm.cols].to_dict("records")
    ]
    # Select genuine high-risk regimes using oracle baseline risk (>= 0.50)
    scored_rows: list[tuple[float, int]] = []
    for idx, row_state in enumerate(records):
        o_base, _ = oracle_simulate_do(scenario_id, row_state, {})
        if o_base >= 0.50:
            scored_rows.append((o_base, idx))

    if not scored_rows:
        return None

    # Pick spread-out high-risk incidents (include default baseline incident only if it is actually high risk)
    scored_rows.sort(key=lambda x: -x[0])
    chosen_indices: list[int] = []
    inc_default = cfg.get("baseline_incident_index")
    if inc_default is not None:
        d_idx = int(inc_default)
        if oracle_simulate_do(scenario_id, records[d_idx], {})[0] >= 0.50:
            chosen_indices.append(d_idx)
    for _, idx in scored_rows:
        if all(abs(idx - prev) >= 8 for prev in chosen_indices):
            chosen_indices.append(idx)
        if len(chosen_indices) >= max_cases:
            break
    if len(chosen_indices) < max_cases:
        for _, idx in scored_rows:
            if idx not in chosen_indices:
                chosen_indices.append(idx)
            if len(chosen_indices) >= max_cases:
                break

    success_threshold = max(target_risk + 0.08, 0.28)
    oracle_base_list: list[float] = []
    oracle_post_list: list[float] = []
    trap_deltas: list[float] = []
    succeeded = 0

    for idx in chosen_indices:
        obs_state = records[idx]
        rec = recommend_minimal_interventions(
            dataset_id=bundle.dataset_id,
            scm=scm,
            observed_state=obs_state,
            baseline_vs_causal=baseline_vs_causal,
            baseline_index=idx,
            target_risk=target_risk,
            include_alternatives=False,
            grid_points=25,
            compute_plan_ci=False,
        )
        plan_iv = {ch.node_id: ch.recommended_value for ch in rec.primary_plan.changes}
        o_base, o_post = oracle_simulate_do(scenario_id, obs_state, plan_iv)
        oracle_base_list.append(o_base)
        oracle_post_list.append(o_post)
        if o_post <= success_threshold and (o_base - o_post) >= 0.25:
            succeeded += 1

        symptom_traps = [
            t for t in rec.ineffective_traps if scm.node_meta[t.node_id].kind == "symptom"
        ]
        target_traps = symptom_traps or rec.ineffective_traps
        if target_traps:
            t0 = target_traps[0]
            h_val = scm.node_meta[t0.node_id].healthy_value
            t_base, t_post = oracle_simulate_do(scenario_id, obs_state, {t0.node_id: h_val})
            trap_deltas.append(abs(t_post - t_base))

    n_tested = len(chosen_indices)
    mean_base = float(np.mean(oracle_base_list))
    mean_post = float(np.mean(oracle_post_list))
    mean_trap_delta = float(np.mean(trap_deltas)) if trap_deltas else 0.0

    return {
        "scenario_id": scenario_id,
        "cases_tested": n_tested,
        "cases_succeeded": succeeded,
        "success_rate_pct": round(100.0 * succeeded / max(1, n_tested), 1),
        "oracle_mean_baseline_prob": round(mean_base, 4),
        "oracle_mean_post_prob": round(mean_post, 4),
        "oracle_mean_trap_delta_pts": round(mean_trap_delta * 100.0, 2),
        "summary": (
            f"Validated in true simulator equations: recommended fixes prevented failure in "
            f"{succeeded} of {n_tested} failing incidents (mean true risk {mean_base*100:.1f}% → {mean_post*100:.1f}%, "
            f"trap intervention change {mean_trap_delta*100:.1f} pts)."
        ),
    }
