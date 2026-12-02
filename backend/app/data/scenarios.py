from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
import numpy as np
import pandas as pd

from app.models import EventRecord, NodeMetadata


@dataclass
class TwinDatasetBundle:
    dataset_id: str
    name: str
    subtitle: str
    kind: str  # "simulation" | "real" | "custom"
    df: pd.DataFrame
    events: list[EventRecord]
    node_meta: dict[str, NodeMetadata]
    target_node: str
    ground_truth_edges: list[tuple[str, str]] | None = None
    scenario_config: dict[str, Any] | None = None


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _build_timestamps(n_steps: int, start: datetime | None = None, step_minutes: int = 5) -> list[str]:
    t0 = start or datetime(2026, 12, 1, 8, 0, 0)
    return [(t0 + timedelta(minutes=step_minutes * i)).isoformat() for i in range(n_steps)]


def generate_cnc_turbine_scenario(
    n_steps: int = 600,
    noise_level: float = 1.0,
    confounder_strength: float = 1.0,
    inject_regime_shift: bool = False,
    seed: int = 42,
    offset_step: int = 0,
) -> TwinDatasetBundle:
    """
    Scenario 1: Smart CNC / Industrial Turbine Digital Twin.
    Ground-Truth Causal Structure:
      Ambient_Temp -> Coolant_Flow, Bearing_Temp, Power_Draw
      Event_Valve_Clog -> Coolant_Flow
      Coolant_Flow -> Bearing_Temp
      Spindle_Load -> Bearing_Temp, Power_Draw, Failure
      Bearing_Temp -> Acoustic_Vibration, Failure
      Acoustic_Vibration -> Alarm_Rate, Failure
    Intentional Correlation Traps (Spurious for intervention):
      - Power_Draw: strongly correlated with Failure via shared causes (Spindle_Load, Ambient_Temp),
        yet intervening on Power_Draw (e.g. power meter / aux load) does NOT reduce Failure.
      - Alarm_Rate: pure downstream symptom of Acoustic_Vibration; silencing alarms does NOT fix Failure.
    """
    rng = np.random.default_rng(seed)
    timestamps = _build_timestamps(n_steps, datetime(2026, 12, 1, 8, 0, 0) + timedelta(minutes=5 * offset_step))

    t = np.arange(n_steps, dtype=float)
    # Use independent stochastic AR(1) + multi-harmonic processes so exogenous variables have near-zero correlation
    ambient_temp = np.zeros(n_steps, dtype=float)
    ambient_temp[0] = 27.0
    spindle_load = np.zeros(n_steps, dtype=float)
    spindle_load[0] = 60.0
    for k in range(1, n_steps):
        ambient_temp[k] = np.clip(
            0.80 * ambient_temp[k - 1]
            + 0.20 * (27.5 + 4.5 * np.sin(2 * np.pi * k / 113.0))
            + rng.normal(0, 1.4 * noise_level),
            16.0,
            44.0,
        )
        spindle_load[k] = np.clip(
            0.70 * spindle_load[k - 1]
            + 0.30 * (63.0 + 16.0 * np.cos(2 * np.pi * k / 67.0 + 1.1))
            + rng.normal(0, 5.5 * noise_level),
            25.0,
            98.0,
        )

    # Asynchronous discrete events: 7 evenly/jittered valve clogging episodes (uncorrelated with ambient/load)
    event_valve_clog = np.zeros(n_steps, dtype=float)
    events: list[EventRecord] = []

    clog_starts = [int(n_steps * frac) for frac in [0.10, 0.22, 0.36, 0.50, 0.63, 0.74, 0.85]]
    if inject_regime_shift:
        clog_starts.append(int(n_steps * 0.43))

    for idx, cs in enumerate(sorted(set(clog_starts))):
        if cs >= n_steps - 8:
            continue
        duration = int(rng.integers(14, 24))
        mag = 1.35 if (inject_regime_shift and idx == len(clog_starts) - 1) else (1.15 if idx == len(clog_starts) - 1 else 0.95)
        for k in range(cs, min(n_steps, cs + duration)):
            decay = np.exp(-(k - cs) / 14.0)
            event_valve_clog[k] = max(event_valve_clog[k], mag * decay)
        events.append(
            EventRecord(
                timestamp=timestamps[cs],
                step_index=cs,
                event_type="COOLANT_VALVE_CLOG",
                severity="critical" if mag > 1.05 else "warning",
                target_node="Event_Valve_Clog",
                magnitude=round(float(mag), 2),
                description=f"Particulate blockage detected in coolant intake line (severity {mag:.2f}x).",
            )
        )
        clear_idx = min(n_steps - 1, cs + duration)
        events.append(
            EventRecord(
                timestamp=timestamps[clear_idx],
                step_index=clear_idx,
                event_type="VALVE_FLUSH_COMPLETE",
                severity="info",
                target_node="Event_Valve_Clog",
                magnitude=0.2,
                description="Automated coolant bypass flush cleared partial intake obstruction.",
            )
        )

    incident_center = int(n_steps * 0.86)
    event_valve_clog[incident_center] = max(event_valve_clog[incident_center], 1.15)
    spindle_load[incident_center] = max(spindle_load[incident_center], 83.0)

    # Coolant Flow has independent pump speed fluctuations + ambient derating - valve clog shock
    coolant_flow = np.zeros(n_steps, dtype=float)
    coolant_flow[0] = 56.0
    for k in range(n_steps):
        pump_osc = 4.8 * np.sin(2 * np.pi * k / 53.0 + 0.4)
        coolant_flow[k] = np.clip(
            56.0
            + pump_osc
            - 0.60 * (ambient_temp[k] - 27.0)
            - 18.0 * event_valve_clog[k]
            + rng.normal(0, 3.8 * noise_level),
            18.0,
            80.0,
        )

    # Bearing Temp (with 1-step thermal inertia, baseline center ~68°C)
    bearing_temp = np.zeros(n_steps, dtype=float)
    bearing_temp[0] = 68.0
    for k in range(n_steps):
        prev_bt = bearing_temp[k - 1] if k > 0 else 68.0
        prev_load = spindle_load[k - 1] if k > 0 else spindle_load[k]
        prev_flow = coolant_flow[k - 1] if k > 0 else coolant_flow[k]
        target_bt = (
            66.0
            + 0.35 * (prev_load - 62.0)
            + 0.35 * (spindle_load[k] - 62.0)
            - 0.45 * (prev_flow - 52.0)
            - 0.55 * (coolant_flow[k] - 52.0)
            + 0.72 * (ambient_temp[k] - 27.0)
            + (4.5 if inject_regime_shift and k > int(n_steps * 0.55) else 0.0)
        )
        bearing_temp[k] = 0.25 * prev_bt + 0.75 * target_bt + rng.normal(0, 2.0 * noise_level)
    bearing_temp = np.clip(bearing_temp, 35.0, 130.0)

    # Acoustic Vibration driven by Bearing Temp with realistic mechanical variance
    acoustic_vib = np.clip(
        1.7
        + 0.12 * np.maximum(bearing_temp - 54.0, 0.0)
        + rng.normal(0, 0.85 * noise_level, n_steps),
        0.4,
        12.0,
    )

    # Correlation Trap 1: Power Draw is confounded by Spindle Load & Ambient Temp (does NOT cause Failure!)
    c_mult = max(0.2, confounder_strength)
    power_draw = np.clip(
        8.0
        + 0.42 * c_mult * spindle_load
        + 0.55 * c_mult * (ambient_temp - 25.0)
        + rng.normal(0, 1.8 * noise_level, n_steps),
        10.0,
        65.0,
    )

    # Correlation Trap 2: Alarm Rate is a pure downstream symptom of Acoustic Vibration (with PLC debounce jitter)
    alarm_rate = np.clip(
        np.round(
            np.maximum(0.0, 1.8 * (acoustic_vib - 1.6) + rng.normal(0, 1.75 * noise_level, n_steps))
        ),
        0.0,
        25.0,
    )

    # Calibrated Failure probability (~12% overall rate, peaking >85% on incidents)
    logit = (
        -3.1
        + 0.14 * (bearing_temp - 71.0)
        + 0.08 * (spindle_load - 68.0)
        + 1.05 * (acoustic_vib - 3.2)
    )
    failure_prob = _sigmoid(logit)
    failure = (rng.random(n_steps) < failure_prob).astype(int)
    # Guarantee deterministic failure markers on peak incident for clear demo
    failure[incident_center] = 1

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "Ambient_Temp": np.round(ambient_temp, 2),
            "Event_Valve_Clog": np.round(event_valve_clog, 3),
            "Spindle_Load": np.round(spindle_load, 2),
            "Coolant_Flow": np.round(coolant_flow, 2),
            "Bearing_Temp": np.round(bearing_temp, 2),
            "Acoustic_Vibration": np.round(acoustic_vib, 2),
            "Power_Draw": np.round(power_draw, 2),
            "Alarm_Rate": alarm_rate,
            "Failure": failure,
        }
    )

    node_meta = {
        "Ambient_Temp": NodeMetadata(
            id="Ambient_Temp",
            label="Ambient Temp",
            unit="°C",
            kind="exogenous",
            actionable=False,
            min_val=15.0,
            max_val=45.0,
            baseline_mean=float(df["Ambient_Temp"].mean()),
            baseline_std=float(df["Ambient_Temp"].std()),
            current_value=float(df["Ambient_Temp"].iloc[incident_center]),
            healthy_value=26.0,
            description="Facility ambient air temperature (exogenous environmental driver).",
            tier=0,
        ),
        "Event_Valve_Clog": NodeMetadata(
            id="Event_Valve_Clog",
            label="Valve Clog Event",
            unit="idx",
            kind="event",
            actionable=True,
            min_val=0.0,
            max_val=1.5,
            baseline_mean=float(df["Event_Valve_Clog"].mean()),
            baseline_std=float(df["Event_Valve_Clog"].std()),
            current_value=float(df["Event_Valve_Clog"].iloc[incident_center]),
            healthy_value=0.0,
            description="Asynchronous valve obstruction fault hazard decoded from event logs (flushable).",
            tier=0,
        ),
        "Spindle_Load": NodeMetadata(
            id="Spindle_Load",
            label="Spindle Load",
            unit="%",
            kind="telemetry",
            actionable=True,
            min_val=25.0,
            max_val=98.0,
            baseline_mean=float(df["Spindle_Load"].mean()),
            baseline_std=float(df["Spindle_Load"].std()),
            current_value=float(df["Spindle_Load"].iloc[incident_center]),
            healthy_value=58.0,
            description="Controllable CNC cutting torque/spindle load percentage.",
            tier=1,
        ),
        "Coolant_Flow": NodeMetadata(
            id="Coolant_Flow",
            label="Coolant Flow",
            unit="L/min",
            kind="telemetry",
            actionable=True,
            min_val=18.0,
            max_val=80.0,
            baseline_mean=float(df["Coolant_Flow"].mean()),
            baseline_std=float(df["Coolant_Flow"].std()),
            current_value=float(df["Coolant_Flow"].iloc[incident_center]),
            healthy_value=58.0,
            description="Controllable primary coolant circulation pump flow rate.",
            tier=1,
        ),
        "Bearing_Temp": NodeMetadata(
            id="Bearing_Temp",
            label="Bearing Temp",
            unit="°C",
            kind="telemetry",
            actionable=False,
            min_val=35.0,
            max_val=130.0,
            baseline_mean=float(df["Bearing_Temp"].mean()),
            baseline_std=float(df["Bearing_Temp"].std()),
            current_value=float(df["Bearing_Temp"].iloc[incident_center]),
            healthy_value=60.0,
            description="Observed internal spindle bearing temperature (not directly settable; driven by load & cooling).",
            tier=2,
        ),
        "Acoustic_Vibration": NodeMetadata(
            id="Acoustic_Vibration",
            label="Acoustic Vibration",
            unit="mm/s",
            kind="telemetry",
            actionable=False,
            min_val=0.4,
            max_val=12.0,
            baseline_mean=float(df["Acoustic_Vibration"].mean()),
            baseline_std=float(df["Acoustic_Vibration"].std()),
            current_value=float(df["Acoustic_Vibration"].iloc[incident_center]),
            healthy_value=1.8,
            description="High-frequency structural vibration caused by thermal expansion.",
            tier=3,
        ),
        "Power_Draw": NodeMetadata(
            id="Power_Draw",
            label="Power Draw (Trap)",
            unit="kW",
            kind="symptom",
            actionable=True,
            min_val=10.0,
            max_val=65.0,
            baseline_mean=float(df["Power_Draw"].mean()),
            baseline_std=float(df["Power_Draw"].std()),
            current_value=float(df["Power_Draw"].iloc[incident_center]),
            healthy_value=30.0,
            description="Auxiliary power meter reading — strongly confounded by Spindle Load & Ambient Temp (Correlation Trap!).",
            tier=4,
        ),
        "Alarm_Rate": NodeMetadata(
            id="Alarm_Rate",
            label="Alarm Rate (Symptom)",
            unit="alerts/hr",
            kind="symptom",
            actionable=True,
            min_val=0.0,
            max_val=25.0,
            baseline_mean=float(df["Alarm_Rate"].mean()),
            baseline_std=float(df["Alarm_Rate"].std()),
            current_value=float(df["Alarm_Rate"].iloc[incident_center]),
            healthy_value=0.0,
            description="PLC alert frequency downstream of vibration — muting alarms hides symptoms without fixing root cause.",
            tier=4,
        ),
        "Failure": NodeMetadata(
            id="Failure",
            label="Turbine Failure",
            unit="prob",
            kind="target",
            actionable=False,
            min_val=0.0,
            max_val=1.0,
            baseline_mean=float(df["Failure"].mean()),
            baseline_std=float(df["Failure"].std()),
            current_value=float(failure_prob[incident_center]),
            healthy_value=0.02,
            description="System failure indicator (1 = mechanical shutdown / thermal trip).",
            tier=5,
        ),
    }

    gt_edges = [
        ("Ambient_Temp", "Coolant_Flow"),
        ("Ambient_Temp", "Bearing_Temp"),
        ("Ambient_Temp", "Power_Draw"),
        ("Event_Valve_Clog", "Coolant_Flow"),
        ("Coolant_Flow", "Bearing_Temp"),
        ("Spindle_Load", "Bearing_Temp"),
        ("Spindle_Load", "Power_Draw"),
        ("Spindle_Load", "Failure"),
        ("Bearing_Temp", "Acoustic_Vibration"),
        ("Bearing_Temp", "Failure"),
        ("Acoustic_Vibration", "Alarm_Rate"),
        ("Acoustic_Vibration", "Failure"),
    ]

    return TwinDatasetBundle(
        dataset_id="cnc_turbine",
        name="CNC Industrial Turbine Twin",
        subtitle="Thermal-mechanical cascade with coolant clog events & power/alarm correlation traps",
        kind="simulation",
        df=df,
        events=sorted(events, key=lambda e: e.step_index),
        node_meta=node_meta,
        target_node="Failure",
        ground_truth_edges=gt_edges,
        scenario_config={
            "scenario_id": "cnc_turbine",
            "n_steps": n_steps,
            "noise_level": noise_level,
            "confounder_strength": confounder_strength,
            "inject_regime_shift": inject_regime_shift,
            "seed": seed,
            "baseline_incident_index": incident_center,
        },
    )


def generate_cloud_k8s_scenario(
    n_steps: int = 600,
    noise_level: float = 1.0,
    confounder_strength: float = 1.0,
    inject_regime_shift: bool = False,
    seed: int = 42,
) -> TwinDatasetBundle:
    """
    Scenario 2: Cloud Microservice & Kubernetes Cascade Twin.
    Ground-Truth Causal Structure:
      Traffic_RPS -> CPU_Util, DB_Pool_Wait_ms
      Event_Memory_Leak -> Heap_Memory_Pct
      DB_Pool_Size -> DB_Pool_Wait_ms
      Cache_Hit_Ratio -> DB_Pool_Wait_ms, CPU_Util
      CPU_Util -> Log_Bytes_MBps, P99_Latency_ms
      DB_Pool_Wait_ms -> P99_Latency_ms, Service_Failure
      Heap_Memory_Pct -> P99_Latency_ms, Service_Failure
      P99_Latency_ms -> Service_Failure
    Correlation Traps:
      - Log_Bytes_MBps (downstream of CPU_Util; disabling logging gives 0 failure fix)
    """
    rng = np.random.default_rng(seed + 101)
    timestamps = _build_timestamps(n_steps, datetime(2026, 12, 1, 9, 0, 0), step_minutes=2)
    t = np.arange(n_steps, dtype=float)

    traffic_rps = np.clip(
        1400.0 + 680.0 * np.sin(2 * np.pi * t / 131.0) + rng.normal(0, 150.0 * noise_level, n_steps),
        400.0,
        3500.0,
    )
    db_pool_size = np.clip(
        48.0 + 12.0 * np.cos(2 * np.pi * t / 173.0 + 0.8) + rng.normal(0, 4.5 * noise_level, n_steps),
        16.0,
        128.0,
    )
    cache_hit = np.clip(
        76.0 + 8.0 * np.sin(2 * np.pi * t / 97.0 + 1.9) + rng.normal(0, 4.2 * noise_level, n_steps),
        40.0,
        98.0,
    )

    event_mem_leak = np.zeros(n_steps, dtype=float)
    events: list[EventRecord] = []
    leak_starts = [int(n_steps * f) for f in [0.12, 0.27, 0.44, 0.61, 0.76, 0.85]]
    if inject_regime_shift:
        leak_starts.append(int(n_steps * 0.52))

    for ls in sorted(set(leak_starts)):
        dur = int(rng.integers(14, 24))
        for k in range(ls, min(n_steps, ls + dur)):
            event_mem_leak[k] = min(1.4, (k - ls + 1) / 12.0)
        events.append(
            EventRecord(
                timestamp=timestamps[ls],
                step_index=ls,
                event_type="DEPLOY_MEMORY_LEAK",
                severity="critical",
                target_node="Event_Memory_Leak",
                magnitude=1.0,
                description="Canary rollout v2.14.3 triggered unmanaged connection buffer retention.",
            )
        )
        rb_idx = min(n_steps - 1, ls + dur)
        events.append(
            EventRecord(
                timestamp=timestamps[rb_idx],
                step_index=rb_idx,
                event_type="POD_ROLLING_RESTART",
                severity="info",
                target_node="Event_Memory_Leak",
                magnitude=0.1,
                description="Kubernetes HPA / OOM controller cycled affected worker pods.",
            )
        )

    incident_center = int(n_steps * 0.86)
    event_mem_leak[incident_center] = max(event_mem_leak[incident_center], 1.1)

    heap_memory = np.clip(
        46.0 + 34.0 * event_mem_leak + 0.007 * (traffic_rps - 1400.0) + rng.normal(0, 3.2 * noise_level, n_steps),
        20.0,
        99.0,
    )
    cpu_util = np.clip(
        28.0 + 0.022 * traffic_rps - 0.45 * (cache_hit - 70.0) + rng.normal(0, 3.5 * noise_level, n_steps),
        12.0,
        98.0,
    )
    db_pool_wait = np.clip(
        52.0
        + 0.055 * (traffic_rps - 1200.0)
        - 1.85 * (db_pool_size - 45.0)
        - 1.35 * (cache_hit - 72.0)
        + rng.normal(0, 10.0 * noise_level, n_steps),
        4.0,
        380.0,
    )
    p99_latency = np.clip(
        48.0
        + 1.35 * db_pool_wait
        + 2.3 * np.maximum(heap_memory - 52.0, 0.0)
        + 1.15 * np.maximum(cpu_util - 48.0, 0.0)
        + rng.normal(0, 22.0 * noise_level, n_steps),
        25.0,
        950.0,
    )
    c_mult = max(0.2, confounder_strength)
    log_bytes = np.clip(
        12.0 + 0.85 * c_mult * cpu_util + 0.015 * c_mult * traffic_rps + rng.normal(0, 4.5 * noise_level, n_steps),
        8.0,
        160.0,
    )

    logit = (
        -3.1
        + 0.032 * (db_pool_wait - 72.0)
        + 0.095 * (heap_memory - 62.0)
        + 0.018 * (p99_latency - 195.0)
    )
    failure_prob = _sigmoid(logit)
    failure = (rng.random(n_steps) < failure_prob).astype(int)
    failure[incident_center] = 1

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "Traffic_RPS": np.round(traffic_rps, 1),
            "Event_Memory_Leak": np.round(event_mem_leak, 3),
            "DB_Pool_Size": np.round(db_pool_size, 1),
            "Cache_Hit_Ratio": np.round(cache_hit, 2),
            "Heap_Memory_Pct": np.round(heap_memory, 2),
            "CPU_Util": np.round(cpu_util, 2),
            "DB_Pool_Wait_ms": np.round(db_pool_wait, 2),
            "Log_Bytes_MBps": np.round(log_bytes, 2),
            "P99_Latency_ms": np.round(p99_latency, 2),
            "Service_Failure": failure,
        }
    )

    node_meta = {
        "Traffic_RPS": NodeMetadata(
            id="Traffic_RPS",
            label="Ingress Traffic",
            unit="req/s",
            kind="exogenous",
            actionable=False,
            min_val=400.0,
            max_val=3500.0,
            baseline_mean=float(df["Traffic_RPS"].mean()),
            baseline_std=float(df["Traffic_RPS"].std()),
            current_value=float(df["Traffic_RPS"].iloc[incident_center]),
            healthy_value=1400.0,
            description="External incoming API request volume (uncontrollable demand).",
            tier=0,
        ),
        "Event_Memory_Leak": NodeMetadata(
            id="Event_Memory_Leak",
            label="Deploy Leak Event",
            unit="idx",
            kind="event",
            actionable=True,
            min_val=0.0,
            max_val=1.4,
            baseline_mean=float(df["Event_Memory_Leak"].mean()),
            baseline_std=float(df["Event_Memory_Leak"].std()),
            current_value=float(df["Event_Memory_Leak"].iloc[incident_center]),
            healthy_value=0.0,
            description="Deployment anomaly hazard decoded from CI/CD events (reversible via rollback).",
            tier=0,
        ),
        "DB_Pool_Size": NodeMetadata(
            id="DB_Pool_Size",
            label="DB Pool Size",
            unit="conns",
            kind="telemetry",
            actionable=True,
            min_val=16.0,
            max_val=128.0,
            baseline_mean=float(df["DB_Pool_Size"].mean()),
            baseline_std=float(df["DB_Pool_Size"].std()),
            current_value=float(df["DB_Pool_Size"].iloc[incident_center]),
            healthy_value=64.0,
            description="Max active PostgreSQL connection pool slots per service replica.",
            tier=1,
        ),
        "Cache_Hit_Ratio": NodeMetadata(
            id="Cache_Hit_Ratio",
            label="Cache Hit Ratio",
            unit="%",
            kind="telemetry",
            actionable=True,
            min_val=40.0,
            max_val=98.0,
            baseline_mean=float(df["Cache_Hit_Ratio"].mean()),
            baseline_std=float(df["Cache_Hit_Ratio"].std()),
            current_value=float(df["Cache_Hit_Ratio"].iloc[incident_center]),
            healthy_value=84.0,
            description="Redis edge cache hit percentage (tunable via TTL/warm-up).",
            tier=1,
        ),
        "Heap_Memory_Pct": NodeMetadata(
            id="Heap_Memory_Pct",
            label="JVM/Node Heap",
            unit="%",
            kind="telemetry",
            actionable=False,
            min_val=20.0,
            max_val=99.0,
            baseline_mean=float(df["Heap_Memory_Pct"].mean()),
            baseline_std=float(df["Heap_Memory_Pct"].std()),
            current_value=float(df["Heap_Memory_Pct"].iloc[incident_center]),
            healthy_value=48.0,
            description="Container heap utilization driven by traffic and deploy memory leaks.",
            tier=2,
        ),
        "CPU_Util": NodeMetadata(
            id="CPU_Util",
            label="CPU Utilization",
            unit="%",
            kind="telemetry",
            actionable=False,
            min_val=12.0,
            max_val=98.0,
            baseline_mean=float(df["CPU_Util"].mean()),
            baseline_std=float(df["CPU_Util"].std()),
            current_value=float(df["CPU_Util"].iloc[incident_center]),
            healthy_value=45.0,
            description="Worker compute saturation.",
            tier=2,
        ),
        "DB_Pool_Wait_ms": NodeMetadata(
            id="DB_Pool_Wait_ms",
            label="DB Queue Wait",
            unit="ms",
            kind="telemetry",
            actionable=False,
            min_val=4.0,
            max_val=380.0,
            baseline_mean=float(df["DB_Pool_Wait_ms"].mean()),
            baseline_std=float(df["DB_Pool_Wait_ms"].std()),
            current_value=float(df["DB_Pool_Wait_ms"].iloc[incident_center]),
            healthy_value=22.0,
            description="Time requests stall waiting for an available DB connection.",
            tier=2,
        ),
        "Log_Bytes_MBps": NodeMetadata(
            id="Log_Bytes_MBps",
            label="Log Volume (Trap)",
            unit="MB/s",
            kind="symptom",
            actionable=True,
            min_val=8.0,
            max_val=160.0,
            baseline_mean=float(df["Log_Bytes_MBps"].mean()),
            baseline_std=float(df["Log_Bytes_MBps"].std()),
            current_value=float(df["Log_Bytes_MBps"].iloc[incident_center]),
            healthy_value=45.0,
            description="Telemetry logging throughput confounded by traffic & CPU — muting logs won't prevent outages.",
            tier=4,
        ),
        "P99_Latency_ms": NodeMetadata(
            id="P99_Latency_ms",
            label="P99 Latency",
            unit="ms",
            kind="telemetry",
            actionable=False,
            min_val=25.0,
            max_val=950.0,
            baseline_mean=float(df["P99_Latency_ms"].mean()),
            baseline_std=float(df["P99_Latency_ms"].std()),
            current_value=float(df["P99_Latency_ms"].iloc[incident_center]),
            healthy_value=95.0,
            description="End-to-end 99th percentile tail latency.",
            tier=3,
        ),
        "Service_Failure": NodeMetadata(
            id="Service_Failure",
            label="5xx Service Outage",
            unit="prob",
            kind="target",
            actionable=False,
            min_val=0.0,
            max_val=1.0,
            baseline_mean=float(df["Service_Failure"].mean()),
            baseline_std=float(df["Service_Failure"].std()),
            current_value=float(failure_prob[incident_center]),
            healthy_value=0.02,
            description="HTTP 5xx timeout / pod crash-loop failure indicator.",
            tier=5,
        ),
    }

    gt_edges = [
        ("Traffic_RPS", "CPU_Util"),
        ("Traffic_RPS", "DB_Pool_Wait_ms"),
        ("Traffic_RPS", "Log_Bytes_MBps"),
        ("Event_Memory_Leak", "Heap_Memory_Pct"),
        ("DB_Pool_Size", "DB_Pool_Wait_ms"),
        ("Cache_Hit_Ratio", "DB_Pool_Wait_ms"),
        ("Cache_Hit_Ratio", "CPU_Util"),
        ("CPU_Util", "Log_Bytes_MBps"),
        ("CPU_Util", "P99_Latency_ms"),
        ("DB_Pool_Wait_ms", "P99_Latency_ms"),
        ("DB_Pool_Wait_ms", "Service_Failure"),
        ("Heap_Memory_Pct", "P99_Latency_ms"),
        ("Heap_Memory_Pct", "Service_Failure"),
        ("P99_Latency_ms", "Service_Failure"),
    ]

    return TwinDatasetBundle(
        dataset_id="cloud_k8s",
        name="Cloud Kubernetes Cascade Twin",
        subtitle="Microservice connection pool starvation, memory leak deploy events & logging traps",
        kind="simulation",
        df=df,
        events=sorted(events, key=lambda e: e.step_index),
        node_meta=node_meta,
        target_node="Service_Failure",
        ground_truth_edges=gt_edges,
        scenario_config={
            "scenario_id": "cloud_k8s",
            "n_steps": n_steps,
            "noise_level": noise_level,
            "confounder_strength": confounder_strength,
            "inject_regime_shift": inject_regime_shift,
            "seed": seed,
            "baseline_incident_index": incident_center,
        },
    )


def generate_ev_battery_scenario(
    n_steps: int = 600,
    noise_level: float = 1.0,
    confounder_strength: float = 1.0,
    inject_regime_shift: bool = False,
    seed: int = 42,
) -> TwinDatasetBundle:
    """
    Scenario 3: EV Fast-Charge Battery Thermal Runaway Twin.
    """
    rng = np.random.default_rng(seed + 202)
    timestamps = _build_timestamps(n_steps, datetime(2026, 12, 1, 10, 0, 0), step_minutes=1)
    t = np.arange(n_steps, dtype=float)

    ambient_temp = 29.0 + 5.5 * np.sin(2 * np.pi * t / 193.0) + rng.normal(0, 1.2 * noise_level, n_steps)
    charge_current = np.clip(
        2.2 + 0.9 * np.cos(2 * np.pi * t / 89.0 + 0.7) + rng.normal(0, 0.35 * noise_level, n_steps),
        0.5,
        4.2,
    )

    event_pump_fault = np.zeros(n_steps, dtype=float)
    events: list[EventRecord] = []
    for fs in [int(n_steps * f) for f in [0.11, 0.25, 0.41, 0.57, 0.72, 0.85]]:
        dur = 18
        for k in range(fs, min(n_steps, fs + dur)):
            event_pump_fault[k] = np.exp(-(k - fs) / 14.0)
        events.append(
            EventRecord(
                timestamp=timestamps[fs],
                step_index=fs,
                event_type="THERMAL_LOOP_CAVITATION",
                severity="warning",
                target_node="Event_Pump_Fault",
                magnitude=1.0,
                description="Battery chiller impeller cavitation lowered heat rejection capacity.",
            )
        )

    incident_center = int(n_steps * 0.86)
    event_pump_fault[incident_center] = max(event_pump_fault[incident_center], 1.1)

    fan_rpm = np.clip(
        2600.0 - 780.0 * event_pump_fault - 22.0 * (ambient_temp - 29.0) + rng.normal(0, 140.0 * noise_level, n_steps),
        900.0,
        4500.0,
    )
    cell_temp = np.clip(
        24.0
        + 0.75 * ambient_temp
        + 6.2 * charge_current
        - 0.0075 * fan_rpm
        + (5.0 if inject_regime_shift else 0.0)
        + rng.normal(0, 1.8 * noise_level, n_steps),
        22.0,
        85.0,
    )
    voltage_drift = np.clip(
        18.0 + 1.8 * np.maximum(cell_temp - 40.0, 0.0) + 5.5 * charge_current + rng.normal(0, 4.5 * noise_level, n_steps),
        5.0,
        140.0,
    )
    c_mult = max(0.2, confounder_strength)
    bms_ripple = np.clip(
        2.0 + 3.2 * c_mult * charge_current + 0.18 * c_mult * (ambient_temp - 20.0) + rng.normal(0, 0.7 * noise_level, n_steps),
        1.0,
        28.0,
    )

    logit = -3.0 + 0.18 * (cell_temp - 45.0) + 0.055 * (voltage_drift - 42.0) + 1.1 * (charge_current - 2.6)
    failure_prob = _sigmoid(logit)
    failure = (rng.random(n_steps) < failure_prob).astype(int)
    failure[incident_center] = 1

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "Ambient_Temp": np.round(ambient_temp, 2),
            "Event_Pump_Fault": np.round(event_pump_fault, 3),
            "Charge_Current_C": np.round(charge_current, 2),
            "Cooling_Fan_RPM": np.round(fan_rpm, 0),
            "Cell_Temp": np.round(cell_temp, 2),
            "Voltage_Drift_mV": np.round(voltage_drift, 2),
            "BMS_Ripple_mV": np.round(bms_ripple, 2),
            "Thermal_Failure": failure,
        }
    )

    node_meta = {
        "Ambient_Temp": NodeMetadata(
            id="Ambient_Temp",
            label="Ambient Temp",
            unit="°C",
            kind="exogenous",
            actionable=False,
            min_val=15.0,
            max_val=48.0,
            baseline_mean=float(df["Ambient_Temp"].mean()),
            baseline_std=float(df["Ambient_Temp"].std()),
            current_value=float(df["Ambient_Temp"].iloc[incident_center]),
            healthy_value=26.0,
            description="Charging station ambient air temperature.",
            tier=0,
        ),
        "Event_Pump_Fault": NodeMetadata(
            id="Event_Pump_Fault",
            label="Pump Fault Event",
            unit="idx",
            kind="event",
            actionable=True,
            min_val=0.0,
            max_val=1.2,
            baseline_mean=float(df["Event_Pump_Fault"].mean()),
            baseline_std=float(df["Event_Pump_Fault"].std()),
            current_value=float(df["Event_Pump_Fault"].iloc[incident_center]),
            healthy_value=0.0,
            description="Chiller cavitation event hazard.",
            tier=0,
        ),
        "Charge_Current_C": NodeMetadata(
            id="Charge_Current_C",
            label="Charge Rate",
            unit="C",
            kind="telemetry",
            actionable=True,
            min_val=0.5,
            max_val=4.2,
            baseline_mean=float(df["Charge_Current_C"].mean()),
            baseline_std=float(df["Charge_Current_C"].std()),
            current_value=float(df["Charge_Current_C"].iloc[incident_center]),
            healthy_value=1.8,
            description="DC fast-charging C-rate delivered to battery pack.",
            tier=1,
        ),
        "Cooling_Fan_RPM": NodeMetadata(
            id="Cooling_Fan_RPM",
            label="Cooling Fan",
            unit="RPM",
            kind="telemetry",
            actionable=True,
            min_val=900.0,
            max_val=4500.0,
            baseline_mean=float(df["Cooling_Fan_RPM"].mean()),
            baseline_std=float(df["Cooling_Fan_RPM"].std()),
            current_value=float(df["Cooling_Fan_RPM"].iloc[incident_center]),
            healthy_value=3200.0,
            description="Active pack thermal management fan speed.",
            tier=1,
        ),
        "Cell_Temp": NodeMetadata(
            id="Cell_Temp",
            label="Cell Core Temp",
            unit="°C",
            kind="telemetry",
            actionable=False,
            min_val=22.0,
            max_val=85.0,
            baseline_mean=float(df["Cell_Temp"].mean()),
            baseline_std=float(df["Cell_Temp"].std()),
            current_value=float(df["Cell_Temp"].iloc[incident_center]),
            healthy_value=36.0,
            description="Internal Li-ion cell core temperature.",
            tier=2,
        ),
        "Voltage_Drift_mV": NodeMetadata(
            id="Voltage_Drift_mV",
            label="Cell Voltage Drift",
            unit="mV",
            kind="telemetry",
            actionable=False,
            min_val=5.0,
            max_val=140.0,
            baseline_mean=float(df["Voltage_Drift_mV"].mean()),
            baseline_std=float(df["Voltage_Drift_mV"].std()),
            current_value=float(df["Voltage_Drift_mV"].iloc[incident_center]),
            healthy_value=24.0,
            description="Inter-cell voltage imbalance driven by heat & current load.",
            tier=3,
        ),
        "BMS_Ripple_mV": NodeMetadata(
            id="BMS_Ripple_mV",
            label="BMS Ripple (Trap)",
            unit="mV",
            kind="symptom",
            actionable=True,
            min_val=1.0,
            max_val=28.0,
            baseline_mean=float(df["BMS_Ripple_mV"].mean()),
            baseline_std=float(df["BMS_Ripple_mV"].std()),
            current_value=float(df["BMS_Ripple_mV"].iloc[incident_center]),
            healthy_value=9.0,
            description="Sensor bus ripple confounded by charge current — filtering ripple does not cool cells.",
            tier=4,
        ),
        "Thermal_Failure": NodeMetadata(
            id="Thermal_Failure",
            label="Thermal Cutoff Risk",
            unit="prob",
            kind="target",
            actionable=False,
            min_val=0.0,
            max_val=1.0,
            baseline_mean=float(df["Thermal_Failure"].mean()),
            baseline_std=float(df["Thermal_Failure"].std()),
            current_value=float(failure_prob[incident_center]),
            healthy_value=0.02,
            description="Battery thermal runaway / BMS emergency cutoff probability.",
            tier=5,
        ),
    }

    gt_edges = [
        ("Ambient_Temp", "Cooling_Fan_RPM"),
        ("Ambient_Temp", "Cell_Temp"),
        ("Ambient_Temp", "BMS_Ripple_mV"),
        ("Event_Pump_Fault", "Cooling_Fan_RPM"),
        ("Charge_Current_C", "Cell_Temp"),
        ("Charge_Current_C", "Voltage_Drift_mV"),
        ("Charge_Current_C", "BMS_Ripple_mV"),
        ("Charge_Current_C", "Thermal_Failure"),
        ("Cooling_Fan_RPM", "Cell_Temp"),
        ("Cell_Temp", "Voltage_Drift_mV"),
        ("Cell_Temp", "Thermal_Failure"),
        ("Voltage_Drift_mV", "Thermal_Failure"),
    ]

    return TwinDatasetBundle(
        dataset_id="ev_battery",
        name="EV Battery Thermal Twin",
        subtitle="Fast-charge thermal stress, chiller cavitation events & bus ripple traps",
        kind="simulation",
        df=df,
        events=sorted(events, key=lambda e: e.step_index),
        node_meta=node_meta,
        target_node="Thermal_Failure",
        ground_truth_edges=gt_edges,
        scenario_config={
            "scenario_id": "ev_battery",
            "n_steps": n_steps,
            "noise_level": noise_level,
            "confounder_strength": confounder_strength,
            "inject_regime_shift": inject_regime_shift,
            "seed": seed,
            "baseline_incident_index": incident_center,
        },
    )


def get_scenario(
    scenario_id: str,
    n_steps: int = 600,
    noise_level: float = 1.0,
    confounder_strength: float = 1.0,
    inject_regime_shift: bool = False,
    seed: int = 42,
) -> TwinDatasetBundle:
    if scenario_id == "cnc_turbine":
        return generate_cnc_turbine_scenario(n_steps, noise_level, confounder_strength, inject_regime_shift, seed)
    if scenario_id == "cloud_k8s":
        return generate_cloud_k8s_scenario(n_steps, noise_level, confounder_strength, inject_regime_shift, seed)
    if scenario_id == "ev_battery":
        return generate_ev_battery_scenario(n_steps, noise_level, confounder_strength, inject_regime_shift, seed)
    raise ValueError(f"Unknown scenario_id: {scenario_id}")
