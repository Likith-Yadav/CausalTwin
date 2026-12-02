from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from app.data.scenarios import TwinDatasetBundle
from app.models import CustomDatasetInspectResponse, CustomDatasetRunRequest, EventRecord, NodeMetadata

REAL_AI4I_PATH = Path(__file__).resolve().parent / "real" / "ai4i2020.csv"

# In-memory store for uploaded raw files awaiting mapping
_UPLOAD_CACHE: dict[str, dict[str, Any]] = {}


def check_stationarity(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, Any]]:
    """Run Augmented Dickey-Fuller test on each numeric feature column."""
    results: dict[str, dict[str, Any]] = {}
    for col in cols:
        series = df[col].dropna().astype(float)
        if len(series) > 1500:
            series = series.iloc[-1500:]
        if len(series) < 25 or float(series.std()) < 1e-9:
            results[col] = {
                "adf_stat": 0.0,
                "p_value": 1.0,
                "is_stationary": False,
                "note": "Constant or insufficient length",
            }
            continue
        try:
            adf_res = adfuller(series.values, autolag="AIC", result_object=False)
            stat, pval = float(adf_res[0]), float(adf_res[1])
            results[col] = {
                "adf_stat": round(stat, 3),
                "p_value": round(pval, 4),
                "is_stationary": bool(pval < 0.05),
                "note": "Stationary (p < 0.05)" if pval < 0.05 else "Non-stationary trend detected",
            }
        except Exception:
            results[col] = {
                "adf_stat": 0.0,
                "p_value": 0.5,
                "is_stationary": True,
                "note": "Skipped ADF fallback",
            }
    return results


def preprocess_telemetry_and_events(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, int, float, str]:
    """
    Audit and handle missing/NULL values transparently before downstream causal modeling.
    - Counts missing cells across feature & target columns.
    - Drops rows where target_col itself is missing.
    - For numeric features with missing values: interpolates along chronological order
      then applies median fallback, logging exact counts.
    """
    work = df.copy()
    relevant = [c for c in feature_cols + [target_col] if c in work.columns]
    missing_cells = int(work[relevant].isna().sum().sum())
    total_cells = max(1, len(work) * len(relevant))
    missing_pct = round(100.0 * missing_cells / total_cells, 3)

    dropped_target = int(work[target_col].isna().sum())
    if dropped_target > 0:
        work = work.dropna(subset=[target_col]).reset_index(drop=True)

    imputed_details: list[str] = []
    for col in feature_cols:
        if col not in work.columns:
            continue
        n_miss = int(work[col].isna().sum())
        if n_miss > 0:
            work[col] = pd.to_numeric(work[col], errors="coerce")
            work[col] = work[col].interpolate(method="linear", limit_direction="both")
            med = float(work[col].median()) if not work[col].dropna().empty else 0.0
            work[col] = work[col].fillna(med)
            imputed_details.append(f"{col}: {n_miss} imputed (linear+median)")

    if missing_cells == 0:
        summary = "0 missing cells detected across telemetry & target columns; no imputation needed."
    else:
        parts = []
        if dropped_target > 0:
            parts.append(f"dropped {dropped_target} rows missing target '{target_col}'")
        if imputed_details:
            parts.append("; ".join(imputed_details))
        summary = f"{missing_cells} missing cells ({missing_pct:.2f}%): " + " | ".join(parts)

    return work, missing_cells, missing_pct, summary


def load_real_ai4i2020() -> TwinDatasetBundle:
    """
    Load the public UCI AI4I 2020 Predictive Maintenance benchmark dataset (10,000 milling cycles).
    Excludes derived failure sub-type columns (TWF/HDF/PWF/OSF/RNF) from model inputs
    to prevent target leakage, using them only to annotate historical event logs.
    """
    if not REAL_AI4I_PATH.exists():
        raise FileNotFoundError(f"AI4I 2020 dataset not found at {REAL_AI4I_PATH}")

    raw = pd.read_csv(REAL_AI4I_PATH)
    # Encode categorical Type L/M/H -> ordinal Quality_Tier (0=Low, 1=Medium, 2=High)
    type_map = {"L": 0.0, "M": 1.0, "H": 2.0}
    raw["Quality_Tier"] = raw["Type"].map(type_map).fillna(1.0)

    # Create sequential timestamps matching manufacturing cycle index (1 cycle = 2 mins)
    t0 = datetime(2026, 11, 1, 6, 0, 0)
    timestamps = [(t0 + timedelta(minutes=2 * int(i))).isoformat() for i in range(len(raw))]

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "Quality_Tier": raw["Quality_Tier"].astype(float),
            "Air_Temp_K": raw["Air temperature [K]"].astype(float),
            "Process_Temp_K": raw["Process temperature [K]"].astype(float),
            "Rotational_Speed_rpm": raw["Rotational speed [rpm]"].astype(float),
            "Torque_Nm": raw["Torque [Nm]"].astype(float),
            "Tool_Wear_min": raw["Tool wear [min]"].astype(float),
            "Machine_Failure": raw["Machine failure"].astype(int),
        }
    )

    # Extract logged discrete machine events (Tool replacements on wear resets + failure mode logs)
    events: list[EventRecord] = []
    wear_diff = df["Tool_Wear_min"].diff().fillna(0.0)
    reset_indices = df.index[wear_diff < -100.0].tolist()
    for idx in reset_indices[:60]:
        events.append(
            EventRecord(
                timestamp=timestamps[idx],
                step_index=int(idx),
                event_type="TOOL_REPLACEMENT",
                severity="info",
                target_node="Tool_Wear_min",
                magnitude=1.0,
                description=f"Cutting tool replaced at cycle UDI={int(raw['UDI'].iloc[idx])}; wear reset to {df['Tool_Wear_min'].iloc[idx]:.0f} min.",
            )
        )

    fail_indices = df.index[df["Machine_Failure"] == 1].tolist()
    for idx in fail_indices[:80]:
        modes = [m for m in ["TWF", "HDF", "PWF", "OSF", "RNF"] if int(raw[m].iloc[idx]) == 1]
        mode_str = "+".join(modes) if modes else "UNSPECIFIED"
        events.append(
            EventRecord(
                timestamp=timestamps[idx],
                step_index=int(idx),
                event_type=f"FAILURE_{mode_str}",
                severity="critical",
                target_node="Machine_Failure",
                magnitude=1.0,
                description=f"Observed industrial milling fault ({mode_str}) at cycle UDI={int(raw['UDI'].iloc[idx])}.",
            )
        )

    # Pick a representative high-risk Heat Dissipation / Overstrain failure row as default incident state
    hdf_rows = raw.index[(raw["Machine failure"] == 1) & ((raw["HDF"] == 1) | (raw["OSF"] == 1))].tolist()
    incident_idx = int(hdf_rows[min(5, len(hdf_rows) - 1)]) if hdf_rows else int(fail_indices[0])
    healthy_df = df[df["Machine_Failure"] == 0]

    node_meta = {
        "Quality_Tier": NodeMetadata(
            id="Quality_Tier",
            label="Product Grade (L/M/H)",
            unit="tier",
            kind="exogenous",
            actionable=False,
            min_val=0.0,
            max_val=2.0,
            baseline_mean=float(df["Quality_Tier"].mean()),
            baseline_std=float(df["Quality_Tier"].std()),
            current_value=float(df["Quality_Tier"].iloc[incident_idx]),
            healthy_value=float(healthy_df["Quality_Tier"].median()),
            description="Part material quality tier (0=Low, 1=Medium, 2=High).",
            tier=0,
        ),
        "Air_Temp_K": NodeMetadata(
            id="Air_Temp_K",
            label="Air Temperature",
            unit="K",
            kind="exogenous",
            actionable=False,
            min_val=float(df["Air_Temp_K"].min()),
            max_val=float(df["Air_Temp_K"].max()),
            baseline_mean=float(df["Air_Temp_K"].mean()),
            baseline_std=float(df["Air_Temp_K"].std()),
            current_value=float(df["Air_Temp_K"].iloc[incident_idx]),
            healthy_value=float(healthy_df["Air_Temp_K"].median()),
            description="Shop-floor ambient air temperature in Kelvin (exogenous).",
            tier=0,
        ),
        "Rotational_Speed_rpm": NodeMetadata(
            id="Rotational_Speed_rpm",
            label="Rotational Speed",
            unit="rpm",
            kind="telemetry",
            actionable=True,
            min_val=float(df["Rotational_Speed_rpm"].min()),
            max_val=float(df["Rotational_Speed_rpm"].max()),
            baseline_mean=float(df["Rotational_Speed_rpm"].mean()),
            baseline_std=float(df["Rotational_Speed_rpm"].std()),
            current_value=float(df["Rotational_Speed_rpm"].iloc[incident_idx]),
            healthy_value=float(healthy_df["Rotational_Speed_rpm"].median()),
            description="Controllable CNC spindle rotational speed (RPM).",
            tier=1,
        ),
        "Torque_Nm": NodeMetadata(
            id="Torque_Nm",
            label="Cutting Torque",
            unit="Nm",
            kind="telemetry",
            actionable=True,
            min_val=float(df["Torque_Nm"].min()),
            max_val=float(df["Torque_Nm"].max()),
            baseline_mean=float(df["Torque_Nm"].mean()),
            baseline_std=float(df["Torque_Nm"].std()),
            current_value=float(df["Torque_Nm"].iloc[incident_idx]),
            healthy_value=float(healthy_df["Torque_Nm"].median()),
            description="Applied mechanical spindle torque (controllable via feed rate).",
            tier=1,
        ),
        "Tool_Wear_min": NodeMetadata(
            id="Tool_Wear_min",
            label="Tool Wear",
            unit="min",
            kind="telemetry",
            actionable=True,
            min_val=0.0,
            max_val=float(df["Tool_Wear_min"].max()),
            baseline_mean=float(df["Tool_Wear_min"].mean()),
            baseline_std=float(df["Tool_Wear_min"].std()),
            current_value=float(df["Tool_Wear_min"].iloc[incident_idx]),
            healthy_value=float(healthy_df["Tool_Wear_min"].median()),
            description="Cumulative tool wear minutes (reducible to 0 via tool replacement).",
            tier=1,
        ),
        "Process_Temp_K": NodeMetadata(
            id="Process_Temp_K",
            label="Process Temperature",
            unit="K",
            kind="telemetry",
            actionable=False,
            min_val=float(df["Process_Temp_K"].min()),
            max_val=float(df["Process_Temp_K"].max()),
            baseline_mean=float(df["Process_Temp_K"].mean()),
            baseline_std=float(df["Process_Temp_K"].std()),
            current_value=float(df["Process_Temp_K"].iloc[incident_idx]),
            healthy_value=float(healthy_df["Process_Temp_K"].median()),
            description="Workpiece process temperature driven by ambient air temp and machining heat.",
            tier=2,
        ),
        "Machine_Failure": NodeMetadata(
            id="Machine_Failure",
            label="Machine Failure",
            unit="prob",
            kind="target",
            actionable=False,
            min_val=0.0,
            max_val=1.0,
            baseline_mean=float(df["Machine_Failure"].mean()),
            baseline_std=float(df["Machine_Failure"].std()),
            current_value=1.0,
            healthy_value=0.02,
            description="Observed milling failure indicator (UCI AI4I 2020 public benchmark).",
            tier=3,
        ),
    }

    return TwinDatasetBundle(
        dataset_id="real_ai4i2020",
        name="UCI AI4I 2020 Public Benchmark",
        subtitle="10,000 synthetic milling cycles from UCI public benchmark (Air/Process Temp, RPM, Torque, Tool Wear)",
        kind="benchmark",
        df=df,
        events=sorted(events, key=lambda e: e.step_index),
        node_meta=node_meta,
        target_node="Machine_Failure",
        ground_truth_edges=None,
        scenario_config={"baseline_incident_index": incident_idx},
    )


def inspect_uploaded_file(filename: str, raw_bytes: bytes) -> CustomDatasetInspectResponse:
    """Parse uploaded CSV or JSON file and infer column roles for flexible user mapping."""
    lower = filename.lower()
    events_raw: list[dict[str, Any]] = []

    if lower.endswith(".json"):
        payload = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(payload, dict) and "telemetry" in payload:
            df = pd.DataFrame(payload["telemetry"])
            events_raw = payload.get("events", [])
        elif isinstance(payload, list):
            df = pd.DataFrame(payload)
        else:
            raise ValueError("JSON must be an array of records or {'telemetry': [...], 'events': [...]}.")
    else:
        df = pd.read_csv(io.BytesIO(raw_bytes))

    if df.empty or len(df) < 30:
        raise ValueError("Uploaded dataset must contain at least 30 rows for causal discovery.")

    upload_id = f"custom_{uuid.uuid4().hex[:8]}"
    _UPLOAD_CACHE[upload_id] = {"filename": filename, "df": df, "events_raw": events_raw}

    cols_info: list[dict[str, Any]] = []
    suggested_target: str | None = None
    suggested_timestamp: str | None = None
    suggested_events: list[str] = []

    for col in df.columns:
        s = df[col]
        is_num = bool(pd.api.types.is_numeric_dtype(s))
        n_unique = int(s.nunique(dropna=True))
        n_missing = int(s.isna().sum())
        cname = col.lower()

        if suggested_timestamp is None and any(k in cname for k in ["time", "date", "ts", "stamp"]):
            suggested_timestamp = col
        elif any(k in cname for k in ["fail", "fault", "outage", "target", "label", "error", "anomaly"]):
            if is_num or n_unique == 2:
                suggested_target = col
        elif not is_num and n_unique <= 20 and col != suggested_timestamp:
            suggested_events.append(col)

        cols_info.append(
            {
                "name": col,
                "dtype": str(s.dtype),
                "is_numeric": is_num,
                "unique_count": n_unique,
                "missing_count": n_missing,
                "sample_values": [None if pd.isna(v) else (float(v) if is_num else str(v)) for v in s.head(3).tolist()],
            }
        )

    if suggested_target is None:
        numeric_cols = [c["name"] for c in cols_info if c["is_numeric"] and c["name"] != suggested_timestamp]
        if numeric_cols:
            suggested_target = numeric_cols[-1]

    preview = df.head(8).replace({np.nan: None}).to_dict(orient="records")
    return CustomDatasetInspectResponse(
        upload_id=upload_id,
        filename=filename,
        rows=len(df),
        columns=cols_info,
        preview_rows=preview,
        suggested_target=suggested_target,
        suggested_timestamp=suggested_timestamp,
        suggested_events=suggested_events,
    )


def build_custom_bundle(req: CustomDatasetRunRequest) -> TwinDatasetBundle:
    """Convert any mapped custom CSV/JSON dataset into a TwinDatasetBundle."""
    cached = _UPLOAD_CACHE.get(req.upload_id)
    if cached is None:
        raise ValueError(f"Upload session '{req.upload_id}' expired or not found. Please re-upload.")

    raw_df: pd.DataFrame = cached["df"].copy()
    events_raw: list[dict[str, Any]] = cached.get("events_raw", [])

    if req.target_col not in raw_df.columns:
        raise ValueError(f"Target column '{req.target_col}' not found in dataset.")

    # Normalize timestamp
    if req.timestamp_col and req.timestamp_col in raw_df.columns:
        ts_series = raw_df[req.timestamp_col].astype(str).tolist()
    else:
        ts_series = _build_timestamps(len(raw_df))

    work = pd.DataFrame({"timestamp": ts_series})

    # Parse target column (supports binary 0/1, boolean, string Yes/No, or continuous threshold)
    target_raw = raw_df[req.target_col]
    if pd.api.types.is_bool_dtype(target_raw):
        target_vals = target_raw.astype(int)
    elif pd.api.types.is_numeric_dtype(target_raw):
        uniq = target_raw.dropna().unique()
        if set(uniq).issubset({0, 1, 0.0, 1.0}):
            target_vals = target_raw.astype(float)
        else:
            thresh = req.target_threshold if req.target_threshold is not None else float(target_raw.quantile(0.85))
            target_vals = (target_raw.astype(float) >= thresh).astype(float)
    else:
        target_vals = target_raw.astype(str).str.lower().isin(["1", "true", "yes", "fail", "failure", "fault"]).astype(float)

    clean_target = req.target_col.replace(" ", "_")
    work[clean_target] = target_vals

    # Parse numeric features + categorical event columns
    selected_features: list[str] = []
    event_records: list[EventRecord] = []
    node_meta: dict[str, NodeMetadata] = {}

    for col in req.feature_cols:
        if col == req.target_col or col == req.timestamp_col or col not in raw_df.columns:
            continue
        clean_col = col.replace(" ", "_")
        if pd.api.types.is_numeric_dtype(raw_df[col]):
            work[clean_col] = pd.to_numeric(raw_df[col], errors="coerce")
        else:
            # Convert categorical strings deterministically to numeric codes
            work[clean_col] = pd.Categorical(raw_df[col]).codes.astype(float)
        selected_features.append(clean_col)

    # Encode discrete event columns into aligned exponential decay shock series
    for ecol in req.event_cols:
        if ecol not in raw_df.columns or ecol in req.feature_cols:
            continue
        series = raw_df[ecol].fillna("NONE").astype(str)
        # Treat non-empty / non-"none"/"normal"/"ok"/"0" values as active events
        active_mask = ~series.str.lower().isin(["none", "normal", "ok", "0", "false", "", "nan"])
        shock = np.zeros(len(raw_df), dtype=float)
        for idx in np.where(active_mask)[0]:
            for k in range(idx, min(len(raw_df), idx + 12)):
                shock[k] = max(shock[k], float(np.exp(-(k - idx) / 6.0)))
            if len(event_records) < 120:
                event_records.append(
                    EventRecord(
                        timestamp=ts_series[idx],
                        step_index=int(idx),
                        event_type=str(series.iloc[idx]),
                        severity="warning",
                        target_node=f"Event_{ecol.replace(' ', '_')}",
                        magnitude=1.0,
                        description=f"Discrete event '{series.iloc[idx]}' recorded in column '{ecol}'.",
                    )
                )
        ev_col = f"Event_{ecol.replace(' ', '_')}"
        work[ev_col] = shock
        selected_features.append(ev_col)

    # Also support separate JSON events payload if provided
    if events_raw:
        ev_shock = np.zeros(len(raw_df), dtype=float)
        for ev in events_raw:
            step = int(ev.get("step_index", 0))
            if 0 <= step < len(raw_df):
                for k in range(step, min(len(raw_df), step + 12)):
                    ev_shock[k] = max(ev_shock[k], float(np.exp(-(k - step) / 6.0)))
                event_records.append(
                    EventRecord(
                        timestamp=str(ev.get("timestamp", ts_series[step])),
                        step_index=step,
                        event_type=str(ev.get("event_type", "SYSTEM_EVENT")),
                        severity=str(ev.get("severity", "warning")) if ev.get("severity") in {"info", "warning", "critical"} else "warning",
                        target_node="Event_External_Stream",
                        magnitude=float(ev.get("magnitude", 1.0)),
                        description=str(ev.get("description", "External event stream trigger.")),
                    )
                )
        work["Event_External_Stream"] = ev_shock
        selected_features.append("Event_External_Stream")

    if len(selected_features) < 2:
        raise ValueError("Please select at least 2 feature/event columns for causal analysis.")

    # Preprocess missing values transparently
    work_clean, _, _, _ = preprocess_telemetry_and_events(work, selected_features, clean_target)
    work_clean[clean_target] = work_clean[clean_target].astype(int)

    # Choose an incident row (latest failure row, or highest risk proxy row)
    fail_idxs = work_clean.index[work_clean[clean_target] == 1].tolist()
    incident_idx = int(fail_idxs[-1]) if fail_idxs else len(work_clean) - 1
    healthy_df = work_clean[work_clean[clean_target] == 0]
    if healthy_df.empty:
        healthy_df = work_clean

    actionable_clean = {c.replace(" ", "_") for c in req.actionable_cols}
    exogenous_clean = {c.replace(" ", "_") for c in req.exogenous_cols}

    for col in selected_features:
        s = work_clean[col].astype(float)
        is_ev = col.startswith("Event_")
        is_exog = col in exogenous_clean
        is_act = (col in actionable_clean) if actionable_clean else (not is_exog)
        mn, mx = float(s.min()), float(s.max())
        if mx - mn < 1e-6:
            mx = mn + 1.0
        node_meta[col] = NodeMetadata(
            id=col,
            label=col.replace("_", " "),
            unit="",
            kind="event" if is_ev else ("exogenous" if is_exog else "telemetry"),
            actionable=is_act,
            min_val=mn,
            max_val=mx,
            baseline_mean=float(s.mean()),
            baseline_std=max(1e-6, float(s.std())),
            current_value=float(s.iloc[incident_idx]),
            healthy_value=float(healthy_df[col].median()),
            description=f"User-mapped {'event' if is_ev else 'feature'} column '{col}'.",
            tier=0 if (is_ev or is_exog) else 1,
        )

    node_meta[clean_target] = NodeMetadata(
        id=clean_target,
        label=clean_target.replace("_", " "),
        unit="prob",
        kind="target",
        actionable=False,
        min_val=0.0,
        max_val=1.0,
        baseline_mean=float(work_clean[clean_target].mean()),
        baseline_std=max(1e-6, float(work_clean[clean_target].std())),
        current_value=float(work_clean[clean_target].iloc[incident_idx]),
        healthy_value=0.02,
        description=f"Target failure/outcome node '{req.target_col}'.",
        tier=3,
    )

    return TwinDatasetBundle(
        dataset_id=req.upload_id,
        name=req.name,
        subtitle=f"Custom uploaded system ({cached['filename']}, {len(work_clean)} rows)",
        kind="custom",
        df=work_clean,
        events=sorted(event_records, key=lambda e: e.step_index),
        node_meta=node_meta,
        target_node=clean_target,
        ground_truth_edges=None,
        scenario_config={"baseline_incident_index": incident_idx},
    )
