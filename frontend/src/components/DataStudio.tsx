import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  FileSpreadsheet,
  History,
  RefreshCw,
  Sliders,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { inspectUploadedFile, runCustomDataset } from "../api/client";
import type { AnalysisHistoryEntry } from "../App";
import { SEMANTIC } from "../theme/colors";
import type {
  AnalysisOptions,
  CustomDatasetInspectResponse,
  FullAnalysisResponse,
  NodeMetadata,
} from "../types/causal";

interface DataStudioProps {
  analysis: FullAnalysisResponse;
  activePresetId: string;
  baselineIndex: number;
  onSelectBaselineIndex: (idx: number) => void;
  onRunSimulationConfig: (cfg: {
    preset_id: string;
    n_steps: number;
    noise_level: number;
    confounder_strength: number;
    inject_regime_shift: boolean;
  }) => Promise<void>;
  onCustomAnalysisLoaded: (res: FullAnalysisResponse) => void;
  options: AnalysisOptions;
  onReanalyzeOptions: (opts: AnalysisOptions) => Promise<void>;
  history?: AnalysisHistoryEntry[];
  onSelectHistoryPreset?: (id: string) => void;
}

export const DataStudio: React.FC<DataStudioProps> = ({
  analysis,
  activePresetId,
  baselineIndex,
  onSelectBaselineIndex,
  onRunSimulationConfig,
  onCustomAnalysisLoaded,
  options,
  onReanalyzeOptions,
  history = [],
  onSelectHistoryPreset,
}) => {
  const isSim = analysis.overview.kind === "simulation";
  const featureNodes = useMemo(
    () => analysis.nodes.filter((n) => n.id !== analysis.overview.target_node),
    [analysis.nodes, analysis.overview.target_node]
  );

  // Pick up to 3 varied default lanes (top cause/mitigator, top trap/symptom, top event)
  const [selectedSignals, setSelectedSignals] = useState<string[]>([]);
  useEffect(() => {
    const picks: string[] = [];
    const byAte = [...analysis.baseline_vs_causal].sort(
      (a, b) => Math.abs(b.causal_ate) - Math.abs(a.causal_ate)
    );
    const causeNode = byAte.find((b) => b.is_causal_driver);
    if (causeNode) picks.push(causeNode.feature);
    const trapNode = analysis.baseline_vs_causal.find(
      (b) => b.trap_warning && !picks.includes(b.feature)
    );
    if (trapNode) picks.push(trapNode.feature);
    const eventNode = featureNodes.find(
      (n) => n.kind === "event" && !picks.includes(n.id)
    );
    if (eventNode) picks.push(eventNode.id);
    for (const n of featureNodes) {
      if (picks.length >= 3) break;
      if (!picks.includes(n.id)) picks.push(n.id);
    }
    setSelectedSignals(picks.slice(0, 3));
  }, [analysis.overview.dataset_id, analysis.baseline_vs_causal, featureNodes]);

  // Simulator tuning state
  const [nSteps, setNSteps] = useState<number>(Math.min(1200, Math.max(400, analysis.overview.rows)));
  const [noiseLevel, setNoiseLevel] = useState<number>(1.0);
  const [confounderStrength, setConfounderStrength] = useState<number>(1.0);
  const [injectRegimeShift, setInjectRegimeShift] = useState<boolean>(false);
  const [simRunning, setSimRunning] = useState<boolean>(false);

  // Discovery hyperparams
  const [localOpts, setLocalOpts] = useState<AnalysisOptions>(options);
  useEffect(() => {
    setLocalOpts(options);
  }, [options]);
  const [reanalyzing, setReanalyzing] = useState<boolean>(false);

  // Custom CSV/JSON Upload wizard state
  const [inspectRes, setInspectRes] = useState<CustomDatasetInspectResponse | null>(null);
  const [customName, setCustomName] = useState<string>("Uploaded System Twin");
  const [targetCol, setTargetCol] = useState<string>("");
  const [timestampCol, setTimestampCol] = useState<string>("");
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [eventCols, setEventCols] = useState<string[]>([]);
  const [actionableCols, setActionableCols] = useState<string[]>([]);
  const [exogenousCols, setExogenousCols] = useState<string[]>([]);
  const [uploadBusy, setUploadBusy] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const nodeColorFor = (node: NodeMetadata): string => {
    if (node.kind === "symptom") return SEMANTIC.trap.hex;
    if (node.kind === "event") return SEMANTIC.event.hex;
    if (node.kind === "exogenous") return SEMANTIC.neutral.hex;
    const item = analysis.baseline_vs_causal.find((b) => b.feature === node.id);
    if (item && item.causal_ate < -0.5) return SEMANTIC.mitigator.hex;
    return SEMANTIC.cause.hex;
  };

  const chartData = useMemo<Record<string, any>[]>(() => {
    return analysis.telemetry_sample.map((row, idx) => ({
      ...row,
      step_index: typeof row.step_index === "number" ? row.step_index : idx,
      Failure_Risk_Pct:
        typeof row.Failure_Risk_Pct === "number"
          ? row.Failure_Risk_Pct
          : Math.round((row[analysis.overview.target_node] ?? 0) * 1000) / 10,
    }));
  }, [analysis.telemetry_sample, analysis.overview.target_node]);

  const minStep = chartData[0]?.step_index ?? 0;
  const maxStep = chartData[chartData.length - 1]?.step_index ?? Math.max(1, analysis.overview.rows - 1);

  const visibleEvents = useMemo(
    () =>
      analysis.events
        .filter((ev) => ev.step_index >= minStep && ev.step_index <= maxStep)
        .slice(0, 12),
    [analysis.events, minStep, maxStep]
  );

  const activeLanes = useMemo(
    () =>
      selectedSignals
        .map((id) => featureNodes.find((n) => n.id === id))
        .filter((n): n is NodeMetadata => Boolean(n))
        .slice(0, 3),
    [selectedSignals, featureNodes]
  );

  const toggleChannel = (id: string) => {
    setSelectedSignals((prev) => {
      if (prev.includes(id)) {
        return prev.length > 1 ? prev.filter((x) => x !== id) : prev;
      }
      return [...prev.slice(-2), id];
    });
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    setUploadBusy(true);
    try {
      const inspected = await inspectUploadedFile(file);
      setInspectRes(inspected);
      setCustomName(inspected.filename.replace(/\.(csv|json|txt)$/i, "") || "Custom System");
      const tgt = inspected.suggested_target || inspected.columns.find((c) => c.is_numeric)?.name || "";
      const ts = inspected.suggested_timestamp || "";
      setTargetCol(tgt);
      setTimestampCol(ts);
      const numCols = inspected.columns
        .filter((c) => c.is_numeric && c.name !== tgt && c.name !== ts)
        .map((c) => c.name)
        .slice(0, 10);
      setSelectedFeatures(numCols);
      setEventCols(inspected.suggested_events.filter((c) => numCols.includes(c)));
      setActionableCols(
        numCols.filter((c) => !inspected.suggested_events.includes(c)).slice(0, 4)
      );
      setExogenousCols([]);
    } catch (err: any) {
      setUploadError(err.message || "Could not parse uploaded file.");
    } finally {
      setUploadBusy(false);
    }
  };

  const handleRunCustom = async () => {
    if (!inspectRes || !targetCol || selectedFeatures.length < 2) {
      setUploadError("Select at least 2 numeric signal columns and 1 target column.");
      return;
    }
    setUploadError(null);
    setUploadBusy(true);
    try {
      const res = await runCustomDataset({
        upload_id: inspectRes.upload_id,
        name: customName.trim() || "Custom System Twin",
        timestamp_col: timestampCol || null,
        target_col: targetCol,
        feature_cols: selectedFeatures,
        event_cols: eventCols.filter((c) => selectedFeatures.includes(c)),
        actionable_cols: actionableCols.filter((c) => selectedFeatures.includes(c)),
        exogenous_cols: exogenousCols.filter((c) => selectedFeatures.includes(c)),
        options: localOpts,
      });
      onCustomAnalysisLoaded(res);
    } catch (err: any) {
      setUploadError(err.message || "Failed to discover causal graph on uploaded dataset.");
    } finally {
      setUploadBusy(false);
    }
  };

  const activeRow =
    chartData.find((d) => d.step_index === baselineIndex) ||
    chartData.reduce((best, cur) =>
      Math.abs(cur.step_index - baselineIndex) < Math.abs(best.step_index - baselineIndex)
        ? cur
        : best
    , chartData[0]);

  return (
    <div className="space-y-4">
      {/* Top Section: Synchronized Stacked Small-Multiple Signal Lanes */}
      <section className="glass-panel rounded-[22px] p-5">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3 border-b border-[#262928] pb-3.5">
          <div>
            <div className="flex items-center gap-2 text-[12px] font-semibold uppercase tracking-wider text-emerald-300">
              <Activity className="h-4 w-4 text-emerald-400" />
              Live Telemetry Signals
            </div>
            <h2 className="mt-1 font-display text-lg font-bold text-[#F4F4F0]">
              {analysis.overview.name} — Stacked Signal Alignment
            </h2>
            <p className="mt-0.5 text-[13px] text-[#CBD5E1]">
              Click any point on a signal chart to snap the Digital Twin to{" "}
              <code className="font-mono text-emerald-300">t={baselineIndex}</code>.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-full border border-[#2F3331] bg-[#0E100F] px-3 py-1 font-mono text-[12px] text-emerald-300">
              Step t={baselineIndex}
            </span>
            <span className="rounded-full border border-amber-400/30 bg-[#1A160D] px-3 py-1 font-mono text-[12px] text-amber-300">
              {analysis.events.length} Shocks
            </span>
            <span className="rounded-full border border-rose-400/30 bg-[#1B1215] px-3 py-1 font-mono text-[12px] text-rose-300">
              Alert ≥ 50%
            </span>
          </div>
        </div>

        {/* Channel Picker Pills */}
        <div className="mb-3 flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[12px] font-medium text-[#CBD5E1]">
            Compare up to 3 lanes:
          </span>
          {featureNodes.map((n) => {
            const active = selectedSignals.includes(n.id);
            const color = nodeColorFor(n);
            return (
              <button
                key={n.id}
                type="button"
                onClick={() => toggleChannel(n.id)}
                className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-[12px] font-medium transition ${
                  active
                    ? "border-[#4B5563] bg-[#F4F4F0] font-semibold text-[#0B0C0B]"
                    : "border-[#262928] bg-[#0E100F] text-[#CBD5E1] hover:border-[#383C3A] hover:text-[#F4F4F0]"
                }`}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: color }}
                />
                <span>{n.label}</span>
              </button>
            );
          })}
        </div>

        {/* Lane 0: Failure Probability % with Shaded Failure Band + Event Markers */}
        <div className="space-y-2">
          <div className="rounded-md border border-[#262928] bg-[#0E100F] p-2.5">
            <div className="mb-1 flex items-center justify-between px-1">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-rose-400" />
                <span className="text-[12px] font-semibold text-[#F4F4F0]">
                  Modeled Failure Risk ({analysis.overview.target_node})
                </span>
                <span className="rounded bg-[#1B1215] px-1.5 py-0.5 font-mono text-[11px] text-rose-300">
                  Target · 0–100%
                </span>
              </div>
              <span className="font-mono text-[12px] font-semibold text-rose-300">
                at t={baselineIndex}: {activeRow?.Failure_Risk_Pct ?? Math.round(analysis.overview.current_failure_prob * 1000) / 10}%
              </span>
            </div>
            <div className="h-[115px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={chartData}
                  syncId="telemetry-lanes"
                  margin={{ top: 6, right: 12, bottom: 2, left: 0 }}
                  onClick={(st) => {
                    const idx = Number(st?.activeLabel);
                    if (Number.isFinite(idx)) onSelectBaselineIndex(idx);
                  }}
                >
                  <CartesianGrid stroke="#262928" strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="step_index"
                    type="number"
                    domain={["dataMin", "dataMax"]}
                    hide={activeLanes.length > 0}
                    tick={{ fill: "#CBD5E1", fontSize: 11 }}
                  />
                  <YAxis
                    domain={[0, 100]}
                    ticks={[0, 50, 100]}
                    width={44}
                    tickFormatter={(v) => `${v}%`}
                    tick={{ fill: "#CBD5E1", fontSize: 11, fontFamily: "JetBrains Mono, monospace" }}
                  />
                  <ReferenceArea
                    y1={50}
                    y2={100}
                    fill={SEMANTIC.trap.hex}
                    fillOpacity={0.12}
                    strokeOpacity={0}
                  />
                  <ReferenceLine
                    y={50}
                    stroke={SEMANTIC.trap.hex}
                    strokeDasharray="4 4"
                    strokeOpacity={0.55}
                  />
                  {visibleEvents.map((ev, i) => (
                    <ReferenceLine
                      key={`ev-risk-${ev.step_index}-${i}`}
                      x={ev.step_index}
                      stroke={SEMANTIC.event.hex}
                      strokeDasharray="2 3"
                      strokeOpacity={0.7}
                    />
                  ))}
                  <ReferenceLine
                    x={baselineIndex}
                    stroke={SEMANTIC.mitigator.hex}
                    strokeWidth={2}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#131514",
                      border: "1px solid #2F3331",
                      borderRadius: "6px",
                      fontSize: "12px",
                      color: "#F4F4F0",
                    }}
                    labelFormatter={(v) => `Step t=${v}`}
                    formatter={(val: any) => [`${val}%`, "Failure Risk"]}
                  />
                  <Area
                    type="monotone"
                    dataKey="Failure_Risk_Pct"
                    stroke={SEMANTIC.trap.hex}
                    strokeWidth={2}
                    fill={SEMANTIC.trap.hex}
                    fillOpacity={0.2}
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Feature Lanes 1..3 sharing syncId & shared XAxis at the bottom */}
          {activeLanes.map((node, idx) => {
            const isLast = idx === activeLanes.length - 1;
            const strokeColor = nodeColorFor(node);
            const curVal = activeRow?.[node.id] ?? node.current_value;
            return (
              <div
                key={node.id}
                className="rounded-md border border-[#262928] bg-[#0E100F] p-2.5"
              >
                <div className="mb-1 flex items-center justify-between px-1">
                  <div className="flex items-center gap-2">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: strokeColor }}
                    />
                    <span className="text-[12px] font-semibold text-[#F4F4F0]">
                      {node.label}
                    </span>
                    <span className="rounded border border-[#262928] bg-[#131514] px-1.5 py-0.5 font-mono text-[11px] uppercase text-[#CBD5E1]">
                      {node.kind} {node.unit ? `· ${node.unit}` : ""}
                    </span>
                  </div>
                  <span
                    className="font-mono text-[12px] font-semibold"
                    style={{ color: strokeColor }}
                  >
                    {typeof curVal === "number" ? curVal.toFixed(2) : curVal} {node.unit}
                  </span>
                </div>

                <div className={isLast ? "h-[118px] w-full" : "h-[96px] w-full"}>
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart
                      data={chartData}
                      syncId="telemetry-lanes"
                      margin={{ top: 4, right: 12, bottom: isLast ? 4 : 0, left: 0 }}
                      onClick={(st) => {
                        const clickIdx = Number(st?.activeLabel);
                        if (Number.isFinite(clickIdx)) onSelectBaselineIndex(clickIdx);
                      }}
                    >
                      <CartesianGrid stroke="#262928" strokeDasharray="3 3" vertical={false} />
                      <XAxis
                        dataKey="step_index"
                        type="number"
                        domain={["dataMin", "dataMax"]}
                        hide={!isLast}
                        tick={{ fill: "#CBD5E1", fontSize: 11, fontFamily: "JetBrains Mono, monospace" }}
                      />
                      <YAxis
                        domain={["auto", "auto"]}
                        width={44}
                        tickCount={3}
                        tick={{ fill: "#CBD5E1", fontSize: 11, fontFamily: "JetBrains Mono, monospace" }}
                      />
                      {visibleEvents.map((ev, i) => (
                        <ReferenceLine
                          key={`ev-${node.id}-${ev.step_index}-${i}`}
                          x={ev.step_index}
                          stroke={SEMANTIC.event.hex}
                          strokeDasharray="2 3"
                          strokeOpacity={0.6}
                        />
                      ))}
                      <ReferenceLine
                        x={baselineIndex}
                        stroke={SEMANTIC.mitigator.hex}
                        strokeWidth={2}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#131514",
                          border: "1px solid #2F3331",
                          borderRadius: "6px",
                          fontSize: "12px",
                          color: "#F4F4F0",
                        }}
                        labelFormatter={(v) => `Step t=${v}`}
                        formatter={(val: any) => [
                          `${val} ${node.unit}`,
                          node.label,
                        ]}
                      />
                      <Area
                        type="monotone"
                        dataKey={node.id}
                        stroke={strokeColor}
                        strokeWidth={1.8}
                        fill={strokeColor}
                        fillOpacity={0.14}
                        isAnimationActive={false}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Bottom Workspace Grid: Simulation & Engine Tuning | Custom Upload | Dataset Audit & Session History */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Left: Simulation Generator & Discovery Engine Hyperparameters */}
        <section className="glass-panel flex flex-col justify-between rounded-[22px] p-5 xl:col-span-5">
          <div className="space-y-4">
            <div className="flex items-center justify-between border-b border-[#262928] pb-3">
              <div className="flex items-center gap-2">
                <Sliders className="h-4 w-4 text-indigo-400" />
                <h3 className="font-display text-sm font-bold text-[#F4F4F0]">
                  Discovery &amp; Simulation Parameters
                </h3>
              </div>
              <span className="rounded border border-[#2F3331] bg-[#0E100F] px-2 py-0.5 font-mono text-[11px] text-[#CBD5E1]">
                {isSim ? "Synthetic Twin" : "Uploaded / Benchmark"}
              </span>
            </div>

            {isSim && (
              <div className="space-y-3 rounded-md border border-[#262928] bg-[#0E100F] p-3.5">
                <div className="flex items-center justify-between text-[12px] font-semibold text-[#F4F4F0]">
                  <span>Simulator Stress Test Generator</span>
                  <span className="font-mono text-indigo-300">{nSteps} steps</span>
                </div>

                <div>
                  <div className="mb-1 flex justify-between text-[12px] text-[#CBD5E1]">
                    <span>Observation Length</span>
                    <span className="font-mono">{nSteps} rows</span>
                  </div>
                  <input
                    type="range"
                    min={400}
                    max={1200}
                    step={100}
                    value={nSteps}
                    onChange={(e) => setNSteps(Number(e.target.value))}
                    className="w-full accent-indigo-400"
                  />
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <div className="mb-1 flex justify-between text-[12px] text-[#CBD5E1]">
                      <span>Sensor Noise</span>
                      <span className="font-mono">{noiseLevel.toFixed(1)}×</span>
                    </div>
                    <input
                      type="range"
                      min={0.3}
                      max={2.0}
                      step={0.1}
                      value={noiseLevel}
                      onChange={(e) => setNoiseLevel(Number(e.target.value))}
                      className="w-full accent-indigo-400"
                    />
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between text-[12px] text-[#CBD5E1]">
                      <span>Trap Strength</span>
                      <span className="font-mono">{confounderStrength.toFixed(1)}×</span>
                    </div>
                    <input
                      type="range"
                      min={0.5}
                      max={2.0}
                      step={0.1}
                      value={confounderStrength}
                      onChange={(e) => setConfounderStrength(Number(e.target.value))}
                      className="w-full accent-rose-400"
                    />
                  </div>
                </div>

                <label className="flex cursor-pointer items-center gap-2 text-[12px] text-[#CBD5E1]">
                  <input
                    type="checkbox"
                    checked={injectRegimeShift}
                    onChange={(e) => setInjectRegimeShift(e.target.checked)}
                    className="rounded border-[#2F3331] accent-amber-400"
                  />
                  <span>Inject non-stationary regime shift shock</span>
                </label>

                <button
                  type="button"
                  disabled={simRunning}
                  onClick={async () => {
                    setSimRunning(true);
                    try {
                      await onRunSimulationConfig({
                        preset_id: activePresetId,
                        n_steps: nSteps,
                        noise_level: noiseLevel,
                        confounder_strength: confounderStrength,
                        inject_regime_shift: injectRegimeShift,
                      });
                    } finally {
                      setSimRunning(false);
                    }
                  }}
                  className="flex w-full items-center justify-center gap-2 rounded-full border border-indigo-400/50 bg-indigo-500/15 px-3 py-2 text-[12px] font-semibold text-indigo-200 transition hover:bg-indigo-500/25 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${simRunning ? "animate-spin" : ""}`} />
                  {simRunning ? "Generating Telemetry…" : "Regenerate Simulator Telemetry"}
                </button>
              </div>
            )}

            {/* Causal Discovery Engine Tuning */}
            <div className="space-y-3 rounded-md border border-[#262928] bg-[#0E100F] p-3.5">
              <div className="flex items-center gap-2 text-[12px] font-semibold text-[#F4F4F0]">
                <Cpu className="h-3.5 w-3.5 text-emerald-400" />
                PC + Granger Engine Controls
              </div>

              <div className="grid grid-cols-2 gap-3 text-[12px]">
                <label className="block">
                  <span className="text-[#CBD5E1]">Significance α</span>
                  <select
                    value={localOpts.alpha}
                    onChange={(e) =>
                      setLocalOpts({ ...localOpts, alpha: Number(e.target.value) })
                    }
                    className="mt-1 w-full rounded border border-[#2F3331] bg-[#131514] px-2.5 py-1.5 font-mono text-[12px] text-[#F4F4F0]"
                  >
                    <option value={0.01}>0.01 (Strict)</option>
                    <option value={0.05}>0.05 (Standard)</option>
                    <option value={0.1}>0.10 (Sensitive)</option>
                  </select>
                </label>

                <label className="block">
                  <span className="text-[#CBD5E1]">Granger Max Lag</span>
                  <select
                    value={localOpts.max_lag}
                    onChange={(e) =>
                      setLocalOpts({ ...localOpts, max_lag: Number(e.target.value) })
                    }
                    className="mt-1 w-full rounded border border-[#2F3331] bg-[#131514] px-2.5 py-1.5 font-mono text-[12px] text-[#F4F4F0]"
                  >
                    <option value={1}>1 step</option>
                    <option value={2}>2 steps</option>
                    <option value={3}>3 steps</option>
                  </select>
                </label>
              </div>

              <div className="flex flex-wrap gap-4 text-[12px] text-[#CBD5E1]">
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={localOpts.respect_domain_tiers}
                    onChange={(e) =>
                      setLocalOpts({
                        ...localOpts,
                        respect_domain_tiers: e.target.checked,
                      })
                    }
                    className="accent-emerald-400"
                  />
                  <span>Domain Causal Tiers</span>
                </label>

                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={localOpts.use_nonlinear}
                    onChange={(e) =>
                      setLocalOpts({ ...localOpts, use_nonlinear: e.target.checked })
                    }
                    className="accent-emerald-400"
                  />
                  <span>Nonlinear SCM Splines</span>
                </label>
              </div>

              <button
                type="button"
                disabled={reanalyzing}
                onClick={async () => {
                  setReanalyzing(true);
                  try {
                    await onReanalyzeOptions(localOpts);
                  } finally {
                    setReanalyzing(false);
                  }
                }}
                className="flex w-full items-center justify-center gap-2 rounded-full border border-emerald-400/50 bg-emerald-500/15 px-3 py-2 text-[12px] font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {reanalyzing ? "Re-Discovering Causal DAG…" : "Re-Run Causal Discovery"}
              </button>
            </div>
          </div>
        </section>

        {/* Middle: Upload Custom CSV / JSON Wizard */}
        <section className="glass-panel flex flex-col justify-between rounded-[22px] p-5 xl:col-span-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between border-b border-[#262928] pb-3">
              <div className="flex items-center gap-2">
                <FileSpreadsheet className="h-4 w-4 text-emerald-400" />
                <h3 className="font-display text-sm font-bold text-[#F4F4F0]">
                  Upload Custom CSV / JSON
                </h3>
              </div>
              <span className="font-mono text-[11px] text-[#CBD5E1]">Any Domain</span>
            </div>

            <label className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-md border border-dashed border-[#383C3A] bg-[#0E100F] px-4 py-5 text-center transition hover:border-emerald-400/60">
              <UploadCloud className="h-6 w-6 text-emerald-400" />
              <div className="text-[13px] font-semibold text-[#F4F4F0]">
                {uploadBusy ? "Inspecting schema…" : "Drop or select CSV / JSON telemetry"}
              </div>
              <div className="text-[12px] text-[#CBD5E1]">
                Auto-detects numeric channels, discrete events &amp; target outcome
              </div>
              <input
                type="file"
                accept=".csv,.json,.txt"
                onChange={handleFileUpload}
                className="hidden"
              />
            </label>

            {uploadError && (
              <div className="flex items-center gap-2 rounded border border-rose-400/40 bg-[#1B1215] px-3 py-2 text-[12px] text-rose-300">
                <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
                <span>{uploadError}</span>
              </div>
            )}

            {inspectRes ? (
              <div className="space-y-3 rounded-md border border-[#262928] bg-[#0E100F] p-3">
                <div className="flex items-center justify-between text-[12px]">
                  <span className="font-semibold text-emerald-300">
                    {inspectRes.filename}
                  </span>
                  <span className="font-mono text-[#CBD5E1]">
                    {inspectRes.rows} rows · {inspectRes.columns.length} cols
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-2 text-[12px]">
                  <label>
                    <span className="text-[#CBD5E1]">Target</span>
                    <select
                      value={targetCol}
                      onChange={(e) => setTargetCol(e.target.value)}
                      className="mt-1 w-full rounded border border-[#2F3331] bg-[#131514] px-2 py-1 text-[12px] text-[#F4F4F0]"
                    >
                      {inspectRes.columns
                        .filter((c) => c.is_numeric)
                        .map((c) => (
                          <option key={c.name} value={c.name}>
                            {c.name}
                          </option>
                        ))}
                    </select>
                  </label>
                  <label>
                    <span className="text-[#CBD5E1]">Timestamp</span>
                    <select
                      value={timestampCol}
                      onChange={(e) => setTimestampCol(e.target.value)}
                      className="mt-1 w-full rounded border border-[#2F3331] bg-[#131514] px-2 py-1 text-[12px] text-[#F4F4F0]"
                    >
                      <option value="">Row Index</option>
                      {inspectRes.columns.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    <span className="text-[#CBD5E1]">Twin Name</span>
                    <input
                      type="text"
                      value={customName}
                      onChange={(e) => setCustomName(e.target.value)}
                      className="mt-1 w-full rounded border border-[#2F3331] bg-[#131514] px-2 py-1 text-[12px] text-[#F4F4F0]"
                    />
                  </label>
                </div>

                <div>
                  <div className="mb-1 text-[12px] text-[#CBD5E1]">
                    Actionable Control Levers ({actionableCols.length}) · Events ({eventCols.length}) · Exogenous ({exogenousCols.length})
                  </div>
                  <div className="flex max-h-24 flex-wrap gap-1 overflow-y-auto">
                    {selectedFeatures.map((col) => {
                      const isAct = actionableCols.includes(col);
                      const isEv = eventCols.includes(col);
                      const isExo = exogenousCols.includes(col);
                      return (
                        <button
                          key={col}
                          type="button"
                          onClick={() => {
                            if (isAct) {
                              setActionableCols((p) => p.filter((x) => x !== col));
                              setEventCols((p) => [...p, col]);
                            } else if (isEv) {
                              setEventCols((p) => p.filter((x) => x !== col));
                              setExogenousCols((p) => [...p, col]);
                            } else if (isExo) {
                              setExogenousCols((p) => p.filter((x) => x !== col));
                            } else {
                              setActionableCols((p) => [...p, col]);
                            }
                          }}
                          title="Click to cycle role: Actionable -> Event -> Exogenous -> State"
                          className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                            isAct
                              ? "border-indigo-400/50 bg-[#141726] text-indigo-200"
                              : isEv
                              ? "border-amber-400/50 bg-[#1A160D] text-amber-200"
                              : isExo
                              ? "border-slate-400/40 bg-[#181B1A] text-[#CBD5E1]"
                              : "border-[#262928] bg-[#131514] text-[#CBD5E1]"
                          }`}
                        >
                          {col} {isAct ? "(Act)" : isEv ? "(Evt)" : isExo ? "(Exo)" : ""}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <button
                  type="button"
                  disabled={uploadBusy}
                  onClick={handleRunCustom}
                  className="flex w-full items-center justify-center gap-2 rounded-md bg-emerald-500 px-3 py-2 text-[12px] font-semibold text-[#0B0C0B] transition hover:bg-emerald-400 disabled:opacity-50"
                >
                  <CheckCircle2 className="h-4 w-4" />
                  Build Custom Causal Twin →
                </button>
              </div>
            ) : (
              <div className="rounded-md border border-[#262928] bg-[#0E100F] p-3 text-[12px] leading-relaxed text-[#CBD5E1]">
                Upload any CSV or JSON with timestamped telemetry or tabular benchmark records. CausalTwin imputes gaps, detects stationarity, and builds a live{" "}
                <code className="font-mono text-indigo-300">do(X)</code> simulator in seconds.
              </div>
            )}
          </div>
        </section>

        {/* Right: Dataset Audit Summary & Upload/Analysis History */}
        <section className="glass-panel flex flex-col justify-between rounded-[22px] p-5 xl:col-span-3">
          <div className="space-y-4">
            <div className="flex items-center justify-between border-b border-[#262928] pb-3">
              <div className="flex items-center gap-2">
                <Database className="h-4 w-4 text-indigo-400" />
                <h3 className="font-display text-sm font-bold text-[#F4F4F0]">
                  Dataset Summary &amp; History
                </h3>
              </div>
              <span className="font-mono text-[11px] uppercase text-[#CBD5E1]">Audit</span>
            </div>

            {/* Summary KPIs */}
            <div className="grid grid-cols-2 gap-2 text-[12px]">
              <div className="rounded-md border border-[#262928] bg-[#0E100F] p-2.5">
                <div className="text-[#CBD5E1]">Observations</div>
                <div className="mt-0.5 font-mono text-sm font-bold text-[#F4F4F0]">
                  {analysis.overview.rows.toLocaleString()}
                </div>
              </div>
              <div className="rounded-md border border-[#262928] bg-[#0E100F] p-2.5">
                <div className="text-[#CBD5E1]">Failure Base Rate</div>
                <div className="mt-0.5 font-mono text-sm font-bold text-rose-300">
                  {(analysis.overview.failure_rate * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-md border border-[#262928] bg-[#0E100F] p-2.5">
                <div className="text-[#CBD5E1]">Missing Imputed</div>
                <div className="mt-0.5 font-mono text-sm font-bold text-indigo-300">
                  {analysis.overview.missing_cells} ({analysis.overview.missing_pct}%)
                </div>
              </div>
              <div className="rounded-md border border-[#262928] bg-[#0E100F] p-2.5">
                <div className="text-[#CBD5E1]">ML Baseline AUC</div>
                <div className="mt-0.5 font-mono text-sm font-bold text-[#F4F4F0]">
                  {(analysis.overview.ml_baseline_metrics?.roc_auc ?? 0).toFixed(3)}
                </div>
              </div>
            </div>

            {/* Recent Events Quick Jump */}
            <div>
              <div className="mb-1.5 flex items-center gap-1.5 text-[12px] font-semibold text-[#F4F4F0]">
                <Clock className="h-3.5 w-3.5 text-amber-400" />
                Jump to Discrete Shock Event
              </div>
              {analysis.events.length === 0 ? (
                <div className="rounded border border-[#262928] bg-[#0E100F] px-3 py-2 text-[12px] text-[#CBD5E1]">
                  No discrete shock logs attached.
                </div>
              ) : (
                <div className="space-y-1.5">
                  {analysis.events.slice(-3).map((ev, i) => (
                    <button
                      key={`${ev.step_index}-${i}`}
                      type="button"
                      onClick={() => onSelectBaselineIndex(ev.step_index)}
                      className="flex w-full items-center justify-between rounded border border-[#262928] bg-[#0E100F] px-2.5 py-1.5 text-left text-[12px] transition hover:border-amber-400/50"
                    >
                      <span className="truncate font-medium text-[#F4F4F0]">
                        {ev.event_type}
                      </span>
                      <span className="ml-2 shrink-0 font-mono text-amber-300">
                        t={ev.step_index}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Analyzed / Uploaded Session History */}
            <div>
              <div className="mb-1.5 flex items-center gap-1.5 text-[12px] font-semibold text-[#F4F4F0]">
                <History className="h-3.5 w-3.5 text-emerald-400" />
                Session Analysis History ({history.length})
              </div>
              <div className="space-y-1.5">
                {history.length === 0 ? (
                  <div className="rounded border border-[#262928] bg-[#0E100F] px-3 py-2 text-[12px] text-[#CBD5E1]">
                    Loaded: {analysis.overview.name}
                  </div>
                ) : (
                  history.map((item) => {
                    const isCurrent = item.datasetId === analysis.overview.dataset_id;
                    return (
                      <button
                        key={item.datasetId}
                        type="button"
                        onClick={() => {
                          if (!isCurrent && item.kind !== "custom" && onSelectHistoryPreset) {
                            onSelectHistoryPreset(item.datasetId);
                          }
                        }}
                        className={`flex w-full items-center justify-between rounded border px-2.5 py-2 text-left text-[12px] transition ${
                          isCurrent
                            ? "border-emerald-400/50 bg-[#0E1A16]"
                            : "border-[#262928] bg-[#0E100F] hover:border-[#4B5563]"
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="truncate font-semibold text-[#F4F4F0]">
                            {item.name}
                          </div>
                          <div className="font-mono text-[11px] text-[#CBD5E1]">
                            {item.causalEdges} edges · {item.prunedEdges} pruned · {item.analyzedAt}
                          </div>
                        </div>
                        <span className="ml-2 shrink-0 font-mono text-[12px] font-semibold text-rose-300">
                          {Math.round(item.failureProb * 100)}%
                        </span>
                      </button>
                    );
                  })
                )}
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
