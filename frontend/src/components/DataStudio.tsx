import React, { useMemo, useState } from "react";
import {
  Activity,
  Database,
  FileSpreadsheet,
  FlaskConical,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Upload,
} from "lucide-react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { inspectUploadedFile, runCustomDataset } from "../api/client";
import type {
  AnalysisOptions,
  CustomDatasetInspectResponse,
  FullAnalysisResponse,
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
  }) => void;
  onCustomAnalysisLoaded: (res: FullAnalysisResponse) => void;
  options: AnalysisOptions;
  onReanalyzeOptions: (opts: AnalysisOptions) => void;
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
}) => {
  const [nSteps, setNSteps] = useState(600);
  const [noiseLevel, setNoiseLevel] = useState(1.0);
  const [confounderStrength, setConfounderStrength] = useState(1.0);
  const [regimeShift, setRegimeShift] = useState(false);

  const [alpha, setAlpha] = useState(options.alpha);
  const [maxLag, setMaxLag] = useState(options.max_lag);
  const [respectTiers, setRespectTiers] = useState(options.respect_domain_tiers);
  const [useNonlinear, setUseNonlinear] = useState(options.use_nonlinear);

  const featureNodes = useMemo(
    () => analysis.nodes.filter((n) => n.id !== analysis.overview.target_node),
    [analysis.nodes, analysis.overview.target_node]
  );
  const [selectedChannels, setSelectedChannels] = useState<string[]>(() =>
    featureNodes.slice(0, 2).map((n) => n.id)
  );

  const [inspectData, setInspectData] = useState<CustomDatasetInspectResponse | null>(null);
  const [customName, setCustomName] = useState("Custom Uploaded Twin");
  const [targetCol, setTargetCol] = useState("");
  const [tsCol, setTsCol] = useState<string>("");
  const [featCols, setFeatCols] = useState<string[]>([]);
  const [eventCols, setEventCols] = useState<string[]>([]);
  const [actionCols, setActionCols] = useState<string[]>([]);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);

  const handleFileChange = async (file: File | null) => {
    if (!file) return;
    setUploadError(null);
    setUploading(true);
    try {
      const res = await inspectUploadedFile(file);
      setInspectData(res);
      setCustomName(res.filename.replace(/\.(csv|json)$/i, ""));
      setTargetCol(res.suggested_target || "");
      setTsCol(res.suggested_timestamp || "");
      const numCols = res.columns
        .filter((c) => c.is_numeric && c.name !== res.suggested_target && c.name !== res.suggested_timestamp)
        .map((c) => c.name);
      setFeatCols(numCols);
      setEventCols(res.suggested_events);
      setActionCols(numCols.slice(0, 3));
    } catch (e: any) {
      setUploadError(e.message || "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleRunCustom = async () => {
    if (!inspectData || !targetCol || featCols.length < 2) {
      setUploadError("Please select a target column and at least 2 feature columns.");
      return;
    }
    setUploadError(null);
    setUploading(true);
    try {
      const res = await runCustomDataset({
        upload_id: inspectData.upload_id,
        name: customName,
        timestamp_col: tsCol || null,
        target_col: targetCol,
        feature_cols: featCols,
        event_cols: eventCols,
        actionable_cols: actionCols,
        exogenous_cols: featCols.filter((c) => !actionCols.includes(c)),
        options,
      });
      onCustomAnalysisLoaded(res);
    } catch (e: any) {
      setUploadError(e.message || "Analysis failed");
    } finally {
      setUploading(false);
    }
  };

  // Normalize selected channels 0..100 for interactive Recharts timeline
  const chartData = useMemo(() => {
    const pts = analysis.telemetry_sample;
    const ranges: Record<string, { mn: number; span: number }> = {};
    selectedChannels.forEach((ch) => {
      const vals = pts.map((p) => Number(p[ch] ?? 0));
      const mn = Math.min(...vals);
      const mx = Math.max(...vals);
      ranges[ch] = { mn, span: Math.max(1e-6, mx - mn) };
    });
    return pts.map((p) => {
      const row: Record<string, any> = {
        step_index: p.step_index,
        Failure_Risk_Pct: p.Failure_Risk_Pct ?? 0,
      };
      selectedChannels.forEach((ch) => {
        const { mn, span } = ranges[ch];
        row[`${ch}_norm`] = Math.round(((Number(p[ch] ?? 0) - mn) / span) * 1000) / 10;
      });
      return row;
    });
  }, [analysis.telemetry_sample, selectedChannels]);

  const channelColors = ["#6366f1", "#10b981", "#a855f7"];

  return (
    <div className="space-y-4">
      {/* Interactive Recharts Timeline + Event Stream */}
      <div className="glass-card rounded-2xl p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-indigo-400" />
              <h3 className="font-display text-sm font-bold text-white">
                Heterogeneous Time-Series &amp; Event Stream ({analysis.overview.rows.toLocaleString()} steps · {analysis.overview.event_count} events)
              </h3>
            </div>
            <p className="text-xs text-zinc-400">
              Click any point on the chart to set the active Incident Snapshot (<span className="font-mono text-indigo-300">#{baselineIndex}</span>) for What-If simulation.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {featureNodes.slice(0, 6).map((n) => {
              const active = selectedChannels.includes(n.id);
              return (
                <button
                  key={n.id}
                  onClick={() =>
                    setSelectedChannels((prev) =>
                      prev.includes(n.id) ? prev.filter((x) => x !== n.id) : [...prev.slice(-2), n.id]
                    )
                  }
                  className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                    active
                      ? "bg-indigo-500/20 text-indigo-200 ring-1 ring-indigo-400/45"
                      : "bg-white/[0.04] text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {n.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="h-[235px] w-full rounded-xl bg-[#05060A] p-2">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart
              data={chartData}
              margin={{ top: 10, right: 16, left: -12, bottom: 4 }}
              onClick={(state: any) => {
                if (state?.activePayload?.[0]?.payload?.step_index !== undefined) {
                  onSelectBaselineIndex(Number(state.activePayload[0].payload.step_index));
                }
              }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" vertical={false} />
              <XAxis dataKey="step_index" tick={{ fill: "#71717a", fontSize: 10 }} />
              <YAxis domain={[0, 100]} unit="%" tick={{ fill: "#71717a", fontSize: 10 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "rgba(11, 13, 20, 0.96)",
                  border: "1px solid rgba(255,255,255,0.12)",
                  borderRadius: "10px",
                  fontSize: "11px",
                }}
              />
              {analysis.events.slice(0, 12).map((ev, i) => (
                <ReferenceLine
                  key={`${ev.event_type}-${i}`}
                  x={ev.step_index}
                  stroke="#f59e0b"
                  strokeDasharray="3 3"
                  strokeOpacity={0.45}
                />
              ))}
              <ReferenceLine x={baselineIndex} stroke="#10b981" strokeWidth={2} />
              <Area
                type="monotone"
                dataKey="Failure_Risk_Pct"
                name="Failure Risk %"
                stroke="#f43f5e"
                fill="#f43f5e"
                fillOpacity={0.14}
                strokeWidth={2}
              />
              {selectedChannels.map((ch, idx) => (
                <Line
                  key={ch}
                  type="monotone"
                  dataKey={`${ch}_norm`}
                  name={`${ch} (norm %)`}
                  stroke={channelColors[idx % channelColors.length]}
                  dot={false}
                  strokeWidth={1.6}
                />
              ))}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Simulation Controls + Custom Upload */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="glass-card space-y-4 rounded-2xl p-4">
          <div className="flex items-center gap-2">
            <FlaskConical className="h-4 w-4 text-indigo-400" />
            <h3 className="font-display text-sm font-bold text-white">
              Flexible Twin Simulation &amp; Discovery Controls
            </h3>
          </div>

          {analysis.overview.kind === "simulation" && (
            <div className="space-y-3 rounded-xl border border-white/10 bg-white/[0.02] p-3">
              <div className="text-xs font-semibold text-indigo-300">
                Twin Generator Parameters ({activePresetId})
              </div>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <label className="space-y-1">
                  <div className="flex justify-between text-zinc-300">
                    <span>Sample Steps</span>
                    <span className="font-mono">{nSteps}</span>
                  </div>
                  <input type="range" min={300} max={1500} step={100} value={nSteps} onChange={(e) => setNSteps(Number(e.target.value))} className="w-full accent-indigo-400" />
                </label>

                <label className="space-y-1">
                  <div className="flex justify-between text-zinc-300">
                    <span>Sensor Noise</span>
                    <span className="font-mono">{noiseLevel.toFixed(1)}x</span>
                  </div>
                  <input type="range" min={0.4} max={2.2} step={0.2} value={noiseLevel} onChange={(e) => setNoiseLevel(Number(e.target.value))} className="w-full accent-indigo-400" />
                </label>

                <label className="space-y-1">
                  <div className="flex justify-between text-zinc-300">
                    <span>Confounder Trap Strength</span>
                    <span className="font-mono">{confounderStrength.toFixed(1)}x</span>
                  </div>
                  <input type="range" min={0.2} max={2.2} step={0.2} value={confounderStrength} onChange={(e) => setConfounderStrength(Number(e.target.value))} className="w-full accent-rose-400" />
                </label>

                <label className="flex cursor-pointer items-center gap-2 pt-3 text-zinc-200">
                  <input type="checkbox" checked={regimeShift} onChange={(e) => setRegimeShift(e.target.checked)} className="rounded accent-amber-400" />
                  <span>Inject Mid-Run Regime Shift</span>
                </label>
              </div>

              <button
                onClick={() =>
                  onRunSimulationConfig({
                    preset_id: activePresetId,
                    n_steps: nSteps,
                    noise_level: noiseLevel,
                    confounder_strength: confounderStrength,
                    inject_regime_shift: regimeShift,
                  })
                }
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-500/20 py-2 text-xs font-semibold text-indigo-200 ring-1 ring-indigo-400/40 hover:bg-indigo-500/30 transition"
              >
                <Play className="h-3.5 w-3.5" /> Regenerate Simulation &amp; Re-Discover DAG
              </button>
            </div>
          )}

          <div className="space-y-3 rounded-xl border border-white/10 bg-white/[0.02] p-3">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-emerald-300">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Causal Discovery Hyperparameters (Applies to Any Dataset)
            </div>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <div className="flex justify-between text-zinc-300">
                  <span>Significance (α)</span>
                  <span className="font-mono">{alpha}</span>
                </div>
                <input type="range" min={0.01} max={0.15} step={0.01} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} className="w-full accent-emerald-400" />
              </label>

              <label className="space-y-1">
                <div className="flex justify-between text-zinc-300">
                  <span>Granger Max Lag</span>
                  <span className="font-mono">{maxLag}</span>
                </div>
                <input type="range" min={1} max={4} step={1} value={maxLag} onChange={(e) => setMaxLag(Number(e.target.value))} className="w-full accent-emerald-400" />
              </label>

              <label className="flex cursor-pointer items-center gap-2 text-zinc-200">
                <input type="checkbox" checked={respectTiers} onChange={(e) => setRespectTiers(e.target.checked)} className="rounded accent-emerald-400" />
                <span>Use Physical Domain Tiers</span>
              </label>

              <label className="flex cursor-pointer items-center gap-2 text-zinc-200">
                <input type="checkbox" checked={useNonlinear} onChange={(e) => setUseNonlinear(e.target.checked)} className="rounded accent-emerald-400" />
                <span>Nonlinear GBR + Poly Risk</span>
              </label>
            </div>

            <button
              onClick={() =>
                onReanalyzeOptions({
                  ...options,
                  alpha,
                  max_lag: maxLag,
                  respect_domain_tiers: respectTiers,
                  use_nonlinear: useNonlinear,
                })
              }
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/15 py-2 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25 transition"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Re-Run Causal Engine on Active Data
            </button>
          </div>
        </div>

        {/* Custom CSV / JSON Upload Wizard */}
        <div className="glass-card space-y-3 rounded-2xl p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <FileSpreadsheet className="h-4 w-4 text-emerald-400" />
              <h3 className="font-display text-sm font-bold text-white">
                Upload Your Own System Telemetry (CSV / JSON)
              </h3>
            </div>
            <span className="font-mono text-[10px] text-zinc-400">Auto-Imputation + ADF + PC + SCM</span>
          </div>

          <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-white/15 bg-white/[0.02] p-5 text-center hover:border-indigo-400/60 transition">
            <Upload className="mb-2 h-6 w-6 text-indigo-400" />
            <span className="text-xs font-semibold text-white">
              {uploading ? "Processing dataset..." : "Click to upload CSV or JSON time-series / event log"}
            </span>
            <span className="mt-1 text-[11px] text-zinc-400">
              Supports telemetry CSVs or JSON &#123; telemetry: [...], events: [...] &#125;
            </span>
            <input type="file" accept=".csv,.json" className="hidden" onChange={(e) => handleFileChange(e.target.files?.[0] || null)} />
          </label>

          {uploadError && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-200">
              {uploadError}
            </div>
          )}

          {inspectData ? (
            <div className="space-y-3 rounded-xl border border-white/10 bg-white/[0.02] p-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-emerald-300">
                  Loaded: {inspectData.filename} ({inspectData.rows.toLocaleString()} rows)
                </span>
                <input value={customName} onChange={(e) => setCustomName(e.target.value)} className="rounded border border-white/15 bg-[#05060A] px-2 py-1 text-xs text-white" />
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="mb-1 block text-[11px] text-zinc-400">Target Failure Column</label>
                  <select value={targetCol} onChange={(e) => setTargetCol(e.target.value)} className="w-full rounded-lg border border-white/15 bg-[#05060A] px-2 py-1.5 text-xs text-white">
                    {inspectData.columns.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name} ({c.dtype})
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-zinc-400">Timestamp Column (Optional)</label>
                  <select value={tsCol} onChange={(e) => setTsCol(e.target.value)} className="w-full rounded-lg border border-white/15 bg-[#05060A] px-2 py-1.5 text-xs text-white">
                    <option value="">Auto Index</option>
                    {inspectData.columns.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <div className="mb-1 text-[11px] text-zinc-400">
                  Features (click to toggle) · Violet = Actionable Control Knob
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {inspectData.columns
                    .filter((c) => c.name !== targetCol && c.name !== tsCol)
                    .map((c) => {
                      const inc = featCols.includes(c.name);
                      const isAct = actionCols.includes(c.name);
                      const isEv = eventCols.includes(c.name);
                      return (
                        <div key={c.name} className="flex items-center gap-0.5">
                          <button
                            onClick={() =>
                              setFeatCols((prev) =>
                                prev.includes(c.name) ? prev.filter((x) => x !== c.name) : [...prev, c.name]
                              )
                            }
                            className={`rounded-l-lg px-2 py-1 text-[11px] font-medium ${
                              inc
                                ? "bg-indigo-500/20 text-indigo-200 ring-1 ring-indigo-500/40"
                                : isEv
                                ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-500/40"
                                : "bg-zinc-800 text-zinc-400"
                            }`}
                          >
                            {c.name}
                          </button>
                          {inc && (
                            <button
                              onClick={() =>
                                setActionCols((prev) =>
                                  prev.includes(c.name) ? prev.filter((x) => x !== c.name) : [...prev, c.name]
                                )
                              }
                              className={`rounded-r-lg px-1.5 py-1 font-mono text-[10px] ${
                                isAct ? "bg-violet-500/30 text-violet-200" : "bg-zinc-900 text-zinc-500"
                              }`}
                            >
                              {isAct ? "KNOB" : "OBS"}
                            </button>
                          )}
                        </div>
                      );
                    })}
                </div>
              </div>

              <button
                onClick={handleRunCustom}
                disabled={uploading}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 to-emerald-500 py-2 text-xs font-bold text-zinc-950 hover:brightness-110 transition"
              >
                <Database className="h-3.5 w-3.5" /> Discover Causal Twin on Uploaded Data
              </button>
            </div>
          ) : (
            <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3 text-xs text-zinc-400">
              <strong className="text-zinc-200">Want a ready benchmark dataset immediately?</strong> Select{" "}
              <strong className="text-emerald-300">UCI AI4I 2020 Public Benchmark</strong> from the top dropdown
              to analyze 10,000 synthetic benchmark milling cycles, or upload your own CSV above.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
