import React from "react";
import {
  AlertOctagon,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Download,
  Lock,
  Scissors,
  ShieldAlert,
  Sliders,
  Swords,
  Target,
  Unlock,
  Wand2,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useTheme } from "../theme/ThemeContext";
import type {
  CausalEdge,
  FullAnalysisResponse,
  InterventionPlan,
  InterventionResponse,
  NodeMetadata,
  PrunedEdgeLog,
  RecommendationResponse,
} from "../types/causal";
import type { GraphMode } from "./CausalGraphCanvas";

export type SidebarTab = "inspect" | "fix" | "traps";

interface TwinSidebarProps {
  analysis: FullAnalysisResponse;
  graphMode?: GraphMode;
  activeTab: SidebarTab;
  onChangeTab: (tab: SidebarTab) => void;
  selectedNode: NodeMetadata | null;
  selectedEdge: CausalEdge | null;
  onSelectNode: (nodeId: string) => void;
  interventions: Record<string, number>;
  onUpdateIntervention: (nodeId: string, value: number) => void;
  onClearNodeIntervention: (nodeId: string) => void;
  simResult: InterventionResponse | null;
  recResult: RecommendationResponse | null;
  loadingRec?: boolean;
  targetRisk: number;
  onChangeTargetRisk: (val: number) => void;
  lockedNodes: string[];
  onToggleLock: (nodeId: string) => void;
  onApplyPlan: (plan: InterventionPlan) => void;
  onHighlightPrunedPair: (pair: [string, string]) => void;
}

const PRUNE_CAT_META: Record<PrunedEdgeLog["category"], { label: string; cls: string }> = {
  spurious_confounder: {
    label: "Confounder Trap",
    cls: "border-rose-500/40 bg-rose-500/15 text-rose-300",
  },
  indirect_mediated: {
    label: "Mediated Path",
    cls: "border-slate-500/40 bg-slate-600/20 text-[#CBD5E1]",
  },
  reverse_causality: {
    label: "Reverse / Symptom",
    cls: "border-rose-500/40 bg-rose-500/15 text-rose-300",
  },
  insignificant: {
    label: "Weak Noise",
    cls: "border-[#353937] bg-[#1A1D1B] text-[#94A3B8]",
  },
};

export const TwinSidebar: React.FC<TwinSidebarProps> = ({
  analysis,
  graphMode = "causal",
  activeTab,
  onChangeTab,
  selectedNode,
  selectedEdge,
  onSelectNode,
  interventions,
  onUpdateIntervention,
  onClearNodeIntervention,
  recResult,
  loadingRec,
  targetRisk,
  onChangeTargetRisk,
  lockedNodes,
  onToggleLock,
  onApplyPlan,
  onHighlightPrunedPair,
}) => {
  const { isLight } = useTheme();
  const eq = selectedNode
    ? analysis.structural_equations.find((s) => s.node === selectedNode.id)
    : null;

  const incoming = selectedNode
    ? analysis.causal_edges.filter((e) => e.target === selectedNode.id)
    : [];
  const outgoing = selectedNode
    ? analysis.causal_edges.filter((e) => e.source === selectedNode.id)
    : [];

  const getNodeLabel = (id: string) =>
    analysis.nodes.find((n) => n.id === id)?.label || id;

  const trapItems = analysis.baseline_vs_causal.filter((b) => Boolean(b.trap_warning));
  const topDrivers = analysis.baseline_vs_causal.filter(
    (b) => b.is_causal_driver && b.actionable
  );

  // Ranked forensic list: put strong spurious confounders & reverse traps first
  const rankedPruned = [...analysis.pruned_edges].sort((a, b) => {
    const scoreA =
      (a.category === "spurious_confounder" || a.category === "reverse_causality" ? 10 : 0) +
      Math.abs(a.raw_corr);
    const scoreB =
      (b.category === "spurious_confounder" || b.category === "reverse_causality" ? 10 : 0) +
      Math.abs(b.raw_corr);
    return scoreB - scoreA;
  });

  return (
    <aside
      data-tour="sidebar-tabs"
      className="glass-panel flex h-full min-h-[260px] flex-col overflow-hidden rounded-[22px]"
    >
      <div className="border-b border-[#222524] bg-[#121413] p-2">
        <div className="grid grid-cols-3 gap-1 rounded-full border border-[#262928] bg-[#0B0C0B] p-1">
          {(
            [
              ["inspect", "Inspect & Act"],
              ["fix", "Minimal Fix"],
              ["traps", `Pruned (${analysis.pruned_edges.length})`],
            ] as [SidebarTab, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => onChangeTab(id)}
              className={`rounded-full py-1.5 text-xs font-semibold transition ${
                activeTab === id
                  ? "bg-[#F4F4F0] text-[#0B0C0B] shadow-sm"
                  : "text-[#CBD5E1] hover:text-[#F4F4F0]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {activeTab === "inspect" && (
          <>
            {selectedEdge ? (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="rounded border border-indigo-500/40 bg-indigo-500/15 px-2 py-0.5 font-mono text-xs font-semibold text-indigo-300">
                    CAUSAL LINK
                  </span>
                  <span className="font-mono text-xs text-emerald-300">
                    {(selectedEdge.confidence * 100).toFixed(0)}% conf
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-sm font-bold text-[#F4F4F0]">
                  <button
                    onClick={() => onSelectNode(selectedEdge.source)}
                    className="underline decoration-[#383D3B] hover:text-indigo-300"
                  >
                    {getNodeLabel(selectedEdge.source)}
                  </button>
                  <ArrowRight className="h-4 w-4 shrink-0 text-indigo-400" />
                  <button
                    onClick={() => onSelectNode(selectedEdge.target)}
                    className="underline decoration-[#383D3B] hover:text-indigo-300"
                  >
                    {getNodeLabel(selectedEdge.target)}
                  </button>
                </div>

                <p className="text-xs leading-relaxed text-[#CBD5E1]">{selectedEdge.explanation}</p>

                <div className="grid grid-cols-2 gap-2 font-mono text-xs">
                  <div className="arch-well rounded-md p-2.5">
                    <div className="font-sans text-xs text-[#94A3B8]">Std. Weight (β)</div>
                    <div className="mt-0.5 text-sm font-bold text-indigo-300">
                      {selectedEdge.weight >= 0 ? "+" : ""}
                      {selectedEdge.weight.toFixed(3)}
                    </div>
                  </div>
                  <div className="arch-well rounded-md p-2.5">
                    <div className="font-sans text-xs text-[#94A3B8]">Partial r / Raw r</div>
                    <div className="mt-0.5 text-sm font-bold text-[#F4F4F0]">
                      {selectedEdge.partial_corr.toFixed(2)} / {selectedEdge.raw_corr.toFixed(2)}
                    </div>
                  </div>
                  <div className="arch-well rounded-md p-2.5">
                    <div className="font-sans text-xs text-[#94A3B8]">p-value</div>
                    <div className="mt-0.5 text-xs font-semibold text-emerald-300">
                      {selectedEdge.p_value.toExponential(2)}
                    </div>
                  </div>
                  <div className="arch-well rounded-md p-2.5">
                    <div className="font-sans text-xs text-[#94A3B8]">90% CI</div>
                    <div className="mt-0.5 text-xs text-[#CBD5E1]">
                      [{selectedEdge.ci_low.toFixed(2)}, {selectedEdge.ci_high.toFixed(2)}]
                    </div>
                  </div>
                </div>
                <div className="text-xs text-[#CBD5E1]">
                  Discovery: <span className="font-medium text-[#F4F4F0]">{selectedEdge.method}</span>
                  {selectedEdge.granger_f ? (
                    <span className="font-mono text-[#94A3B8]">
                      {" "}· F={selectedEdge.granger_f.toFixed(1)}
                    </span>
                  ) : null}
                </div>
              </div>
            ) : selectedNode ? (
              <div className="space-y-4">
                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <span className="rounded border border-[#2F3331] bg-[#0E100F] px-2 py-0.5 font-mono text-xs uppercase text-indigo-300">
                      {selectedNode.kind}
                    </span>
                    <span className="font-mono text-xs text-[#94A3B8]">
                      Mean {selectedNode.baseline_mean.toFixed(1)} ± {selectedNode.baseline_std.toFixed(1)}
                    </span>
                  </div>
                  <h3 className="font-display text-base font-bold text-[#F4F4F0]">{selectedNode.label}</h3>
                  <p className="mt-1 text-xs leading-relaxed text-[#CBD5E1]">{selectedNode.description}</p>
                </div>

                {selectedNode.actionable ? (
                  (() => {
                    const obsVal = analysis.incident_state[selectedNode.id] ?? selectedNode.current_value;
                    const isActive = selectedNode.id in interventions;
                    const curVal = isActive ? interventions[selectedNode.id] : obsVal;
                    const step = Math.max(0.01, (selectedNode.max_val - selectedNode.min_val) / 100);

                    return (
                      <div
                        className={`rounded-md border p-3 ${
                          isActive
                            ? "border-indigo-500/60 bg-[#141726]"
                            : "border-[#2F3331] bg-[#0E100F]"
                        }`}
                      >
                        <div className="mb-2 flex items-center justify-between">
                          <span className="flex items-center gap-1.5 text-xs font-semibold text-[#F4F4F0]">
                            <Sliders className="h-3.5 w-3.5 text-indigo-400" />
                            Intervene: <code className="font-mono text-indigo-300">do({selectedNode.id})</code>
                          </span>
                          {isActive && (
                            <button
                              onClick={() => onClearNodeIntervention(selectedNode.id)}
                              className="text-xs text-[#CBD5E1] underline hover:text-[#F4F4F0]"
                            >
                              Reset
                            </button>
                          )}
                        </div>

                        <input
                          type="range"
                          min={selectedNode.min_val}
                          max={selectedNode.max_val}
                          step={step}
                          value={curVal}
                          onChange={(e) => onUpdateIntervention(selectedNode.id, parseFloat(e.target.value))}
                          className="w-full accent-indigo-400"
                        />

                        <div className="mt-1.5 flex items-center justify-between font-mono text-xs">
                          <span className="text-[#CBD5E1]">
                            Obs: {obsVal.toFixed(2)} {selectedNode.unit}
                          </span>
                          <span className={isActive ? "font-bold text-indigo-300" : "text-[#F4F4F0]"}>
                            {curVal.toFixed(2)} {selectedNode.unit}
                          </span>
                        </div>

                        {selectedNode.kind === "symptom" && (
                          <p className="mt-2 text-xs text-rose-300">
                            Correlation Trap: dragging this slider severs incoming links and proves risk stays unchanged.
                          </p>
                        )}

                        {(() => {
                          const curve = analysis.sensitivity_curves?.[selectedNode.id] || [];
                          if (curve.length < 2) return null;
                          const risks = curve.map((pt) => pt.risk_pct);
                          const span = Math.max(...risks) - Math.min(...risks);
                          const isFlat = span < 1.5;
                          const nearestX = curve.reduce(
                            (best, pt) => (Math.abs(pt.x_val - curVal) < Math.abs(best.x_val - curVal) ? pt : best),
                            curve[0]
                          ).x_val;
                          const strokeCol = isFlat ? "#fb7185" : selectedNode.kind === "telemetry" ? "#818cf8" : "#34d399";
                          return (
                            <div className="mt-3 rounded-lg border border-[#262928] bg-[#0B0C0B]/85 p-2.5">
                              <div className="mb-1 flex items-center justify-between gap-1 text-[11px]">
                                <span className="font-semibold text-[#CBD5E1]">
                                  do(X) Dose-Response
                                </span>
                                <span
                                  className={`rounded-full px-2 py-0.5 font-mono font-bold ${
                                    isFlat
                                      ? "bg-rose-500/20 text-rose-300"
                                      : "bg-emerald-500/20 text-emerald-300"
                                  }`}
                                >
                                  {isFlat ? "0.0pt Flat Trap" : `${span.toFixed(1)}pt Span`}
                                </span>
                              </div>
                              <div className="h-[74px] w-full">
                                <ResponsiveContainer width="100%" height="100%">
                                  <AreaChart data={curve} margin={{ top: 4, right: 6, left: -26, bottom: 0 }}>
                                    <CartesianGrid
                                      strokeDasharray="3 3"
                                      stroke={isLight ? "#E2E8F0" : "#222524"}
                                      vertical={false}
                                    />
                                    <XAxis
                                      dataKey="x_val"
                                      tick={{ fill: isLight ? "#64748B" : "#94A3B8", fontSize: 9 }}
                                      tickFormatter={(v: number) =>
                                        Math.abs(selectedNode.max_val - selectedNode.min_val) >= 15
                                          ? String(Math.round(v))
                                          : Number(v).toFixed(1)
                                      }
                                      interval="preserveStartEnd"
                                    />
                                    <YAxis
                                      domain={[0, 100]}
                                      tick={{ fill: isLight ? "#64748B" : "#94A3B8", fontSize: 9 }}
                                      unit="%"
                                    />
                                    <Tooltip
                                      formatter={(v: any) => [`${v}% Risk`, "do(X) Risk"]}
                                      labelFormatter={(lx) => `${selectedNode.label}: ${lx} ${selectedNode.unit}`}
                                      contentStyle={{
                                        backgroundColor: isLight ? "#FFFFFF" : "#131514",
                                        border: `1px solid ${isLight ? "#CBD5E1" : "#353937"}`,
                                        borderRadius: "6px",
                                        fontSize: "11px",
                                        color: isLight ? "#0F172A" : "#F4F4F0",
                                      }}
                                    />
                                    <ReferenceLine
                                      x={nearestX}
                                      stroke={isLight ? "#0F172A" : "#F4F4F0"}
                                      strokeDasharray="3 2"
                                      strokeWidth={1.5}
                                    />
                                    <Area
                                      isAnimationActive={false}
                                      type="monotone"
                                      dataKey="risk_pct"
                                      stroke={strokeCol}
                                      strokeDasharray={isFlat ? "5 4" : undefined}
                                      fill={strokeCol}
                                      fillOpacity={isFlat ? 0.08 : 0.22}
                                      strokeWidth={2}
                                    />
                                  </AreaChart>
                                </ResponsiveContainer>
                              </div>
                            </div>
                          );
                        })()}
                      </div>
                    );
                  })()
                ) : (
                  <div className="arch-well rounded-md p-3 text-xs text-[#CBD5E1]">
                    This variable is <strong className="text-[#F4F4F0]">not directly controllable</strong>.
                    {selectedNode.kind === "target"
                      ? " Select an upstream cause lever or click Apply Minimal Fix to reduce failure risk."
                      : " Intervene on its upstream causes below to shift this state."}
                  </div>
                )}

                <div className="space-y-2.5">
                  <div>
                    <div className="mb-1 text-xs font-semibold text-[#CBD5E1]">
                      Direct Causes ({incoming.length})
                    </div>
                    {incoming.length === 0 ? (
                      <span className="text-xs text-[#94A3B8]">Root node (no causal parents)</span>
                    ) : (
                      <div className="flex flex-wrap gap-1.5">
                        {incoming.map((e) => (
                          <button
                            key={e.source}
                            onClick={() => onSelectNode(e.source)}
                            className="flex items-center gap-1.5 rounded border border-[#2F3331] bg-[#0E100F] px-2.5 py-1 text-xs text-[#F4F4F0] hover:border-indigo-400"
                          >
                            <span>{getNodeLabel(e.source)}</span>
                            <span className="font-mono text-indigo-300">
                              {e.weight >= 0 ? "+" : ""}
                              {e.weight.toFixed(2)}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <div>
                    <div className="mb-1 text-xs font-semibold text-[#CBD5E1]">
                      Direct Effects ({outgoing.length})
                    </div>
                    {outgoing.length === 0 ? (
                      <span className="text-xs text-[#94A3B8]">Terminal outcome node</span>
                    ) : (
                      <div className="flex flex-wrap gap-1.5">
                        {outgoing.map((e) => (
                          <button
                            key={e.target}
                            onClick={() => onSelectNode(e.target)}
                            className="flex items-center gap-1.5 rounded border border-[#2F3331] bg-[#0E100F] px-2.5 py-1 text-xs text-[#F4F4F0] hover:border-emerald-400"
                          >
                            <span>{getNodeLabel(e.target)}</span>
                            <span className="font-mono text-emerald-300">
                              {e.weight >= 0 ? "+" : ""}
                              {e.weight.toFixed(2)}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                {eq && (
                  <div className="arch-well rounded-md p-3">
                    <div className="mb-1 flex items-center justify-between text-xs font-semibold text-indigo-300">
                      <span>Structural Equation</span>
                      <span className="font-mono text-emerald-300">R² = {eq.r2_score.toFixed(2)}</span>
                    </div>
                    <code className="block break-words font-mono text-xs leading-relaxed text-[#CBD5E1]">
                      {eq.formula_str}
                    </code>
                  </div>
                )}
              </div>
            ) : graphMode === "traps" || graphMode === "correlation" ? (
              /* Mode-Reactive Right Inspector: switches cleanly when viewing Raw Correlation or Pruned Edges! */
              <div className="space-y-3">
                <div className="rounded-2xl border border-rose-500/40 bg-[#1B1215]/60 p-3.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-rose-300">
                      {graphMode === "traps"
                        ? "Pruned Non-Causal Edges"
                        : "Raw Correlation Web (Naive ML)"}
                    </span>
                    <span className="font-mono text-xs text-[#CBD5E1]">
                      {rankedPruned.length} removed
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-[#CBD5E1]">
                    {graphMode === "traps"
                      ? "Each link below showed raw correlation but vanished after conditioning on common causes."
                      : "Standard ML sees entangled correlations. Click any pair below to see why CausalTwin prunes it."}
                  </p>
                </div>

                <div className="space-y-2">
                  {rankedPruned.slice(0, 10).map((p: PrunedEdgeLog, i: number) => {
                    const cat = PRUNE_CAT_META[p.category];
                    return (
                      <button
                        key={`${p.source}-${p.target}-${i}`}
                        onClick={() => onHighlightPrunedPair([p.source, p.target])}
                        className="w-full rounded-2xl border border-[#262928] bg-[#0E100F] p-3 text-left transition hover:border-rose-400/60"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <span className="text-xs font-semibold text-[#F4F4F0]">
                            {getNodeLabel(p.source)} → {getNodeLabel(p.target)}
                          </span>
                          <span className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${cat.cls}`}>
                            {cat.label}
                          </span>
                        </div>
                        <div className="mt-1 font-mono text-xs text-rose-300">
                          |r| {Math.abs(p.raw_corr).toFixed(2)} → {Math.abs(p.partial_corr).toFixed(2)} (partial)
                        </div>
                        <p className="mt-1 text-xs leading-snug text-[#CBD5E1]">{p.reason}</p>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              /* Causal Graph Default Overview */
              <div className="space-y-3.5">
                {analysis.root_cause_attribution && analysis.root_cause_attribution.length > 0 && (
                  <div className="arch-well rounded-xl p-3">
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-indigo-300">
                        Why Risk Hit {(analysis.overview.current_failure_prob * 100).toFixed(1)}% (Blame)
                      </span>
                      <span className="font-mono text-[11px] text-[#94A3B8]">
                        Counterfactual Attribution
                      </span>
                    </div>
                    <div className="space-y-1.5">
                      {analysis.root_cause_attribution.slice(0, 5).map((item) => {
                        const isPos = !item.is_trap && item.blame_pts > 0.5;
                        const barW = item.is_trap
                          ? 0
                          : Math.min(100, Math.max(4, item.share_pct));
                        return (
                          <button
                            key={item.node_id}
                            type="button"
                            onClick={() => onSelectNode(item.node_id)}
                            className="w-full rounded-lg border border-[#262928] bg-[#131514] px-2.5 py-1.5 text-left transition hover:border-indigo-400/60"
                          >
                            <div className="flex items-center justify-between gap-2 text-xs">
                              <span className="truncate font-medium text-[#F4F4F0]">
                                {item.label}
                              </span>
                              <span
                                className={`shrink-0 font-mono text-[11px] font-bold ${
                                  item.is_trap
                                    ? "text-rose-300"
                                    : isPos
                                    ? "text-emerald-300"
                                    : "text-[#94A3B8]"
                                }`}
                              >
                                {item.is_trap
                                  ? `0.0pt blame (r=${item.naive_corr.toFixed(2)})`
                                  : isPos
                                  ? `${item.blame_pts.toFixed(1)}pt (${item.share_pct.toFixed(0)}%)`
                                  : "0.0pt"}
                              </span>
                            </div>
                            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#222624]">
                              <div
                                className={`h-full rounded-full ${
                                  item.is_trap
                                    ? "bg-rose-400/40"
                                    : item.kind === "event"
                                    ? "bg-amber-400"
                                    : "bg-emerald-400"
                                }`}
                                style={{ width: `${barW}%` }}
                              />
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {analysis.structural_health && (
                  <div
                    className={`rounded-xl border p-3 ${
                      analysis.structural_health.overall_status === "nominal"
                        ? "border-[#262928] bg-[#131514]/85"
                        : "border-amber-500/45 bg-[#1A160D]/70"
                    }`}
                  >
                    <div className="mb-1 flex items-center justify-between gap-2">
                      <span className="flex items-center gap-1.5 text-xs font-bold text-indigo-300">
                        <ShieldAlert className="h-3.5 w-3.5 text-emerald-400" />
                        SCM Physics Drift Radar
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-bold ${
                          analysis.structural_health.overall_status === "nominal"
                            ? "bg-emerald-500/15 text-emerald-300"
                            : "bg-amber-500/20 text-amber-300"
                        }`}
                      >
                        {analysis.structural_health.overall_status === "nominal"
                          ? `Nominal (${analysis.structural_health.max_z_score.toFixed(1)}σ)`
                          : `Drift +${analysis.structural_health.max_z_score.toFixed(1)}σ`}
                      </span>
                    </div>
                    <p className="text-xs leading-snug text-[#CBD5E1]">
                      {analysis.structural_health.summary}
                    </p>
                  </div>
                )}

                <div className="arch-well rounded-md p-3">
                  <div className="text-xs font-bold text-indigo-300">
                    Verified Causal DAG ({analysis.causal_edges.length} edges)
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-[#CBD5E1]">
                    Select any node or edge to inspect learned mechanisms and test{" "}
                    <code className="font-mono text-indigo-300">do(X)</code> interventions.
                  </p>
                </div>

                {topDrivers.length > 0 && (
                  <div>
                    <div className="mb-1.5 text-xs font-semibold text-[#F4F4F0]">
                      Actionable Cause Levers (True ATE)
                    </div>
                    <div className="space-y-1.5">
                      {topDrivers.slice(0, 4).map((d) => (
                        <button
                          key={d.feature}
                          onClick={() => onSelectNode(d.feature)}
                          className="flex w-full items-center justify-between rounded-2xl border border-[#262928] bg-[#0E100F] px-3.5 py-2.5 text-left text-xs transition hover:border-indigo-400"
                        >
                          <span className="font-medium text-[#F4F4F0]">{d.label}</span>
                          <span
                            className={`font-mono font-bold ${
                              d.causal_ate < 0 ? "text-emerald-300" : "text-indigo-300"
                            }`}
                          >
                            ATE {d.causal_ate >= 0 ? "+" : ""}
                            {(d.causal_ate * 100).toFixed(1)}pt →
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {trapItems.length > 0 && (
                  <div className="rounded-2xl border border-rose-500/40 bg-[#1B1215]/60 p-3.5">
                    <div className="mb-1.5 flex items-center justify-between">
                      <span className="flex items-center gap-1.5 text-xs font-bold text-rose-300">
                        <AlertOctagon className="h-3.5 w-3.5" /> Correlation Traps ({trapItems.length})
                      </span>
                      <button
                        onClick={() => onChangeTab("traps")}
                        className="text-xs text-rose-200 underline hover:text-[#F4F4F0]"
                      >
                        Inspect pruned →
                      </button>
                    </div>
                    <p className="text-xs leading-relaxed text-[#CBD5E1]">
                      {trapItems.map((t) => `${t.label} (r=${t.naive_corr.toFixed(2)})`).join(", ")} correlate strongly in ML baselines, yet intervening on them leaves risk unchanged.
                    </p>
                  </div>
                )}
              </div>
            )}
          </>
        )}

        {activeTab === "fix" && (
          <div className="space-y-3.5">
            <div className="arch-well rounded-md p-3">
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 font-medium text-[#F4F4F0]">
                  <Target className="h-3.5 w-3.5 text-emerald-400" /> Target Failure Risk
                </span>
                <span className="font-mono font-bold text-emerald-300">
                  ≤ {(targetRisk * 100).toFixed(0)}%
                </span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.4}
                step={0.05}
                value={targetRisk}
                onChange={(e) => onChangeTargetRisk(parseFloat(e.target.value))}
                className="w-full accent-emerald-400"
              />

              <div className="mt-2.5 flex flex-wrap gap-1.5">
                {analysis.nodes
                  .filter((n) => n.actionable && n.kind !== "symptom")
                  .map((n) => {
                    const locked = lockedNodes.includes(n.id);
                    return (
                      <button
                        key={n.id}
                        onClick={() => onToggleLock(n.id)}
                        className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition ${
                          locked
                            ? "border border-amber-500/50 bg-amber-500/15 text-amber-200"
                            : "border border-[#262928] bg-[#131514] text-[#CBD5E1] hover:text-[#F4F4F0]"
                        }`}
                      >
                        {locked ? <Lock className="h-3 w-3" /> : <Unlock className="h-3 w-3" />}
                        {n.label}
                      </button>
                    );
                  })}
              </div>
            </div>

            {loadingRec || !recResult ? (
              <div className="arch-well rounded-md p-4 text-center text-xs text-[#CBD5E1]">
                <div className="mx-auto mb-2 h-4 w-4 animate-spin rounded-full border-2 border-indigo-400 border-t-transparent" />
                Computing optimal L1 counterfactual intervention…
              </div>
            ) : (
              <>
                <div className="space-y-2.5 rounded-2xl border border-emerald-500/45 bg-[#0B2219]/75 p-3.5">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1.5 text-xs font-bold text-emerald-300">
                      <Wand2 className="h-3.5 w-3.5" /> {recResult.primary_plan.plan_name}
                    </span>
                    <span className="rounded-full bg-emerald-500/20 px-2.5 py-0.5 font-mono text-xs font-semibold text-emerald-200">
                      {(recResult.primary_plan.post_failure_prob * 100).toFixed(1)}% Risk
                    </span>
                  </div>

                  <p className="text-xs leading-relaxed text-[#F4F4F0]">{recResult.headline}</p>

                  {(() => {
                    const isPrimaryApplied =
                      recResult.primary_plan.changes.length > 0 &&
                      recResult.primary_plan.changes.every(
                        (c) =>
                          c.node_id in interventions &&
                          Math.abs(interventions[c.node_id] - c.recommended_value) < 0.05
                      );
                    return (
                      <button
                        onClick={() => onApplyPlan(recResult.primary_plan)}
                        className={`flex w-full items-center justify-center gap-1.5 rounded-full py-2 text-xs font-bold transition ${
                          isPrimaryApplied
                            ? "border border-emerald-400/50 bg-[#0E1A16] text-emerald-300"
                            : "bg-emerald-500 text-[#0B0C0B] hover:bg-emerald-400"
                        }`}
                      >
                        <Scissors className="h-3.5 w-3.5" />
                        {isPrimaryApplied ? "✓ Active on Causal Graph" : "Apply to Causal Graph"}
                      </button>
                    );
                  })()}

                  {recResult.oracle_verification && (() => {
                    const ov = recResult.oracle_verification;
                    const batchSolved = (ov.cases_succeeded ?? 0) > 0;
                    return (
                      <div
                        className={`rounded border px-2.5 py-2 text-xs leading-relaxed ${
                          batchSolved
                            ? "border-emerald-500/35 bg-[#0E100F] text-emerald-200"
                            : "border-amber-500/45 bg-[#1A160D]/70 text-amber-200"
                        }`}
                      >
                        <div className={`flex items-center gap-1.5 font-bold ${batchSolved ? "text-emerald-300" : "text-amber-300"}`}>
                          {!batchSolved && <AlertTriangle className="h-3.5 w-3.5" />}
                          {batchSolved
                            ? "TRUE SIMULATOR ORACLE VERIFIED"
                            : "KNOWN SATURATION LIMIT (CLOUD K8S)"}
                        </div>
                        <div className="mt-0.5 font-mono">
                          This case:{" "}
                          {((ov.single_case_baseline_prob ?? 0) * 100).toFixed(1)}% →{" "}
                          <strong>{((ov.single_case_post_prob ?? 0) * 100).toFixed(1)}%</strong>
                          {typeof ov.cases_tested === "number" && (
                            <span>
                              {" "}· {ov.cases_succeeded}/{ov.cases_tested} under 20%
                            </span>
                          )}
                        </div>
                        {!batchSolved && (
                          <p className="mt-1 text-xs text-[#CBD5E1]">
                            Active heap leak &amp; high traffic cap risk drop around ~51% under DB/cache tuning alone (trap effect: 0.0 pts); full pod scale-out/rollback is required to clear 20%.
                          </p>
                        )}
                      </div>
                    );
                  })()}

                  <button
                    type="button"
                    onClick={() => {
                      const attrLines = (analysis.root_cause_attribution || [])
                        .map((a) => `- **${a.label}**: ${a.blame_pts.toFixed(1)} pts blame (${a.share_pct.toFixed(0)}%, raw r=${a.naive_corr.toFixed(2)}, trap=${a.is_trap})`)
                        .join("\n");
                      const trapLines = recResult.ineffective_traps
                        .map((t) => `- **DO NOT ADJUST ${t.label}**: r=${t.naive_corr.toFixed(2)}, predicted ΔRisk = ${t.predicted_risk_change_pts.toFixed(1)} pts`)
                        .join("\n");
                      const changeLines = recResult.primary_plan.changes
                        .map((c) => `- **${c.label}**: ${c.current_value.toFixed(2)} → ${c.recommended_value.toFixed(2)} ${c.unit} (${c.pct_change >= 0 ? "+" : ""}${c.pct_change.toFixed(1)}%)`)
                        .join("\n");
                      const md = [
                        `# CausalTwin Incident Remediation Brief`,
                        `- **System:** ${analysis.overview.name} (\`${analysis.overview.dataset_id}\`)`,
                        `- **Snapshot Index:** t=${recResult.baseline_index}`,
                        `- **Baseline Risk:** ${(recResult.baseline_failure_prob * 100).toFixed(1)}% → **Target:** ${(recResult.primary_plan.post_failure_prob * 100).toFixed(1)}%`,
                        ``,
                        `## Root-Cause Blame Attribution`,
                        attrLines || "- See causal graph nodes",
                        ``,
                        `## Verified Minimal Intervention`,
                        recResult.headline,
                        changeLines,
                        ``,
                        `## Ignored Correlation Traps (0.0 pt Leverage)`,
                        trapLines || "- None detected",
                        ``,
                        `## True Simulator Oracle Verification`,
                        recResult.oracle_verification?.summary || "Real-world observational / custom CSV run — verify physically on downstream sensors.",
                      ].join("\n");
                      const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
                      const url = URL.createObjectURL(blob);
                      const a = document.createElement("a");
                      a.href = url;
                      a.download = `${analysis.overview.dataset_id}_incident_sop.md`;
                      a.click();
                      URL.revokeObjectURL(url);
                    }}
                    className="flex w-full items-center justify-center gap-1.5 rounded-full border border-[#2F3331] bg-[#0E100F] py-1.5 text-xs font-semibold text-[#F4F4F0] transition hover:border-indigo-400"
                  >
                    <Download className="h-3.5 w-3.5 text-indigo-400" />
                    Export Incident SOP (.md)
                  </button>
                </div>

                {recResult.naive_ml_knockout && (() => {
                  const ko = recResult.naive_ml_knockout;
                  const koTrueRisk = (ko.oracle_post_prob ?? ko.actual_causal_prob) * 100;
                  const ctTrueRisk =
                    (recResult.oracle_verification?.single_case_post_prob ??
                      recResult.primary_plan.post_failure_prob) * 100;
                  return (
                    <div className="rounded-2xl border border-rose-500/45 bg-[#1B1215]/70 p-3.5 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="flex items-center gap-1.5 text-xs font-bold text-rose-300">
                          <Swords className="h-3.5 w-3.5" />
                          Naive ML vs. CausalTwin Knockout
                        </span>
                        <span className="rounded-full bg-rose-500/20 px-2 py-0.5 font-mono text-[11px] font-bold text-rose-200">
                          Red-Team
                        </span>
                      </div>

                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div className="rounded-lg border border-rose-500/35 bg-[#0E100F]/90 p-2">
                          <div className="text-[11px] font-semibold text-rose-300">
                            Naive ML ({ko.label})
                          </div>
                          <div className="mt-1 font-mono text-[11px] text-[#CBD5E1]">
                            Claims: <strong>{(ko.naive_predicted_prob * 100).toFixed(1)}%</strong>
                          </div>
                          <div className="font-mono text-[11px] font-bold text-rose-400">
                            True Physics: {koTrueRisk.toFixed(1)}% ✕
                          </div>
                        </div>

                        <div className="rounded-lg border border-emerald-500/35 bg-[#0E100F]/90 p-2">
                          <div className="text-[11px] font-semibold text-emerald-300">
                            CausalTwin do(X)
                          </div>
                          <div className="mt-1 font-mono text-[11px] text-[#CBD5E1]">
                            Claims: <strong>{(recResult.primary_plan.post_failure_prob * 100).toFixed(1)}%</strong>
                          </div>
                          <div className="font-mono text-[11px] font-bold text-emerald-400">
                            True Physics: {ctTrueRisk.toFixed(1)}% ✓
                          </div>
                        </div>
                      </div>

                      <p className="text-[11px] leading-snug text-[#CBD5E1]">{ko.summary}</p>

                      <button
                        type="button"
                        onClick={() => onUpdateIntervention(ko.node_id, ko.naive_recommended_value)}
                        className="flex w-full items-center justify-center gap-1.5 rounded-full border border-rose-400/50 bg-rose-500/15 py-1.5 text-xs font-bold text-rose-200 transition hover:bg-rose-500/25"
                      >
                        Test Naive Fix on Graph ({ko.label} → {ko.naive_recommended_value.toFixed(1)})
                      </button>
                    </div>
                  );
                })()}

                {recResult.pareto_alternatives.slice(0, 2).map((alt) => (
                  <div key={alt.plan_name} className="arch-well space-y-1.5 rounded-md p-3">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-[#F4F4F0]">{alt.plan_name}</span>
                      <span className="font-mono text-xs font-bold text-indigo-300">
                        → {(alt.post_failure_prob * 100).toFixed(1)}%
                      </span>
                    </div>
                    {alt.changes.map((c) => (
                      <div key={c.node_id} className="font-mono text-xs text-[#CBD5E1]">
                        {c.label}: {c.current_value.toFixed(1)} → {c.recommended_value.toFixed(1)} {c.unit}
                      </div>
                    ))}
                    <button
                      onClick={() => onApplyPlan(alt)}
                      className="mt-1 text-xs font-semibold text-indigo-300 hover:underline"
                    >
                      Simulate this alternative →
                    </button>
                  </div>
                ))}

                {recResult.ineffective_traps.length > 0 && (
                  <div className="space-y-1.5 rounded-md border border-rose-500/40 bg-[#1B1215]/60 p-3">
                    <div className="text-xs font-bold text-rose-300">Prove Why Traps Fail</div>
                    {recResult.ineffective_traps.slice(0, 2).map((t) => (
                      <div key={t.node_id} className="text-xs text-[#CBD5E1]">
                        <div className="flex justify-between font-mono">
                          <span className="text-rose-200">{t.label}</span>
                          <span>ΔRisk: {t.predicted_risk_change_pts.toFixed(1)}pt</span>
                        </div>
                        <button
                          onClick={() => {
                            const node = analysis.nodes.find((n) => n.id === t.node_id);
                            if (node) onUpdateIntervention(node.id, node.healthy_value);
                          }}
                          className="text-xs text-rose-300 underline hover:text-rose-200"
                        >
                          Test do({t.label} = {t.attempted_pct_change.toFixed(0)}%)
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {activeTab === "traps" && (
          <div className="space-y-4">
            <div className="rounded-md border border-rose-500/40 bg-[#1B1215]/60 p-3">
              <div className="mb-1 flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs font-bold text-rose-300">
                  <AlertOctagon className="h-3.5 w-3.5" /> Correlation Traps ({trapItems.length})
                </span>
                <span className="font-mono text-xs text-rose-200">
                  {analysis.pruned_edges.length} pruned
                </span>
              </div>
              <p className="text-xs leading-relaxed text-[#CBD5E1]">
                {trapItems.length > 0
                  ? `${trapItems.map((t) => `${t.label} (r=${t.naive_corr.toFixed(2)})`).join(", ")} look predictive in ML yet carry ~0 causal leverage.`
                  : "0 high-correlation traps detected above threshold; indirect edges were still pruned cleanly."}
              </p>
            </div>

            <div>
              <h4 className="mb-2 text-xs font-semibold text-[#F4F4F0]">
                Naive Correlation vs. True Causal ATE
              </h4>
              <div className="space-y-1.5">
                {analysis.baseline_vs_causal.map((item) => {
                  const isTrap = Boolean(item.trap_warning);
                  return (
                    <div
                      key={item.feature}
                      onClick={() => onSelectNode(item.feature)}
                      className={`cursor-pointer rounded-md border p-2.5 text-xs transition ${
                        isTrap
                          ? "border-rose-500/40 bg-[#1B1215]/50 hover:border-rose-400"
                          : "border-[#262928] bg-[#0E100F] hover:border-indigo-400"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-1.5 font-medium text-[#F4F4F0]">
                          {isTrap ? (
                            <AlertOctagon className="h-3.5 w-3.5 text-rose-400" />
                          ) : item.is_causal_driver ? (
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                          ) : (
                            <span className="h-2 w-2 rounded-full bg-slate-500" />
                          )}
                          <span>{item.label}</span>
                        </div>
                        <span
                          className={`font-mono font-bold ${
                            item.is_causal_driver
                              ? item.causal_ate < 0
                                ? "text-emerald-300"
                                : "text-indigo-300"
                              : "text-[#94A3B8]"
                          }`}
                        >
                          ATE {item.causal_ate >= 0 ? "+" : ""}
                          {(item.causal_ate * 100).toFixed(1)}pt
                        </span>
                      </div>
                      <div className="mt-1 flex justify-between font-mono text-xs text-[#94A3B8]">
                        <span>Corr r={item.naive_corr.toFixed(2)}</span>
                        <span>ML Imp={(item.ml_importance * 100).toFixed(0)}%</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div>
              <div className="mb-2 flex items-center gap-1.5">
                <ShieldAlert className="h-3.5 w-3.5 text-rose-400" />
                <h4 className="text-xs font-semibold text-[#F4F4F0]">
                  Ranked Pruned Links (Click to Highlight)
                </h4>
              </div>
              <div className="space-y-1.5">
                {rankedPruned.slice(0, 10).map((p: PrunedEdgeLog, i: number) => {
                  const cat = PRUNE_CAT_META[p.category];
                  return (
                    <button
                      key={`${p.source}-${p.target}-${i}`}
                      onClick={() => onHighlightPrunedPair([p.source, p.target])}
                      className="w-full rounded-md border border-[#262928] bg-[#0E100F] p-2.5 text-left transition hover:border-rose-400/60"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <span className="text-xs font-semibold text-[#F4F4F0]">
                          {getNodeLabel(p.source)} — {getNodeLabel(p.target)}
                        </span>
                        <span className={`rounded border px-1.5 py-0.5 text-[11px] ${cat.cls}`}>
                          {cat.label}
                        </span>
                      </div>
                      <div className="mt-1 font-mono text-xs text-rose-300">
                        |r| {Math.abs(p.raw_corr).toFixed(2)} → {Math.abs(p.partial_corr).toFixed(2)}
                      </div>
                      <p className="mt-1 text-xs leading-snug text-[#CBD5E1]">{p.reason}</p>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
