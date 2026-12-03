import React, { useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  AlertOctagon,
  ArrowRight,
  Box,
  CheckCircle2,
  RotateCcw,
  Scissors,
  Wand2,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { recommendInterventions, simulateIntervention } from "../api/client";
import type {
  CausalEdge,
  FullAnalysisResponse,
  InterventionPlan,
  InterventionResponse,
  RecommendationResponse,
} from "../types/causal";
import { CausalGraphCanvas, type GraphMode, type RenderView } from "./CausalGraphCanvas";
import { buildPresenterSteps } from "./PresenterOverlay";
import { TwinSidebar, type SidebarTab } from "./TwinSidebar";

interface TwinWorkspaceProps {
  analysis: FullAnalysisResponse;
  baselineIndex: number;
  emergingEdgeKeys: string[];
  isStreaming: boolean;
  onToggleStream: () => void;
  onTriggerShock: () => void;
  presenterActive?: boolean;
  presenterStep?: number;
  onSyncPresenterStep?: (stepIdx: number) => void;
  onRecUpdated?: (rec: RecommendationResponse | null) => void;
}

const _REC_INFLIGHT = new Map<string, Promise<RecommendationResponse>>();
const _REC_CACHE = new Map<string, RecommendationResponse>();

function getOrFetchRecommendation(
  datasetId: string,
  rows: number,
  targetRisk: number,
  baselineIndex: number,
  lockedNodes: string[]
): Promise<RecommendationResponse> {
  const key = `${datasetId}|${rows}|${targetRisk}|${baselineIndex}|${[...lockedNodes].sort().join(",")}`;
  const cached = _REC_CACHE.get(key);
  if (cached) return Promise.resolve(cached);
  const existing = _REC_INFLIGHT.get(key);
  if (existing) return existing;

  const req = recommendInterventions({
    dataset_id: datasetId,
    target_risk: targetRisk,
    baseline_index: baselineIndex,
    locked_nodes: lockedNodes,
  })
    .then((res) => {
      if (_REC_CACHE.size > 16) {
        const firstKey = _REC_CACHE.keys().next().value;
        if (firstKey) _REC_CACHE.delete(firstKey);
      }
      _REC_CACHE.set(key, res);
      return res;
    })
    .finally(() => {
      _REC_INFLIGHT.delete(key);
    });

  _REC_INFLIGHT.set(key, req);
  return req;
}

export const TwinWorkspace: React.FC<TwinWorkspaceProps> = ({
  analysis,
  baselineIndex,
  emergingEdgeKeys,
  isStreaming,
  onToggleStream,
  onTriggerShock,
  presenterActive = false,
  presenterStep = 0,
  onSyncPresenterStep,
  onRecUpdated,
}) => {
  const [graphMode, setGraphMode] = useState<GraphMode>("causal");
  const [renderView, setRenderView] = useState<RenderView>("2d");
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>("inspect");
  // Open at 100% brightness (no initial node dimming)
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<CausalEdge | null>(null);
  const [highlightedPair, setHighlightedPair] = useState<[string, string] | null>(null);

  const [interventions, setInterventions] = useState<Record<string, number>>({});
  const [simResult, setSimResult] = useState<InterventionResponse | null>(null);
  const [loadingSim, setLoadingSim] = useState<boolean>(false);
  const [recResult, setRecResult] = useState<RecommendationResponse | null>(null);
  const [loadingRec, setLoadingRec] = useState<boolean>(false);
  const [applyingFix, setApplyingFix] = useState<boolean>(false);
  const [targetRisk, setTargetRisk] = useState<number>(0.15);
  const [lockedNodes, setLockedNodes] = useState<string[]>([]);
  const presenterManualSyncRef = React.useRef<boolean>(false);

  useEffect(() => {
    setInterventions({});
    setSimResult(null);
    setApplyingFix(false);
    setSelectedEdge(null);
    setSelectedNodeId(null);
    setHighlightedPair(null);
    setGraphMode("causal");
    setLockedNodes([]);
    setRecResult(null);
    onRecUpdated?.(null);
  }, [analysis.overview.dataset_id, baselineIndex, analysis.overview.target_node]);

  useEffect(() => {
    let active = true;
    setLoadingSim(true);
    simulateIntervention({
      dataset_id: analysis.overview.dataset_id,
      interventions,
      baseline_index: baselineIndex,
      horizon: 24,
    })
      .then((res) => {
        if (active) setSimResult(res);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoadingSim(false);
      });
    return () => {
      active = false;
    };
  }, [analysis.overview.dataset_id, interventions, baselineIndex]);

  useEffect(() => {
    let active = true;
    setLoadingRec(true);
    getOrFetchRecommendation(
      analysis.overview.dataset_id,
      analysis.overview.rows,
      targetRisk,
      baselineIndex,
      lockedNodes
    )
      .then((res) => {
        if (active) {
          setRecResult(res);
          onRecUpdated?.(res);
        }
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoadingRec(false);
      });
    return () => {
      active = false;
    };
  }, [analysis.overview.dataset_id, analysis.overview.rows, targetRisk, baselineIndex, lockedNodes]);

  // Synchronize TwinWorkspace UI when Presenter Mode advances or scenario switches
  useEffect(() => {
    if (!presenterActive) return;
    if (presenterManualSyncRef.current) {
      presenterManualSyncRef.current = false;
      return;
    }
    const steps = buildPresenterSteps(analysis, recResult);
    const stepId = steps[presenterStep]?.id;
    if (stepId === "overview") {
      setGraphMode("causal");
      setRenderView("2d");
      setSidebarTab("inspect");
      setSelectedNodeId(null);
      setInterventions({});
      setLockedNodes([]);
    } else if (stepId === "raw_corr") {
      setGraphMode("correlation");
      setRenderView("2d");
      setSidebarTab("inspect");
      setSelectedNodeId(null);
      setInterventions({});
    } else if (stepId === "causal_pruned") {
      setGraphMode("traps");
      setRenderView("2d");
      setSidebarTab("traps");
      setSelectedNodeId(null);
      setInterventions({});
    } else if (stepId === "trap_test") {
      setGraphMode("causal");
      setRenderView("2d");
      setSidebarTab("fix");
      const trap = recResult?.ineffective_traps?.[0];
      const fallbackSym = analysis.nodes.find((n) => n.kind === "symptom" && n.actionable);
      const targetTrapId = trap?.node_id ?? fallbackSym?.id;
      const meta = targetTrapId ? analysis.nodes.find((n) => n.id === targetTrapId) : null;
      if (meta) {
        setSelectedNodeId(meta.id);
        setInterventions({ [meta.id]: meta.healthy_value });
      }
    } else if (stepId === "minimal_fix") {
      setGraphMode("causal");
      setRenderView("3d");
      setSidebarTab("fix");
      setLockedNodes([]);
      if (recResult?.primary_plan) {
        const next: Record<string, number> = {};
        recResult.primary_plan.changes.forEach((c) => {
          next[c.node_id] = c.recommended_value;
        });
        setInterventions(next);
        if (recResult.primary_plan.changes[0]) {
          setSelectedNodeId(recResult.primary_plan.changes[0].node_id);
        }
      }
    } else if (stepId === "lock_switch") {
      setGraphMode("causal");
      setRenderView("2d");
      setSidebarTab("fix");
      const firstKnob = recResult?.primary_plan?.changes?.[0]?.node_id;
      if (firstKnob && !lockedNodes.includes(firstKnob)) {
        setLockedNodes([firstKnob]);
      }
    }
  }, [presenterActive, presenterStep, analysis.overview.dataset_id, recResult?.baseline_index]);

  const handleApplyPlan = (plan: InterventionPlan) => {
    const next: Record<string, number> = {};
    plan.changes.forEach((c) => {
      next[c.node_id] = c.recommended_value;
    });
    setInterventions(next);
    setGraphMode("causal");
    if (plan.changes.length > 0) {
      setSelectedNodeId(plan.changes[0].node_id);
      setSelectedEdge(null);
    }
  };

  const handleFindOptimalFix = async () => {
    setSidebarTab("fix");
    if (presenterActive) {
      presenterManualSyncRef.current = true;
      onSyncPresenterStep?.(4);
    }
    if (recResult) {
      handleApplyPlan(recResult.primary_plan);
      return;
    }
    setApplyingFix(true);
    setLoadingRec(true);
    try {
      const res = await getOrFetchRecommendation(
        analysis.overview.dataset_id,
        analysis.overview.rows,
        targetRisk,
        baselineIndex,
        lockedNodes
      );
      setRecResult(res);
      onRecUpdated?.(res);
      handleApplyPlan(res.primary_plan);
    } catch {
      // ignore network error; sidebar handles loading cleanly
    } finally {
      setLoadingRec(false);
      setApplyingFix(false);
    }
  };

  const selectedNode = analysis.nodes.find((n) => n.id === selectedNodeId) || null;
  const selectedEdgeKey = selectedEdge ? `${selectedEdge.source}->${selectedEdge.target}` : null;

  const hasActiveIntervention = Object.keys(interventions).length > 0;
  const basePct = (simResult?.baseline_failure_prob ?? analysis.overview.current_failure_prob) * 100;
  const postPct = (simResult?.post_failure_prob ?? analysis.overview.current_failure_prob) * 100;
  const deltaPts = postPct - basePct;
  const isTrapAttempt = hasActiveIntervention && Math.abs(deltaPts) < 1.5;
  const isFixVerified = hasActiveIntervention && deltaPts <= -1.5;

  const appliedLabels = Object.keys(interventions)
    .map((id) => analysis.nodes.find((n) => n.id === id)?.label || id)
    .join(", ");

  const trapCount = analysis.baseline_vs_causal.filter((b) => Boolean(b.trap_warning)).length;
  const oracleOverview = analysis.overview.oracle_verification;
  const nodeKindMap = new Map(analysis.nodes.map((n) => [n.id, n.kind]));
  const topAffectedDeltas = (simResult?.node_deltas || [])
    .filter(
      (d) =>
        !d.is_intervened &&
        d.node_id !== analysis.overview.target_node &&
        nodeKindMap.get(d.node_id) !== "symptom" &&
        Math.abs(d.pct_change) >= 1.5
    )
    .sort((a, b) => Math.abs(b.pct_change) - Math.abs(a.pct_change))
    .slice(0, 3);

    return (
    <div className="flex flex-col gap-2.5 xl:h-[calc(100vh-74px)] xl:min-h-[580px]">
      {/* Non-Spoiler 3-Act Diagnostic Hero Banner */}
      <div
        data-tour="risk-banner"
        className="glass-card flex shrink-0 flex-wrap items-center justify-between gap-3 rounded-2xl border border-indigo-500/25 px-4 py-2"
      >
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2.5 font-mono">
            <div>
              <div className="text-[10px] uppercase tracking-wider text-zinc-400">
                Incident Risk
              </div>
              <div
                className={`text-lg font-extrabold ${
                  basePct >= 60 ? "text-rose-400" : basePct >= 25 ? "text-amber-300" : "text-emerald-400"
                }`}
              >
                {basePct.toFixed(1)}%
              </div>
            </div>

            {hasActiveIntervention && (
              <>
                <ArrowRight className="h-4 w-4 text-zinc-500" />
                <div>
                  <div className="text-[10px] uppercase tracking-wider text-zinc-400">
                    {isTrapAttempt ? "After Trap do(X)" : "After do(X) Surgery"}
                  </div>
                  <div className="flex items-baseline gap-2">
                    <span
                      className={`text-xl font-extrabold ${
                        postPct <= targetRisk * 100 + 2
                          ? "text-emerald-400"
                          : postPct < basePct - 5
                          ? "text-amber-300"
                          : "text-rose-400"
                      }`}
                    >
                      {postPct.toFixed(1)}%
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[11px] font-bold ${
                        isTrapAttempt
                          ? "bg-rose-500/20 text-rose-300"
                          : "bg-emerald-500/20 text-emerald-300"
                      }`}
                    >
                      {deltaPts >= 0 ? "+" : ""}
                      {deltaPts.toFixed(1)} pts {isTrapAttempt ? "· Trap!" : ""}
                    </span>
                    {appliedLabels && (
                      <span className="hidden md:inline text-[11px] text-zinc-400">
                        via {appliedLabels}
                      </span>
                    )}
                    {simResult?.oracle_post_failure_prob != null && (
                      <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] text-emerald-300">
                        Oracle True: {(simResult.oracle_post_failure_prob * 100).toFixed(1)}%
                      </span>
                    )}
                  </div>
                </div>
              </>
            )}
          </div>

          {!hasActiveIntervention ? (
            <div className="hidden lg:flex items-center gap-1.5 rounded-full border border-white/10 bg-[#05060A]/90 px-2.5 py-1 text-[11px]">
              <button
                onClick={() => {
                  setGraphMode("traps");
                  setSidebarTab("traps");
                }}
                className={`rounded-full px-2 py-0.5 font-semibold transition ${
                  graphMode === "traps" || sidebarTab === "traps"
                    ? "bg-rose-500/20 text-rose-200"
                    : "text-zinc-400 hover:text-rose-200"
                }`}
              >
                1 · Spot Traps ({trapCount})
              </button>
              <span className="text-zinc-600">→</span>
              <button
                onClick={() => {
                  setGraphMode("causal");
                  setSidebarTab("inspect");
                }}
                className={`rounded-full px-2 py-0.5 font-semibold transition ${
                  graphMode === "causal" && sidebarTab === "inspect"
                    ? "bg-indigo-500/20 text-indigo-200"
                    : "text-zinc-400 hover:text-indigo-200"
                }`}
              >
                2 · Trace Causes
              </button>
              <span className="text-zinc-600">→</span>
              <button
                onClick={handleFindOptimalFix}
                className="rounded-full px-2 py-0.5 font-semibold text-emerald-300 hover:bg-emerald-500/15 transition"
              >
                3 · Apply Minimal Fix (≤ {(targetRisk * 100).toFixed(0)}%)
              </button>
            </div>
          ) : (
            isFixVerified &&
            oracleOverview && (
              <div
                className={`hidden lg:flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] ${
                  oracleOverview.cases_succeeded > 0
                    ? "border-emerald-500/30 bg-emerald-950/25 text-emerald-300"
                    : "border-indigo-500/30 bg-indigo-950/25 text-indigo-200"
                }`}
              >
                <CheckCircle2
                  className={`h-3.5 w-3.5 ${
                    oracleOverview.cases_succeeded > 0 ? "text-emerald-400" : "text-indigo-400"
                  }`}
                />
                <span>
                  {oracleOverview.cases_succeeded > 0
                    ? `True Simulator Oracle: ${oracleOverview.cases_succeeded}/${oracleOverview.cases_tested} incidents solved`
                    : `Oracle Check: ${(oracleOverview.oracle_mean_baseline_prob * 100).toFixed(0)}% → ${(oracleOverview.oracle_mean_post_prob * 100).toFixed(0)}% (${oracleOverview.oracle_mean_trap_delta_pts.toFixed(1)}pt trap)`}
                </span>
              </div>
            )
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {loadingSim && hasActiveIntervention && (
            <span className="font-mono text-[11px] text-indigo-300 animate-pulse">
              Simulating…
            </span>
          )}

          <button
            onClick={() => {
              setSidebarTab("traps");
              setGraphMode("traps");
              if (presenterActive) {
                presenterManualSyncRef.current = true;
                onSyncPresenterStep?.(2);
              }
            }}
            className="flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-1.5 text-xs font-semibold text-rose-200 hover:bg-rose-500/20 transition"
          >
            <AlertOctagon className="h-3.5 w-3.5 text-rose-400" />
            <span>Correlation traps ({trapCount})</span>
          </button>

          <button
            onClick={() => {
              const next = renderView === "2d" ? "3d" : "2d";
              setRenderView(next);
              if (presenterActive && next === "3d") {
                presenterManualSyncRef.current = true;
                onSyncPresenterStep?.(4);
              }
            }}
            className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
              renderView === "3d"
                ? "border-indigo-400/50 bg-indigo-500/25 text-indigo-200"
                : "border-white/10 bg-white/[0.04] text-zinc-300 hover:text-white"
            }`}
          >
            <Box className="h-3.5 w-3.5 text-indigo-400" />
            <span>{renderView === "3d" ? "Back to 2D" : "Explore in 3D"}</span>
          </button>

          {!hasActiveIntervention ? (
            <button
              onClick={handleFindOptimalFix}
              disabled={applyingFix}
              className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-indigo-500 to-emerald-500 px-3 py-1.5 text-xs font-bold text-zinc-950 shadow-md shadow-indigo-500/20 hover:brightness-110 disabled:opacity-75 transition"
            >
              <Wand2 className="h-3.5 w-3.5" />
              <span>{applyingFix ? "Solving & Applying…" : "Apply Minimal Fix"}</span>
            </button>
          ) : (
            <button
              onClick={() => {
                setInterventions({});
                setSelectedNodeId(null);
              }}
              className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/[0.05] px-3 py-1.5 text-xs font-semibold text-zinc-200 hover:text-white"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Clear Surgery
            </button>
          )}
        </div>
      </div>

      <div className="grid flex-1 min-h-0 grid-cols-1 gap-3 xl:grid-cols-12">
        {/* Left: Full-Height 2D / 3D Causal Graph (Never Squished) */}
        <div className="flex h-full min-h-[340px] flex-col xl:col-span-8">
          <div className="flex-1 min-h-0">
            <CausalGraphCanvas
              nodes={analysis.nodes}
              causalEdges={analysis.causal_edges}
              correlationEdges={analysis.correlation_edges}
              prunedEdges={analysis.pruned_edges}
              targetNode={analysis.overview.target_node}
              mode={graphMode}
              onChangeMode={(m) => {
                setGraphMode(m);
                setHighlightedPair(null);
                if (presenterActive) {
                  presenterManualSyncRef.current = true;
                  if (m === "correlation") onSyncPresenterStep?.(1);
                  else if (m === "traps") onSyncPresenterStep?.(2);
                  else onSyncPresenterStep?.(0);
                }
              }}
              renderView={renderView}
              onChangeRenderView={(v) => {
                setRenderView(v);
                if (presenterActive && v === "3d") {
                  presenterManualSyncRef.current = true;
                  onSyncPresenterStep?.(4);
                }
              }}
              selectedNodeId={selectedNodeId}
              selectedEdgeKey={selectedEdgeKey}
              highlightedPair={highlightedPair}
              onSelectNode={(id) => {
                setSelectedNodeId(id);
                setSelectedEdge(null);
                setHighlightedPair(null);
                setSidebarTab("inspect");
              }}
              onSelectEdge={(edge) => {
                setSelectedEdge(edge);
                if (edge) {
                  setSelectedNodeId(null);
                  setSidebarTab("inspect");
                }
              }}
              interventions={interventions}
              severedEdges={simResult?.severed_edges || []}
              nodeDeltas={simResult?.node_deltas || []}
              emergingEdgeKeys={emergingEdgeKeys}
              onFindOptimalFix={handleFindOptimalFix}
              onResetInterventions={() => {
                setInterventions({});
                setSelectedNodeId(null);
              }}
              isSimulation={analysis.overview.kind === "simulation"}
              isStreaming={isStreaming}
              onToggleStream={onToggleStream}
              onTriggerShock={onTriggerShock}
            />
          </div>
        </div>

        {/* Right: Counterfactual Outcome Chart (when active) + Contextual Sidebar */}
        <div className="flex h-full min-h-0 flex-col gap-2.5 xl:col-span-4">
          <AnimatePresence>
            {hasActiveIntervention && simResult && (
              <motion.div
                initial={{ opacity: 0, y: -8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.2 }}
                className="glass-card shrink-0 space-y-2 rounded-2xl border border-violet-500/35 px-3 py-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-violet-300">
                    <Scissors className="h-3 w-3" /> Counterfactual Outcome
                  </div>
                  <div className="flex items-center gap-2 font-mono">
                    <span className="text-xs text-zinc-400 line-through">{basePct.toFixed(1)}%</span>
                    <ArrowRight className="h-3 w-3 text-zinc-500" />
                    <span
                      className={`text-sm font-extrabold ${
                        postPct <= targetRisk * 100
                          ? "text-emerald-400"
                          : postPct >= 50
                          ? "text-rose-400"
                          : "text-amber-300"
                      }`}
                    >
                      {postPct.toFixed(1)}%
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                        deltaPts < -1 ? "bg-emerald-500/20 text-emerald-300" : "bg-rose-500/20 text-rose-300"
                      }`}
                    >
                      {deltaPts >= 0 ? "+" : ""}
                      {deltaPts.toFixed(1)}pt
                    </span>
                    <button
                      onClick={() => {
                        setInterventions({});
                        setSelectedNodeId(null);
                      }}
                      title="Clear Intervention"
                      className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[10px] text-zinc-300 hover:text-white"
                    >
                      Clear
                    </button>
                  </div>
                </div>

                <div className="w-full rounded-xl border border-white/[0.08] bg-[#05060A] p-1.5">
                  <div className="mb-0.5 flex items-center justify-between gap-2 px-1">
                    <span className="truncate font-mono text-[9px] font-semibold uppercase tracking-wider text-zinc-400">
                      Risk Projection · CI [{(simResult.ci_low * 100).toFixed(0)}–{(simResult.ci_high * 100).toFixed(0)}%]
                    </span>
                    <span className="shrink-0 whitespace-nowrap font-mono text-[9px] text-zinc-500">
                      Unmitigated vs do(X)
                    </span>
                  </div>
                  <div className="h-[88px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={simResult.trajectory} margin={{ top: 4, right: 14, left: -24, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" vertical={false} />
                        <XAxis dataKey="label" tick={{ fill: "#71717a", fontSize: 9 }} interval={5} />
                        <YAxis domain={[0, 100]} tick={{ fill: "#71717a", fontSize: 9 }} unit="%" />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0B0D14",
                            border: "1px solid rgba(255,255,255,0.12)",
                            borderRadius: "8px",
                            fontSize: "11px",
                          }}
                        />
                        <Area
                          isAnimationActive={false}
                          type="monotone"
                          dataKey="ci_high"
                          stroke="none"
                          fill="#10b981"
                          fillOpacity={0.14}
                          name="CI High %"
                        />
                        <Area
                          isAnimationActive={false}
                          type="monotone"
                          dataKey="unmitigated_risk"
                          stroke="#f43f5e"
                          strokeDasharray="4 3"
                          fill="none"
                          strokeWidth={1.6}
                          name="Unmitigated %"
                        />
                        <Area
                          isAnimationActive={false}
                          type="monotone"
                          dataKey="counterfactual_risk"
                          stroke="#10b981"
                          fill="#10b981"
                          fillOpacity={0.2}
                          strokeWidth={2.2}
                          name="do(X) Risk %"
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {topAffectedDeltas.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {topAffectedDeltas.slice(0, 2).map((d) => (
                      <span
                        key={d.node_id}
                        className="rounded-md border border-emerald-500/25 bg-emerald-950/20 px-1.5 py-0.5 font-mono text-[10px] text-emerald-200"
                      >
                        {d.label}: {d.before.toFixed(1)} → {d.after.toFixed(1)} {d.unit}
                      </span>
                    ))}
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>

          <div className="flex-1 min-h-0">
          <TwinSidebar
            analysis={analysis}
            activeTab={sidebarTab}
            onChangeTab={(tab) => {
              setSidebarTab(tab);
              if (presenterActive) {
                presenterManualSyncRef.current = true;
                if (tab === "traps") onSyncPresenterStep?.(2);
                else if (tab === "fix") onSyncPresenterStep?.(4);
                else onSyncPresenterStep?.(0);
              }
            }}
            selectedNode={selectedNode}
            selectedEdge={selectedEdge}
            onSelectNode={(id) => {
              setSelectedNodeId(id);
              setSelectedEdge(null);
              setSidebarTab("inspect");
            }}
            interventions={interventions}
            onUpdateIntervention={(nodeId, val) =>
              setInterventions((prev) => ({ ...prev, [nodeId]: val }))
            }
            onClearNodeIntervention={(nodeId) =>
              setInterventions((prev) => {
                const copy = { ...prev };
                delete copy[nodeId];
                return copy;
              })
            }
            simResult={simResult}
            recResult={recResult}
            loadingRec={loadingRec}
            targetRisk={targetRisk}
            onChangeTargetRisk={setTargetRisk}
            lockedNodes={lockedNodes}
            onToggleLock={(id) => {
              const nextLocked = lockedNodes.includes(id)
                ? lockedNodes.filter((x) => x !== id)
                : [...lockedNodes, id];
              setLockedNodes(nextLocked);
              if (presenterActive && nextLocked.length > 0) {
                presenterManualSyncRef.current = true;
                onSyncPresenterStep?.(5);
              }
            }}
            onApplyPlan={handleApplyPlan}
            onHighlightPrunedPair={(pair) => {
              setGraphMode("traps");
              setHighlightedPair(pair);
            }}
          />
          </div>
        </div>
      </div>
    </div>
  );
};
