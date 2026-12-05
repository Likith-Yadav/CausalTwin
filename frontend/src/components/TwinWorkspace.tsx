import React, { useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  AlertTriangle,
  ArrowRight,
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
import { useTheme } from "../theme/ThemeContext";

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

  const { isLight } = useTheme();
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
    <div className="flex flex-col gap-2.5 xl:h-[calc(100vh-72px)] xl:min-h-[580px]">
      {/* Non-Spoiler 3-Act Diagnostic Header Strip (Rounded Bento Banner + Pill Controls) */}
      <div
        data-tour="risk-banner"
        className="glass-card flex shrink-0 flex-wrap items-center justify-between gap-3 rounded-[20px] px-4 py-2"
      >
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-3 font-mono">
            <div>
              <div className="font-sans text-xs font-medium text-[#94A3B8]">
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
                <ArrowRight className="h-4 w-4 text-[#94A3B8]" />
                <div>
                  <div className="font-sans text-xs font-medium text-[#94A3B8]">
                    {isTrapAttempt ? "After Trap do(X)" : "After do(X) Surgery"}
                  </div>
                  <div className="flex flex-wrap items-baseline gap-2">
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
                      className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${
                        isTrapAttempt
                          ? "bg-rose-500/20 text-rose-300"
                          : "bg-emerald-500/20 text-emerald-300"
                      }`}
                    >
                      {deltaPts >= 0 ? "+" : ""}
                      {deltaPts.toFixed(1)} pts {isTrapAttempt ? "· Trap!" : ""}
                    </span>
                    {appliedLabels && (
                      <span className="hidden md:inline font-sans text-xs text-[#CBD5E1]">
                        via {appliedLabels}
                      </span>
                    )}
                    {simResult?.oracle_post_failure_prob != null && (
                      <span
                        className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                          simResult.oracle_post_failure_prob <= targetRisk + 0.05
                            ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                            : "border-amber-500/45 bg-amber-500/15 text-amber-200"
                        }`}
                      >
                        Oracle: {(simResult.oracle_post_failure_prob * 100).toFixed(1)}%
                      </span>
                    )}
                  </div>
                </div>
              </>
            )}
          </div>

          {!hasActiveIntervention ? (
            <div className="hidden lg:flex items-center gap-1 rounded-full border border-[#262928] bg-[#0E100F] p-1 text-xs">
              <button
                onClick={() => {
                  setGraphMode("traps");
                  setSidebarTab("traps");
                }}
                className={`rounded-full px-3 py-1 font-semibold transition ${
                  graphMode === "traps" || sidebarTab === "traps"
                    ? "bg-rose-500/20 text-rose-300"
                    : "text-[#CBD5E1] hover:text-rose-300"
                }`}
              >
                1 · Spot Traps ({trapCount})
              </button>
              <span className="text-[#94A3B8]">→</span>
              <button
                onClick={() => {
                  setGraphMode("causal");
                  setSidebarTab("inspect");
                }}
                className={`rounded-full px-3 py-1 font-semibold transition ${
                  graphMode === "causal" && sidebarTab === "inspect"
                    ? "bg-indigo-500/20 text-indigo-300"
                    : "text-[#CBD5E1] hover:text-indigo-300"
                }`}
              >
                2 · Trace Causes
              </button>
              <span className="text-[#94A3B8]">→</span>
              <button
                onClick={handleFindOptimalFix}
                className="rounded-full px-3 py-1 font-semibold text-emerald-300 hover:bg-emerald-500/15 transition"
              >
                3 · Apply Fix (≤ <span className="font-mono">{(targetRisk * 100).toFixed(0)}%</span>)
              </button>
              {oracleOverview && oracleOverview.cases_succeeded === 0 && (
                <span className="hidden lg:inline-flex items-center gap-1 rounded-full border border-amber-500/45 bg-[#1A160D] px-2.5 py-0.5 font-mono text-[11px] text-amber-200">
                  <AlertTriangle className="h-3 w-3 text-amber-400" />
                  Partial Saturation Limit ({(oracleOverview.oracle_mean_baseline_prob * 100).toFixed(0)}% → {(oracleOverview.oracle_mean_post_prob * 100).toFixed(0)}%)
                </span>
              )}
            </div>
          ) : (
            isFixVerified &&
            oracleOverview && (
              <div
                className={`hidden lg:flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs ${
                  oracleOverview.cases_succeeded > 0
                    ? "border-emerald-500/35 bg-[#0B2219] text-emerald-300"
                    : "border-amber-500/45 bg-[#1A160D] text-amber-200"
                }`}
              >
                {oracleOverview.cases_succeeded > 0 ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                )}
                <span className="font-mono">
                  {oracleOverview.cases_succeeded > 0
                    ? `True Simulator Oracle: ${oracleOverview.cases_succeeded}/${oracleOverview.cases_tested} solved`
                    : `Partial Saturation Limit: ${(oracleOverview.oracle_mean_baseline_prob * 100).toFixed(0)}% → ${(oracleOverview.oracle_mean_post_prob * 100).toFixed(0)}% (${oracleOverview.oracle_mean_trap_delta_pts.toFixed(1)}pt trap)`}
                </span>
              </div>
            )
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {loadingSim && hasActiveIntervention && (
            <span className="font-mono text-xs text-indigo-300 animate-pulse">
              Simulating…
            </span>
          )}

          {!hasActiveIntervention ? (
            <button
              onClick={handleFindOptimalFix}
              disabled={applyingFix}
              className="flex items-center gap-1.5 rounded-full bg-emerald-500 px-4 py-1.5 text-xs font-bold text-[#0B0C0B] shadow-md hover:bg-emerald-400 disabled:opacity-75 transition"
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
              className="flex items-center gap-1.5 rounded-full border border-[#353937] bg-[#1A1D1B] px-3.5 py-1.5 text-xs font-semibold text-[#F4F4F0] hover:border-[#4B5563]"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Clear Surgery
            </button>
          )}
        </div>
      </div>

      <div className="grid flex-1 min-h-0 grid-cols-1 gap-3 xl:grid-cols-12">
        {/* Left: Full-Height 2D Map / 3D Depth Causal Graph */}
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
              onResetInterventions={() => {
                setInterventions({});
                setSelectedNodeId(null);
              }}
              isSimulation={analysis.overview.kind === "simulation"}
              isStreaming={isStreaming}
              onToggleStream={onToggleStream}
              onTriggerShock={onTriggerShock}
              riskPct={basePct}
              postRiskPct={postPct}
              onApplyMinimalFix={handleFindOptimalFix}
              rootCauseAttribution={analysis.root_cause_attribution}
              structuralHealth={analysis.structural_health}
            />
          </div>
        </div>

        {/* Right: Counterfactual Outcome Chart + Mode-Reactive Sidebar */}
        <div className="flex h-full min-h-0 flex-col gap-2.5 xl:col-span-4">
          <AnimatePresence>
            {hasActiveIntervention && simResult && (
              <motion.div
                initial={{ opacity: 0, y: -8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.2 }}
                className="glass-card shrink-0 space-y-2 rounded-[20px] border border-[#353937] px-3.5 py-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-[#F4F4F0]">
                    <Scissors className="h-3.5 w-3.5 text-indigo-400" /> Counterfactual Outcome
                  </div>
                  <div className="flex items-center gap-2 font-mono">
                    <span className="text-xs text-[#94A3B8] line-through">{basePct.toFixed(1)}%</span>
                    <ArrowRight className="h-3 w-3 text-[#94A3B8]" />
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
                      className={`rounded px-1.5 py-0.5 text-xs font-bold ${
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
                        className="rounded-full border border-[#262928] bg-[#0E100F] px-2.5 py-0.5 font-sans text-xs text-[#CBD5E1] hover:text-[#F4F4F0]"
                      >
                        Clear
                      </button>
                  </div>
                </div>

                <div className="arch-well w-full rounded-md p-2">
                  <div className="mb-1 flex items-center justify-between gap-2 px-1">
                    <span className="truncate font-mono text-[11px] font-semibold text-[#CBD5E1]">
                      Risk Projection · CI [{(simResult.ci_low * 100).toFixed(0)}–{(simResult.ci_high * 100).toFixed(0)}%]
                    </span>
                    <span className="shrink-0 whitespace-nowrap text-xs text-[#94A3B8]">
                      Slate = Unmitigated
                    </span>
                  </div>
                  <div className="h-[88px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={simResult.trajectory} margin={{ top: 4, right: 14, left: -24, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke={isLight ? "#E2E8F0" : "#262928"} vertical={false} />
                        <XAxis dataKey="label" tick={{ fill: isLight ? "#64748B" : "#94A3B8", fontSize: 10 }} interval={5} />
                        <YAxis domain={[0, 100]} tick={{ fill: isLight ? "#64748B" : "#94A3B8", fontSize: 10 }} unit="%" />
                        <Tooltip
                          contentStyle={
                            isLight
                              ? {
                                  backgroundColor: "#FFFFFF",
                                  border: "1px solid #CBD5E1",
                                  borderRadius: "6px",
                                  fontSize: "12px",
                                  color: "#0F172A",
                                }
                              : {
                                  backgroundColor: "#131514",
                                  border: "1px solid #353937",
                                  borderRadius: "6px",
                                  fontSize: "12px",
                                  color: "#F4F4F0",
                                }
                          }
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
                          stroke="#94a3b8"
                          strokeDasharray="4 3"
                          fill="none"
                          strokeWidth={1.6}
                          name="Unmitigated %"
                        />
                        <Area
                          isAnimationActive={false}
                          type="monotone"
                          dataKey="counterfactual_risk"
                          stroke="#34d399"
                          fill="#10b981"
                          fillOpacity={0.22}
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
                        className="rounded-full border border-emerald-500/35 bg-[#0B2219] px-2.5 py-0.5 font-mono text-xs text-emerald-300"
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
            graphMode={graphMode}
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
