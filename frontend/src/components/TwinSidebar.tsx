import React from "react";
import {
  AlertOctagon,
  ArrowRight,
  CheckCircle2,
  Lock,
  Scissors,
  ShieldAlert,
  Sliders,
  Target,
  Unlock,
  Wand2,
} from "lucide-react";
import type {
  CausalEdge,
  FullAnalysisResponse,
  InterventionPlan,
  InterventionResponse,
  NodeMetadata,
  PrunedEdgeLog,
  RecommendationResponse,
} from "../types/causal";

export type SidebarTab = "inspect" | "fix" | "traps";

interface TwinSidebarProps {
  analysis: FullAnalysisResponse;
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

export const TwinSidebar: React.FC<TwinSidebarProps> = ({
  analysis,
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

  return (
    <aside
      data-tour="sidebar-tabs"
      className="glass-panel flex h-full min-h-[260px] flex-col overflow-hidden rounded-2xl border border-white/[0.08]"
    >
      <div className="grid grid-cols-3 gap-1 border-b border-white/[0.07] bg-[#080A12]/90 p-1.5">
        {(
          [
            ["inspect", "Inspect & Act"],
            ["fix", "Minimal Fix"],
            ["traps", `Pruned edges (${analysis.pruned_edges.length})`],
          ] as [SidebarTab, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            onClick={() => onChangeTab(id)}
            className={`rounded-lg py-1.5 text-xs font-semibold transition ${
              activeTab === id
                ? "bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-400/40"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {activeTab === "inspect" && (
          <>
            {selectedEdge ? (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="rounded bg-indigo-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-indigo-300">
                    CAUSAL LINK
                  </span>
                  <span className="font-mono text-xs text-emerald-300">
                    {(selectedEdge.confidence * 100).toFixed(0)}% conf
                  </span>
                </div>

                <div className="flex items-center gap-2 text-sm font-bold text-white">
                  <button
                    onClick={() => onSelectNode(selectedEdge.source)}
                    className="underline decoration-zinc-700 hover:text-indigo-300"
                  >
                    {getNodeLabel(selectedEdge.source)}
                  </button>
                  <ArrowRight className="h-4 w-4 shrink-0 text-indigo-400" />
                  <button
                    onClick={() => onSelectNode(selectedEdge.target)}
                    className="underline decoration-zinc-700 hover:text-indigo-300"
                  >
                    {getNodeLabel(selectedEdge.target)}
                  </button>
                </div>

                <p className="text-xs leading-relaxed text-zinc-300">{selectedEdge.explanation}</p>

                <div className="grid grid-cols-2 gap-2 font-mono text-xs">
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-2.5">
                    <div className="text-[10px] text-zinc-400">Std. Weight (β)</div>
                    <div className="mt-0.5 text-sm font-bold text-indigo-300">
                      {selectedEdge.weight >= 0 ? "+" : ""}
                      {selectedEdge.weight.toFixed(3)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-2.5">
                    <div className="text-[10px] text-zinc-400">Partial r / Raw r</div>
                    <div className="mt-0.5 text-sm font-bold text-white">
                      {selectedEdge.partial_corr.toFixed(2)} / {selectedEdge.raw_corr.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-2.5">
                    <div className="text-[10px] text-zinc-400">p-value</div>
                    <div className="mt-0.5 text-xs font-semibold text-emerald-300">
                      {selectedEdge.p_value.toExponential(2)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-white/[0.03] p-2.5">
                    <div className="text-[10px] text-zinc-400">90% CI</div>
                    <div className="mt-0.5 text-xs text-zinc-200">
                      [{selectedEdge.ci_low.toFixed(2)}, {selectedEdge.ci_high.toFixed(2)}]
                    </div>
                  </div>
                </div>
                <div className="text-[11px] text-zinc-400">
                  Discovery: <span className="text-zinc-200">{selectedEdge.method}</span>
                  {selectedEdge.granger_f ? ` · Granger F=${selectedEdge.granger_f.toFixed(1)}` : ""}
                </div>
              </div>
            ) : selectedNode ? (
              <div className="space-y-4">
                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <span className="rounded bg-white/[0.06] px-2 py-0.5 font-mono text-[10px] uppercase text-indigo-300">
                      {selectedNode.kind}
                    </span>
                    <span className="font-mono text-xs text-zinc-400">
                      Mean {selectedNode.baseline_mean.toFixed(1)} ± {selectedNode.baseline_std.toFixed(1)}
                    </span>
                  </div>
                  <h3 className="font-display text-base font-bold text-white">{selectedNode.label}</h3>
                  <p className="mt-1 text-xs leading-relaxed text-zinc-400">{selectedNode.description}</p>
                </div>

                {selectedNode.actionable ? (
                  (() => {
                    const obsVal = analysis.incident_state[selectedNode.id] ?? selectedNode.current_value;
                    const isActive = selectedNode.id in interventions;
                    const curVal = isActive ? interventions[selectedNode.id] : obsVal;
                    const step = Math.max(0.01, (selectedNode.max_val - selectedNode.min_val) / 100);

                    return (
                      <div
                        className={`rounded-xl border p-3 ${
                          isActive
                            ? "border-violet-500/50 bg-violet-950/20"
                            : "border-indigo-500/30 bg-white/[0.03]"
                        }`}
                      >
                        <div className="mb-2 flex items-center justify-between">
                          <span className="flex items-center gap-1.5 text-xs font-semibold text-white">
                            <Sliders className="h-3.5 w-3.5 text-violet-300" />
                            Intervene: <code className="text-violet-300">do({selectedNode.id})</code>
                          </span>
                          {isActive && (
                            <button
                              onClick={() => onClearNodeIntervention(selectedNode.id)}
                              className="font-mono text-[10px] text-zinc-400 hover:text-white"
                            >
                              reset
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
                          className={`w-full ${isActive ? "accent-violet-400" : "accent-indigo-400"}`}
                        />

                        <div className="mt-1.5 flex items-center justify-between font-mono text-xs">
                          <span className="text-zinc-400">
                            Observed: {obsVal.toFixed(2)} {selectedNode.unit}
                          </span>
                          <span className={isActive ? "font-bold text-violet-200" : "text-indigo-200"}>
                            {curVal.toFixed(2)} {selectedNode.unit}
                          </span>
                        </div>

                        {selectedNode.kind === "symptom" && (
                          <p className="mt-2 text-[11px] text-rose-300">
                            Correlation Trap: dragging this slider severs incoming links and proves it does not fix failure!
                          </p>
                        )}
                      </div>
                    );
                  })()
                ) : (
                  <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3 text-xs text-zinc-400">
                    This node is <strong className="text-zinc-200">not directly controllable</strong>.
                    {selectedNode.kind === "target"
                      ? " Click an upstream control node or click 'Find Minimal Fix' to reduce this risk."
                      : " Intervene on its upstream causes below to shift its state."}
                  </div>
                )}

                <div className="space-y-2.5">
                  <div>
                    <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                      Direct Causes ({incoming.length})
                    </div>
                    {incoming.length === 0 ? (
                      <span className="text-xs text-zinc-500">Root node (no causal parents)</span>
                    ) : (
                      <div className="flex flex-wrap gap-1.5">
                        {incoming.map((e) => (
                          <button
                            key={e.source}
                            onClick={() => onSelectNode(e.source)}
                            className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.03] px-2 py-1 text-[11px] text-zinc-200 hover:border-indigo-400/50 hover:text-indigo-200"
                          >
                            <span>{getNodeLabel(e.source)}</span>
                            <span className="font-mono text-[10px] text-indigo-400">
                              {e.weight >= 0 ? "+" : ""}
                              {e.weight.toFixed(2)}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <div>
                    <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                      Direct Effects ({outgoing.length})
                    </div>
                    {outgoing.length === 0 ? (
                      <span className="text-xs text-zinc-500">Terminal node</span>
                    ) : (
                      <div className="flex flex-wrap gap-1.5">
                        {outgoing.map((e) => (
                          <button
                            key={e.target}
                            onClick={() => onSelectNode(e.target)}
                            className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.03] px-2 py-1 text-[11px] text-zinc-200 hover:border-emerald-400/50 hover:text-emerald-200"
                          >
                            <span>{getNodeLabel(e.target)}</span>
                            <span className="font-mono text-[10px] text-emerald-400">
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
                  <div className="rounded-xl border border-white/10 bg-[#05060A] p-3">
                    <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-indigo-400">
                      <span>STRUCTURAL EQUATION</span>
                      <span className="text-emerald-300">R² = {eq.r2_score.toFixed(2)}</span>
                    </div>
                    <code className="block break-words font-mono text-[11px] leading-relaxed text-zinc-300">
                      {eq.formula_str}
                    </code>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-3.5">
                <div className="rounded-xl border border-indigo-500/30 bg-indigo-950/15 p-3">
                  <div className="font-mono text-[10px] font-bold uppercase tracking-wider text-indigo-300">
                    Full System View · Click Any Node in 2D or 3D
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-zinc-300">
                    All {analysis.nodes.length} variables and {analysis.causal_edges.length} discovered causal edges are shown at full brightness.
                    Select any node or edge to inspect equations and test <code className="text-violet-300">do(X)</code> surgery.
                  </p>
                </div>

                {topDrivers.length > 0 && (
                  <div>
                    <div className="mb-1.5 text-[11px] font-semibold text-zinc-300">
                      Actionable Root Levers (High Causal ATE)
                    </div>
                    <div className="space-y-1.5">
                      {topDrivers.slice(0, 4).map((d) => (
                        <button
                          key={d.feature}
                          onClick={() => onSelectNode(d.feature)}
                          className="flex w-full items-center justify-between rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2 text-left text-xs hover:border-indigo-400/50 transition"
                        >
                          <span className="font-medium text-white">{d.label}</span>
                          <span className="font-mono text-[11px] font-bold text-emerald-300">
                            ATE {d.causal_ate >= 0 ? "+" : ""}
                            {(d.causal_ate * 100).toFixed(1)}pt →
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {trapItems.length > 0 && (
                  <div className="rounded-xl border border-rose-500/30 bg-rose-950/15 p-3">
                    <div className="mb-1.5 flex items-center justify-between">
                      <span className="flex items-center gap-1.5 text-xs font-bold text-rose-300">
                        <AlertOctagon className="h-3.5 w-3.5" /> Correlation traps ({trapItems.length})
                      </span>
                      <button
                        onClick={() => onChangeTab("traps")}
                        className="text-[11px] text-rose-200 underline hover:text-white"
                      >
                        Inspect pruned edges →
                      </button>
                    </div>
                    <p className="text-[11px] leading-relaxed text-zinc-300">
                      {trapItems.map((t) => `${t.label} (r=${t.naive_corr.toFixed(2)})`).join(", ")} look predictive in naive ML, yet intervening on them produces ~0 causal impact.
                    </p>
                  </div>
                )}
              </div>
            )}
          </>
        )}

        {activeTab === "fix" && (
          <div className="space-y-3.5">
            <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 font-medium text-zinc-200">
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
                        className={`flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-medium transition ${
                          locked
                            ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-500/40"
                            : "bg-white/[0.06] text-zinc-300 hover:text-white"
                        }`}
                      >
                        {locked ? <Lock className="h-2.5 w-2.5" /> : <Unlock className="h-2.5 w-2.5" />}
                        {n.label}
                      </button>
                    );
                  })}
              </div>
            </div>

            {(loadingRec || !recResult) ? (
              <div className="rounded-xl border border-indigo-500/25 bg-indigo-950/15 p-4 text-center text-xs text-zinc-300">
                <div className="mx-auto mb-2 h-4 w-4 animate-spin rounded-full border-2 border-indigo-400 border-t-transparent" />
                Computing optimal L1 counterfactual intervention…
              </div>
            ) : (
              <>
                <div className="space-y-2.5 rounded-xl border border-emerald-500/35 bg-emerald-950/15 p-3">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1.5 text-xs font-bold text-emerald-300">
                      <Wand2 className="h-3.5 w-3.5" /> {recResult.primary_plan.plan_name}
                    </span>
                    <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] text-emerald-200">
                      {(recResult.primary_plan.post_failure_prob * 100).toFixed(1)}% Risk
                    </span>
                  </div>

                  <p className="text-xs leading-relaxed text-zinc-200">{recResult.headline}</p>

                  <button
                    onClick={() => onApplyPlan(recResult.primary_plan)}
                    className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-gradient-to-r from-indigo-500 to-emerald-500 py-2 text-xs font-bold text-zinc-950 hover:brightness-110 transition"
                  >
                    <Scissors className="h-3.5 w-3.5" /> Apply to Causal Graph
                  </button>

                  {recResult.oracle_verification && (
                    <div className="rounded-lg border border-emerald-500/30 bg-[#050A08] px-2.5 py-2 font-mono text-[10px] leading-relaxed text-emerald-200">
                      <div className="font-bold text-emerald-300">
                        TRUE SIMULATOR ORACLE VERIFIED
                      </div>
                      <div>
                        This case:{" "}
                        {((recResult.oracle_verification.single_case_baseline_prob ?? 0) * 100).toFixed(1)}% →{" "}
                        <strong className="text-emerald-300">
                          {((recResult.oracle_verification.single_case_post_prob ?? 0) * 100).toFixed(1)}%
                        </strong>
                        {typeof recResult.oracle_verification.cases_tested === "number" && (
                          <span>
                            {" "}· {recResult.oracle_verification.cases_succeeded}/
                            {recResult.oracle_verification.cases_tested} batch incidents solved
                          </span>
                        )}
                      </div>
                    </div>
                  )}
                </div>

                {recResult.pareto_alternatives.slice(0, 2).map((alt) => (
                  <div key={alt.plan_name} className="space-y-1.5 rounded-xl border border-white/10 bg-white/[0.02] p-3">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-white">{alt.plan_name}</span>
                      <span className="font-mono text-[11px] text-indigo-300">
                        → {(alt.post_failure_prob * 100).toFixed(1)}%
                      </span>
                    </div>
                    {alt.changes.map((c) => (
                      <div key={c.node_id} className="font-mono text-[11px] text-zinc-300">
                        {c.label}: {c.current_value.toFixed(1)} → {c.recommended_value.toFixed(1)} {c.unit}
                      </div>
                    ))}
                    <button onClick={() => onApplyPlan(alt)} className="mt-1 text-[11px] font-semibold text-indigo-300 hover:underline">
                      Simulate this alternative →
                    </button>
                  </div>
                ))}

                {recResult.ineffective_traps.length > 0 && (
                  <div className="space-y-1.5 rounded-xl border border-rose-500/30 bg-rose-950/15 p-3">
                    <div className="text-xs font-bold text-rose-300">Prove Why Traps Fail</div>
                    {recResult.ineffective_traps.slice(0, 2).map((t) => (
                      <div key={t.node_id} className="text-[11px] text-zinc-300">
                        <div className="flex justify-between font-mono">
                          <span className="text-rose-200">{t.label}</span>
                          <span>ΔRisk: {t.predicted_risk_change_pts.toFixed(1)}pt</span>
                        </div>
                        <button
                          onClick={() => {
                            const node = analysis.nodes.find((n) => n.id === t.node_id);
                            if (node) onUpdateIntervention(node.id, node.healthy_value);
                          }}
                          className="text-[10px] text-rose-300 underline hover:text-rose-200"
                        >
                          Click to test do({t.label} = {t.attempted_pct_change.toFixed(0)}%)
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
            <div className="rounded-xl border border-rose-500/35 bg-rose-950/20 p-3">
              <div className="mb-1 flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs font-bold text-rose-300">
                  <AlertOctagon className="h-3.5 w-3.5" /> Correlation traps ({trapItems.length})
                </span>
                <span className="font-mono text-[10px] text-rose-200">
                  {analysis.pruned_edges.length} pruned links total
                </span>
              </div>
              {trapItems.length > 0 ? (
                <p className="text-[11px] leading-relaxed text-zinc-300">
                  Only <strong>{trapItems.length}</strong> variable(s) act as deceptive correlation traps (
                  {trapItems.map((t) => `${t.label} r=${t.naive_corr.toFixed(2)}`).join(", ")}). Conditioning on shared causes removed{" "}
                  {analysis.pruned_edges.length} total non-causal correlations.
                </p>
              ) : (
                <p className="text-[11px] text-zinc-300">
                  0 deceptive high-correlation traps detected above threshold; {analysis.pruned_edges.length} indirect/confounded edges were still pruned.
                </p>
              )}
            </div>

            <div>
              <h4 className="mb-2 text-xs font-semibold text-white">
                Naive Correlation / ML vs. True Causal Effect (ATE)
              </h4>
              <div className="space-y-1.5">
                {analysis.baseline_vs_causal.map((item) => {
                  const isTrap = Boolean(item.trap_warning);
                  return (
                    <div
                      key={item.feature}
                      onClick={() => onSelectNode(item.feature)}
                      className={`cursor-pointer rounded-xl border p-2.5 text-xs transition ${
                        isTrap
                          ? "border-rose-500/35 bg-rose-950/15 hover:border-rose-400"
                          : "border-white/10 bg-white/[0.02] hover:border-indigo-400/50"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-1.5 font-medium text-white">
                          {isTrap ? (
                            <AlertOctagon className="h-3.5 w-3.5 text-rose-400" />
                          ) : item.is_causal_driver ? (
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                          ) : (
                            <span className="h-2 w-2 rounded-full bg-zinc-600" />
                          )}
                          <span>{item.label}</span>
                        </div>
                        <span className={`font-mono text-[11px] font-bold ${item.is_causal_driver ? "text-emerald-300" : "text-zinc-500"}`}>
                          ATE {item.causal_ate >= 0 ? "+" : ""}
                          {(item.causal_ate * 100).toFixed(1)}pt
                        </span>
                      </div>
                      <div className="mt-1 flex justify-between font-mono text-[10px] text-zinc-400">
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
                <h4 className="text-xs font-semibold text-white">
                  Pruned Spurious Links (Click to Highlight)
                </h4>
              </div>
              <div className="space-y-1.5">
                {analysis.pruned_edges.slice(0, 10).map((p: PrunedEdgeLog, i: number) => (
                  <button
                    key={`${p.source}-${p.target}-${i}`}
                    onClick={() => onHighlightPrunedPair([p.source, p.target])}
                    className="w-full rounded-xl border border-white/10 bg-white/[0.02] p-2.5 text-left hover:border-rose-500/45 transition"
                  >
                    <div className="flex items-center justify-between font-mono text-[11px] font-semibold text-zinc-200">
                      <span>
                        {p.source} — {p.target}
                      </span>
                      <span className="text-rose-300">
                        |r| {Math.abs(p.raw_corr).toFixed(2)} → {Math.abs(p.partial_corr).toFixed(2)}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] leading-snug text-zinc-400">{p.reason}</p>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
