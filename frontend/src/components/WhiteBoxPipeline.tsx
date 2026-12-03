import React, { useState } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  Award,
  CheckCircle2,
  ChevronRight,
  Code2,
  Cpu,
  ShieldCheck,
  Sigma,
  Sparkles,
} from "lucide-react";
import type { BenchmarkResponse, FullAnalysisResponse } from "../types/causal";

interface WhiteBoxPipelineProps {
  analysis: FullAnalysisResponse;
  benchmarks?: BenchmarkResponse | null;
}

type DetailTab = "equations" | "benchmarks" | "audit";

export const WhiteBoxPipeline: React.FC<WhiteBoxPipelineProps> = ({
  analysis,
  benchmarks,
}) => {
  const [activeStage, setActiveStage] = useState<number>(1);
  const [showMath, setShowMath] = useState<boolean>(false);
  const [detailTab, setDetailTab] = useState<DetailTab>("equations");

  const { overview, pipeline_trace, structural_equations } = analysis;
  const currentStep =
    pipeline_trace.find((s) => s.step_number === activeStage) || pipeline_trace[0];
  const nodeLabelMap = new Map(analysis.nodes.map((n) => [n.id, n.label]));
  const getLabel = (id: string) => nodeLabelMap.get(id) || id;

  const shortStageNames: Record<number, string> = {
    1: "Event Align",
    2: "Stationarity",
    3: "ML Baseline",
    4: "Causal Prune",
    5: "Learn Twin",
    6: "Minimal Fix",
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      className="space-y-5"
    >
      {/* Calm Visual Header & 4 Clean KPI Cards */}
      <div className="glass-card rounded-2xl p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl">
            <div className="mb-1 flex items-center gap-2 font-mono text-[11px] font-bold uppercase tracking-wider text-indigo-300">
              <Cpu className="h-3.5 w-3.5" /> Transparent Glass-Box Architecture
            </div>
            <h2 className="font-display text-xl font-extrabold text-white">
              How CausalTwin Analyzes {overview.name}
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-zinc-400">
              Instead of guessing from raw correlations, CausalTwin executes six clear stages—from event alignment
              through counterfactual surgery. Click any stage below to see what it did in plain English.
            </p>
          </div>

          {overview.oracle_verification && (
            <div className="rounded-xl border border-emerald-500/35 bg-emerald-950/20 px-3.5 py-2 text-xs">
              <div className="flex items-center gap-1.5 font-semibold text-emerald-300">
                <ShieldCheck className="h-4 w-4" />
                {overview.oracle_verification.cases_succeeded > 0
                  ? `True Simulator Oracle: ${overview.oracle_verification.cases_succeeded}/${overview.oracle_verification.cases_tested} incidents solved`
                  : `True Simulator Oracle: Mean Risk ${(overview.oracle_verification.oracle_mean_baseline_prob * 100).toFixed(0)}% → ${(overview.oracle_verification.oracle_mean_post_prob * 100).toFixed(0)}%`}
              </div>
              <div className="mt-0.5 font-mono text-[10.5px] text-emerald-200/80">
                Correlated trap intervention change: {overview.oracle_verification.oracle_mean_trap_delta_pts.toFixed(1)} pts
              </div>
            </div>
          )}
        </div>

        <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-white/10 bg-[#070911] p-3.5">
            <div className="text-[11px] font-medium text-zinc-400">Data &amp; Imputation</div>
            <div className="mt-1 font-mono text-lg font-extrabold text-white">
              {overview.rows.toLocaleString()} rows
            </div>
            <div className="mt-0.5 text-[11px] text-zinc-500">
              {overview.event_count} events · {overview.missing_cells} missing
            </div>
          </div>

          <div className="rounded-xl border border-white/10 bg-[#070911] p-3.5">
            <div className="text-[11px] font-medium text-zinc-400">Standard ML Baseline</div>
            <div className="mt-1 font-mono text-lg font-extrabold text-amber-300">
              AUC {(overview.ml_baseline_metrics.roc_auc ?? 0).toFixed(3)}
            </div>
            <div className="mt-0.5 text-[11px] text-zinc-500">
              High accuracy, yet fooled by traps
            </div>
          </div>

          <div className="rounded-xl border border-white/10 bg-[#070911] p-3.5">
            <div className="text-[11px] font-medium text-zinc-400">Causal Graph Pruning</div>
            <div className="mt-1 font-mono text-lg font-extrabold text-indigo-300">
              {analysis.causal_edges.length} kept · {analysis.pruned_edges.length} pruned
            </div>
            <div className="mt-0.5 text-[11px] text-zinc-500">
              Removed indirect &amp; confounded links
            </div>
          </div>

          <div className="rounded-xl border border-white/10 bg-[#070911] p-3.5">
            <div className="text-[11px] font-medium text-zinc-400">
              {overview.ground_truth_eval ? "Single-Run vs. Truth" : "Learned Twin Nodes"}
            </div>
            <div className="mt-1 font-mono text-lg font-extrabold text-emerald-300">
              {overview.ground_truth_eval
                ? `F1 ${(overview.ground_truth_eval.f1 * 100).toFixed(1)}%`
                : `${structural_equations.length} equations`}
            </div>
            <div className="mt-0.5 text-[11px] text-zinc-500">
              {overview.ground_truth_eval
                ? `Prec ${(overview.ground_truth_eval.precision * 100).toFixed(0)}% · Rec ${(overview.ground_truth_eval.recall * 100).toFixed(0)}%`
                : "Fitted structural mechanisms"}
            </div>
          </div>
        </div>
      </div>

      {/* Horizontal 6-Step Journey + Single Calm Focal Inspector */}
      <div className="glass-card space-y-4 rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-display text-sm font-bold text-white">
            Interactive 6-Stage Walkthrough
          </h3>
          <button
            onClick={() => setShowMath((v) => !v)}
            className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-mono text-[11px] transition ${
              showMath
                ? "border-indigo-400/50 bg-indigo-500/20 text-indigo-200"
                : "border-white/10 bg-white/[0.03] text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Sigma className="h-3.5 w-3.5" />
            <span>{showMath ? "Hide Math Formula" : "Show Math Formula"}</span>
          </button>
        </div>

        {/* Stepper Pills */}
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
          {pipeline_trace.map((step) => {
            const active = activeStage === step.step_number;
            return (
              <button
                key={step.id}
                onClick={() => setActiveStage(step.step_number)}
                className={`group flex items-center justify-between rounded-xl border px-3 py-2.5 text-left transition ${
                  active
                    ? "border-indigo-400/60 bg-gradient-to-br from-indigo-500/20 to-emerald-500/10 shadow-lg shadow-indigo-950/50"
                    : "border-white/10 bg-[#070911] hover:border-white/25"
                }`}
              >
                <div>
                  <div
                    className={`font-mono text-[10px] font-bold ${
                      active ? "text-emerald-300" : "text-zinc-500"
                    }`}
                  >
                    STEP 0{step.step_number}
                  </div>
                  <div className={`text-xs font-semibold ${active ? "text-white" : "text-zinc-300"}`}>
                    {shortStageNames[step.step_number] || step.title}
                  </div>
                </div>
                <ChevronRight
                  className={`h-4 w-4 transition ${
                    active ? "text-indigo-300 translate-x-0.5" : "text-zinc-600"
                  }`}
                />
              </button>
            );
          })}
        </div>

        {/* Focused Stage Card */}
        {currentStep && (
          <motion.div
            key={currentStep.id}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2 }}
            className="rounded-2xl border border-indigo-500/25 bg-[#070911]/90 p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-indigo-500/20 font-mono text-xs font-bold text-indigo-300 ring-1 ring-indigo-400/40">
                  0{currentStep.step_number}
                </span>
                <h4 className="font-display text-base font-bold text-white">
                  {currentStep.title}
                </h4>
              </div>
              <span className="flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                <CheckCircle2 className="h-3 w-3" /> Executed Live
              </span>
            </div>

            <p className="mt-3 text-sm leading-relaxed text-zinc-200">
              {currentStep.plain_summary}
            </p>

            {currentStep.highlights.length > 0 && (
              <div className="mt-4 grid grid-cols-1 gap-2 md:grid-cols-2">
                {currentStep.highlights.slice(0, 4).map((h, i) => (
                  <div
                    key={i}
                    className="flex items-start gap-2 rounded-xl border border-white/[0.07] bg-white/[0.02] px-3 py-2 text-xs text-zinc-300"
                  >
                    <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-400" />
                    <span className="leading-relaxed">{h}</span>
                  </div>
                ))}
              </div>
            )}

            {showMath && (
              <div className="mt-4 rounded-xl border border-indigo-500/30 bg-[#05060A] p-3">
                <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-indigo-400">
                  <Sigma className="h-3 w-3" /> Underlying Mathematical Rule
                </div>
                <code className="block break-words font-mono text-xs text-indigo-100">
                  {currentStep.math_detail}
                </code>
              </div>
            )}
          </motion.div>
        )}
      </div>

      {/* Clean Tabbed Deep Dive: Visual Equations vs Benchmarks vs Data Audit */}
      <div className="glass-card rounded-2xl p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-3">
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ["equations", "Learned Node Rules", Code2],
                ["benchmarks", "Benchmarks & Modeling Limits", Award],
                ["audit", "Sensor Stationarity Audit", Activity],
              ] as [DetailTab, string, any][]
            ).map(([id, label, Icon]) => {
              const active = detailTab === id;
              return (
                <button
                  key={id}
                  onClick={() => setDetailTab(id)}
                  className={`flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                    active
                      ? "bg-indigo-500/20 text-indigo-200 ring-1 ring-indigo-400/45"
                      : "bg-white/[0.03] text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>
          <span className="font-mono text-[11px] text-zinc-500">
            {structural_equations.length} nodes modeled
          </span>
        </div>

        {/* Sub-Tab 1: Visual Structural Rules */}
        {detailTab === "equations" && (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {structural_equations.map((eq) => {
              const r2Pct = Math.max(0, Math.min(100, Math.round((eq.nonlinear_r2 ?? eq.r2_score) * 100)));
              return (
                <div
                  key={eq.node}
                  className="rounded-xl border border-white/10 bg-[#070911] p-4"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      {eq.parents.length > 0 ? (
                        <>
                          <span className="text-zinc-400">Driven by</span>
                          {eq.parents.map((p) => (
                            <span
                              key={p}
                              className="rounded-md bg-indigo-500/15 px-2 py-0.5 font-medium text-indigo-200"
                            >
                              {getLabel(p)}
                            </span>
                          ))}
                          <ArrowRight className="h-3.5 w-3.5 text-zinc-500" />
                        </>
                      ) : (
                        <span className="text-zinc-500">Root node →</span>
                      )}
                      <span className="font-bold text-white">{getLabel(eq.node)}</span>
                    </div>

                    <span className="shrink-0 rounded-md bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] font-bold text-emerald-300">
                      {r2Pct}% fit
                    </span>
                  </div>

                  {/* Clean Fidelity Bar */}
                  <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-emerald-400"
                      style={{ width: `${r2Pct}%` }}
                    />
                  </div>

                  {showMath && (
                    <div className="mt-2.5 rounded-lg bg-[#05060A] px-2.5 py-1.5 font-mono text-[10.5px] text-zinc-300">
                      {eq.formula_str}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {/* Sub-Tab 2: Multi-Seed Benchmarks & Honest Disclosures */}
        {detailTab === "benchmarks" && (
          <div className="space-y-4">
            {benchmarks && Object.keys(benchmarks.scenarios).length > 0 && (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                {Object.entries(benchmarks.scenarios).map(([sid, sc]) => {
                  const withPct = Math.round(sc.with_tiers.f1_mean * 100);
                  const offPct = Math.round(sc.without_tiers.f1_mean * 100);
                  return (
                    <div key={sid} className="rounded-xl border border-white/10 bg-[#070911] p-4 text-xs">
                      <div className="font-display font-bold text-white">{sc.name}</div>
                      <div className="mt-1 font-mono text-[10px] text-zinc-400">
                        8 seeds mean ± std
                      </div>

                      <div className="mt-3 space-y-2 font-mono text-[11px]">
                        <div>
                          <div className="flex justify-between text-emerald-300">
                            <span>With Engineering Tiers</span>
                            <span>
                              {sc.with_tiers.f1_mean.toFixed(2)} ± {sc.with_tiers.f1_std.toFixed(2)}
                            </span>
                          </div>
                          <div className="mt-1 h-1.5 rounded-full bg-white/[0.07]">
                            <div
                              className="h-full rounded-full bg-emerald-400"
                              style={{ width: `${withPct}%` }}
                            />
                          </div>
                        </div>

                        <div>
                          <div className="flex justify-between text-amber-300">
                            <span>Statistical Only (Tiers OFF)</span>
                            <span>
                              {sc.without_tiers.f1_mean.toFixed(2)} ± {sc.without_tiers.f1_std.toFixed(2)}
                            </span>
                          </div>
                          <div className="mt-1 h-1.5 rounded-full bg-white/[0.07]">
                            <div
                              className="h-full rounded-full bg-amber-400"
                              style={{ width: `${offPct}%` }}
                            />
                          </div>
                        </div>
                      </div>

                      <div className="mt-3 border-t border-white/[0.08] pt-2.5 text-[11px] text-indigo-200">
                        {sc.oracle_validation.cases_succeeded > 0
                          ? `Oracle solved ${sc.oracle_validation.cases_succeeded}/${sc.oracle_validation.cases_tested} failing cases (${(sc.oracle_validation.oracle_mean_baseline_prob * 100).toFixed(0)}% → ${(sc.oracle_validation.oracle_mean_post_prob * 100).toFixed(0)}%)`
                          : `Oracle mean drop: ${(sc.oracle_validation.oracle_mean_baseline_prob * 100).toFixed(0)}% → ${(sc.oracle_validation.oracle_mean_post_prob * 100).toFixed(0)}%`}
                        {" · "}Trap effect: {sc.oracle_validation.oracle_mean_trap_delta_pts.toFixed(1)}pt
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 text-xs">
              <div className="rounded-xl border border-indigo-500/25 bg-indigo-950/15 p-3.5">
                <div className="font-semibold text-indigo-200">Why Engineering Tiers Are Disclosed</div>
                <p className="mt-1 leading-relaxed text-zinc-300">
                  We constrain edge orientation using coarse physical orderings (ambient/events → control levers → sensors → symptoms). Unchecking tiers drops F1 noticeably, so both scores are reported transparently above.
                </p>
              </div>
              <div className="rounded-xl border border-amber-500/25 bg-amber-950/15 p-3.5">
                <div className="font-semibold text-amber-200">Illustrative Horizon &amp; Benchmark Data</div>
                <p className="mt-1 leading-relaxed text-zinc-300">
                  The <code className="text-amber-200">t+0..t+24</code> counterfactual risk chart uses a smooth illustrative exponential relaxation toward the SCM equilibrium, not learned temporal ODEs. UCI AI4I 2020 is labeled strictly as a public synthetic benchmark dataset.
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Sub-Tab 3: Clean ADF Audit Table */}
        {detailTab === "audit" && (
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3 font-mono text-xs">
            {Object.entries(overview.stationarity).map(([col, st]) => (
              <div
                key={col}
                className="flex items-center justify-between rounded-xl border border-white/10 bg-[#070911] px-3.5 py-2.5"
              >
                <div>
                  <div className="font-semibold text-white">{getLabel(col)}</div>
                  <div className="text-[10px] text-zinc-500">ADF p = {st.p_value}</div>
                </div>
                <span
                  className={`rounded-md px-2 py-0.5 text-[10px] font-bold ${
                    st.is_stationary
                      ? "bg-emerald-500/15 text-emerald-300"
                      : "bg-amber-500/15 text-amber-300"
                  }`}
                >
                  {st.is_stationary ? "STATIONARY" : "TREND"}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </motion.div>
  );
};
