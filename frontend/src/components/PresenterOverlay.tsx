import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  Presentation,
  RotateCcw,
  X,
} from "lucide-react";
import type { FullAnalysisResponse, RecommendationResponse } from "../types/causal";

export interface PresenterStep {
  id: string;
  timeTag: string;
  title: string;
  talkingPoint: string;
  uiCue: string;
}

export function buildPresenterSteps(
  analysis: FullAnalysisResponse | null,
  recResult: RecommendationResponse | null
): PresenterStep[] {
  const sysName = analysis?.overview.name ?? "Active Digital Twin";
  const basePct = ((analysis?.overview.current_failure_prob ?? 0.95) * 100).toFixed(1);
  const nodeCount = analysis?.nodes.length ?? 9;
  const edgeCount = analysis?.causal_edges.length ?? 11;
  const prunedCount = analysis?.pruned_edges.length ?? 19;

  const traps = (analysis?.baseline_vs_causal ?? []).filter((b) => Boolean(b.trap_warning));
  const sortedByCorr = [...(analysis?.baseline_vs_causal ?? [])].sort(
    (a, b) => Math.abs(b.naive_corr) - Math.abs(a.naive_corr)
  );
  const topTrap = traps[0] ?? sortedByCorr[sortedByCorr.length - 1];
  const topTrapText = traps.length
    ? traps
        .slice(0, 2)
        .map((t) => `${t.label} (r=${t.naive_corr >= 0 ? "+" : ""}${t.naive_corr.toFixed(2)})`)
        .join(" and ")
    : topTrap
    ? `${topTrap.label} (r=${topTrap.naive_corr >= 0 ? "+" : ""}${topTrap.naive_corr.toFixed(2)})`
    : "correlated telemetry";

  const firstPruned = analysis?.pruned_edges?.[0];
  const prunedExample = firstPruned
    ? `${firstPruned.source} — ${firstPruned.target} (|r| ${Math.abs(firstPruned.raw_corr).toFixed(2)} → ${Math.abs(firstPruned.partial_corr).toFixed(2)} via ${firstPruned.conditioning_set.join(", ") || "conditioning"})`
    : `${prunedCount} non-causal shortcuts`;

  const recTrap = recResult?.ineffective_traps?.[0];
  const recTrapTitle = recTrap ? recTrap.label : topTrap?.label ?? "Correlated Trap";
  const recTrapDelta = recTrap ? `${recTrap.predicted_risk_change_pts >= 0 ? "+" : ""}${recTrap.predicted_risk_change_pts.toFixed(1)} pts` : "+0.0 pts";

  const plan = recResult?.primary_plan;
  const primaryLever = plan?.changes?.[0]?.label ?? "Primary Root Cause";
  const afterPct = plan ? (plan.post_failure_prob * 100).toFixed(1) : "15.0";
  const oracle = analysis?.overview.oracle_verification;
  const oraclePhrase = oracle
    ? oracle.cases_succeeded > 0
      ? `Independent true-simulator oracle verified ${oracle.cases_succeeded}/${oracle.cases_tested} incidents solved (${(oracle.oracle_mean_baseline_prob * 100).toFixed(1)}% → ${(oracle.oracle_mean_post_prob * 100).toFixed(1)}%).`
      : `Independent oracle measured ${(oracle.oracle_mean_baseline_prob * 100).toFixed(1)}% → ${(oracle.oracle_mean_post_prob * 100).toFixed(1)}% true mean risk across ${oracle.cases_tested} extreme regimes.`
    : `Estimated directly via Pearl Abduction → Graph Surgery → Prediction across ${analysis?.overview.rows.toLocaleString() ?? "all"} cycles.`;

  const altLever =
    recResult?.pareto_alternatives?.find((a) => a.changes.length === 1)?.changes?.[0]?.label ??
    analysis?.baseline_vs_causal?.find(
      (b) => b.is_causal_driver && b.actionable && b.label !== primaryLever
    )?.label ??
    "secondary causal lever";

  return [
    {
      id: "overview",
      timeTag: "0:00",
      title: `1. ${sysName} at ${basePct}% Failure Risk`,
      talkingPoint: `Currently viewing ${sysName} (${nodeCount} variables, ${edgeCount} causal links). Predictive ML flags a ${basePct}% failure risk, but cannot tell operators which knob actually prevents breakdown.`,
      uiCue: "Twin Workspace · Full Brightness Graph",
    },
    {
      id: "raw_corr",
      timeTag: "0:25",
      title: "2. What Normal ML Sees (Raw Correlation)",
      talkingPoint: `In Raw Correlation mode on ${sysName}, ${topTrapText} appear tightly linked to failure alongside real physical drivers—tricking correlation-only baselines.`,
      uiCue: "Mode: Raw Correlation",
    },
    {
      id: "causal_pruned",
      timeTag: "0:50",
      title: `3. True Causal Graph & ${prunedCount} Pruned Edges`,
      talkingPoint: `Conditioning via Fisher-Z and PCMCI pruned ${prunedCount} spurious shortcuts (e.g., ${prunedExample}) and isolated ${traps.length} actionable correlation trap(s).`,
      uiCue: `Mode: Causal Graph + Pruned edges (${prunedCount})`,
    },
    {
      id: "trap_test",
      timeTag: "1:15",
      title: `4. Trap Failure Proof (${recTrapTitle}: ${recTrapDelta})`,
      talkingPoint: recTrap
        ? `Testing do(${recTrapTitle} = ${recTrap.attempted_pct_change.toFixed(0)}%) severs its incoming edge under graph surgery, yet downstream failure stays near ${basePct}% (${recTrapDelta}).`
        : `Intervening on non-causal proxies leaves upstream root drivers untouched, so risk barely moves (${recTrapDelta}).`,
      uiCue: `Testing do(${recTrapTitle})`,
    },
    {
      id: "minimal_fix",
      timeTag: "1:40",
      title: `5. Minimal Fix (${basePct}% → ${afterPct}%) & 3D Explorer`,
      talkingPoint: `Bounded L1 search adjusts ${primaryLever} to bring risk from ${basePct}% down to ${afterPct}%, cascading live in 3D space. ${oraclePhrase}`,
      uiCue: `3D Explorer · do(${primaryLever})`,
    },
    {
      id: "lock_switch",
      timeTag: "2:15",
      title: `6. Constraint Lock & Pivot (${primaryLever} → ${altLever})`,
      talkingPoint: `If ${primaryLever} cannot be altered operationally, locking it causes CausalTwin to re-solve constrained graph surgery and pivot cleanly to ${altLever}.`,
      uiCue: `Locked ${primaryLever} · Solver Pivoted`,
    },
    {
      id: "whitebox",
      timeTag: "2:40",
      title: "7. Glass-Box Equations, Benchmarks & Audit",
      talkingPoint: `Inside How It Works (/how-it-works), judges can inspect all ${analysis?.structural_equations.length ?? ""} learned structural equations, 8-seed domain-tier ablations, ADF checks, and modeling disclosures.`,
      uiCue: "Route: /how-it-works",
    },
  ];
}

interface PresenterOverlayProps {
  active: boolean;
  stepIndex: number;
  analysis: FullAnalysisResponse | null;
  recResult?: RecommendationResponse | null;
  onSelectStep: (idx: number) => void;
  onClose: () => void;
}

export const PresenterOverlay: React.FC<PresenterOverlayProps> = ({
  active,
  stepIndex,
  analysis,
  recResult = null,
  onSelectStep,
  onClose,
}) => {
  const [autoPlay, setAutoPlay] = useState<boolean>(false);
  const steps = buildPresenterSteps(analysis, recResult);

  useEffect(() => {
    if (!active || !autoPlay) return;
    const id = window.setInterval(() => {
      onSelectStep(stepIndex >= steps.length - 1 ? 0 : stepIndex + 1);
    }, 10000);
    return () => window.clearInterval(id);
  }, [active, autoPlay, stepIndex, steps.length, onSelectStep]);

  if (!active) return null;

  const step = steps[stepIndex] || steps[0];

  return (
    <AnimatePresence>
      <div className="pointer-events-none fixed inset-x-0 bottom-4 z-50 flex justify-center px-4">
        <motion.div
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: 24 }}
          transition={{ duration: 0.25 }}
          className="pointer-events-auto w-[min(94vw,760px)] rounded-2xl border border-indigo-400/45 bg-[#090B14]/95 p-4 shadow-2xl shadow-indigo-950/70 backdrop-blur-xl"
        >
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="flex items-center gap-1 rounded-full bg-indigo-500/20 px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-indigo-300 ring-1 ring-indigo-400/40">
                <Presentation className="h-3 w-3" /> Presenter Mode · {step.timeTag}
              </span>
              <span className="font-mono text-[11px] text-emerald-300">{step.uiCue}</span>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                onClick={() => setAutoPlay((v) => !v)}
                className={`flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-semibold transition ${
                  autoPlay
                    ? "border-emerald-500/45 bg-emerald-500/15 text-emerald-300"
                    : "border-white/10 bg-white/[0.04] text-zinc-300 hover:text-white"
                }`}
              >
                {autoPlay ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                <span>{autoPlay ? "Auto 10s" : "Auto-Play"}</span>
              </button>
              <button
                onClick={() => {
                  setAutoPlay(false);
                  onSelectStep(0);
                }}
                title="Restart Pitch"
                className="rounded-lg border border-white/10 bg-white/[0.04] p-1 text-zinc-400 hover:text-white"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => {
                  setAutoPlay(false);
                  onClose();
                }}
                title="Exit Presenter Mode"
                className="rounded-lg border border-white/10 bg-white/[0.04] p-1 text-zinc-400 hover:text-rose-300"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="mb-3">
            <h4 className="font-display text-sm font-bold text-white">{step.title}</h4>
            <p className="mt-1 text-xs leading-relaxed text-zinc-300">{step.talkingPoint}</p>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-1">
              {steps.map((s, idx) => (
                <button
                  key={s.id}
                  onClick={() => onSelectStep(idx)}
                  title={s.title}
                  className={`h-2 rounded-full transition-all ${
                    idx === stepIndex
                      ? "w-7 bg-gradient-to-r from-indigo-400 to-emerald-400"
                      : "w-2.5 bg-zinc-700 hover:bg-zinc-500"
                  }`}
                />
              ))}
            </div>

            <div className="flex items-center gap-2">
              <button
                disabled={stepIndex === 0}
                onClick={() => onSelectStep(Math.max(0, stepIndex - 1))}
                className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-xs font-medium text-zinc-200 disabled:opacity-40 hover:border-indigo-400/40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                onClick={() =>
                  onSelectStep(stepIndex >= steps.length - 1 ? 0 : stepIndex + 1)
                }
                className="flex items-center gap-1 rounded-lg bg-gradient-to-r from-indigo-500 to-emerald-500 px-3 py-1 text-xs font-bold text-zinc-950 hover:brightness-110 transition"
              >
                <span>{stepIndex >= steps.length - 1 ? "Loop to Start" : "Next Step"}</span>
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </motion.div>
      </div>
    </AnimatePresence>
  );
};
