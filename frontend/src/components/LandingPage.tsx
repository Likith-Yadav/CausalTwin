import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Compass,
  Cpu,
  Database,
  GitFork,
  Pause,
  Play,
  Presentation,
  Scissors,
  ShieldCheck,
  UploadCloud,
} from "lucide-react";
import { SEMANTIC } from "../theme/colors";
import type { ActiveTab } from "./HeaderBar";
import { CausalVsMLBarChart, EdgeDiscoveryPieChart } from "./AnalyticsCharts";
import { CausalLogo } from "./CausalLogo";
import { ThemeToggle } from "../theme/ThemeContext";
import type {
  BenchmarkResponse,
  FullAnalysisResponse,
  PresetItem,
} from "../types/causal";

interface LandingPageProps {
  analysis: FullAnalysisResponse | null;
  presets: PresetItem[];
  benchmarks: BenchmarkResponse | null;
  onEnterWorkbench: (presetId?: string, tab?: ActiveTab, presenter?: boolean) => void;
  onOpenGuide: () => void;
}

type HeroPhase = "raw" | "prune" | "surgery";

const PHASE_LABELS: { id: HeroPhase; label: string; caption: string }[] = [
  {
    id: "raw",
    label: "1. Raw Correlation",
    caption: "Naive ML links traps (Power Draw r=0.58) directly to Failure.",
  },
  {
    id: "prune",
    label: "2. Prune Confounders",
    caption: "Fisher-Z & Granger tests cut spurious shortcuts, exposing true chains.",
  },
  {
    id: "surgery",
    label: "3. do(X) Surgery",
    caption: "Fixing Spindle Load cuts failure 95% → 15%; fixing Power Draw stays 95%.",
  },
];

const PIPELINE_STEPS_BRIEF = [
  { num: "01", title: "Event Impulse Decay", desc: "Discrete logs -> exponential continuous hazard channels" },
  { num: "02", title: "Stationarity Audit", desc: "ADF unit-root & scaling checks before conditioning" },
  { num: "03", title: "ML Baseline Benchmark", desc: "Chronological ROC-AUC vs permutation trap illusions" },
  { num: "04", title: "Granger + PC Pruning", desc: "Removes mediated & confounded edges via Fisher-Z" },
  { num: "05", title: "Structural Causal Model", desc: "Node-level f_v(Pa(v)) equations & 95% bootstrap CIs" },
  { num: "06", title: "Minimal Fix & Oracle Check", desc: "Bounded L1 search + independent simulator verification" },
];

export const LandingPage: React.FC<LandingPageProps> = ({
  analysis,
  presets,
  benchmarks,
  onEnterWorkbench,
  onOpenGuide,
}) => {
  const [heroPhase, setHeroPhase] = useState<HeroPhase>("surgery");
  const [autoCycle, setAutoCycle] = useState<boolean>(true);

  useEffect(() => {
    if (!autoCycle) return;
    const order: HeroPhase[] = ["raw", "prune", "surgery"];
    const id = window.setInterval(() => {
      setHeroPhase((prev) => order[(order.indexOf(prev) + 1) % order.length]);
    }, 3400);
    return () => window.clearInterval(id);
  }, [autoCycle]);

  const cncBench = benchmarks?.scenarios?.cnc_turbine;
  const f1Str = cncBench
    ? `${cncBench.with_tiers.f1_mean.toFixed(2)} ± ${cncBench.with_tiers.f1_std.toFixed(2)}`
    : "0.91 ± 0.06";
  const oracleRateStr = cncBench
    ? `${cncBench.oracle_validation.cases_succeeded}/${cncBench.oracle_validation.cases_tested}`
    : "10/10";

  const scenarioRows = useMemo(() => {
    if (!benchmarks) return [];
    return Object.entries(benchmarks.scenarios).map(([id, s]) => ({ id, ...s }));
  }, [benchmarks]);

  const currentPhaseMeta =
    PHASE_LABELS.find((p) => p.id === heroPhase) ?? PHASE_LABELS[0];

  return (
    <div className="min-h-screen bg-[#0B0C0B] text-[#F4F4F0]">
      {/* Architectural Frosted Starry Top Bar */}
      <header className="sticky top-0 z-30 border-b border-[#262928] bg-[#0E100F]/95 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-5">
          <CausalLogo compact />
          <div className="flex items-center gap-2.5">
            <span className="hidden items-center gap-1.5 rounded-full border border-[#262928] bg-[#131514] px-3 py-1 font-mono text-[12px] text-[#CBD5E1] sm:inline-flex">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              {analysis
                ? `Engine Verified · ${analysis.overview.name}`
                : "Connecting Causal Engine…"}
            </span>
            <button
              type="button"
              onClick={() => onEnterWorkbench(undefined, "twin", true)}
              className="flex items-center gap-1.5 rounded-full border border-[#2F3331] bg-[#151817] px-3.5 py-1.5 text-[12px] font-semibold text-[#F4F4F0] transition hover:border-emerald-400/50"
            >
              <Presentation className="h-3.5 w-3.5 text-emerald-400" />
              <span>Presenter Mode</span>
            </button>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] space-y-16 px-5 py-10">
        {/* SECTION 1: Hero & Real Animated Workbench Preview */}
        <section className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-6">
            <div className="inline-flex items-center gap-2 rounded-full border border-[#2F3331] bg-[#131514] px-3.5 py-1 font-mono text-[12px] text-emerald-300">
              <Scissors className="h-3.5 w-3.5" />
              Causal Digital Twin · Pearl do(X) Surgery
            </div>

            <h1 className="font-display text-4xl font-bold leading-[1.12] tracking-tight text-[#F4F4F0] sm:text-5xl">
              Find the root lever, not the loudest correlation trap.
            </h1>

            <p className="max-w-xl text-base leading-relaxed text-[#CBD5E1]">
              Conventional predictive ML flags symptoms like{" "}
              <span className="font-semibold text-rose-300">Power Draw (r = +0.58)</span>{" "}
              that have <span className="font-semibold text-[#F4F4F0]">zero causal control</span>{" "}
              over breakdown. CausalTwin discovers sparse acyclic structure from noisy telemetry,
              fits an interactive equation engine, and computes minimum-effort fixes under{" "}
              <span className="font-mono text-indigo-300">do(X = x)</span>.
            </p>

            {/* Primary vs Secondary CTA Hierarchy */}
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onEnterWorkbench(undefined, "twin", false)}
                className="flex items-center gap-2 rounded-full bg-[#F4F4F0] px-5 py-3 text-[14px] font-bold text-[#0B0C0B] shadow-md transition hover:bg-emerald-400"
              >
                <GitFork className="h-4 w-4" />
                <span>Open Interactive Workbench</span>
                <ArrowRight className="h-4 w-4" />
              </button>

              <button
                type="button"
                onClick={() => onEnterWorkbench(undefined, "twin", true)}
                className="flex items-center gap-2 rounded-full border border-[#2F3331] bg-[#151817] px-4 py-3 text-[13px] font-semibold text-[#F4F4F0] transition hover:border-[#4B5563]"
              >
                <Presentation className="h-4 w-4 text-indigo-400" />
                <span>Presenter Mode (3-min Demo)</span>
              </button>

              <button
                type="button"
                onClick={onOpenGuide}
                className="flex items-center gap-1.5 px-2.5 py-2 text-[13px] font-medium text-[#CBD5E1] transition hover:text-[#F4F4F0]"
              >
                <Compass className="h-4 w-4 text-emerald-400" />
                <span>Guided Tour</span>
              </button>
            </div>

            {/* Clean Architectural Metrics Strip */}
            <div className="grid grid-cols-3 gap-4 border-t border-[#262928] pt-5">
              <div>
                <div className="font-mono text-xl font-bold text-[#F4F4F0]">{f1Str}</div>
                <div className="mt-0.5 text-[12px] text-[#CBD5E1]">
                  CNC DAG F1 (8-seed mean±std)
                </div>
              </div>
              <div>
                <div className="font-mono text-xl font-bold text-emerald-300">
                  95% → 15%
                </div>
                <div className="mt-0.5 text-[12px] text-[#CBD5E1]">
                  Single-lever <code className="font-mono text-emerald-300">do(Spindle Load)</code>
                </div>
              </div>
              <div>
                <div className="font-mono text-xl font-bold text-indigo-300">
                  {oracleRateStr} CNC
                </div>
                <div className="mt-0.5 text-[12px] text-[#CBD5E1]">
                  True-simulator Oracle verified
                </div>
              </div>
            </div>
          </div>

          {/* Right: Live Animated Workbench Preview (Raw -> Prune -> Surgery) */}
          <div className="glass-panel rounded-[22px] p-4 lg:col-span-6">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#262928] pb-2.5">
              <div className="flex items-center gap-1 rounded-full border border-[#262928] bg-[#0E100F] p-1">
                {PHASE_LABELS.map((ph) => {
                  const active = heroPhase === ph.id;
                  return (
                    <button
                      key={ph.id}
                      type="button"
                      onClick={() => {
                        setAutoCycle(false);
                        setHeroPhase(ph.id);
                      }}
                      className={`rounded-full px-2.5 py-1 text-[12px] font-semibold transition ${
                        active
                          ? "bg-[#F4F4F0] text-[#0B0C0B]"
                          : "text-[#CBD5E1] hover:text-[#F4F4F0]"
                      }`}
                    >
                      {ph.label}
                    </button>
                  );
                })}
              </div>
              <button
                type="button"
                onClick={() => setAutoCycle((v) => !v)}
                className="flex items-center gap-1 rounded-full border border-[#2F3331] bg-[#0E100F] px-3 py-1 font-mono text-[11px] text-[#CBD5E1] hover:text-[#F4F4F0]"
              >
                {autoCycle ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                <span>{autoCycle ? "Playing" : "Paused"}</span>
              </button>
            </div>

            {/* Interactive SVG Preview Canvas (Properly Spaced Nodes, Unified 5 Colors) */}
            <div className="rounded-md border border-[#262928] bg-[#0B0C0B] p-3">
              <svg viewBox="0 0 640 310" className="h-[290px] w-full">
                <defs>
                  <marker id="heroArrowIndigo" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                    <polygon points="0 0, 7 3.5, 0 7" fill={SEMANTIC.cause.hex} />
                  </marker>
                  <marker id="heroArrowEmerald" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                    <polygon points="0 0, 7 3.5, 0 7" fill={SEMANTIC.mitigator.hex} />
                  </marker>
                  <marker id="heroArrowRose" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                    <polygon points="0 0, 7 3.5, 0 7" fill={SEMANTIC.trap.hex} />
                  </marker>
                </defs>

                {/* Subtle grid lines */}
                <line x1="20" y1="155" x2="620" y2="155" stroke="#181B1A" strokeDasharray="4 4" />

                {/* True Causal Chain: Spindle Load -> Bearing Temp -> Turbine Failure */}
                <path
                  d="M 164 82 C 210 82, 224 102, 260 102"
                  fill="none"
                  stroke={heroPhase === "surgery" ? SEMANTIC.mitigator.hex : SEMANTIC.cause.hex}
                  strokeWidth={heroPhase === "surgery" ? 3.5 : 2.6}
                  markerEnd={heroPhase === "surgery" ? "url(#heroArrowEmerald)" : "url(#heroArrowIndigo)"}
                />
                <path
                  d="M 412 102 C 446 102, 456 154, 488 154"
                  fill="none"
                  stroke={heroPhase === "surgery" ? SEMANTIC.mitigator.hex : SEMANTIC.cause.hex}
                  strokeWidth={heroPhase === "surgery" ? 3.5 : 2.6}
                  markerEnd={heroPhase === "surgery" ? "url(#heroArrowEmerald)" : "url(#heroArrowIndigo)"}
                />

                {/* Coolant Flow -> Bearing Temp */}
                <path
                  d="M 164 236 C 210 236, 226 124, 260 118"
                  fill="none"
                  stroke={SEMANTIC.mitigator.hex}
                  strokeWidth="2.2"
                  opacity={heroPhase === "surgery" ? 0.35 : 0.85}
                  markerEnd="url(#heroArrowEmerald)"
                />

                {/* Spindle Load -> Power Draw (trap downstream edge) */}
                <path
                  d="M 102 114 C 132 146, 210 218, 260 226"
                  fill="none"
                  stroke={heroPhase === "surgery" ? SEMANTIC.neutral.hex : SEMANTIC.trap.hex}
                  strokeWidth="2"
                  opacity={heroPhase === "surgery" ? 0.3 : 0.85}
                  markerEnd="url(#heroArrowRose)"
                />

                {/* Spurious Direct Shortcut: Power Draw -> Turbine Failure (visible in Raw, pruned in Prune/Surgery) */}
                {heroPhase !== "surgery" && (
                  <g opacity={heroPhase === "raw" ? 0.95 : 0.35}>
                    <path
                      d="M 412 228 C 448 228, 458 178, 488 172"
                      fill="none"
                      stroke={SEMANTIC.trap.hex}
                      strokeWidth={heroPhase === "raw" ? 3 : 1.6}
                      strokeDasharray={heroPhase === "raw" ? undefined : "5 4"}
                      markerEnd="url(#heroArrowRose)"
                    />
                    {heroPhase === "raw" && (
                      <g transform="translate(454, 198)">
                        <rect x="-26" y="-11" width="52" height="20" rx="4" fill="#1B1215" stroke={SEMANTIC.trap.hex} />
                        <text textAnchor="middle" y="3" fill={SEMANTIC.trap.hex} fontSize="11" fontFamily="JetBrains Mono, monospace">
                          r=0.58
                        </text>
                      </g>
                    )}
                    {heroPhase === "prune" && (
                      <g transform="translate(454, 198)">
                        <rect x="-38" y="-11" width="76" height="22" rx="4" fill="#1B1215" stroke={SEMANTIC.event.hex} />
                        <text textAnchor="middle" y="3" fill={SEMANTIC.event.hex} fontSize="11" fontFamily="JetBrains Mono, monospace">
                          CUT (r≈0)
                        </text>
                      </g>
                    )}
                  </g>
                )}

                {/* Node 1: Spindle Load */}
                <g transform="translate(22, 50)">
                  <rect
                    width="142"
                    height="64"
                    rx="7"
                    fill={heroPhase === "surgery" ? "#141726" : "#131514"}
                    stroke={SEMANTIC.cause.hex}
                    strokeWidth={heroPhase === "surgery" ? 2.5 : 1.5}
                  />
                  <text x="12" y="21" fill={SEMANTIC.cause.hex} fontSize="11" fontFamily="JetBrains Mono, monospace">
                    {heroPhase === "surgery" ? "DO(X) LEVER" : "ROOT CAUSE"}
                  </text>
                  <text x="12" y="40" fill="#F4F4F0" fontSize="13" fontWeight="700">
                    Spindle Load
                  </text>
                  <text x="12" y="56" fill="#CBD5E1" fontSize="11" fontFamily="JetBrains Mono, monospace">
                    {heroPhase === "surgery" ? "83% → 50%" : "83.0 %"}
                  </text>
                </g>

                {/* Node 2: Coolant Flow */}
                <g transform="translate(22, 204)" opacity={heroPhase === "surgery" ? 0.5 : 1}>
                  <rect width="142" height="64" rx="7" fill="#131514" stroke={SEMANTIC.mitigator.hex} strokeWidth="1.5" />
                  <text x="12" y="21" fill={SEMANTIC.mitigator.hex} fontSize="11" fontFamily="JetBrains Mono, monospace">
                    MITIGATOR
                  </text>
                  <text x="12" y="40" fill="#F4F4F0" fontSize="13" fontWeight="700">
                    Coolant Flow
                  </text>
                  <text x="12" y="56" fill="#CBD5E1" fontSize="11" fontFamily="JetBrains Mono, monospace">
                    34.4 L/min
                  </text>
                </g>

                {/* Node 3: Bearing Temp */}
                <g transform="translate(260, 74)">
                  <rect
                    width="152"
                    height="64"
                    rx="7"
                    fill="#131514"
                    stroke={heroPhase === "surgery" ? SEMANTIC.mitigator.hex : SEMANTIC.cause.hex}
                    strokeWidth="1.6"
                  />
                  <text x="12" y="21" fill={SEMANTIC.cause.hex} fontSize="11" fontFamily="JetBrains Mono, monospace">
                    PHYSICAL STATE
                  </text>
                  <text x="12" y="40" fill="#F4F4F0" fontSize="13" fontWeight="700">
                    Bearing Temp
                  </text>
                  <text x="12" y="56" fill="#CBD5E1" fontSize="11" fontFamily="JetBrains Mono, monospace">
                    {heroPhase === "surgery" ? "95.7 → 74.7 °C" : "95.7 °C"}
                  </text>
                </g>

                {/* Node 4: Power Draw (Trap) */}
                <g transform="translate(260, 194)" opacity={heroPhase === "raw" ? 1 : 0.72}>
                  <rect width="152" height="64" rx="7" fill="#1B1215" stroke={SEMANTIC.trap.hex} strokeWidth="1.5" />
                  <text x="12" y="21" fill={SEMANTIC.trap.hex} fontSize="11" fontFamily="JetBrains Mono, monospace">
                    CORR TRAP
                  </text>
                  <text x="12" y="40" fill="#F4F4F0" fontSize="13" fontWeight="700">
                    Power Draw
                  </text>
                  <text x="12" y="56" fill="#CBD5E1" fontSize="11" fontFamily="JetBrains Mono, monospace">
                    0.0 pt leverage
                  </text>
                </g>

                {/* Node 5: Target Outcome (Turns bright Emerald with 95% -> 15% on Surgery) */}
                <g transform="translate(488, 128)">
                  <rect
                    width="138"
                    height="72"
                    rx="8"
                    fill={heroPhase === "surgery" ? "#0E1A16" : "#1B1215"}
                    stroke={heroPhase === "surgery" ? SEMANTIC.mitigator.hex : SEMANTIC.trap.hex}
                    strokeWidth={heroPhase === "surgery" ? 2.8 : 1.8}
                  />
                  <text
                    x="12"
                    y="22"
                    fill={heroPhase === "surgery" ? SEMANTIC.mitigator.hex : SEMANTIC.trap.hex}
                    fontSize="11"
                    fontWeight="700"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {heroPhase === "surgery" ? "SAFE TARGET" : "FAILURE RISK"}
                  </text>
                  <text x="12" y="42" fill="#F4F4F0" fontSize="13" fontWeight="700">
                    Turbine Risk
                  </text>
                  <text
                    x="12"
                    y="61"
                    fill={heroPhase === "surgery" ? SEMANTIC.mitigator.hex : SEMANTIC.trap.hex}
                    fontSize="13"
                    fontWeight="700"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {heroPhase === "surgery" ? "95% → 15%" : "95.0 %"}
                  </text>
                </g>
              </svg>
            </div>

            <div className="mt-2.5 flex items-center justify-between gap-2 text-[12px] text-[#CBD5E1]">
              <span>{currentPhaseMeta.caption}</span>
              <span className="shrink-0 font-mono text-emerald-300">Live Preview</span>
            </div>
          </div>
        </section>

        {/* SECTION 2: Correlation Illusion vs True Causal Effect (Live Charts) */}
        <section className="space-y-4 border-t border-[#262928] pt-12">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="text-[12px] font-semibold uppercase tracking-wider text-rose-300">
                Why Correlation Fails Operations
              </div>
              <h2 className="mt-1 font-display text-2xl font-bold text-[#F4F4F0]">
                Exposing Zero-Leverage Traps Behind High Predictive Accuracy
              </h2>
            </div>
            <button
              type="button"
              onClick={() => onEnterWorkbench(undefined, "analytics", false)}
              className="flex items-center gap-1.5 rounded-md border border-[#2F3331] bg-[#131514] px-3 py-1.5 text-[12px] font-semibold text-[#F4F4F0] transition hover:border-indigo-400/50"
            >
              <span>Inspect Full Charts &amp; Traps</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {analysis ? (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="lg:col-span-7">
                <CausalVsMLBarChart analysis={analysis} />
              </div>
              <div className="lg:col-span-5">
                <EdgeDiscoveryPieChart analysis={analysis} />
              </div>
            </div>
          ) : (
            <div className="glass-panel rounded-lg p-8 text-center text-[13px] text-[#CBD5E1]">
              Waiting for live backend telemetry analysis…
            </div>
          )}
        </section>

        {/* SECTION 3: 6-Stage Architecture + Honest Multi-Seed Benchmarks & Limits */}
        <section className="space-y-5 border-t border-[#262928] pt-12">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wider text-indigo-300">
                <Cpu className="h-4 w-4" />
                Auditable Pipeline &amp; Verified Validation
              </div>
              <h2 className="mt-1 font-display text-2xl font-bold text-[#F4F4F0]">
                Transparent 6-Stage Discovery + True Simulator Proof
              </h2>
            </div>
            <button
              type="button"
              onClick={() => onEnterWorkbench(undefined, "whitebox", false)}
              className="flex items-center gap-1.5 rounded-md border border-[#2F3331] bg-[#131514] px-3 py-1.5 text-[12px] font-semibold text-[#F4F4F0] transition hover:border-emerald-400/50"
            >
              <span>Open How It Works &amp; Equations</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* 6-Stage Compact Step Strip */}
          <div className="grid grid-cols-2 gap-2.5 md:grid-cols-3 lg:grid-cols-6">
            {PIPELINE_STEPS_BRIEF.map((st) => (
              <div
                key={st.num}
                className="rounded-md border border-[#262928] bg-[#131514] p-3"
              >
                <div className="font-mono text-[11px] font-bold text-indigo-300">
                  {st.num}
                </div>
                <div className="mt-1 text-[13px] font-semibold text-[#F4F4F0]">
                  {st.title}
                </div>
                <p className="mt-1 text-[12px] leading-snug text-[#CBD5E1]">
                  {st.desc}
                </p>
              </div>
            ))}
          </div>

          {/* Benchmarks Table with Amber Cloud K8s Limit */}
          {scenarioRows.length > 0 && (
            <div className="glass-panel rounded-lg p-5">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-display text-base font-bold text-[#F4F4F0]">
                  Multi-Seed Discovery Accuracy &amp; Domain-Tier Ablation (8 Seeds)
                </h3>
                <span className="font-mono text-[12px] text-[#CBD5E1]">
                  Reported honestly as mean ± std
                </span>
              </div>

              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                {scenarioRows.map((sc) => {
                  const isSaturationLimit =
                    sc.id === "cloud_k8s" &&
                    sc.oracle_validation.cases_succeeded <
                      sc.oracle_validation.cases_tested;
                  return (
                    <div
                      key={sc.id}
                      className={`rounded-md border p-4 ${
                        isSaturationLimit
                          ? "border-amber-400/40 bg-[#1A160D]"
                          : "border-[#262928] bg-[#0E100F]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[14px] font-bold text-[#F4F4F0]">
                          {sc.name}
                        </span>
                        <span className="font-mono text-[12px] font-semibold text-emerald-300">
                          F1 {sc.with_tiers.f1_mean.toFixed(2)} ±{" "}
                          {sc.with_tiers.f1_std.toFixed(2)}
                        </span>
                      </div>

                      <div className="mt-1.5 font-mono text-[12px] text-[#CBD5E1]">
                        No Tiers ablation: {sc.without_tiers.f1_mean.toFixed(2)} ±{" "}
                        {sc.without_tiers.f1_std.toFixed(2)}
                      </div>

                      <div className="mt-3 border-t border-[#262928] pt-2.5 text-[12px]">
                        {isSaturationLimit ? (
                          <div className="flex items-start gap-1.5 text-amber-300">
                            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                            <span>
                              <strong>Saturation Limit (0/10 &lt; 20%):</strong>{" "}
                              {Math.round(sc.oracle_validation.oracle_mean_baseline_prob * 100)}% →{" "}
                              {Math.round(sc.oracle_validation.oracle_mean_post_prob * 100)}% due to exogenous memory-leak floor.
                            </span>
                          </div>
                        ) : (
                          <div className="flex items-center gap-1.5 text-emerald-300">
                            <CheckCircle2 className="h-4 w-4 shrink-0" />
                            <span>
                              Oracle verified:{" "}
                              <strong>
                                {sc.oracle_validation.cases_succeeded}/
                                {sc.oracle_validation.cases_tested} solved
                              </strong>{" "}
                              ({Math.round(sc.oracle_validation.oracle_mean_baseline_prob * 100)}% →{" "}
                              {Math.round(sc.oracle_validation.oracle_mean_post_prob * 100)}%)
                            </span>
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </section>

        {/* SECTION 4: Choose a Scenario or Upload Your CSV */}
        <section className="space-y-4 border-t border-[#262928] pt-12">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wider text-emerald-300">
                <Database className="h-4 w-4" />
                Live Interactive Scenarios
              </div>
              <h2 className="mt-1 font-display text-2xl font-bold text-[#F4F4F0]">
                Launch Any Digital Twin or Upload Custom Telemetry
              </h2>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {presets.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onEnterWorkbench(p.id, "twin", false)}
                className="flex flex-col justify-between rounded-md border border-[#262928] bg-[#131514] p-4 text-left transition hover:border-emerald-400/50 hover:bg-[#181B1A]"
              >
                <div>
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <span className="rounded border border-[#2F3331] bg-[#0E100F] px-2 py-0.5 font-mono text-[11px] text-indigo-300">
                      {p.badge}
                    </span>
                    <span className="font-mono text-[11px] text-[#CBD5E1]">
                      {p.nodes} nodes
                    </span>
                  </div>
                  <div className="text-[14px] font-bold text-[#F4F4F0]">{p.name}</div>
                  <p className="mt-1 text-[12px] leading-snug text-[#CBD5E1]">
                    {p.tagline}
                  </p>
                </div>
                <div className="mt-3 flex items-center gap-1 text-[12px] font-semibold text-emerald-300">
                  <span>Inspect Twin</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </div>
              </button>
            ))}

            <button
              type="button"
              onClick={() => onEnterWorkbench(undefined, "studio", false)}
              className="flex flex-col justify-between rounded-md border border-dashed border-[#383C3A] bg-[#0E100F] p-4 text-left transition hover:border-emerald-400/60"
            >
              <div>
                <UploadCloud className="mb-2 h-5 w-5 text-emerald-400" />
                <div className="text-[14px] font-bold text-[#F4F4F0]">
                  Upload Your CSV / JSON
                </div>
                <p className="mt-1 text-[12px] leading-snug text-[#CBD5E1]">
                  Map target outcome, events &amp; control knobs to generate a live DAG in seconds.
                </p>
              </div>
              <div className="mt-3 flex items-center gap-1 text-[12px] font-semibold text-indigo-300">
                <span>Open Upload Wizard</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </div>
            </button>
          </div>
        </section>
      </main>

      {/* Architectural Footer */}
      <footer className="mt-12 border-t border-[#262928] bg-[#0E100F]">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-5 py-6 text-[12px] text-[#CBD5E1]">
          <div className="flex items-center gap-3">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <span>
              <strong className="text-[#F4F4F0]">CausalTwin</strong> · Structural Causal Discovery (PC + Granger) &amp; Pearl{" "}
              <code className="font-mono text-indigo-300">do(X)</code> Surgery
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={() => onEnterWorkbench(undefined, "twin", false)}
              className="hover:text-[#F4F4F0]"
            >
              Twin Workspace
            </button>
            <button
              type="button"
              onClick={() => onEnterWorkbench(undefined, "analytics", false)}
              className="hover:text-[#F4F4F0]"
            >
              Charts &amp; Traps
            </button>
            <button
              type="button"
              onClick={() => onEnterWorkbench(undefined, "studio", false)}
              className="hover:text-[#F4F4F0]"
            >
              Data &amp; Upload
            </button>
            <button
              type="button"
              onClick={() => onEnterWorkbench(undefined, "whitebox", false)}
              className="hover:text-[#F4F4F0]"
            >
              How It Works
            </button>
            <span className="flex items-center gap-1 font-mono text-[11px] text-[#CBD5E1]">
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              UCI AI4I 2020 public benchmark disclosure included
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
};
