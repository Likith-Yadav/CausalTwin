import React, { useState } from "react";
import { motion, useScroll, useSpring } from "framer-motion";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  HelpCircle,
  Layers,
  Presentation,
  Scissors,
  ShieldCheck,
  Sparkles,
  Upload,
  Wand2,
} from "lucide-react";
import type { BenchmarkResponse, FullAnalysisResponse, PresetItem } from "../types/causal";
import { CausalVsMLBarChart, EdgeDiscoveryPieChart } from "./AnalyticsCharts";
import { CausalLogo } from "./CausalLogo";

interface LandingPageProps {
  analysis: FullAnalysisResponse | null;
  presets: PresetItem[];
  benchmarks?: BenchmarkResponse | null;
  onEnterWorkbench: (
    presetId?: string,
    tab?: "twin" | "analytics" | "studio" | "whitebox",
    presenter?: boolean
  ) => void;
  onOpenGuide: () => void;
}

const fadeUp = {
  hidden: { opacity: 0, y: 26 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.55, ease: [0.22, 1, 0.36, 1] as const } },
};

const stagger = {
  hidden: {},
  visible: { transition: { staggerChildren: 0.09 } },
};

type HeroDemoMode = "baseline" | "trap" | "causal";

export const LandingPage: React.FC<LandingPageProps> = ({
  analysis,
  presets,
  benchmarks,
  onEnterWorkbench,
  onOpenGuide,
}) => {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, { stiffness: 180, damping: 28 });
  const [heroMode, setHeroMode] = useState<HeroDemoMode>("baseline");

  const cncBench = benchmarks?.scenarios?.cnc_turbine;
  const evBench = benchmarks?.scenarios?.ev_battery;
  const k8sBench = benchmarks?.scenarios?.cloud_k8s;

  const isCnc = analysis?.overview.dataset_id === "cnc_turbine";
  const getLiveVal = (id: string, fallback: number) =>
    isCnc ? analysis?.nodes.find((n) => n.id === id)?.current_value ?? fallback : fallback;
  const liveRiskPct = isCnc
    ? `${((analysis?.overview.current_failure_prob ?? 0.95) * 100).toFixed(1)}%`
    : "95.0%";
  const liveSpindle = `${getLiveVal("spindle_load", 83).toFixed(0)}%`;
  const liveFlow = `${getLiveVal("coolant_flow", 34).toFixed(0)}`;
  const liveBearing = `${getLiveVal("bearing_temp", 95.7).toFixed(1)} °C`;
  const liveVib = `${getLiveVal("vibration", 5.84).toFixed(2)} mm/s`;
  const liveTrapR = isCnc
    ? `r=${(analysis?.baseline_vs_causal.find((b) => b.feature === "power_draw")?.naive_corr ?? 0.58).toFixed(2)}`
    : "r=+0.58";

  const stages = [
    {
      num: "01",
      title: "Heterogeneous Event Alignment",
      desc: "Transforms asynchronous fault & deploy events into continuous hazard decay series aligned to sensor telemetry.",
      formula: "Event_k(t) = max mag(e) · exp(-(t - t_e)/τ)",
      color: "text-amber-300 border-amber-500/30",
    },
    {
      num: "02",
      title: "ADF Stationarity & Audit",
      desc: "Audits missing values with chronological interpolation and evaluates Augmented Dickey-Fuller stationarity per channel.",
      formula: "Δy_t = α + γ·y_{t-1} + ∑ β_j·Δy_{t-j} + ε_t",
      color: "text-indigo-300 border-indigo-500/30",
    },
    {
      num: "03",
      title: "Leakage-Free ML Baseline",
      desc: "Chronological 75/25 split before scaling trains RandomForest & LogReg to expose why naive ML rewards traps.",
      formula: "PermImp = Δ(Test ROC-AUC) under shuffle",
      color: "text-sky-300 border-sky-500/30",
    },
    {
      num: "04",
      title: "Granger + PC + PCMCI Discovery",
      desc: "Combines lagged F-tests, Fisher-Z conditional independence, LiNGAM asymmetry, and lag-1 pruning into a strict DAG.",
      formula: "z = ½ ln((1+|r_{XY|S}|)/(1-|r_{XY|S}|)) √(N-|S|-3)",
      color: "text-emerald-300 border-emerald-500/30",
    },
    {
      num: "05",
      title: "SCM & Pearl Backdoor ATE",
      desc: "Blends interpretable Ridge equations with nonlinear GBR & degree-2 polynomial logistic risk heads plus 25x bootstrap.",
      formula: "ATE = E[P(Y|do(X+0.5σ)) - P(Y|do(X-0.5σ))]",
      color: "text-violet-300 border-violet-500/30",
    },
    {
      num: "06",
      title: "Graph Surgery & Minimal L1 Fix",
      desc: "Runs Abduction → Sever Pa(k) → Prediction and solves bounded L1 optimization for the smallest safe intervention.",
      formula: "min ||(x' - x_obs)/σ||_1  s.t. P(Fail|do(x')) ≤ τ",
      color: "text-rose-300 border-rose-500/30",
    },
  ];

  const heroStats =
    heroMode === "baseline"
      ? {
          risk: liveRiskPct,
          badge: "1 · Observed Incident",
          badgeCls: "border-rose-500/40 bg-rose-500/15 text-rose-300",
          temp: liveBearing,
          vib: liveVib,
          note: "High spindle load + coolant valve clog push bearing temperature and vibration into failure zone.",
        }
      : heroMode === "trap"
      ? {
          risk: liveRiskPct,
          badge: "2 · +0.0 pts · Correlation Trap!",
          badgeCls: "border-rose-500/40 bg-rose-500/15 text-rose-300",
          temp: liveBearing,
          vib: liveVib,
          note: "Clamping do(Power Draw = -30%) severs incoming edges, yet bearing heat and failure risk stay completely unchanged!",
        }
      : {
          risk: "15.0%",
          badge: "3 · Minimal Fix Verified",
          badgeCls: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
          temp: "74.3 °C",
          vib: "3.66 mm/s",
          note: "Intervening on true root causes (Coolant Flow / Spindle Load) cascades downstream and restores safe operation.",
        };

  return (
    <div className="relative min-h-screen overflow-x-hidden bg-arch-grid text-zinc-100">
      {/* Scroll Progress Indicator */}
      <motion.div
        style={{ scaleX }}
        className="fixed left-0 right-0 top-0 z-50 h-0.5 origin-left bg-gradient-to-r from-indigo-500 via-violet-500 to-emerald-400"
      />

      {/* Sticky Editorial Top Nav */}
      <header className="sticky top-0 z-40 border-b border-white/[0.07] bg-[#06070B]/85 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-3">
          <CausalLogo />

          <nav className="hidden md:flex items-center gap-7 text-xs font-medium text-zinc-400">
            <a href="#problem" className="hover:text-white transition">The Problem</a>
            <a href="#analytics" className="hover:text-white transition">Live Charts</a>
            <a href="#engine" className="hover:text-white transition">6-Stage Math &amp; Benchmarks</a>
            <a href="#systems" className="hover:text-white transition">Twins &amp; Benchmark</a>
          </nav>

          <div className="flex items-center gap-2.5">
            <button
              onClick={() => onEnterWorkbench("cnc_turbine", "twin", true)}
              className="hidden sm:flex items-center gap-1.5 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/20 transition"
            >
              <Presentation className="h-3.5 w-3.5" />
              <span>Presenter Mode</span>
            </button>
            <button
              onClick={onOpenGuide}
              className="hidden sm:flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.03] px-3 py-1.5 text-xs font-medium text-zinc-300 hover:border-indigo-400/40 hover:text-white transition"
            >
              <HelpCircle className="h-3.5 w-3.5 text-indigo-400" />
              <span>Demo Guide</span>
            </button>
            <button
              onClick={() => onEnterWorkbench("cnc_turbine", "twin")}
              className="flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-indigo-500 to-emerald-500 px-4 py-2 text-xs font-bold text-zinc-950 shadow-lg shadow-indigo-500/25 hover:brightness-110 transition"
            >
              <span>Launch Workbench</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* HERO SECTION */}
      <section className="mx-auto max-w-7xl px-6 pb-16 pt-14 lg:pt-20">
        <div className="grid grid-cols-1 items-center gap-12 lg:grid-cols-12">
          <motion.div
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6 }}
            className="lg:col-span-6 space-y-6"
          >
            <div className="inline-flex items-center gap-2 rounded-full border border-indigo-500/35 bg-indigo-500/10 px-3.5 py-1 font-mono text-[11px] font-semibold text-indigo-300">
              <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
              SNH'26 · GLASS-BOX 2D &amp; 3D CAUSAL DIGITAL TWIN
            </div>

            <h1 className="font-display text-4xl font-extrabold leading-[1.08] tracking-tight text-white sm:text-5xl lg:text-6xl">
              Don't Just Predict Failures.{" "}
              <span className="bg-gradient-to-r from-indigo-400 via-violet-400 to-emerald-400 bg-clip-text text-transparent">
                Discover Why
              </span>{" "}
              &amp; Prove the Fix.
            </h1>

            <p className="max-w-xl text-base leading-relaxed text-zinc-400">
              Traditional ML alerts you that failure risk is 95%, then tricks operators with correlated alarms and
              confounded meters. <strong className="text-zinc-200">CausalTwin</strong> discovers the Structural Causal Model,
              explores causal paths in <strong className="text-indigo-300">interactive 3D</strong>, runs Pearl{" "}
              <code className="text-indigo-300">do(X)</code> graph surgery, and validates fixes against true simulator dynamics.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                onClick={() => onEnterWorkbench("cnc_turbine", "twin")}
                className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 via-violet-500 to-emerald-500 px-6 py-3 text-sm font-bold text-white shadow-xl shadow-indigo-500/25 hover:brightness-110 transition"
              >
                <Wand2 className="h-4 w-4" />
                <span>Open Interactive Workbench</span>
                <ArrowRight className="h-4 w-4" />
              </button>

              <button
                onClick={() => onEnterWorkbench("real_ai4i2020", "twin")}
                className="flex items-center gap-2 rounded-xl border border-white/15 bg-white/[0.04] px-5 py-3 text-sm font-semibold text-zinc-200 hover:border-emerald-400/50 hover:text-white transition"
              >
                <Database className="h-4 w-4 text-emerald-400" />
                <span>Try AI4I 2020 Benchmark</span>
              </button>
            </div>

            <div className="grid grid-cols-2 gap-4 border-t border-white/[0.08] pt-6 sm:grid-cols-4">
              {[
                {
                  val: cncBench ? `${cncBench.with_tiers.f1_mean.toFixed(2)} ± ${cncBench.with_tiers.f1_std.toFixed(2)}` : "0.91 ± 0.06",
                  lbl: "CNC F1 (8 Seeds)",
                },
                {
                  val: cncBench ? `${cncBench.with_tiers.precision_mean.toFixed(2)} ± ${cncBench.with_tiers.precision_std.toFixed(2)}` : "0.97 ± 0.06",
                  lbl: "CNC Precision (8 Seeds)",
                },
                {
                  val: cncBench ? `${cncBench.oracle_validation.cases_succeeded}/${cncBench.oracle_validation.cases_tested}` : "10/10",
                  lbl: "Oracle Simulator Fixes",
                },
                { val: "10,000", lbl: "AI4I Benchmark Cycles" },
              ].map((s) => (
                <div key={s.lbl}>
                  <div className="font-mono text-xl font-extrabold text-white">{s.val}</div>
                  <div className="text-[11px] text-zinc-400">{s.lbl}</div>
                </div>
              ))}
            </div>
          </motion.div>

          {/* Interactive Hero Demo Card */}
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: 20 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: 0.65, delay: 0.1 }}
            className="lg:col-span-6"
          >
            <div className="glass-card rounded-3xl border border-white/10 p-6">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-indigo-300">
                    Interactive Hook · CNC Turbine Twin
                  </span>
                  <h3 className="font-display text-lg font-bold text-white">
                    Test Correlation vs. Intervention Live
                  </h3>
                </div>
                <span className={`rounded-full border px-3 py-1 font-mono text-xs font-bold ${heroStats.badgeCls}`}>
                  {heroStats.badge}
                </span>
              </div>

              {/* 3 Interactive Buttons */}
              <div className="grid grid-cols-3 gap-2 rounded-xl border border-white/10 bg-[#06070B] p-1.5 text-xs">
                <button
                  onClick={() => setHeroMode("baseline")}
                  className={`rounded-lg py-2 font-semibold transition ${
                    heroMode === "baseline"
                      ? "bg-zinc-800 text-white"
                      : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  1. Failing State
                </button>
                <button
                  onClick={() => setHeroMode("trap")}
                  className={`rounded-lg py-2 font-semibold transition ${
                    heroMode === "trap"
                      ? "bg-rose-500/25 text-rose-200 ring-1 ring-rose-500/40"
                      : "text-zinc-400 hover:text-rose-200"
                  }`}
                >
                  2. Clamp Trap (ML)
                </button>
                <button
                  onClick={() => setHeroMode("causal")}
                  className={`rounded-lg py-2 font-semibold transition ${
                    heroMode === "causal"
                      ? "bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-500/40"
                      : "text-zinc-400 hover:text-emerald-200"
                  }`}
                >
                  3. Minimal Fix
                </button>
              </div>

              {/* Dynamic SVG Mini-Graph inside Hero */}
              <div className="mt-4 rounded-2xl border border-white/[0.07] bg-[#05060A] p-4">
                <svg viewBox="0 0 560 200" className="w-full">
                  <defs>
                    <marker id="hArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill={heroMode === "causal" ? "#10b981" : "#6366f1"} />
                    </marker>
                  </defs>

                  {/* Root Control */}
                  <rect
                    x="14"
                    y="18"
                    width="148"
                    height="56"
                    rx="12"
                    fill={heroMode === "causal" ? "#1e1035" : "#111629"}
                    stroke={heroMode === "causal" ? "#a855f7" : "#6366f1"}
                    strokeWidth="2"
                  />
                  <text x="88" y="40" textAnchor="middle" fill="#a5b4fc" fontSize="10" fontFamily="JetBrains Mono" fontWeight="700">
                    {heroMode === "causal" ? "DO(COOLANT / LOAD)" : "ROOT CONTROLS"}
                  </text>
                  <text x="88" y="60" textAnchor="middle" fill="#fff" fontSize="13" fontWeight="700">
                    {heroMode === "causal" ? "Coolant / Load Fixed" : `Spindle ${liveSpindle} · Flow ${liveFlow}`}
                  </text>

                  {/* Trap Node */}
                  <rect
                    x="14"
                    y="122"
                    width="148"
                    height="56"
                    rx="12"
                    fill={heroMode === "trap" ? "#2e0d1a" : "#160e16"}
                    stroke={heroMode === "trap" ? "#f43f5e" : "#fb7185"}
                    strokeWidth={heroMode === "trap" ? "2.4" : "1.2"}
                  />
                  <text x="88" y="144" textAnchor="middle" fill="#fda4af" fontSize="10" fontFamily="JetBrains Mono" fontWeight="700">
                    {heroMode === "trap" ? "DO(POWER TRAP)" : "CORRELATION TRAP"}
                  </text>
                  <text x="88" y="164" textAnchor="middle" fill="#fff" fontSize="13" fontWeight="700">
                    Power Draw {heroMode === "trap" ? "-30%" : `(${liveTrapR})`}
                  </text>

                  {/* Bearing Temp */}
                  <rect
                    x="212"
                    y="68"
                    width="142"
                    height="62"
                    rx="12"
                    fill={heroMode === "causal" ? "#063b2d" : "#131726"}
                    stroke={heroMode === "causal" ? "#10b981" : "#38bdf8"}
                    strokeWidth="1.8"
                  />
                  <text x="283" y="91" textAnchor="middle" fill="#93c5fd" fontSize="10" fontFamily="JetBrains Mono">
                    PHYSICAL STATE
                  </text>
                  <text x="283" y="113" textAnchor="middle" fill="#fff" fontSize="14" fontWeight="700">
                    Bearing {heroStats.temp}
                  </text>

                  {/* Failure Target */}
                  <rect
                    x="402"
                    y="68"
                    width="142"
                    height="62"
                    rx="12"
                    fill={heroMode === "causal" ? "#064e3b" : "#2d0b18"}
                    stroke={heroMode === "causal" ? "#10b981" : "#f43f5e"}
                    strokeWidth="2.2"
                  />
                  <text x="473" y="91" textAnchor="middle" fill={heroMode === "causal" ? "#6ee7b7" : "#fda4af"} fontSize="10" fontFamily="JetBrains Mono" fontWeight="700">
                    FAILURE RISK
                  </text>
                  <text x="473" y="116" textAnchor="middle" fill="#fff" fontSize="18" fontFamily="JetBrains Mono" fontWeight="800">
                    {heroStats.risk}
                  </text>

                  {/* Edges */}
                  <path
                    d="M 162 46 C 185 46, 185 95, 208 95"
                    fill="none"
                    stroke={heroMode === "causal" ? "#10b981" : "#6366f1"}
                    strokeWidth="2.4"
                    markerEnd="url(#hArr)"
                    className="edge-flow-animate"
                  />
                  <path
                    d="M 88 74 L 88 118"
                    fill="none"
                    stroke={heroMode === "trap" ? "#f59e0b" : "#6366f1"}
                    strokeWidth="1.8"
                    strokeDasharray={heroMode === "trap" ? "4 4" : undefined}
                  />
                  {heroMode === "trap" && (
                    <text x="98" y="101" fill="#fcd34d" fontSize="11" fontFamily="JetBrains Mono" fontWeight="700">
                      ✂ CUT
                    </text>
                  )}
                  <path
                    d="M 162 150 C 260 150, 320 150, 398 112"
                    fill="none"
                    stroke="#f43f5e"
                    strokeWidth="1.8"
                    strokeDasharray="5 4"
                    opacity="0.7"
                  />
                  <text x="275" y="166" textAnchor="middle" fill="#fda4af" fontSize="10" fontFamily="JetBrains Mono">
                    ✕ Spurious (0.0 pt causal effect)
                  </text>
                  <path
                    d="M 354 99 L 396 99"
                    fill="none"
                    stroke={heroMode === "causal" ? "#10b981" : "#fb7185"}
                    strokeWidth="2.6"
                    markerEnd="url(#hArr)"
                    className="edge-flow-fast"
                  />
                </svg>

                <p className="mt-2 border-t border-white/[0.07] pt-2.5 text-xs leading-relaxed text-zinc-300">
                  {heroStats.note}
                </p>
              </div>
            </div>
          </motion.div>
        </div>
      </section>

      {/* SECTION 1: PROBLEM STATEMENT */}
      <section id="problem" className="mx-auto max-w-7xl px-6 py-16">
        <motion.div
          variants={stagger}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, amount: 0.2 }}
          className="space-y-8"
        >
          <motion.div variants={fadeUp} className="max-w-3xl">
            <span className="font-mono text-xs font-bold uppercase tracking-widest text-indigo-400">
              01 · The Problem Statement
            </span>
            <h2 className="mt-2 font-display text-3xl font-extrabold text-white sm:text-4xl">
              Why High Accuracy Prediction Still Fails Operators
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-zinc-400">
              Predictive models treat every correlated signal equally. Under active interventions, confounding and downstream
              symptoms break those predictions completely.
            </p>
          </motion.div>

          <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
            {[
              {
                icon: Activity,
                title: "Confounder Traps",
                tag: "A ← C → B",
                cls: "border-rose-500/30 text-rose-300",
                body: "Shared causes like Spindle Load drive both Power Draw and Bearing Failure. Cutting Power Draw leaves the bearing dangerously hot (+0.0 pts improvement).",
              },
              {
                icon: Scissors,
                title: "Downstream Symptoms",
                tag: "X → F, X → S",
                cls: "border-amber-500/30 text-amber-300",
                body: "Alarm Rate spikes after vibration degrades. Muting alerts hides the symptom on dashboards without fixing the physical root mechanism.",
              },
              {
                icon: ShieldCheck,
                title: "CausalTwin Minimal Fix",
                tag: "min ||do(X)||_1",
                cls: "border-emerald-500/30 text-emerald-300",
                body: "Pearl Graph Surgery severs incoming edges, propagates structural cascades topologically, and solves for the smallest lever change that restores safety.",
              },
            ].map((card) => {
              const Icon = card.icon;
              return (
                <motion.div
                  key={card.title}
                  variants={fadeUp}
                  whileHover={{ y: -4 }}
                  className="glass-card rounded-2xl p-6 transition"
                >
                  <div className="mb-4 flex items-center justify-between">
                    <div className={`flex h-10 w-10 items-center justify-center rounded-xl border bg-white/[0.03] ${card.cls}`}>
                      <Icon className="h-5 w-5" />
                    </div>
                    <span className={`rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ${card.cls}`}>
                      {card.tag}
                    </span>
                  </div>
                  <h3 className="font-display text-lg font-bold text-white">{card.title}</h3>
                  <p className="mt-2 text-xs leading-relaxed text-zinc-400">{card.body}</p>
                </motion.div>
              );
            })}
          </div>
        </motion.div>
      </section>

      {/* SECTION 2: LIVE RECHARTS VISUALIZATIONS (DONUT + BAR) */}
      <section id="analytics" className="mx-auto max-w-7xl px-6 py-12">
        <motion.div
          variants={stagger}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, amount: 0.18 }}
          className="space-y-6"
        >
          <motion.div variants={fadeUp} className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-mono text-xs font-bold uppercase tracking-widest text-emerald-400">
                02 · Live Computed Visualizations
              </span>
              <h2 className="mt-2 font-display text-3xl font-extrabold text-white">
                Edge Filtering &amp; Causal vs. ML Proof (Live Data)
              </h2>
            </div>
            <button
              onClick={() => onEnterWorkbench(undefined, "analytics")}
              className="flex items-center gap-1.5 rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-4 py-2 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25 transition"
            >
              <span>Open Full Analytics Dashboard</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </motion.div>

          {analysis && (
            <motion.div variants={fadeUp} className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <EdgeDiscoveryPieChart analysis={analysis} />
              <CausalVsMLBarChart analysis={analysis} />
            </motion.div>
          )}
        </motion.div>
      </section>

      {/* SECTION 3: 6-STAGE ENGINE */}
      <section id="engine" className="mx-auto max-w-7xl px-6 py-16">
        <motion.div
          variants={stagger}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, amount: 0.15 }}
          className="space-y-8"
        >
          <motion.div variants={fadeUp} className="max-w-3xl">
            <span className="font-mono text-xs font-bold uppercase tracking-widest text-violet-400">
              03 · White-Box Methodology
            </span>
            <h2 className="mt-2 font-display text-3xl font-extrabold text-white sm:text-4xl">
              Six Transparent Mathematical Stages
            </h2>
            <p className="mt-2 text-sm text-zinc-400">
              Every single step, test statistic, and structural equation is computed live in Python and inspectable inside the app.
            </p>
          </motion.div>

          <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
            {stages.map((st) => (
              <motion.div
                key={st.num}
                variants={fadeUp}
                whileHover={{ y: -3 }}
                className="glass-card flex flex-col justify-between rounded-2xl p-5"
              >
                <div>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={`rounded-lg border px-2 py-0.5 font-mono text-xs font-bold ${st.color}`}>
                      STAGE {st.num}
                    </span>
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  </div>
                  <h3 className="font-display text-base font-bold text-white">{st.title}</h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">{st.desc}</p>
                </div>
                <div className="mt-4 rounded-xl border border-white/[0.07] bg-[#05060A] px-3 py-2 font-mono text-[11px] text-indigo-200">
                  {st.formula}
                </div>
              </motion.div>
            ))}
          </div>

          {/* Domain Tiers Ablation & Independent Oracle Proof */}
          <motion.div
            variants={fadeUp}
            className="glass-card rounded-2xl border border-indigo-500/25 p-5"
          >
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="font-display text-base font-bold text-white">
                  Honest Multi-Seed Benchmarks: Domain Tier Priors &amp; True Simulator Oracle
                </h3>
                <p className="text-xs text-zinc-400">
                  We incorporate physical engineering tier constraints (environment/events → actuators → physical state → symptoms); removing priors drops F1 across 8 seeds. Recommended <code className="text-indigo-300">do(X)</code> fixes are independently checked in the true simulator equations.
                </p>
              </div>
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-[11px] text-emerald-300">
                8 Seeds · Mean ± Std
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-3 font-mono text-xs">
              {[
                {
                  name: "CNC Industrial Turbine",
                  data: cncBench,
                  fallbackOn: "0.91 ± 0.06",
                  fallbackOff: "0.73 ± 0.12",
                  fallbackOracle: "10/10 solved (97.6% → 7.7%)",
                },
                {
                  name: "EV Battery Thermal",
                  data: evBench,
                  fallbackOn: "0.81 ± 0.02",
                  fallbackOff: "0.56 ± 0.06",
                  fallbackOracle: "9/10 solved (74.0% → 10.9%)",
                },
                {
                  name: "Cloud K8s Cascade",
                  data: k8sBench,
                  fallbackOn: "0.76 ± 0.04",
                  fallbackOff: "0.70 ± 0.10",
                  fallbackOracle: "81.8% → 51.1% (trap Δ 0.0pt)",
                },
              ].map((row) => (
                <div key={row.name} className="rounded-xl border border-white/10 bg-[#05060A]/80 p-3.5">
                  <div className="font-display text-xs font-bold text-white">{row.name}</div>
                  <div className="mt-2 flex items-center justify-between text-[11px]">
                    <span className="text-zinc-400">With Tier Priors</span>
                    <span className="font-bold text-emerald-300">
                      F1 {row.data ? `${row.data.with_tiers.f1_mean.toFixed(2)} ± ${row.data.with_tiers.f1_std.toFixed(2)}` : row.fallbackOn}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center justify-between text-[11px]">
                    <span className="text-zinc-400">Purely Unconstrained</span>
                    <span className="font-bold text-amber-300">
                      F1 {row.data ? `${row.data.without_tiers.f1_mean.toFixed(2)} ± ${row.data.without_tiers.f1_std.toFixed(2)}` : row.fallbackOff}
                    </span>
                  </div>
                  <div className="mt-2 border-t border-white/[0.08] pt-2 text-[10.5px] text-indigo-200">
                    Oracle: {row.data ? `${row.data.oracle_validation.cases_succeeded}/${row.data.oracle_validation.cases_tested} solved (${(row.data.oracle_validation.oracle_mean_baseline_prob * 100).toFixed(1)}% → ${(row.data.oracle_validation.oracle_mean_post_prob * 100).toFixed(1)}%)` : row.fallbackOracle}
                  </div>
                </div>
              ))}
            </div>
          </motion.div>
        </motion.div>
      </section>

      {/* SECTION 4: SYSTEMS SHOWCASE */}
      <section id="systems" className="mx-auto max-w-7xl px-6 py-14">
        <motion.div
          variants={stagger}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, amount: 0.15 }}
          className="space-y-8"
        >
          <motion.div variants={fadeUp} className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-mono text-xs font-bold uppercase tracking-widest text-indigo-400">
                04 · Flexible Across Twin Simulations &amp; Benchmarks
              </span>
              <h2 className="mt-2 font-display text-3xl font-extrabold text-white">
                Explore Built-In Twins, Public AI4I 2020 Benchmark, or Upload CSV/JSON
              </h2>
            </div>
            <button
              onClick={() => onEnterWorkbench(undefined, "studio")}
              className="flex items-center gap-2 rounded-xl border border-violet-500/40 bg-violet-500/15 px-4 py-2 text-xs font-semibold text-violet-200 hover:bg-violet-500/25 transition"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>Upload CSV / JSON</span>
            </button>
          </motion.div>

          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {presets.map((p) => {
              const isBench = p.kind === "benchmark" || p.kind === "real";
              return (
                <motion.div
                  key={p.id}
                  variants={fadeUp}
                  whileHover={{ y: -4 }}
                  onClick={() => onEnterWorkbench(p.id, "twin")}
                  className="glass-card cursor-pointer rounded-2xl p-5 hover:border-indigo-400/50 transition"
                >
                  <div className="mb-3 flex items-center justify-between">
                    {isBench ? (
                      <Database className="h-5 w-5 text-emerald-400" />
                    ) : (
                      <Cpu className="h-5 w-5 text-indigo-400" />
                    )}
                    <span
                      className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${
                        isBench
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-indigo-500/15 text-indigo-300"
                      }`}
                    >
                      {p.badge}
                    </span>
                  </div>
                  <h3 className="font-display text-base font-bold text-white">{p.name}</h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">{p.tagline}</p>
                  <div className="mt-4 flex items-center justify-between border-t border-white/[0.07] pt-3 text-xs font-semibold text-indigo-300">
                    <span>{p.nodes} causal nodes</span>
                    <span className="flex items-center gap-1">
                      Inspect <ArrowRight className="h-3.5 w-3.5" />
                    </span>
                  </div>
                </motion.div>
              );
            })}
          </div>
        </motion.div>
      </section>

      {/* BOTTOM CTA FOOTER */}
      <section className="mx-auto max-w-7xl px-6 pb-20 pt-8">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="glass-card flex flex-wrap items-center justify-between gap-6 rounded-3xl border border-indigo-500/30 bg-gradient-to-r from-indigo-950/45 via-slate-950/80 to-emerald-950/35 p-8"
        >
          <div>
            <div className="flex items-center gap-2 font-mono text-xs font-bold uppercase tracking-wider text-emerald-300">
              <Layers className="h-4 w-4" /> Ready for Interactive Demonstration
            </div>
            <h2 className="mt-1 font-display text-2xl font-extrabold text-white sm:text-3xl">
              Explore the 3D &amp; 2D CausalTwin Workbench
            </h2>
            <p className="mt-1 text-sm text-zinc-400">
              Launch Presenter Mode for a 3-minute guided pitch, orbit causal traps in 3D, or verify Pearl do-calculus on custom data.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={() => onEnterWorkbench("cnc_turbine", "twin", true)}
              className="flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-5 py-3.5 text-sm font-bold text-emerald-200 hover:bg-emerald-500/25 transition"
            >
              <Presentation className="h-4 w-4" />
              <span>Presenter Mode</span>
            </button>
            <button
              onClick={() => onEnterWorkbench("cnc_turbine", "twin")}
              className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 to-emerald-500 px-6 py-3.5 text-sm font-bold text-zinc-950 shadow-xl shadow-indigo-500/20 hover:brightness-110 transition"
            >
              <span>Launch Workbench</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </motion.div>
      </section>
    </div>
  );
};
