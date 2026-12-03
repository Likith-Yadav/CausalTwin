import React, { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { FullAnalysisResponse } from "../types/causal";

interface AnalyticsChartsProps {
  analysis: FullAnalysisResponse;
  compact?: boolean;
}

const TOOLTIP_STYLE: React.CSSProperties = {
  backgroundColor: "rgba(11, 13, 20, 0.96)",
  border: "1px solid rgba(255, 255, 255, 0.12)",
  borderRadius: "10px",
  fontSize: "12px",
  color: "#f4f4f5",
};

export const EdgeDiscoveryPieChart: React.FC<{ analysis: FullAnalysisResponse }> = ({ analysis }) => {
  const data = useMemo(() => {
    const direct = analysis.causal_edges.filter((e) => e.is_direct_to_target).length;
    const indirectCausal = analysis.causal_edges.length - direct;
    const confounded = analysis.pruned_edges.filter((p) => p.category === "spurious_confounder").length;
    const mediated = analysis.pruned_edges.filter((p) => p.category === "indirect_mediated").length;
    const insig = analysis.pruned_edges.filter((p) => p.category === "insignificant").length;

    return [
      { name: "Direct Failure Causes", value: direct, color: "#6366f1" },
      { name: "Upstream Causal Links", value: indirectCausal, color: "#10b981" },
      { name: "Pruned Confounded Traps", value: confounded, color: "#f43f5e" },
      { name: "Pruned Mediated Shortcuts", value: mediated + insig, color: "#f59e0b" },
    ].filter((d) => d.value > 0);
  }, [analysis]);

  const total = data.reduce((s, d) => s + d.value, 0);

  return (
    <div className="glass-card rounded-2xl p-5">
      <div className="mb-2 flex items-center justify-between gap-3">
        <div>
          <h3 className="font-display text-sm font-bold text-white">
            Causal Filtering Breakdown
          </h3>
          <p className="text-xs text-zinc-400">
            Verified DAG mechanisms vs. spurious correlations pruned by Fisher-Z &amp; PCMCI
          </p>
        </div>
        <span className="shrink-0 whitespace-nowrap rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-0.5 font-mono text-xs font-semibold text-indigo-300">
          {analysis.causal_edges.length} kept · {analysis.pruned_edges.length} pruned
        </span>
      </div>

      <div className="relative h-[240px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="48%"
              innerRadius={58}
              outerRadius={86}
              paddingAngle={4}
              animationDuration={450}
              stroke="rgba(6,7,11,0.9)"
              strokeWidth={2}
            >
              {data.map((entry) => (
                <Cell key={entry.name} fill={entry.color} />
              ))}
            </Pie>
            <Tooltip contentStyle={TOOLTIP_STYLE} />
            <Legend
              verticalAlign="bottom"
              height={36}
              iconType="circle"
              wrapperStyle={{ fontSize: "11px", color: "#d4d4d8" }}
            />
          </PieChart>
        </ResponsiveContainer>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center pb-8">
          <span className="font-mono text-2xl font-extrabold text-white">{total}</span>
          <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
            Links Tested
          </span>
        </div>
      </div>
    </div>
  );
};

export const CausalVsMLBarChart: React.FC<{ analysis: FullAnalysisResponse }> = ({ analysis }) => {
  const data = useMemo(
    () =>
      analysis.baseline_vs_causal.map((item) => ({
        name: item.label.replace(" (Trap)", "").replace(" (Symptom)", ""),
        naiveCorr: Math.round(Math.abs(item.naive_corr) * 100),
        mlImp: Math.round(item.ml_importance * 100),
        causalAte: Math.round(Math.abs(item.causal_ate) * 100),
        isTrap: Boolean(item.trap_warning),
      })),
    [analysis.baseline_vs_causal]
  );

  return (
    <div className="glass-card rounded-2xl p-5">
      <div className="mb-2 flex items-center justify-between gap-2">
        <div>
          <h3 className="font-display text-sm font-bold text-white">
            Naive ML Importance vs. True Causal ATE
          </h3>
          <p className="text-xs text-zinc-400">
            Correlation &amp; ML rank traps highly (amber/rose), while do-calculus ATE isolates real levers (emerald)
          </p>
        </div>
      </div>

      <div className="h-[240px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 10, right: 12, left: -12, bottom: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" vertical={false} />
            <XAxis
              dataKey="name"
              tick={{ fill: "#a1a1aa", fontSize: 10 }}
              interval={0}
              angle={-16}
              textAnchor="end"
              height={46}
            />
            <YAxis tick={{ fill: "#a1a1aa", fontSize: 10 }} unit="%" />
            <Tooltip contentStyle={TOOLTIP_STYLE} />
            <Legend wrapperStyle={{ fontSize: "11px" }} />
            <Bar dataKey="naiveCorr" name="Raw |Corr| %" fill="#f59e0b" radius={[4, 4, 0, 0]} />
            <Bar dataKey="mlImp" name="ML Importance %" fill="#6366f1" radius={[4, 4, 0, 0]} />
            <Bar dataKey="causalAte" name="Causal |ATE| pts" fill="#10b981" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

export const MechanismR2Chart: React.FC<{ analysis: FullAnalysisResponse }> = ({ analysis }) => {
  const eqData = useMemo(
    () =>
      analysis.structural_equations.map((eq) => ({
        node: eq.node.replace("_", " "),
        linearR2: Math.round(eq.r2_score * 100),
        nonlinearR2: Math.round((eq.nonlinear_r2 ?? eq.r2_score) * 100),
      })),
    [analysis.structural_equations]
  );

  const nodeKindData = useMemo(() => {
    const counts: Record<string, number> = {};
    analysis.nodes.forEach((n) => {
      counts[n.kind] = (counts[n.kind] || 0) + 1;
    });
    const palette: Record<string, string> = {
      exogenous: "#71717a",
      event: "#f59e0b",
      telemetry: "#6366f1",
      symptom: "#f43f5e",
      target: "#10b981",
    };
    return Object.entries(counts).map(([k, v]) => ({
      name: k.toUpperCase(),
      value: v,
      color: palette[k] || "#818cf8",
    }));
  }, [analysis.nodes]);

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      <div className="glass-card rounded-2xl p-5 lg:col-span-7">
        <h3 className="font-display text-sm font-bold text-white">
          Structural Mechanism Fit (Linear Ridge vs. Nonlinear GBR R²)
        </h3>
        <p className="mb-3 text-xs text-zinc-400">
          Goodness-of-fit across every learned causal node equation in the Structural Causal Model
        </p>
        <div className="h-[230px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={eqData} margin={{ top: 8, right: 12, left: -10, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" vertical={false} />
              <XAxis dataKey="node" tick={{ fill: "#a1a1aa", fontSize: 10 }} interval={0} angle={-14} textAnchor="end" height={44} />
              <YAxis domain={[0, 100]} unit="%" tick={{ fill: "#a1a1aa", fontSize: 10 }} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: "11px" }} />
              <Bar dataKey="linearR2" name="Linear Ridge R² %" fill="#6366f1" radius={[4, 4, 0, 0]} />
              <Bar dataKey="nonlinearR2" name="Nonlinear GBR R² %" fill="#10b981" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="glass-card rounded-2xl p-5 lg:col-span-5">
        <h3 className="font-display text-sm font-bold text-white">
          System Node Taxonomy ({analysis.nodes.length} Variables)
        </h3>
        <p className="mb-3 text-xs text-zinc-400">
          Separation of external drivers, event hazards, physical states, traps &amp; failure target
        </p>
        <div className="h-[230px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={nodeKindData}
                dataKey="value"
                nameKey="name"
                cx="50%"
                cy="48%"
                innerRadius={48}
                outerRadius={78}
                paddingAngle={4}
                animationDuration={450}
                stroke="rgba(6,7,11,0.9)"
              >
                {nodeKindData.map((d) => (
                  <Cell key={d.name} fill={d.color} />
                ))}
              </Pie>
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend verticalAlign="bottom" height={34} iconType="circle" wrapperStyle={{ fontSize: "10.5px" }} />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};

export const AnalyticsDashboard: React.FC<AnalyticsChartsProps> = ({ analysis }) => {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <EdgeDiscoveryPieChart analysis={analysis} />
        <CausalVsMLBarChart analysis={analysis} />
      </div>
      <MechanismR2Chart analysis={analysis} />
    </div>
  );
};
