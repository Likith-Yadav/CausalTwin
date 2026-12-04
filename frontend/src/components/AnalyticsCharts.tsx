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
import { SEMANTIC } from "../theme/colors";
import { useTheme } from "../theme/ThemeContext";
import type { FullAnalysisResponse } from "../types/causal";

interface AnalyticsChartsProps {
  analysis: FullAnalysisResponse;
  compact?: boolean;
}

const getTooltipStyle = (isLight: boolean): React.CSSProperties =>
  isLight
    ? {
        backgroundColor: "#FFFFFF",
        border: "1px solid #CBD5E1",
        borderRadius: "8px",
        fontSize: "12px",
        color: "#0F172A",
      }
    : {
        backgroundColor: "#131514",
        border: "1px solid #353937",
        borderRadius: "8px",
        fontSize: "12px",
        color: "#F4F4F0",
      };

const renderCountLabel = (props: any) => {
  const { cx, cy, midAngle, innerRadius, outerRadius, value } = props;
  if (!value || value <= 0) return null;
  const RADIAN = Math.PI / 180;
  const r = innerRadius + (outerRadius - innerRadius) * 0.56;
  const x = cx + r * Math.cos(-midAngle * RADIAN);
  const y = cy + r * Math.sin(-midAngle * RADIAN);
  return (
    <text
      x={x}
      y={y}
      fill="#F4F4F0"
      textAnchor="middle"
      dominantBaseline="central"
      fontSize={12}
      fontWeight={700}
      fontFamily="JetBrains Mono, monospace"
    >
      {value}
    </text>
  );
};

export const EdgeDiscoveryPieChart: React.FC<{ analysis: FullAnalysisResponse }> = ({ analysis }) => {
  const { isLight } = useTheme();
  const data = useMemo(() => {
    const direct = analysis.causal_edges.filter((e) => e.is_direct_to_target).length;
    const indirectCausal = analysis.causal_edges.length - direct;
    const confounded = analysis.pruned_edges.filter((p) => p.category === "spurious_confounder").length;
    const mediated = analysis.pruned_edges.filter((p) => p.category === "indirect_mediated").length;
    const reverse = analysis.pruned_edges.filter((p) => p.category === "reverse_causality").length;
    const weak = analysis.pruned_edges.filter((p) => p.category === "insignificant").length;

    return [
      { name: "Direct Causes", value: direct, color: SEMANTIC.cause.solid },
      { name: "Upstream Causal Links", value: indirectCausal, color: SEMANTIC.mitigator.solid },
      { name: "Confounded / Symptom Traps", value: confounded + reverse, color: SEMANTIC.trap.solid },
      { name: "Mediated Shortcuts", value: mediated, color: "#64748b" },
      { name: "Weak Noise Filtered", value: weak, color: "#334155" },
    ].filter((d) => d.value > 0);
  }, [analysis]);

  const total = data.reduce((s, d) => s + d.value, 0);
  const kept = analysis.causal_edges.length;
  const pruned = analysis.pruned_edges.length;

  return (
    <div className="glass-card rounded-[22px] p-5">
      <div className="mb-2 flex items-start justify-between gap-3">
        <div>
          <h3 className="font-display text-sm font-bold text-[#F4F4F0]">
            {kept} Causal Links Kept · {pruned} Non-Causal Links Pruned
          </h3>
          <p className="mt-0.5 text-xs text-[#CBD5E1]">
            Direct cause counts vs. confounded traps &amp; neutral noise pruned by Fisher-Z &amp; PCMCI
          </p>
        </div>
        <span className="shrink-0 whitespace-nowrap rounded-full border border-[#2F3331] bg-[#0E100F] px-3 py-1 font-mono text-xs font-semibold text-indigo-300">
          {kept} / {total}
        </span>
      </div>

      <div className="relative h-[250px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="46%"
              innerRadius={56}
              outerRadius={88}
              paddingAngle={3}
              labelLine={false}
              label={renderCountLabel}
              isAnimationActive={false}
              stroke={isLight ? "#FFFFFF" : "#0E100F"}
              strokeWidth={2}
            >
              {data.map((entry) => (
                <Cell key={entry.name} fill={entry.color} />
              ))}
            </Pie>
            <Tooltip contentStyle={getTooltipStyle(isLight)} />
            <Legend
              verticalAlign="bottom"
              height={42}
              iconType="circle"
              wrapperStyle={{ fontSize: "12px", color: isLight ? "#334155" : "#CBD5E1" }}
            />
          </PieChart>
        </ResponsiveContainer>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center pb-10">
          <span className="font-mono text-2xl font-extrabold text-[#F4F4F0]">{total}</span>
          <span className="text-xs font-medium text-[#CBD5E1]">Pairs</span>
        </div>
      </div>
    </div>
  );
};

export const CausalVsMLBarChart: React.FC<{ analysis: FullAnalysisResponse }> = ({ analysis }) => {
  const rows = useMemo(() => {
    return [...analysis.baseline_vs_causal]
      .map((item) => {
        const cleanLabel = item.label.replace(" (Trap)", "").replace(" (Symptom)", "");
        const corrPct = Math.round(Math.abs(item.naive_corr) * 100);
        const atePts = Math.round(Math.abs(item.causal_ate) * 1000) / 10;
        const isTrap = Boolean(item.trap_warning);
        const isMitigator = item.causal_ate < -0.015;
        return {
          id: item.feature,
          label: cleanLabel,
          naiveCorr: item.naive_corr,
          corrPct,
          atePts,
          signedAtePts: Math.round(item.causal_ate * 1000) / 10,
          mlPct: Math.round(item.ml_importance * 100),
          isTrap,
          isMitigator,
          isDriver: item.is_causal_driver,
        };
      })
      .sort((a, b) => Math.max(b.corrPct, b.atePts * 3) - Math.max(a.corrPct, a.atePts * 3))
      .slice(0, 8);
  }, [analysis.baseline_vs_causal]);

  const topTrap = rows.find((r) => r.isTrap);
  const topDriver = rows.find((r) => r.isDriver);
  const takeawayTitle = topTrap
    ? `${topTrap.label}: r = ${topTrap.naiveCorr.toFixed(2)}, causal effect ${topTrap.atePts.toFixed(1)} pts`
    : topDriver
    ? `${topDriver.label}: causal ATE ${topDriver.signedAtePts >= 0 ? "+" : ""}${topDriver.signedAtePts.toFixed(1)} pts`
    : "Raw Correlation vs. True Causal Effect";

  const maxScale = Math.max(
    65,
    ...rows.map((r) => Math.max(r.corrPct, Math.round(r.atePts * 2.5)))
  );

  return (
    <div className="glass-card rounded-[22px] p-5">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="font-display text-sm font-bold text-[#F4F4F0]">{takeawayTitle}</h3>
          <p className="mt-0.5 text-xs text-[#CBD5E1]">
            Dumbbell gap between passive correlation (slate) and true <code className="font-mono text-indigo-300">do(X)</code> causal effect (hero)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs text-[#CBD5E1]">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-slate-500 ring-1 ring-slate-300/40" /> Raw |r|
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-indigo-400" /> Cause ATE
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" /> Mitigator ATE
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-rose-400" /> Trap (0pt)
          </span>
        </div>
      </div>

      <div className="space-y-2.5 rounded-2xl border border-[#222524] bg-[#0E100F] p-4">
        {rows.map((row) => {
          const corrPos = Math.min(92, (row.corrPct / maxScale) * 86 + 3);
          const ateScaled = Math.min(92, ((row.atePts * 2.5) / maxScale) * 86 + 3);
          const leftPos = Math.min(corrPos, ateScaled);
          const spanWidth = Math.max(0.5, Math.abs(corrPos - ateScaled));
          const heroColor = row.isTrap
            ? SEMANTIC.trap.hex
            : row.isMitigator
            ? SEMANTIC.mitigator.hex
            : row.isDriver
            ? SEMANTIC.cause.hex
            : SEMANTIC.neutral.hex;

          return (
            <div key={row.id} className="grid grid-cols-12 items-center gap-2 text-xs">
              <div className="col-span-4 flex items-center gap-1.5 truncate font-medium text-[#F4F4F0]">
                {row.isTrap && (
                  <span className="h-2 w-2 shrink-0 rounded-full bg-rose-400" title="Correlation Trap" />
                )}
                <span className="truncate">{row.label}</span>
              </div>

              <div className="col-span-5 relative h-6 flex items-center">
                <div className="h-px w-full bg-[#262928]" />
                {/* Connecting gap bar */}
                <div
                  className="absolute h-[2px] rounded-full"
                  style={{
                    left: `${leftPos}%`,
                    width: `${spanWidth}%`,
                    backgroundColor: row.isTrap ? "rgba(251, 113, 133, 0.55)" : "rgba(129, 140, 248, 0.55)",
                  }}
                />
                {/* Passive Raw |r| dot (muted grey/slate) */}
                <div
                  className="absolute h-3 w-3 -translate-x-1/2 rounded-full border border-slate-300/60 bg-slate-600"
                  style={{ left: `${corrPos}%` }}
                  title={`Raw Correlation |r| = ${(row.corrPct / 100).toFixed(2)}`}
                />
                {/* Hero Causal ATE dot */}
                <div
                  className="absolute h-3.5 w-3.5 -translate-x-1/2 rounded-full border-2 border-[#0E100F] shadow-sm"
                  style={{ left: `${ateScaled}%`, backgroundColor: heroColor }}
                  title={`Causal Effect = ${row.atePts.toFixed(1)} pts`}
                />
              </div>

              <div className="col-span-3 flex items-center justify-end gap-2 font-mono text-xs whitespace-nowrap">
                <span className="text-[#94A3B8]">r={(row.corrPct / 100).toFixed(2)}</span>
                <span
                  className="font-bold"
                  style={{ color: heroColor }}
                >
                  {row.isTrap ? "0.0pt" : `${row.atePts.toFixed(1)}pt`}
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export const MechanismR2Chart: React.FC<{ analysis: FullAnalysisResponse }> = ({ analysis }) => {
  const { isLight } = useTheme();
  const eqData = useMemo(
    () =>
      analysis.structural_equations.map((eq) => ({
        node: eq.node.replace(/_/g, " "),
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
      exogenous: SEMANTIC.neutral.mutedBar,
      event: SEMANTIC.event.solid,
      telemetry: SEMANTIC.cause.solid,
      symptom: SEMANTIC.trap.solid,
      target: SEMANTIC.mitigator.solid,
    };
    const labelMap: Record<string, string> = {
      exogenous: "External",
      event: "Event",
      telemetry: "Cause / State",
      symptom: "Trap",
      target: "Target",
    };
    return Object.entries(counts).map(([k, v]) => ({
      name: labelMap[k] || k,
      value: v,
      color: palette[k] || SEMANTIC.cause.solid,
    }));
  }, [analysis.nodes]);

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      <div className="glass-card rounded-[22px] p-5 lg:col-span-7">
        <h3 className="font-display text-sm font-bold text-[#F4F4F0]">
          Structural Equation Fit Across {eqData.length} Modeled Nodes (R²)
        </h3>
        <p className="mb-3 mt-0.5 text-xs text-[#CBD5E1]">
          Comparison between linear Ridge mechanism (slate) and full nonlinear SCM fit (indigo)
        </p>
        <div className="h-[240px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={eqData} margin={{ top: 8, right: 12, left: -10, bottom: 14 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={isLight ? "#E2E8F0" : "#262928"} vertical={false} />
              <XAxis
                dataKey="node"
                tick={{ fill: isLight ? "#334155" : "#CBD5E1", fontSize: 11 }}
                interval={0}
                angle={-14}
                textAnchor="end"
                height={50}
              />
              <YAxis domain={[0, 100]} unit="%" tick={{ fill: isLight ? "#64748B" : "#94A3B8", fontSize: 11 }} />
              <Tooltip contentStyle={getTooltipStyle(isLight)} />
              <Legend wrapperStyle={{ fontSize: "12px", color: isLight ? "#334155" : "#CBD5E1" }} />
              <Bar dataKey="linearR2" name="Linear Ridge R² %" fill={SEMANTIC.neutral.mutedBar} radius={[8, 8, 8, 8]} isAnimationActive={false} />
              <Bar dataKey="nonlinearR2" name="SCM Mechanism R² %" fill={SEMANTIC.cause.solid} radius={[8, 8, 8, 8]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="glass-card rounded-[22px] p-5 lg:col-span-5">
        <h3 className="font-display text-sm font-bold text-[#F4F4F0]">
          System Variable Roles ({analysis.nodes.length} Nodes)
        </h3>
        <p className="mb-3 mt-0.5 text-xs text-[#CBD5E1]">
          Unified color taxonomy separating levers, events, traps &amp; target failure
        </p>
        <div className="relative h-[240px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={nodeKindData}
                dataKey="value"
                nameKey="name"
                cx="50%"
                cy="46%"
                innerRadius={50}
                outerRadius={82}
                paddingAngle={3}
                labelLine={false}
                label={renderCountLabel}
                isAnimationActive={false}
                stroke={isLight ? "#FFFFFF" : "#0E100F"}
                strokeWidth={2}
              >
                {nodeKindData.map((d) => (
                  <Cell key={d.name} fill={d.color} />
                ))}
              </Pie>
              <Tooltip contentStyle={getTooltipStyle(isLight)} />
              <Legend verticalAlign="bottom" height={40} iconType="circle" wrapperStyle={{ fontSize: "12px", color: isLight ? "#334155" : "#CBD5E1" }} />
            </PieChart>
          </ResponsiveContainer>
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center pb-10">
            <span className="font-mono text-2xl font-extrabold text-[#F4F4F0]">{analysis.nodes.length}</span>
            <span className="text-xs font-medium text-[#CBD5E1]">Nodes</span>
          </div>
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
