import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Box,
  Eye,
  EyeOff,
  Grid2X2,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Scissors,
  Sparkles,
  Square,
  Wand2,
  Zap,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { SEMANTIC } from "../theme/colors";
import { useTheme } from "../theme/ThemeContext";
import type {
  CausalEdge,
  CorrelationEdge,
  NodeInterventionDelta,
  NodeMetadata,
  PrunedEdgeLog,
  RootCauseAttribution,
  StructuralHealthSummary,
} from "../types/causal";
import { CausalGraph3D } from "./CausalGraph3D";

export type GraphMode = "causal" | "traps" | "correlation";
export type RenderView = "2d" | "3d";

interface CausalGraphCanvasProps {
  nodes: NodeMetadata[];
  causalEdges: CausalEdge[];
  correlationEdges: CorrelationEdge[];
  prunedEdges: PrunedEdgeLog[];
  targetNode: string;
  mode: GraphMode;
  onChangeMode: (m: GraphMode) => void;
  renderView?: RenderView;
  onChangeRenderView?: (v: RenderView) => void;
  selectedNodeId: string | null;
  selectedEdgeKey: string | null;
  highlightedPair: [string, string] | null;
  onSelectNode: (id: string) => void;
  onSelectEdge: (edge: CausalEdge | null) => void;
  interventions?: Record<string, number>;
  severedEdges?: string[][];
  nodeDeltas?: NodeInterventionDelta[];
  emergingEdgeKeys?: string[];
  onResetInterventions?: () => void;
  isSimulation?: boolean;
  isStreaming?: boolean;
  onToggleStream?: () => void;
  onTriggerShock?: () => void;
  riskPct?: number;
  postRiskPct?: number;
  onApplyMinimalFix?: () => void;
  rootCauseAttribution?: RootCauseAttribution[];
  structuralHealth?: StructuralHealthSummary | null;
}

interface Pos {
  x: number;
  y: number;
  col: number;
}

// Full-canvas Starry Night nodes with generous >=88px column gaps & clean curves
const NODE_W = 176;
const NODE_H = 74;

function computeLayeredLayout(
  nodes: NodeMetadata[],
  edges: CausalEdge[],
  targetNode: string
): Record<string, Pos> {
  const nodeIds = nodes.map((n) => n.id);
  const metaMap = new Map(nodes.map((n) => [n.id, n]));
  const parents = new Map<string, string[]>();
  const children = new Map<string, string[]>();
  nodeIds.forEach((id) => {
    parents.set(id, []);
    children.set(id, []);
  });

  edges.forEach((e) => {
    if (parents.has(e.target) && children.has(e.source)) {
      parents.get(e.target)!.push(e.source);
      children.get(e.source)!.push(e.target);
    }
  });

  const depth = new Map<string, number>();
  const visiting = new Set<string>();

  const getDepth = (id: string): number => {
    if (depth.has(id)) return depth.get(id)!;
    if (visiting.has(id)) return 0;
    visiting.add(id);
    const pars = parents.get(id) || [];
    const d = pars.length === 0 ? 0 : Math.max(...pars.map((p) => getDepth(p) + 1));
    visiting.delete(id);
    depth.set(id, d);
    return d;
  };

  nodeIds.forEach((id) => getDepth(id));

  let maxDepth = Math.max(1, ...Array.from(depth.values()));
  if (depth.has(targetNode)) {
    const othersMax = Math.max(
      1,
      ...nodeIds.filter((id) => id !== targetNode).map((id) => depth.get(id) ?? 0)
    );
    const targetDepth = Math.max(depth.get(targetNode) ?? 1, othersMax + 1);
    depth.set(targetNode, targetDepth);
    maxDepth = targetDepth;
  }

  nodes.forEach((n) => {
    if (n.id !== targetNode && n.kind === "symptom" && (parents.get(n.id) || []).length === 0) {
      depth.set(n.id, Math.max(1, maxDepth - 1));
    }
  });

  const cols = new Map<number, string[]>();
  nodeIds.forEach((id) => {
    const c = depth.get(id) ?? 0;
    const arr = cols.get(c) || [];
    arr.push(id);
    cols.set(c, arr);
  });

  const sortedColKeys = Array.from(cols.keys()).sort((a, b) => a - b);
  const colRank = new Map<number, number>();
  sortedColKeys.forEach((c, idx) => colRank.set(c, idx));

  const colSpacing = sortedColKeys.length >= 6 ? 256 : sortedColKeys.length <= 4 ? 298 : 276;
  const kindOrder = (id: string) => {
    const k = metaMap.get(id)?.kind;
    if (k === "exogenous") return 0;
    if (k === "event") return 1;
    if (k === "telemetry") return 2;
    if (k === "symptom") return 4;
    return 3;
  };

  const yPos = new Map<string, number>();
  sortedColKeys.forEach((c) => {
    const rank = colRank.get(c) ?? 0;
    const group = [...(cols.get(c) || [])].sort((a, b) => kindOrder(a) - kindOrder(b));

    if (group.length === 1) {
      const id = group[0];
      const meta = metaMap.get(id);
      if (id === targetNode) {
        yPos.set(id, -20);
      } else if (meta?.kind === "symptom") {
        yPos.set(id, 195);
      } else {
        yPos.set(id, rank % 2 === 0 ? -125 : 35);
      }
    } else {
      const rowGap = group.length === 2 ? 270 : Math.min(205, 420 / Math.max(1, group.length - 1));
      const totalH = (group.length - 1) * rowGap;
      group.forEach((id, idx) => {
        yPos.set(id, -totalH / 2 + idx * rowGap);
      });
    }
  });

  for (let pass = 0; pass < 2; pass++) {
    sortedColKeys.forEach((c) => {
      const group = cols.get(c) || [];
      if (group.length <= 1) return;
      group.sort((a, b) => {
        const ka = kindOrder(a);
        const kb = kindOrder(b);
        if (ka !== kb && (ka === 4 || kb === 4)) return ka - kb;
        const pa = parents.get(a) || [];
        const pb = parents.get(b) || [];
        const ya = pa.length
          ? pa.reduce((s, p) => s + (yPos.get(p) ?? 0), 0) / pa.length
          : yPos.get(a) ?? 0;
        const yb = pb.length
          ? pb.reduce((s, p) => s + (yPos.get(p) ?? 0), 0) / pb.length
          : yPos.get(b) ?? 0;
        return ya - yb;
      });
      const rowGap = group.length === 2 ? 270 : Math.min(205, 420 / Math.max(1, group.length - 1));
      const totalH = (group.length - 1) * rowGap;
      group.forEach((id, idx) => yPos.set(id, -totalH / 2 + idx * rowGap));
    });
  }

  const out: Record<string, Pos> = {};
  sortedColKeys.forEach((c) => {
    const rank = colRank.get(c) ?? 0;
    const x = rank * colSpacing;
    const group = cols.get(c) || [];
    group.forEach((id) => {
      out[id] = { x, y: yPos.get(id) ?? 0, col: rank };
    });
  });

  return out;
}

export const CausalGraphCanvas: React.FC<CausalGraphCanvasProps> = ({
  nodes,
  causalEdges,
  correlationEdges,
  prunedEdges,
  targetNode,
  mode,
  onChangeMode,
  renderView,
  onChangeRenderView,
  selectedNodeId,
  selectedEdgeKey,
  highlightedPair,
  onSelectNode,
  onSelectEdge,
  interventions = {},
  severedEdges = [],
  nodeDeltas = [],
  emergingEdgeKeys = [],
  onResetInterventions,
  isSimulation = false,
  isStreaming = false,
  onToggleStream,
  onTriggerShock,
  riskPct,
  postRiskPct,
  onApplyMinimalFix,
  rootCauseAttribution = [],
  structuralHealth = null,
}) => {
  const { isLight } = useTheme();
  const defaultPositions = useMemo(
    () => computeLayeredLayout(nodes, causalEdges, targetNode),
    [nodes, causalEdges, targetNode]
  );

  const [positions, setPositions] = useState<Record<string, Pos>>(defaultPositions);
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [hoveredEdgeKey, setHoveredEdgeKey] = useState<string | null>(null);
  const [showAllWeights, setShowAllWeights] = useState<boolean>(false);
  const [zoom, setZoom] = useState<number>(1.0);
  const [internalView, setInternalView] = useState<RenderView>("2d");
  const svgRef = useRef<SVGSVGElement | null>(null);

  // Animated 10-second causal pruning story state (-1 = inactive)
  const [pruneAnimStep, setPruneAnimStep] = useState<number>(-1);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  useEffect(() => {
    if (!isFullscreen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setIsFullscreen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isFullscreen]);

  const activeView = renderView ?? internalView;
  const setActiveView = (v: RenderView) => {
    setInternalView(v);
    onChangeRenderView?.(v);
  };

  useEffect(() => {
    setPositions(defaultPositions);
    setZoom(1.0);
    setDraggingId(null);
    setHoveredNodeId(null);
    setHoveredEdgeKey(null);
    setPruneAnimStep(-1);
  }, [defaultPositions]);

  // Run 4-stage pruning animation sequence when triggered (step -> opacity drop + flowing causal paths)
  useEffect(() => {
    if (pruneAnimStep < 0) return;
    if (pruneAnimStep >= 4) {
      const doneTimer = window.setTimeout(() => setPruneAnimStep(-1), 2600);
      return () => window.clearTimeout(doneTimer);
    }
    const durations: Record<number, number> = { 0: 1700, 1: 2100, 2: 2400, 3: 2400 };
    const nextTimer = window.setTimeout(() => {
      setPruneAnimStep((s) => s + 1);
    }, durations[pruneAnimStep] ?? 2000);
    return () => window.clearTimeout(nextTimer);
  }, [pruneAnimStep]);

  const deltaMap = useMemo(() => {
    const m: Record<string, NodeInterventionDelta> = {};
    nodeDeltas.forEach((d) => (m[d.node_id] = d));
    return m;
  }, [nodeDeltas]);

  const severedSet = useMemo(
    () => new Set(severedEdges.map(([u, v]) => `${u}->${v}`)),
    [severedEdges]
  );
  const emergingSet = useMemo(() => new Set(emergingEdgeKeys), [emergingEdgeKeys]);

  const focusNode = hoveredNodeId || selectedNodeId;
  const connectedNodes = useMemo(() => {
    if (!focusNode) return null;
    const set = new Set<string>([focusNode]);
    causalEdges.forEach((e) => {
      if (e.source === focusNode) set.add(e.target);
      if (e.target === focusNode) set.add(e.source);
    });
    return set;
  }, [focusNode, causalEdges]);

  const hasIntervention = Object.keys(interventions).length > 0;
  const targetDelta = deltaMap[targetNode];
  const isTargetFixed = Boolean(hasIntervention && targetDelta && targetDelta.delta <= -0.015);

  const prunedPairMap = useMemo(() => {
    const m = new Map<string, PrunedEdgeLog>();
    prunedEdges.forEach((p) => {
      m.set(`${p.source}->${p.target}`, p);
      m.set(`${p.target}->${p.source}`, p);
    });
    return m;
  }, [prunedEdges]);

  // Clean Orthogonal Rounded Bus-Channel Edge Router (horizontal ports, staggered parallel trunks, clean overhead/underneath skip highways)
  const buildSmoothEdge = (u: string, v: string, directed: boolean, laneIdx = 0) => {
    const p1 = positions[u];
    const p2 = positions[v];
    if (!p1 || !p2) return null;

    const goingRight = p2.x >= p1.x;
    const sX = goingRight ? 1 : -1;
    const x1 = goingRight ? p1.x + NODE_W / 2 : p1.x - NODE_W / 2;
    const y1 = p1.y;
    const x2 = goingRight
      ? p2.x - NODE_W / 2 - (directed ? 8 : 0)
      : p2.x + NODE_W / 2 + (directed ? 8 : 0);
    const y2 = p2.y;

    const minXSpan = Math.min(p1.x, p2.x) + NODE_W * 0.48;
    const maxXSpan = Math.max(p1.x, p2.x) - NODE_W * 0.48;

    const blockers = Object.entries(positions)
      .filter(([nid, pos]) => nid !== u && nid !== v && pos.x >= minXSpan && pos.x <= maxXSpan)
      .map(([, pos]) => pos);

    const hitBlockers = blockers.filter(
      (b) =>
        b.y + NODE_H / 2 + 16 >= Math.min(y1, y2) &&
        b.y - NODE_H / 2 - 16 <= Math.max(y1, y2)
    );

    if (hitBlockers.length > 0 && Math.abs(x2 - x1) > 72) {
      const minTop = Math.min(...hitBlockers.map((b) => b.y - NODE_H / 2));
      const maxBot = Math.max(...hitBlockers.map((b) => b.y + NODE_H / 2));
      const midY = (y1 + y2) / 2;
      const stagger = (laneIdx % 4) * 10;
      const goAboveY = minTop - 38 - stagger;
      const goBelowY = maxBot + 38 + stagger;
      const busY = Math.abs(goAboveY - midY) <= Math.abs(goBelowY - midY) ? goAboveY : goBelowY;

      const gapOff = 24 + (laneIdx % 3) * 8;
      const mx1 = x1 + sX * gapOff;
      const mx2 = x2 - sX * gapOff;

      const sY1 = busY >= y1 ? 1 : -1;
      const sY2 = y2 >= busY ? 1 : -1;
      const r1 = Math.min(10, Math.abs(mx1 - x1) * 0.45, Math.abs(busY - y1) * 0.45);
      const r2 = Math.min(10, Math.abs(mx2 - mx1) * 0.3, Math.abs(busY - y1) * 0.45);
      const r3 = Math.min(10, Math.abs(mx2 - mx1) * 0.3, Math.abs(y2 - busY) * 0.45);
      const r4 = Math.min(10, Math.abs(x2 - mx2) * 0.45, Math.abs(y2 - busY) * 0.45);

      const d = [
        `M ${x1} ${y1}`,
        `L ${mx1 - sX * r1} ${y1}`,
        `Q ${mx1} ${y1}, ${mx1} ${y1 + sY1 * r1}`,
        `L ${mx1} ${busY - sY1 * r2}`,
        `Q ${mx1} ${busY}, ${mx1 + sX * r2} ${busY}`,
        `L ${mx2 - sX * r3} ${busY}`,
        `Q ${mx2} ${busY}, ${mx2} ${busY + sY2 * r3}`,
        `L ${mx2} ${y2 - sY2 * r4}`,
        `Q ${mx2} ${y2}, ${mx2 + sX * r4} ${y2}`,
        `L ${x2} ${y2}`,
      ].join(" ");

      return { d, labelX: (mx1 + mx2) / 2, labelY: busY, peakY: busY };
    }

    if (Math.abs(y2 - y1) <= 4) {
      return {
        d: `M ${x1} ${y1} L ${x2} ${y2}`,
        labelX: (x1 + x2) / 2,
        labelY: (y1 + y2) / 2,
        peakY: y1,
      };
    }

    // Standard rounded orthogonal step through the column gap lane
    const laneRatio = 0.25 + (laneIdx % 6) * 0.1;
    const midX = x1 + (x2 - x1) * laneRatio;
    const sY = y2 >= y1 ? 1 : -1;
    const r = Math.min(
      11,
      Math.abs(midX - x1) * 0.45,
      Math.abs(x2 - midX) * 0.45,
      Math.abs(y2 - y1) * 0.45
    );

    const d = [
      `M ${x1} ${y1}`,
      `L ${midX - sX * r} ${y1}`,
      `Q ${midX} ${y1}, ${midX} ${y1 + sY * r}`,
      `L ${midX} ${y2 - sY * r}`,
      `Q ${midX} ${y2}, ${midX + sX * r} ${y2}`,
      `L ${x2} ${y2}`,
    ].join(" ");

    return { d, labelX: midX, labelY: (y1 + y2) / 2, peakY: (y1 + y2) / 2 };
  };

  // Compute balanced SVG viewBox centered symmetrically around nodes + orthogonal buses
  const viewBox = useMemo(() => {
    const posList = Object.values(positions);
    if (posList.length === 0) return { x: -40, y: -240, w: 900, h: 520 };

    let minX = Math.min(...posList.map((p) => p.x - NODE_W / 2));
    let maxX = Math.max(...posList.map((p) => p.x + NODE_W / 2));
    let minY = Math.min(...posList.map((p) => p.y - NODE_H / 2));
    let maxY = Math.max(...posList.map((p) => p.y + NODE_H / 2));

    causalEdges.forEach((e, idx) => {
      const geom = buildSmoothEdge(e.source, e.target, true, idx);
      if (geom) {
        minY = Math.min(minY, geom.peakY - 22);
        maxY = Math.max(maxY, geom.peakY + 22);
      }
    });

    const padX = 24;
    const padTop = 48;
    const padBottom = 46;
    return {
      x: minX - padX,
      y: minY - padTop,
      w: Math.max(460, maxX - minX + padX * 2),
      h: Math.max(360, maxY - minY + padTop + padBottom),
    };
  }, [positions, causalEdges]);

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingId || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const scaleX = viewBox.w / rect.width / zoom;
    const scaleY = viewBox.h / rect.height / zoom;
    const x = viewBox.x + (e.clientX - rect.left) * scaleX;
    const y = viewBox.y + (e.clientY - rect.top) * scaleY;
    setPositions((prev) => ({
      ...prev,
      [draggingId]: { ...(prev[draggingId] || { col: 0 }), x, y },
    }));
  };

  // Strict 5-color semantic styling for every node
  const getNodeStyle = (n: NodeMetadata) => {
    const isIntervened = n.id in interventions;
    const delta = deltaMap[n.id];
    const inWave = delta && delta.wave_depth > 0 && Math.abs(delta.delta) > 1e-3;

    // Payoff moment: Target failure node illuminates bright Emerald when risk drops!
    if (n.id === targetNode) {
      if (isTargetFixed) {
        return {
          border: SEMANTIC.mitigator.border,
          fill: isLight ? "#ECFDF5" : "#0B291E",
          dot: SEMANTIC.mitigator.hex,
          role: "VERIFIED FIX",
          dashed: false,
        };
      }
      return {
        border: SEMANTIC.trap.border,
        fill: isLight ? "#FFF1F2" : SEMANTIC.trap.fill,
        dot: SEMANTIC.trap.hex,
        role: "TARGET",
        dashed: false,
      };
    }
    if (isIntervened) {
      return {
        border: SEMANTIC.cause.border,
        fill: isLight ? "#EEF2FF" : "#1E2144",
        dot: SEMANTIC.cause.hex,
        role: "INTERVENTION",
        dashed: false,
      };
    }
    if (n.kind === "event") {
      return {
        border: SEMANTIC.event.border,
        fill: isLight ? "#FFFBEB" : SEMANTIC.event.fill,
        dot: SEMANTIC.event.hex,
        role: "EVENT",
        dashed: false,
      };
    }
    if (n.kind === "symptom") {
      return {
        border: SEMANTIC.trap.border,
        fill: isLight ? "#FFF1F2" : SEMANTIC.trap.fill,
        dot: SEMANTIC.trap.hex,
        role: "TRAP",
        dashed: true,
      };
    }
    if (inWave) {
      return {
        border: SEMANTIC.mitigator.border,
        fill: isLight ? "#ECFDF5" : SEMANTIC.mitigator.fill,
        dot: SEMANTIC.mitigator.hex,
        role: n.actionable ? "CONTROL" : "MITIGATED",
        dashed: false,
      };
    }
    if (n.kind === "exogenous") {
      return {
        border: SEMANTIC.neutral.border,
        fill: isLight ? "#F8FAFC" : SEMANTIC.neutral.fill,
        dot: SEMANTIC.neutral.hex,
        role: "EXTERNAL",
        dashed: false,
      };
    }
    return {
      border: n.actionable ? SEMANTIC.cause.border : isLight ? "#94A3B8" : "#475569",
      fill: isLight
        ? n.actionable
          ? "#EEF2FF"
          : "#FFFFFF"
        : n.actionable
        ? SEMANTIC.cause.fill
        : "#15181C",
      dot: n.actionable ? SEMANTIC.cause.hex : SEMANTIC.neutral.hex,
      role: n.actionable ? "CAUSE LEVER" : "STATE",
      dashed: false,
    };
  };

  // Top meaningful spurious correlation edges (never 19 overlapping spaghetti lines)
  const topSpuriousCorrs = useMemo(() => {
    const scored = correlationEdges
      .filter((c) => c.is_spurious)
      .sort((a, b) => Math.abs(b.corr) - Math.abs(a.corr));
    return scored.slice(0, 8);
  }, [correlationEdges]);

  const topPrunedHeadline = useMemo(() => {
    const conf = prunedEdges.find((p) => p.category === "spurious_confounder" && Math.abs(p.raw_corr) >= 0.25);
    return conf || prunedEdges[0] || null;
  }, [prunedEdges]);

  const pruneNarratives: Record<number, string> = {
    0: `Step 1/4 · Dense Correlation Web (${correlationEdges.length} raw links look entangled)`,
    1: "Step 2/4 · Weak Shortcuts Fade (partial correlation drops unused links)",
    2: topPrunedHeadline
      ? `Step 3/4 · Traps Dim Out (${topPrunedHeadline.source} → ${topPrunedHeadline.target}: r=${topPrunedHeadline.raw_corr.toFixed(2)} → ${topPrunedHeadline.partial_corr.toFixed(2)})`
      : "Step 3/4 · Spurious traps dim while true causal flow lights up",
    3: `Step 4/4 · Clean Causal DAG Flowing (${causalEdges.length} verified edges active)`,
    4: `Pruning Complete · ${prunedEdges.length} non-causal links stripped`,
  };

  const effectiveMode: GraphMode =
    pruneAnimStep === 0 || pruneAnimStep === 1
      ? "correlation"
      : pruneAnimStep === 2
      ? "traps"
      : pruneAnimStep >= 3
      ? "causal"
      : mode;

  return (
    <div
      className={
        isFullscreen
          ? "fixed inset-0 z-50 flex flex-col overflow-hidden bg-[#0B0C0B]"
          : "glass-panel flex h-full min-h-[340px] flex-col overflow-hidden rounded-[22px]"
      }
    >
      {/* Compact Architectural Bento Toolbar */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#222524] bg-[#121413] px-3.5 py-2">
        <div className="flex flex-wrap items-center gap-2">
          <div data-tour="graph-modes" className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-full border border-[#262928] bg-[#0B0C0B] p-0.5 text-xs">
              {(
                [
                  ["causal", "Causal Graph"],
                  ["traps", `Pruned (${prunedEdges.length})`],
                  ["correlation", "Raw Correlation"],
                ] as [GraphMode, string][]
              ).map(([m, label]) => (
                <button
                  key={m}
                  onClick={() => {
                    setPruneAnimStep(-1);
                    onChangeMode(m);
                  }}
                  className={`rounded-full px-3 py-1 font-medium transition ${
                    effectiveMode === m
                      ? m === "traps"
                        ? "bg-rose-500/25 text-rose-200"
                        : m === "correlation"
                        ? "bg-[#2C312F] text-[#F4F4F0]"
                        : "bg-[#F4F4F0] font-semibold text-[#0B0C0B]"
                      : "text-[#CBD5E1] hover:text-[#F4F4F0]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="flex rounded-full border border-[#262928] bg-[#0B0C0B] p-0.5 text-xs">
              <button
                onClick={() => setActiveView("2d")}
                className={`flex items-center gap-1 rounded-full px-3 py-1 font-medium transition ${
                  activeView === "2d"
                    ? "bg-[#262928] text-[#F4F4F0]"
                    : "text-[#CBD5E1] hover:text-[#F4F4F0]"
                }`}
              >
                <Grid2X2 className="h-3.5 w-3.5" />
                <span>2D Map</span>
              </button>
              <button
                onClick={() => setActiveView("3d")}
                className={`flex items-center gap-1 rounded-full px-3 py-1 font-medium transition ${
                  activeView === "3d"
                    ? "bg-indigo-500/25 text-indigo-200"
                    : "text-[#CBD5E1] hover:text-[#F4F4F0]"
                }`}
              >
                <Box className="h-3.5 w-3.5" />
                <span>3D Depth</span>
              </button>
            </div>
          </div>

          {activeView === "2d" && (
            <button
              onClick={() => setShowAllWeights((v) => !v)}
              className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition ${
                showAllWeights
                  ? "border-indigo-500/50 bg-indigo-500/15 text-indigo-200"
                  : "border-[#262928] bg-[#151817] text-[#CBD5E1] hover:text-[#F4F4F0]"
              }`}
            >
              {showAllWeights ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              <span>Weights</span>
            </button>
          )}

          <button
            onClick={() => setPruneAnimStep((s) => (s >= 0 ? -1 : 0))}
            className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition ${
              pruneAnimStep >= 0
                ? "border-rose-500/50 bg-rose-500/15 text-rose-200"
                : "border-[#262928] bg-[#151817] text-[#CBD5E1] hover:text-[#F4F4F0]"
            }`}
            title="Watch unused correlation links fade out while true causal flow lights up"
          >
            {pruneAnimStep >= 0 ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5 text-emerald-400" />}
            <span>{pruneAnimStep >= 0 ? "Stop Story" : "Animate Pruning"}</span>
          </button>

          {hasIntervention && (
            <span className="flex items-center gap-1 rounded-full border border-indigo-500/40 bg-indigo-500/15 px-3 py-0.5 font-mono text-xs font-medium text-indigo-200">
              <Scissors className="h-3.5 w-3.5" />
              {severedEdges.length > 0 ? `${severedEdges.length} Cut` : "do(X) Fixed"}
            </span>
          )}
        </div>

        <div data-tour="graph-actions" className="flex flex-wrap items-center gap-1.5">
          {isSimulation && onToggleStream && onTriggerShock && (
            <div className="flex items-center gap-1.5 pr-1">
              <button
                onClick={onToggleStream}
                className={`flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-medium transition ${
                  isStreaming
                    ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                    : "border-[#262928] bg-[#151817] text-[#CBD5E1] hover:text-[#F4F4F0]"
                }`}
              >
                {isStreaming ? (
                  <>
                    <Square className="h-3 w-3 fill-current" />
                    <Radio className="h-3.5 w-3.5 animate-pulse" />
                    <span>Live</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3 w-3 fill-current" />
                    <span>Stream</span>
                  </>
                )}
              </button>
              <button
                onClick={onTriggerShock}
                className="flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-300 hover:bg-amber-500/20"
              >
                <Zap className="h-3.5 w-3.5" />
                <span>Shock</span>
              </button>
            </div>
          )}

          {hasIntervention && onResetInterventions && (
            <button
              onClick={onResetInterventions}
              className="flex items-center gap-1 rounded-full border border-[#353937] bg-[#151817] px-3 py-1 text-xs font-medium text-[#CBD5E1] hover:text-[#F4F4F0]"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset
            </button>
          )}

          {activeView === "2d" && (
            <div className="flex items-center gap-0.5 rounded-full border border-[#262928] bg-[#0B0C0B] px-1.5 py-0.5">
              <button
                onClick={() => setZoom((z) => Math.max(0.85, +(z - 0.1).toFixed(2)))}
                className="rounded-full p-1 text-[#CBD5E1] hover:bg-[#1E2220] hover:text-[#F4F4F0]"
                title="Zoom Out"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => setZoom((z) => Math.min(1.35, +(z + 0.1).toFixed(2)))}
                className="rounded-full p-1 text-[#CBD5E1] hover:bg-[#1E2220] hover:text-[#F4F4F0]"
                title="Zoom In"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => {
                  setPositions(defaultPositions);
                  setZoom(1.0);
                }}
                className="rounded-full p-1 text-[#CBD5E1] hover:bg-[#1E2220] hover:text-indigo-300"
                title="Fit to Canvas"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {isFullscreen && typeof riskPct === "number" && (
            <div className="flex items-center gap-2 rounded-full border border-[#262928] bg-[#151817] px-3 py-1 text-xs">
              <span className="font-mono text-[#CBD5E1]">
                Risk:{" "}
                <strong className={hasIntervention && (postRiskPct ?? riskPct) <= 20 ? "text-emerald-400" : "text-rose-400"}>
                  {(hasIntervention && typeof postRiskPct === "number" ? postRiskPct : riskPct).toFixed(1)}%
                </strong>
              </span>
              {!hasIntervention && onApplyMinimalFix && (
                <button
                  type="button"
                  onClick={onApplyMinimalFix}
                  className="inline-flex items-center gap-1 rounded-full bg-emerald-500 px-2.5 py-0.5 text-[11px] font-bold text-[#0B0C0B] hover:bg-emerald-400"
                >
                  <Wand2 className="h-3 w-3" />
                  Apply Fix
                </button>
              )}
            </div>
          )}

          <button
            type="button"
            onClick={() => setIsFullscreen((f) => !f)}
            title={isFullscreen ? "Exit Full Screen (Esc)" : "Full Screen Explorer"}
            className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition ${
              isFullscreen
                ? "border-emerald-400/50 bg-[#0E1A16] text-emerald-200 hover:bg-emerald-500/20"
                : "border-[#262928] bg-[#151817] text-[#CBD5E1] hover:border-[#4B5563] hover:text-[#F4F4F0]"
            }`}
          >
            {isFullscreen ? (
              <>
                <Minimize2 className="h-3.5 w-3.5" />
                <span>Exit Full</span>
              </>
            ) : (
              <>
                <Maximize2 className="h-3.5 w-3.5 text-emerald-400" />
                <span>Full Screen</span>
              </>
            )}
          </button>
        </div>
      </div>

      <div data-tour="graph-canvas" className="relative flex-1 min-h-0">
        {activeView === "3d" ? (
          <CausalGraph3D
            nodes={nodes}
            causalEdges={causalEdges}
            correlationEdges={correlationEdges}
            prunedEdges={prunedEdges}
            targetNode={targetNode}
            mode={effectiveMode}
            selectedNodeId={selectedNodeId}
            selectedEdgeKey={selectedEdgeKey}
            highlightedPair={highlightedPair}
            onSelectNode={onSelectNode}
            onSelectEdge={onSelectEdge}
            interventions={interventions}
            severedEdges={severedEdges}
            nodeDeltas={nodeDeltas}
            emergingEdgeKeys={emergingEdgeKeys}
            pruneAnimStep={pruneAnimStep}
            isFullscreen={isFullscreen}
            rootCauseAttribution={rootCauseAttribution}
            structuralHealth={structuralHealth}
          />
        ) : (
          <div className="relative h-full min-h-[300px] w-full overflow-hidden bg-[#0B0C0B]">
            <svg
              ref={svgRef}
              viewBox={`${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`}
              preserveAspectRatio="xMidYMid meet"
              className="h-full w-full select-none"
              style={{ transform: `scale(${zoom})`, transformOrigin: "center center" }}
              onPointerMove={handlePointerMove}
              onPointerUp={() => setDraggingId(null)}
              onPointerLeave={() => setDraggingId(null)}
              onClick={() => onSelectEdge(null)}
            >
              <defs>
                <pattern
                  id="obsGrid"
                  x={Math.floor(viewBox.x / 24) * 24}
                  y={Math.floor(viewBox.y / 24) * 24}
                  width="24"
                  height="24"
                  patternUnits="userSpaceOnUse"
                >
                  <circle cx="1.5" cy="1.5" r="0.9" fill={isLight ? "rgba(15,23,42,0.14)" : "rgba(255,255,255,0.08)"} />
                </pattern>
                <marker id="arrCause" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill={SEMANTIC.cause.hex} />
                </marker>
                <marker id="arrFix" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill={SEMANTIC.mitigator.hex} />
                </marker>
                <marker id="arrTrap" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill={SEMANTIC.trap.hex} />
                </marker>
                <marker id="arrEvent" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1.2 L 10 5 L 0 8.8 z" fill={SEMANTIC.event.hex} />
                </marker>
              </defs>

              <rect x={viewBox.x - 500} y={viewBox.y - 500} width={viewBox.w + 1000} height={viewBox.h + 1000} fill="url(#obsGrid)" />

              {/* Smooth Correlation Web & Progressive Pruning Fade (visible in Correlation/Traps AND across Prune Story steps 0-3) */}
              {(effectiveMode === "correlation" ||
                effectiveMode === "traps" ||
                (pruneAnimStep >= 0 && pruneAnimStep <= 3)) &&
                (effectiveMode === "traps" && pruneAnimStep < 0 && !highlightedPair
                  ? topSpuriousCorrs.slice(0, 6)
                  : correlationEdges
                ).map((ce, cIdx) => {
                  const key = `corr-${ce.source}-${ce.target}`;
                  if (pruneAnimStep < 0 && effectiveMode === "traps" && !ce.is_spurious) return null;
                  if (
                    pruneAnimStep < 0 &&
                    effectiveMode === "traps" &&
                    !highlightedPair &&
                    ce.source !== targetNode &&
                    ce.target !== targetNode &&
                    !prunedPairMap.has(`${ce.source}->${ce.target}`)
                  ) {
                    return null;
                  }
                  const geom = buildSmoothEdge(ce.source, ce.target, false, cIdx);
                  if (!geom) return null;

                  const isPairHighlight =
                    highlightedPair &&
                    ((highlightedPair[0] === ce.source && highlightedPair[1] === ce.target) ||
                      (highlightedPair[1] === ce.source && highlightedPair[0] === ce.target));
                  const isEdgeHover = hoveredEdgeKey === key;

                  let baseOpacity =
                    isPairHighlight || isEdgeHover
                      ? 0.95
                      : highlightedPair
                      ? 0.1
                      : effectiveMode === "traps"
                      ? 0.55
                      : ce.is_spurious
                      ? 0.42
                      : 0.22;

                  if (pruneAnimStep >= 0) {
                    if (pruneAnimStep === 0) {
                      baseOpacity = ce.is_spurious ? 0.82 : 0.48;
                    } else if (pruneAnimStep === 1) {
                      baseOpacity = ce.is_spurious ? 0.65 : 0.11;
                    } else if (pruneAnimStep === 2) {
                      baseOpacity = ce.is_spurious ? 0.18 : 0.05;
                    } else {
                      baseOpacity = 0.03;
                    }
                  }

                  const strokeCol = ce.is_spurious ? SEMANTIC.trap.hex : SEMANTIC.neutral.hex;
                  const showCorrPill = Boolean(isPairHighlight || isEdgeHover || showAllWeights);

                  return (
                    <g
                      key={key}
                      opacity={baseOpacity}
                      style={{ transition: "opacity 650ms ease" }}
                      className={pruneAnimStep >= 3 ? "pointer-events-none" : "cursor-pointer"}
                      onMouseEnter={() => setHoveredEdgeKey(key)}
                      onMouseLeave={() => setHoveredEdgeKey(null)}
                    >
                      <path d={geom.d} fill="none" stroke="transparent" strokeWidth={14} />
                      <path
                        d={geom.d}
                        fill="none"
                        stroke={strokeCol}
                        strokeWidth={isPairHighlight || isEdgeHover ? 2.8 : 1.3 + Math.abs(ce.corr) * 1.4}
                        strokeDasharray={ce.is_spurious ? "6 5" : undefined}
                      />
                      {showCorrPill && (
                        <g transform={`translate(${geom.labelX}, ${geom.labelY})`}>
                          <rect
                            x="-30"
                            y="-11"
                            width="60"
                            height="22"
                            rx="5"
                            fill={isLight ? "#FFFFFF" : "#131514"}
                            stroke={strokeCol}
                            strokeWidth="1.2"
                          />
                          <text
                            textAnchor="middle"
                            dominantBaseline="central"
                            fontSize="10.5"
                            fontFamily="JetBrains Mono"
                            fontWeight={600}
                            fill={isLight ? "#0F172A" : "#F4F4F0"}
                          >
                            {ce.is_spurious ? `✕ r=${ce.corr.toFixed(2)}` : `r=${ce.corr.toFixed(2)}`}
                          </text>
                        </g>
                      )}
                    </g>
                  );
                })}

              {/* Verified Causal DAG Edges (Orthogonal bus routing + animated directional flow) */}
              {(effectiveMode === "causal" || effectiveMode === "traps" || pruneAnimStep >= 0) &&
                causalEdges.map((edge, eIdx) => {
                  const key = `${edge.source}->${edge.target}`;
                  const geom = buildSmoothEdge(edge.source, edge.target, true, eIdx);
                  if (!geom) return null;

                  const isSevered = severedSet.has(key);
                  const isSelected = selectedEdgeKey === key;
                  const isHovered = hoveredEdgeKey === key;
                  const isEmerging = emergingSet.has(key);
                  const srcDelta = deltaMap[edge.source];
                  const isActiveWave =
                    hasIntervention &&
                    !isSevered &&
                    (edge.source in interventions ||
                      (srcDelta && srcDelta.wave_depth >= 0 && Math.abs(srcDelta.delta) > 1e-3));

                  const isConnectedFocus = !connectedNodes || edge.source === focusNode || edge.target === focusNode;
                  let dimOpacity =
                    effectiveMode === "traps"
                      ? 0.35
                      : !isConnectedFocus && !isSelected && !isActiveWave
                      ? 0.25
                      : 1.0;

                  if (pruneAnimStep === 0) {
                    dimOpacity = 0.28;
                  } else if (pruneAnimStep === 1) {
                    dimOpacity = 0.88;
                  } else if (pruneAnimStep >= 2) {
                    dimOpacity = 1.0;
                  }

                  const animateEdgeFlow =
                    !isSevered &&
                    (isActiveWave ||
                      pruneAnimStep >= 1 ||
                      (effectiveMode === "causal" && (isConnectedFocus || !focusNode)));
                  const showPhoton =
                    !isSevered &&
                    (isActiveWave || pruneAnimStep >= 1 || effectiveMode === "causal");
                  const photonDur = isActiveWave
                    ? "1.45s"
                    : pruneAnimStep >= 1
                    ? "1.8s"
                    : "3.4s";

                  // Strict 5-Color Edge Mapping
                  let stroke: string = edge.weight < 0
                    ? SEMANTIC.mitigator.hex
                    : edge.is_direct_to_target
                    ? SEMANTIC.trap.hex
                    : SEMANTIC.cause.hex;
                  let marker = edge.weight < 0
                    ? "url(#arrFix)"
                    : edge.is_direct_to_target
                    ? "url(#arrTrap)"
                    : "url(#arrCause)";

                  if (isSevered) {
                    stroke = SEMANTIC.event.hex;
                    marker = "";
                  } else if (isActiveWave && isTargetFixed) {
                    stroke = SEMANTIC.mitigator.hex;
                    marker = "url(#arrFix)";
                  } else if (isActiveWave) {
                    stroke = SEMANTIC.cause.hex;
                    marker = "url(#arrCause)";
                  } else if (isEmerging) {
                    stroke = SEMANTIC.event.hex;
                    marker = "url(#arrEvent)";
                  }

                  const strokeW =
                    isSelected || isHovered
                      ? 3.8
                      : isActiveWave
                      ? 3.4
                      : 1.5 + Math.min(3.3, Math.abs(edge.weight) * 2.7);

                  // Clean graph: edge labels appear ONLY on hover, selection, `Weights` toggle, or `✂ CUT` surgery
                  const showPill = Boolean(showAllWeights || isSelected || isHovered || isSevered);

                  return (
                    <g
                      key={key}
                      opacity={isSevered ? 0.65 : dimOpacity}
                      style={{ transition: "opacity 550ms ease" }}
                      className="cursor-pointer"
                      onMouseEnter={() => setHoveredEdgeKey(key)}
                      onMouseLeave={() => setHoveredEdgeKey(null)}
                      onClick={(ev) => {
                        ev.stopPropagation();
                        onSelectEdge(edge);
                      }}
                    >
                      <path d={geom.d} fill="none" stroke="transparent" strokeWidth={18} />
                      <path
                        d={geom.d}
                        fill="none"
                        stroke={stroke}
                        strokeWidth={strokeW}
                        strokeDasharray={isSevered ? "6 5" : undefined}
                        markerEnd={marker}
                        className={
                          !isSevered && (isActiveWave || pruneAnimStep >= 1)
                            ? "edge-flow-fast"
                            : animateEdgeFlow
                            ? "edge-flow-animate"
                            : undefined
                        }
                      />
                      {showPhoton && dimOpacity > 0.45 && (
                        <circle
                          r={isActiveWave || pruneAnimStep >= 2 ? 3.5 : 2.5}
                          fill={stroke}
                          opacity="0.95"
                        >
                          <animateMotion
                            dur={photonDur}
                            begin={`${(eIdx * 0.28) % 1.4}s`}
                            repeatCount="indefinite"
                            path={geom.d}
                          />
                        </circle>
                      )}
                      {showPill && (
                        <g transform={`translate(${geom.labelX}, ${geom.labelY})`}>
                          <rect
                            x="-27"
                            y="-11"
                            width="54"
                            height="22"
                            rx="5"
                            fill={isSevered ? (isLight ? "#FEF3C7" : "#241A0B") : isLight ? "#FFFFFF" : "#131514"}
                            stroke={stroke}
                            strokeWidth="1.2"
                          />
                          <text
                            textAnchor="middle"
                            dominantBaseline="central"
                            fontSize="10.5"
                            fontFamily="JetBrains Mono"
                            fontWeight={600}
                            fill={isSevered ? (isLight ? "#B45309" : "#FDE68A") : isLight ? "#0F172A" : "#F4F4F0"}
                          >
                            {isSevered ? "✂ CUT" : `β ${edge.weight >= 0 ? "+" : ""}${edge.weight.toFixed(2)}`}
                          </text>
                        </g>
                      )}
                    </g>
                  );
                })}

              {/* Large Architectural Node Cards */}
              {nodes.map((node) => {
                const pos = positions[node.id];
                if (!pos) return null;
                const st = getNodeStyle(node);
                const isSelected = selectedNodeId === node.id;

                // Keep Target node full brightness after fix; unused/trap nodes dim smoothly during Prune Story
                const isTargetPayoff = node.id === targetNode && isTargetFixed;
                const isPruneDimmed =
                  pruneAnimStep >= 2 &&
                  node.id !== targetNode &&
                  (node.kind === "symptom" || node.kind === "exogenous");
                const isDimmed =
                  Boolean(isPruneDimmed) ||
                  (!isTargetPayoff &&
                    connectedNodes &&
                    !connectedNodes.has(node.id) &&
                    !(node.id in interventions));

                const delta = deltaMap[node.id];
                const displayVal = delta ? delta.after : node.current_value;

                // Show dramatic "95% → 15%" directly inside Target node when minimized!
                const formattedVal =
                  node.kind === "target"
                    ? isTargetPayoff && delta
                      ? `${(delta.before * 100).toFixed(0)}% → ${(delta.after * 100).toFixed(0)}%`
                      : `${(displayVal * 100).toFixed(1)}%`
                    : `${displayVal.toFixed(Math.abs(displayVal) < 10 ? 2 : 1)} ${node.unit}`.trim();

                return (
                  <g
                    key={node.id}
                    transform={`translate(${pos.x}, ${pos.y})`}
                    opacity={isDimmed ? 0.36 : 1.0}
                    style={{ transition: "opacity 600ms ease" }}
                    className="cursor-grab active:cursor-grabbing"
                    onMouseEnter={() => setHoveredNodeId(node.id)}
                    onMouseLeave={() => setHoveredNodeId(null)}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      setDraggingId(node.id);
                      onSelectNode(node.id);
                    }}
                  >
                    {isSelected && (
                      <rect
                        x={-NODE_W / 2 - 4}
                        y={-NODE_H / 2 - 4}
                        width={NODE_W + 8}
                        height={NODE_H + 8}
                        rx="9"
                        fill="none"
                        stroke={st.border}
                        strokeWidth="2"
                        opacity="0.85"
                      />
                    )}

                    <rect
                      x={-NODE_W / 2}
                      y={-NODE_H / 2}
                      width={NODE_W}
                      height={NODE_H}
                      rx="8"
                      fill={st.fill}
                      fillOpacity="0.88"
                      stroke={st.border}
                      strokeDasharray={st.dashed ? "5 4" : undefined}
                      strokeWidth={isSelected || isTargetPayoff ? 2.4 : 1.5}
                    />

                    {/* Role indicator dot + semantic tag */}
                    <circle cx={-NODE_W / 2 + 13} cy={-20} r="3.4" fill={st.dot} />
                    <text
                      x={-NODE_W / 2 + 21}
                      y={-17}
                      fontSize="10"
                      fontFamily="JetBrains Mono"
                      fontWeight={700}
                      fill={st.dot}
                      letterSpacing="0.5"
                    >
                      {st.role}
                    </text>

                    {node.id in interventions && (
                      <text x={NODE_W / 2 - 10} y={-17} textAnchor="end" fontSize="10.5" fontFamily="JetBrains Mono" fill={isLight ? "#4338CA" : "#C7D2FE"}>
                        ✂ DO(X)
                      </text>
                    )}

                    {/* Primary Node Title */}
                    <text
                      x={-NODE_W / 2 + 12}
                      y={3}
                      fontSize="13"
                      fontWeight={600}
                      fill={isLight ? "#0F172A" : "#F4F4F0"}
                      fontFamily="Inter, sans-serif"
                    >
                      {node.label.length > 20 ? node.label.slice(0, 19) + "…" : node.label}
                    </text>

                    {/* Numeric Value + Delta Payoff */}
                    <text
                      x={-NODE_W / 2 + 12}
                      y={22}
                      fontSize="12.5"
                      fontWeight={isTargetPayoff ? 700 : 500}
                      fontFamily="JetBrains Mono"
                      fill={isTargetPayoff ? (isLight ? "#047857" : "#6EE7B7") : isLight ? "#334155" : "#CBD5E1"}
                    >
                      {formattedVal}
                    </text>

                    {delta && Math.abs(delta.pct_change) >= 0.5 && (
                      <text
                        x={NODE_W / 2 - 10}
                        y={22}
                        textAnchor="end"
                        fontSize="11"
                        fontFamily="JetBrains Mono"
                        fontWeight={700}
                        fill={
                          node.kind === "target"
                            ? delta.delta < 0
                              ? SEMANTIC.mitigator.hex
                              : SEMANTIC.trap.hex
                            : delta.delta < 0
                            ? SEMANTIC.mitigator.hex
                            : SEMANTIC.cause.hex
                        }
                      >
                        {delta.delta >= 0 ? "+" : ""}
                        {node.kind === "target" ? `${(delta.delta * 100).toFixed(0)}pt` : `${delta.pct_change.toFixed(0)}%`}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>

            {/* Unified 5-Color Compact Bottom Legend Pill */}
            <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3 rounded-full border border-[#262928] bg-[#131514]/95 px-3.5 py-1.5 text-xs text-[#CBD5E1] shadow-lg">
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-indigo-400" /> Cause / Lever
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" /> Mitigator / Fix
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-rose-400" /> Trap / Failure
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-amber-400" /> Event
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-slate-400" /> External / State
              </span>
            </div>

          </div>
        )}

        {/* Active Mode / Interactive Animated Pruning Progress Pill (works across both 2D and 3D!) */}
        {(activeView === "2d" || pruneAnimStep >= 0) && (
          <div
            className={`${
              pruneAnimStep >= 0 ? "pointer-events-auto" : "pointer-events-none"
            } absolute top-2.5 left-3 z-20 flex max-w-[92%] flex-wrap items-center gap-2 rounded-full border border-[#262928] bg-[#131514]/95 px-3.5 py-1.5 text-xs text-[#F4F4F0] shadow-lg`}
          >
            <Sparkles className={`h-3.5 w-3.5 shrink-0 ${pruneAnimStep >= 0 ? "text-emerald-400" : "text-indigo-400"}`} />
            <span className="font-medium">
              {pruneAnimStep >= 0
                ? pruneNarratives[pruneAnimStep]
                : effectiveMode === "causal"
                ? "Verified Causal DAG · Flowing paths show live causal direction · Click any node to intervene"
                : effectiveMode === "traps"
                ? "Top Spurious Traps Highlighted · Select a pruned pair on the right to isolate"
                : "Raw Correlation Web · Hover any edge to inspect naive correlation vs. causal truth"}
            </span>
            {pruneAnimStep >= 0 && (
              <div className="flex items-center gap-1 border-l border-[#2F3331] pl-2">
                {[
                  [0, "1·Raw"],
                  [1, "2·Fade"],
                  [2, "3·Dim Traps"],
                  [3, "4·DAG Flow"],
                ].map(([idx, lbl]) => (
                  <button
                    key={String(idx)}
                    type="button"
                    onClick={() => setPruneAnimStep(Number(idx))}
                    className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold transition ${
                      pruneAnimStep === Number(idx)
                        ? "bg-emerald-500 text-[#0B0C0B]"
                        : "bg-[#1A1D1B] text-[#CBD5E1] hover:text-[#F4F4F0]"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
