import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Box,
  Eye,
  EyeOff,
  Grid2X2,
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
import type {
  CausalEdge,
  CorrelationEdge,
  NodeInterventionDelta,
  NodeMetadata,
  PrunedEdgeLog,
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
  onFindOptimalFix?: () => void;
  onResetInterventions?: () => void;
  isSimulation?: boolean;
  isStreaming?: boolean;
  onToggleStream?: () => void;
  onTriggerShock?: () => void;
}

interface Pos {
  x: number;
  y: number;
  col: number;
}

const CANVAS_W = 1160;
const CANVAS_H = 560;
const NODE_W = 164;
const NODE_H = 62;

function computeLayeredLayout(
  nodes: NodeMetadata[],
  edges: CausalEdge[],
  targetNode: string
): Record<string, Pos> {
  const nodeIds = nodes.map((n) => n.id);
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
  const numCols = Math.max(1, sortedColKeys.length - 1);

  const padX = 112;
  const usableW = CANVAS_W - padX * 2;
  const padTop = 44;
  const usableH = CANVAS_H - padTop - 52;

  const yPos = new Map<string, number>();
  sortedColKeys.forEach((c) => {
    const group = cols.get(c) || [];
    const stepY = usableH / (group.length + 1);
    group.forEach((id, idx) => yPos.set(id, padTop + stepY * (idx + 1)));
  });

  for (let pass = 0; pass < 2; pass++) {
    sortedColKeys.forEach((c) => {
      const group = cols.get(c) || [];
      if (group.length <= 1) return;
      group.sort((a, b) => {
        const pa = parents.get(a) || [];
        const pb = parents.get(b) || [];
        const ya = pa.length ? pa.reduce((s, p) => s + (yPos.get(p) ?? 280), 0) / pa.length : yPos.get(a) ?? 280;
        const yb = pb.length ? pb.reduce((s, p) => s + (yPos.get(p) ?? 280), 0) / pb.length : yPos.get(b) ?? 280;
        return ya - yb;
      });
      const stepY = usableH / (group.length + 1);
      group.forEach((id, idx) => yPos.set(id, padTop + stepY * (idx + 1)));
    });
  }

  const out: Record<string, Pos> = {};
  sortedColKeys.forEach((c) => {
    const rank = colRank.get(c) ?? 0;
    const x = sortedColKeys.length === 1 ? CANVAS_W / 2 : padX + (rank / numCols) * usableW;
    const group = cols.get(c) || [];
    group.forEach((id) => {
      out[id] = { x, y: yPos.get(id) ?? CANVAS_H / 2, col: rank };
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
  onFindOptimalFix,
  onResetInterventions,
  isSimulation = false,
  isStreaming = false,
  onToggleStream,
  onTriggerShock,
}) => {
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
  }, [defaultPositions]);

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

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingId || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const scaleX = CANVAS_W / rect.width / zoom;
    const scaleY = CANVAS_H / rect.height / zoom;
    const x = Math.max(85, Math.min(CANVAS_W - 85, (e.clientX - rect.left) * scaleX));
    const y = Math.max(46, Math.min(CANVAS_H - 46, (e.clientY - rect.top) * scaleY));
    setPositions((prev) => ({
      ...prev,
      [draggingId]: { ...(prev[draggingId] || { col: 0 }), x, y },
    }));
  };

  const buildSmoothEdge = (u: string, v: string, directed: boolean) => {
    const p1 = positions[u];
    const p2 = positions[v];
    if (!p1 || !p2) return null;

    const goingRight = p2.x >= p1.x;
    const x1 = goingRight ? p1.x + NODE_W / 2 : p1.x - NODE_W / 2;
    const y1 = p1.y;
    const x2 = goingRight ? p2.x - NODE_W / 2 - (directed ? 5 : 0) : p2.x + NODE_W / 2 + (directed ? 5 : 0);
    const y2 = p2.y;

    const dx = x2 - x1;
    const colSpan = Math.abs((p2.col ?? 0) - (p1.col ?? 0));

    let archY = 0;
    if (colSpan >= 2 && Math.abs(y2 - y1) < 110) {
      const avgY = (y1 + y2) / 2;
      archY = avgY < CANVAS_H / 2 ? -75 : 75;
    }

    const ctrlDist = Math.max(44, Math.abs(dx) * 0.44);
    const cx1 = goingRight ? x1 + ctrlDist : x1 - ctrlDist;
    const cy1 = y1 + archY;
    const cx2 = goingRight ? x2 - ctrlDist : x2 + ctrlDist;
    const cy2 = y2 + archY;

    const d = `M ${x1} ${y1} C ${cx1} ${cy1}, ${cx2} ${cy2}, ${x2} ${y2}`;
    const labelX = 0.125 * x1 + 0.375 * cx1 + 0.375 * cx2 + 0.125 * x2;
    const labelY = 0.125 * y1 + 0.375 * cy1 + 0.375 * cy2 + 0.125 * y2;
    return { d, labelX, labelY };
  };

  const getNodeStyle = (n: NodeMetadata) => {
    const isIntervened = n.id in interventions;
    const delta = deltaMap[n.id];
    const inWave = delta && delta.wave_depth > 0 && Math.abs(delta.delta) > 1e-3;

    if (isIntervened) {
      return { border: "#a855f7", fill: "#1d0f36", dot: "#c084fc", role: "DO(X)" };
    }
    if (n.kind === "target") {
      return { border: "#f43f5e", fill: "#280b17", dot: "#fb7185", role: "TARGET" };
    }
    if (n.kind === "event") {
      return { border: "#f59e0b", fill: "#241608", dot: "#fbbf24", role: "EVENT" };
    }
    if (n.kind === "symptom") {
      return { border: "#fb7185", fill: "#1e0c14", dot: "#fda4af", role: "TRAP" };
    }
    if (inWave) {
      return { border: "#10b981", fill: "#07261d", dot: "#34d399", role: n.actionable ? "CONTROL" : "AFFECTED" };
    }
    if (n.kind === "exogenous") {
      return { border: "#52525b", fill: "#11131b", dot: "#a1a1aa", role: "EXTERNAL" };
    }
    return {
      border: n.actionable ? "#6366f1" : "#3b82f6",
      fill: "#0d1224",
      dot: n.actionable ? "#818cf8" : "#60a5fa",
      role: n.actionable ? "CONTROL" : "STATE",
    };
  };

  const hasIntervention = Object.keys(interventions).length > 0;
  const prunedPairMap = useMemo(() => {
    const m = new Map<string, PrunedEdgeLog>();
    prunedEdges.forEach((p) => {
      m.set(`${p.source}->${p.target}`, p);
      m.set(`${p.target}->${p.source}`, p);
    });
    return m;
  }, [prunedEdges]);

  return (
    <div className="glass-panel flex h-full min-h-[260px] flex-col overflow-hidden rounded-2xl border border-white/[0.08]">
      {/* Toolbar */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-1.5 border-b border-white/[0.07] bg-[#080A12]/90 px-3 py-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <div data-tour="graph-modes" className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-lg border border-white/10 bg-[#05060A] p-0.5 text-xs">
            {(
              [
                ["causal", "Causal Graph"],
                ["traps", `Pruned edges (${prunedEdges.filter((p) => p.raw_corr !== 0).length})`],
                ["correlation", "Raw Correlation"],
              ] as [GraphMode, string][]
            ).map(([m, label]) => (
              <button
                key={m}
                onClick={() => onChangeMode(m)}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  mode === m
                    ? m === "traps"
                      ? "bg-rose-500/20 text-rose-200"
                      : m === "correlation"
                      ? "bg-amber-500/20 text-amber-200"
                      : "bg-indigo-500/25 text-indigo-200"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* 2D vs Interactive 3D Explorer Switch */}
          <div className="flex rounded-lg border border-white/10 bg-[#05060A] p-0.5 text-xs">
            <button
              onClick={() => setActiveView("2d")}
              className={`flex items-center gap-1 rounded-md px-2 py-1 font-medium transition ${
                activeView === "2d"
                  ? "bg-white/[0.1] text-white"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Grid2X2 className="h-3 w-3" />
              <span>2D</span>
            </button>
            <button
              onClick={() => setActiveView("3d")}
              className={`flex items-center gap-1 rounded-md px-2 py-1 font-medium transition ${
                activeView === "3d"
                  ? "bg-gradient-to-r from-indigo-500/35 to-emerald-500/30 text-white ring-1 ring-indigo-400/40"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Box className="h-3 w-3 text-indigo-300" />
              <span>3D Explorer</span>
            </button>
          </div>
          </div>

          {activeView === "2d" && (
            <button
              onClick={() => setShowAllWeights((v) => !v)}
              className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                showAllWeights
                  ? "border-indigo-500/40 bg-indigo-500/15 text-indigo-200"
                  : "border-white/10 bg-white/[0.03] text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {showAllWeights ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
              <span>Weights</span>
            </button>
          )}

          {hasIntervention && (
            <span className="flex items-center gap-1 rounded-full border border-violet-500/40 bg-violet-500/15 px-2.5 py-0.5 text-[11px] font-medium text-violet-200">
              <Scissors className="h-3 w-3" />
              {severedEdges.length > 0 ? `Surgery (${severedEdges.length} cut)` : "do(X) Clamped"}
            </span>
          )}
        </div>

        <div data-tour="graph-actions" className="flex flex-wrap items-center gap-2">
          {isSimulation && onToggleStream && onTriggerShock && (
            <div className="flex items-center gap-1.5 border-r border-white/10 pr-2">
              <button
                onClick={onToggleStream}
                className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                  isStreaming
                    ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                    : "border-white/10 bg-white/[0.03] text-zinc-300 hover:text-white"
                }`}
              >
                {isStreaming ? (
                  <>
                    <Square className="h-2.5 w-2.5 fill-current" />
                    <Radio className="h-3 w-3 animate-pulse" />
                    <span>Live</span>
                  </>
                ) : (
                  <>
                    <Play className="h-2.5 w-2.5 fill-current" />
                    <span>Stream</span>
                  </>
                )}
              </button>
              <button
                onClick={onTriggerShock}
                className="flex items-center gap-1 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-200 hover:bg-amber-500/20"
              >
                <Zap className="h-3 w-3" />
                <span>Shock</span>
              </button>
            </div>
          )}

          {onFindOptimalFix && (
            <button
              onClick={onFindOptimalFix}
              className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-indigo-500 to-emerald-500 px-3 py-1.5 text-xs font-bold text-zinc-950 shadow-md shadow-indigo-500/20 hover:brightness-110 transition"
            >
              <Wand2 className="h-3.5 w-3.5" />
              <span>Find Minimal Fix</span>
            </button>
          )}

          {hasIntervention && onResetInterventions && (
            <button
              onClick={onResetInterventions}
              className="flex items-center gap-1 rounded-lg border border-white/15 bg-white/[0.04] px-2.5 py-1.5 text-xs font-medium text-zinc-300 hover:text-white"
            >
              <RotateCcw className="h-3 w-3" /> Reset
            </button>
          )}

          {activeView === "2d" && (
            <div className="flex items-center gap-0.5 rounded-lg border border-white/10 bg-[#05060A] px-1 py-0.5">
              <button onClick={() => setZoom((z) => Math.max(0.8, +(z - 0.1).toFixed(2)))} className="p-1 text-zinc-400 hover:text-white">
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button onClick={() => setZoom((z) => Math.min(1.35, +(z + 0.1).toFixed(2)))} className="p-1 text-zinc-400 hover:text-white">
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => {
                  setPositions(defaultPositions);
                  setZoom(1.0);
                }}
                className="p-1 text-zinc-400 hover:text-indigo-300"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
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
          mode={mode}
          selectedNodeId={selectedNodeId}
          selectedEdgeKey={selectedEdgeKey}
          highlightedPair={highlightedPair}
          onSelectNode={onSelectNode}
          onSelectEdge={onSelectEdge}
          interventions={interventions}
          severedEdges={severedEdges}
          nodeDeltas={nodeDeltas}
          emergingEdgeKeys={emergingEdgeKeys}
        />
      ) : (
        <div className="relative h-full min-h-[260px] w-full overflow-hidden bg-[#05060A]">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${CANVAS_W} ${CANVAS_H}`}
          preserveAspectRatio="xMidYMid meet"
          className="h-full w-full select-none"
          style={{ transform: `scale(${zoom})`, transformOrigin: "center center" }}
          onPointerMove={handlePointerMove}
          onPointerUp={() => setDraggingId(null)}
          onPointerLeave={() => setDraggingId(null)}
          onClick={() => onSelectEdge(null)}
        >
          <defs>
            <pattern id="subtleGrid" width="28" height="28" patternUnits="userSpaceOnUse">
              <circle cx="1.5" cy="1.5" r="0.85" fill="rgba(255,255,255,0.11)" />
            </pattern>
            <marker id="arrPos" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#818cf8" />
            </marker>
            <marker id="arrNeg" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#10b981" />
            </marker>
            <marker id="arrTarget" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#fb7185" />
            </marker>
            <marker id="arrWave" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#c084fc" />
            </marker>
          </defs>

          <rect width={CANVAS_W} height={CANVAS_H} fill="url(#subtleGrid)" />

          {/* Correlation or Trap Overlay Edges */}
          {(mode === "correlation" || mode === "traps") &&
            correlationEdges.map((ce) => {
              if (mode === "traps" && !ce.is_spurious) return null;
              if (
                mode === "traps" &&
                ce.source !== targetNode &&
                ce.target !== targetNode &&
                !prunedPairMap.has(`${ce.source}->${ce.target}`)
              ) {
                return null;
              }
              const geom = buildSmoothEdge(ce.source, ce.target, false);
              if (!geom) return null;

              const isPairHighlight =
                highlightedPair &&
                ((highlightedPair[0] === ce.source && highlightedPair[1] === ce.target) ||
                  (highlightedPair[1] === ce.source && highlightedPair[0] === ce.target));

              const dim =
                (highlightedPair && !isPairHighlight) ||
                (connectedNodes && !connectedNodes.has(ce.source) && !connectedNodes.has(ce.target));

              return (
                <g key={`corr-${ce.source}-${ce.target}`} opacity={dim ? 0.14 : 0.85}>
                  <path
                    d={geom.d}
                    fill="none"
                    stroke={ce.is_spurious ? "#f43f5e" : "#f59e0b"}
                    strokeWidth={isPairHighlight ? 3 : 1.7}
                    strokeDasharray={ce.is_spurious ? "6 5" : undefined}
                  />
                  {(showAllWeights || isPairHighlight || mode === "correlation") && (
                    <g transform={`translate(${geom.labelX}, ${geom.labelY})`}>
                      <rect x="-25" y="-9" width="50" height="18" rx="6" fill="#180a12" stroke="#f43f5e" strokeOpacity="0.6" />
                      <text textAnchor="middle" dominantBaseline="central" fontSize="9" fontFamily="JetBrains Mono" fill="#fda4af">
                        {ce.is_spurious ? `✕ r=${ce.corr.toFixed(2)}` : `r=${ce.corr.toFixed(2)}`}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}

          {/* Verified Causal DAG Edges */}
          {(mode === "causal" || mode === "traps") &&
            causalEdges.map((edge) => {
              const key = `${edge.source}->${edge.target}`;
              const geom = buildSmoothEdge(edge.source, edge.target, true);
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

              const dimOpacity =
                mode === "traps"
                  ? 0.25
                  : !isConnectedFocus && !isSelected && !isActiveWave
                  ? 0.18
                  : 1.0;

              let stroke = edge.is_direct_to_target ? "#fb7185" : edge.weight < 0 ? "#10b981" : "#818cf8";
              let marker = edge.is_direct_to_target
                ? "url(#arrTarget)"
                : edge.weight < 0
                ? "url(#arrNeg)"
                : "url(#arrPos)";

              if (isSevered) {
                stroke = "#f59e0b";
                marker = "";
              } else if (isActiveWave) {
                stroke = "#c084fc";
                marker = "url(#arrWave)";
              } else if (isEmerging) {
                stroke = "#facc15";
              }

              const strokeW = isSelected || isHovered ? 3.4 : isActiveWave ? 3.0 : 1.4 + Math.min(1.6, Math.abs(edge.weight) * 1.5);
              const showPill =
                showAllWeights || isSelected || isHovered || isSevered || isActiveWave || (focusNode && isConnectedFocus);

              return (
                <g
                  key={key}
                  opacity={isSevered ? 0.55 : dimOpacity}
                  className="cursor-pointer transition-opacity duration-200"
                  onMouseEnter={() => setHoveredEdgeKey(key)}
                  onMouseLeave={() => setHoveredEdgeKey(null)}
                  onClick={(ev) => {
                    ev.stopPropagation();
                    onSelectEdge(edge);
                  }}
                >
                  <path d={geom.d} fill="none" stroke="transparent" strokeWidth={16} />
                  {(isSelected || isActiveWave || isEmerging) && !isSevered && (
                    <path d={geom.d} fill="none" stroke={stroke} strokeWidth={strokeW + 5} opacity={0.18} />
                  )}
                  <path
                    d={geom.d}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={strokeW}
                    strokeDasharray={isSevered ? "5 5" : undefined}
                    markerEnd={marker}
                    className={!isSevered ? (isActiveWave ? "edge-flow-fast" : "edge-flow-animate") : undefined}
                  />
                  {showPill && (
                    <g transform={`translate(${geom.labelX}, ${geom.labelY})`}>
                      <rect
                        x="-23"
                        y="-10"
                        width="46"
                        height="20"
                        rx="7"
                        fill={isSevered ? "#271705" : "#070912"}
                        stroke={stroke}
                        strokeOpacity={0.75}
                      />
                      <text
                        textAnchor="middle"
                        dominantBaseline="central"
                        fontSize="9.5"
                        fontFamily="JetBrains Mono"
                        fontWeight={600}
                        fill={isSevered ? "#fcd34d" : "#f4f4f5"}
                      >
                        {isSevered ? "✂ CUT" : `β ${edge.weight >= 0 ? "+" : ""}${edge.weight.toFixed(2)}`}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}

          {/* Node Cards */}
          {nodes.map((node) => {
            const pos = positions[node.id];
            if (!pos) return null;
            const st = getNodeStyle(node);
            const isSelected = selectedNodeId === node.id;
            const isDimmed = connectedNodes && !connectedNodes.has(node.id) && !(node.id in interventions);
            const delta = deltaMap[node.id];
            const displayVal = delta ? delta.after : node.current_value;
            const formattedVal =
              node.kind === "target"
                ? `${(displayVal * 100).toFixed(1)}%`
                : `${displayVal.toFixed(Math.abs(displayVal) < 10 ? 2 : 1)} ${node.unit}`.trim();

            return (
              <g
                key={node.id}
                transform={`translate(${pos.x}, ${pos.y})`}
                opacity={isDimmed ? 0.25 : 1.0}
                className="cursor-grab active:cursor-grabbing transition-opacity duration-200"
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
                    rx="16"
                    fill="none"
                    stroke="#818cf8"
                    strokeWidth="2"
                    opacity="0.75"
                  />
                )}

                <rect x={-NODE_W / 2} y={-NODE_H / 2} width={NODE_W} height={NODE_H} rx="13" fill={st.fill} stroke={st.border} strokeWidth={isSelected ? 2 : 1.3} />

                <circle cx={-NODE_W / 2 + 13} cy={-16} r="3" fill={st.dot} />
                <text x={-NODE_W / 2 + 21} y={-13} fontSize="8.2" fontFamily="JetBrains Mono" fontWeight={700} fill={st.dot} letterSpacing="0.5">
                  {st.role}
                </text>

                {node.id in interventions && (
                  <text x={NODE_W / 2 - 10} y={-13} textAnchor="end" fontSize="9" fontFamily="JetBrains Mono" fill="#e9d5ff">
                    ✂
                  </text>
                )}

                <text x={-NODE_W / 2 + 12} y={4} fontSize="11.5" fontWeight={600} fill="#f4f4f5" fontFamily="Inter, sans-serif">
                  {node.label.length > 20 ? node.label.slice(0, 19) + "…" : node.label}
                </text>

                <text x={-NODE_W / 2 + 12} y={21} fontSize="10.8" fontFamily="JetBrains Mono" fill="#d4d4d8">
                  {formattedVal}
                </text>

                {delta && Math.abs(delta.pct_change) >= 0.5 && (
                  <text
                    x={NODE_W / 2 - 10}
                    y={21}
                    textAnchor="end"
                    fontSize="10"
                    fontFamily="JetBrains Mono"
                    fontWeight={700}
                    fill={node.kind === "target" ? (delta.delta < 0 ? "#10b981" : "#fb7185") : "#c084fc"}
                  >
                    {delta.delta >= 0 ? "+" : ""}
                    {node.kind === "target" ? `${(delta.delta * 100).toFixed(0)}pt` : `${delta.pct_change.toFixed(0)}%`}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        {/* Minimal Floating Legend */}
        <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3 rounded-lg border border-white/10 bg-[#06070B]/85 px-3 py-1.5 text-[11px] text-zinc-300 backdrop-blur">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-indigo-400" /> Cause (+β)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" /> Mitigator (-β)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-violet-400" /> Intervention
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-rose-400" /> Target / Trap
          </span>
          <span className="text-zinc-500">· Hover to trace · Click node to intervene</span>
        </div>

        <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#06070B]/85 px-2.5 py-1 text-[11px] text-zinc-400 backdrop-blur">
          <Sparkles className="h-3 w-3 text-indigo-400" />
          <span>
            {mode === "causal"
              ? "Verified Causal DAG (Left → Right)"
              : mode === "traps"
              ? "Red Dashed = Spurious Correlations Pruned"
              : "Raw Pairwise Correlation Web"}
          </span>
        </div>
      </div>
      )}
      </div>
    </div>
  );
};
