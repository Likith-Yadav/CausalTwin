import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { Box, Compass, Pause, Play, RotateCcw } from "lucide-react";
import type {
  CausalEdge,
  CorrelationEdge,
  NodeInterventionDelta,
  NodeMetadata,
  PrunedEdgeLog,
} from "../types/causal";
import type { GraphMode } from "./CausalGraphCanvas";

interface CausalGraph3DProps {
  nodes: NodeMetadata[];
  causalEdges: CausalEdge[];
  correlationEdges: CorrelationEdge[];
  prunedEdges: PrunedEdgeLog[];
  targetNode: string;
  mode: GraphMode;
  selectedNodeId: string | null;
  selectedEdgeKey: string | null;
  highlightedPair: [string, string] | null;
  onSelectNode: (id: string) => void;
  onSelectEdge: (edge: CausalEdge | null) => void;
  interventions?: Record<string, number>;
  severedEdges?: string[][];
  nodeDeltas?: NodeInterventionDelta[];
  emergingEdgeKeys?: string[];
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

function compute3DPositions(
  nodes: NodeMetadata[],
  edges: CausalEdge[],
  targetNode: string
): Record<string, Vec3> {
  const nodeIds = nodes.map((n) => n.id);
  const parents = new Map<string, string[]>();
  nodeIds.forEach((id) => parents.set(id, []));
  edges.forEach((e) => {
    if (parents.has(e.target) && e.source !== e.target) {
      parents.get(e.target)!.push(e.source);
    }
  });

  const depth = new Map<string, number>();
  const visiting = new Set<string>();
  const getDepth = (id: string): number => {
    if (depth.has(id)) return depth.get(id)!;
    if (visiting.has(id)) return 0;
    visiting.add(id);
    const ps = parents.get(id) || [];
    const d = ps.length === 0 ? 0 : Math.max(...ps.map(getDepth)) + 1;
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
    maxDepth = Math.max(depth.get(targetNode) ?? 1, othersMax + 1);
    depth.set(targetNode, maxDepth);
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

  const sortedCols = Array.from(cols.keys()).sort((a, b) => a - b);
  const rank = new Map<number, number>();
  sortedCols.forEach((c, i) => rank.set(c, i));
  const numCols = Math.max(1, sortedCols.length - 1);

  const metaMap = new Map(nodes.map((n) => [n.id, n]));
  const out: Record<string, Vec3> = {};

  sortedCols.forEach((c) => {
    const group = cols.get(c) || [];
    const x = -7.2 + ((rank.get(c) ?? 0) / numCols) * 14.4;
    const count = group.length;
    group.forEach((id, idx) => {
      const n = metaMap.get(id);
      const yOffset = count === 1 ? 0 : (idx - (count - 1) / 2) * 3.05;
      let z = 0;
      if (n?.kind === "symptom") {
        z = 3.6;
      } else if (n?.kind === "event") {
        z = -2.6;
      } else if (n?.kind === "exogenous") {
        z = -1.9;
      } else if (id === targetNode) {
        z = 0;
      } else {
        z = idx % 2 === 0 ? 0.8 : -0.8;
      }
      out[id] = { x, y: -yOffset, z };
    });
  });

  return out;
}

export const CausalGraph3D: React.FC<CausalGraph3DProps> = ({
  nodes,
  causalEdges,
  correlationEdges,
  prunedEdges,
  targetNode,
  mode,
  selectedNodeId,
  selectedEdgeKey,
  highlightedPair,
  onSelectNode,
  onSelectEdge,
  interventions = {},
  severedEdges = [],
  nodeDeltas = [],
  emergingEdgeKeys = [],
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [autoOrbit, setAutoOrbit] = useState<boolean>(false);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [cameraPreset, setCameraPreset] = useState<"perspective" | "top" | "traps">("perspective");

  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const autoOrbitRef = useRef<boolean>(autoOrbit);
  autoOrbitRef.current = autoOrbit;

  // Refs updated smoothly without destroying WebGL context or resetting camera
  const nodeVisualRefs = useRef<
    Record<
      string,
      {
        mat: THREE.MeshStandardMaterial;
        el: HTMLDivElement;
        baseBorder: string;
        baseOpacity: number;
      }
    >
  >({});
  const edgeVisualRefs = useRef<
    {
      u: string;
      v: string;
      isCausal: boolean;
      key: string;
      baseOpacity: number;
      tubeMat: THREE.MeshBasicMaterial;
      coneMat?: THREE.MeshBasicMaterial;
    }[]
  >([]);

  const onSelectNodeRef = useRef(onSelectNode);
  onSelectNodeRef.current = onSelectNode;
  const onSelectEdgeRef = useRef(onSelectEdge);
  onSelectEdgeRef.current = onSelectEdge;

  const posMap = useMemo(
    () => compute3DPositions(nodes, causalEdges, targetNode),
    [nodes, causalEdges, targetNode]
  );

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

  const applyCameraPreset = (preset: "perspective" | "top" | "traps") => {
    setCameraPreset(preset);
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    ctrl.target.set(0, 0, 0.3);
    if (preset === "perspective") {
      cam.position.set(-1.2, 6.4, 22.0);
    } else if (preset === "top") {
      cam.position.set(0, 22.0, 0.01);
    } else {
      cam.position.set(-4.2, 2.2, 20.0);
      ctrl.target.set(0, -0.3, 1.5);
    }
    ctrl.update();
  };

  // Update visual highlight states seamlessly on hover/selection without rebuilding WebGL scene
  useEffect(() => {
    Object.entries(nodeVisualRefs.current).forEach(([id, v]) => {
      const dim = connectedNodes && !connectedNodes.has(id);
      const isSel = selectedNodeId === id || hoveredNodeId === id;
      v.mat.transparent = Boolean(dim);
      v.mat.opacity = dim ? 0.22 : 1.0;
      v.mat.emissiveIntensity = isSel ? 0.72 : dim ? 0.1 : 0.35;
      v.el.style.opacity = dim ? "0.28" : "1";
      v.el.style.borderColor = isSel ? "#c084fc" : v.baseBorder;
      v.el.style.boxShadow = isSel ? "0 0 18px rgba(168, 85, 247, 0.45)" : "none";
    });

    edgeVisualRefs.current.forEach((ev) => {
      let dim = false;
      if (ev.isCausal) {
        dim = Boolean(connectedNodes && !(connectedNodes.has(ev.u) && connectedNodes.has(ev.v)));
      } else {
        const isPair =
          highlightedPair &&
          ((highlightedPair[0] === ev.u && highlightedPair[1] === ev.v) ||
            (highlightedPair[1] === ev.u && highlightedPair[0] === ev.v));
        dim = Boolean(
          (highlightedPair && !isPair) ||
            (connectedNodes && !connectedNodes.has(ev.u) && !connectedNodes.has(ev.v))
        );
      }
      const isSelEdge = selectedEdgeKey === ev.key;
      const op = dim ? 0.12 : isSelEdge ? 0.98 : ev.baseOpacity;
      ev.tubeMat.opacity = op;
      if (ev.coneMat) ev.coneMat.opacity = op;
    });
  }, [connectedNodes, selectedNodeId, hoveredNodeId, selectedEdgeKey, highlightedPair]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
      });
    } catch (err: any) {
      setWebglError(err?.message || "WebGL 3D context unavailable on this device.");
      return;
    }

    const width = container.clientWidth || 900;
    const height = container.clientHeight || 540;
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x05060a, 1);

    const labelRenderer = new CSS2DRenderer();
    labelRenderer.setSize(width, height);
    labelRenderer.domElement.style.position = "absolute";
    labelRenderer.domElement.style.top = "0";
    labelRenderer.domElement.style.left = "0";
    labelRenderer.domElement.style.pointerEvents = "none";

    container.innerHTML = "";
    container.appendChild(renderer.domElement);
    container.appendChild(labelRenderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x05060a, 0.018);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 120);
    camera.position.set(-1.2, 6.4, 22.0);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 7;
    controls.maxDistance = 32;
    controls.target.set(0, 0, 0.3);
    controls.update();
    controlsRef.current = controls;

    // Lighting
    const ambient = new THREE.AmbientLight(0xc7d2fe, 0.95);
    scene.add(ambient);
    const keyLight = new THREE.PointLight(0x818cf8, 2.2, 50);
    keyLight.position.set(-8, 10, 12);
    scene.add(keyLight);
    const fillLight = new THREE.PointLight(0x10b981, 1.8, 50);
    fillLight.position.set(10, -6, 8);
    scene.add(fillLight);

    // Subtle 3D spatial reference floor grid
    const grid = new THREE.GridHelper(28, 24, 0x312e81, 0x1e293b);
    grid.position.set(0, -5.2, 0);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.28;
    scene.add(grid);

    // Subtle depth stars
    const starCount = 150;
    const starGeo = new THREE.BufferGeometry();
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      starPos[i * 3] = (Math.random() - 0.5) * 44;
      starPos[i * 3 + 1] = (Math.random() - 0.5) * 26;
      starPos[i * 3 + 2] = (Math.random() - 0.5) * 28 - 4;
    }
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({ color: 0x6366f1, size: 0.08, transparent: true, opacity: 0.45 });
    scene.add(new THREE.Points(starGeo, starMat));

    nodeVisualRefs.current = {};
    edgeVisualRefs.current = [];

    const geometries: THREE.BufferGeometry[] = [starGeo];
    const materials: THREE.Material[] = [starMat];
    const pickableMeshes: THREE.Mesh[] = [];
    const animatedRings: THREE.Mesh[] = [];
    const pulsePackets: { mesh: THREE.Mesh; curve: THREE.QuadraticBezierCurve3; speed: number; offset: number }[] = [];

    const getRoleColor = (n: NodeMetadata) => {
      const isInt = n.id in interventions;
      const d = deltaMap[n.id];
      const inWave = d && d.wave_depth > 0 && Math.abs(d.delta) > 1e-3;
      if (isInt) return { hex: 0xa855f7, css: "#c084fc", border: "rgba(168,85,247,0.7)", role: "DO(X)" };
      if (n.kind === "target") return { hex: 0xf43f5e, css: "#fb7185", border: "rgba(244,63,94,0.75)", role: "TARGET" };
      if (n.kind === "event") return { hex: 0xf59e0b, css: "#fbbf24", border: "rgba(245,158,11,0.7)", role: "EVENT" };
      if (n.kind === "symptom") return { hex: 0xfb7185, css: "#fda4af", border: "rgba(251,113,133,0.7)", role: "TRAP" };
      if (inWave) return { hex: 0x10b981, css: "#34d399", border: "rgba(16,185,129,0.75)", role: n.actionable ? "CONTROL" : "AFFECTED" };
      if (n.kind === "exogenous") return { hex: 0x71717a, css: "#a1a1aa", border: "rgba(113,113,122,0.55)", role: "EXTERNAL" };
      return {
        hex: n.actionable ? 0x6366f1 : 0x3b82f6,
        css: n.actionable ? "#818cf8" : "#60a5fa",
        border: n.actionable ? "rgba(99,102,241,0.7)" : "rgba(59,130,246,0.65)",
        role: n.actionable ? "CONTROL" : "STATE",
      };
    };

    // Nodes
    nodes.forEach((n) => {
      const p = posMap[n.id];
      if (!p) return;
      const rc = getRoleColor(n);
      const isInt = n.id in interventions;

      let geo: THREE.BufferGeometry;
      if (n.kind === "target") {
        geo = new THREE.IcosahedronGeometry(0.62, 1);
      } else if (n.kind === "symptom" || isInt) {
        geo = new THREE.OctahedronGeometry(0.52, 0);
      } else if (n.kind === "event") {
        geo = new THREE.BoxGeometry(0.76, 0.76, 0.76);
      } else {
        geo = new THREE.SphereGeometry(0.48, 24, 18);
      }
      geometries.push(geo);

      const mat = new THREE.MeshStandardMaterial({
        color: rc.hex,
        emissive: rc.hex,
        emissiveIntensity: isInt ? 0.65 : 0.35,
        roughness: 0.25,
        metalness: 0.45,
        transparent: false,
        opacity: 1.0,
      });
      materials.push(mat);

      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(p.x, p.y, p.z);
      mesh.userData = { nodeId: n.id };
      scene.add(mesh);
      pickableMeshes.push(mesh);

      if (isInt || n.kind === "target") {
        const ringGeo = new THREE.TorusGeometry(0.78, 0.032, 10, 36);
        const ringMat = new THREE.MeshBasicMaterial({
          color: isInt ? 0xc084fc : rc.hex,
          transparent: true,
          opacity: 0.75,
        });
        geometries.push(ringGeo);
        materials.push(ringMat);
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.position.set(p.x, p.y, p.z);
        ring.rotation.x = Math.PI / 2.4;
        scene.add(ring);
        animatedRings.push(ring);
      }

      const d = deltaMap[n.id];
      const displayVal = d ? d.after : n.current_value;
      const valText =
        n.kind === "target"
          ? `${(displayVal * 100).toFixed(1)}%`
          : `${displayVal.toFixed(Math.abs(displayVal) < 10 ? 2 : 1)} ${n.unit}`.trim();

      const el = document.createElement("div");
      el.style.pointerEvents = "auto";
      el.style.cursor = "pointer";
      el.style.transition = "opacity 0.2s ease";
      el.className = "rounded-lg border px-2 py-1 text-[10px] shadow-lg backdrop-blur-md select-none";
      el.style.background = "rgba(8, 10, 18, 0.88)";
      el.style.borderColor = rc.border;

      const deltaHtml =
        d && Math.abs(d.pct_change) >= 0.5
          ? `<span style="margin-left:6px;font-weight:700;color:${
              n.kind === "target" ? (d.delta < 0 ? "#34d399" : "#fb7185") : "#c084fc"
            }">${d.delta >= 0 ? "+" : ""}${
              n.kind === "target" ? `${(d.delta * 100).toFixed(0)}pt` : `${d.pct_change.toFixed(0)}%`
            }</span>`
          : "";

      el.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;font-family:'JetBrains Mono',monospace;font-size:8px;font-weight:700;color:${rc.css}">
          <span>${rc.role}</span>
          ${isInt ? '<span style="color:#e9d5ff">✂</span>' : ""}
        </div>
        <div style="font-family:Inter,sans-serif;font-weight:600;color:#f4f4f5;font-size:10.5px;white-space:nowrap">${n.label}</div>
        <div style="font-family:'JetBrains Mono',monospace;color:#d4d4d8;font-size:9.5px;white-space:nowrap">${valText}${deltaHtml}</div>
      `;

      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        onSelectNodeRef.current(n.id);
      });
      el.addEventListener("mouseenter", () => setHoveredNodeId(n.id));
      el.addEventListener("mouseleave", () => setHoveredNodeId(null));

      const labelObj = new CSS2DObject(el);
      labelObj.position.set(p.x, p.y + 1.08, p.z);
      scene.add(labelObj);

      nodeVisualRefs.current[n.id] = { mat, el, baseBorder: rc.border, baseOpacity: 1.0 };
    });

    const addEdgeCurve = (
      u: string,
      v: string,
      colorHex: number,
      radius: number,
      baseOpacity: number,
      directed: boolean,
      emitPhotons: boolean,
      isCausal: boolean,
      badgeText?: string
    ) => {
      const p1 = posMap[u];
      const p2 = posMap[v];
      if (!p1 || !p2) return;
      const v1 = new THREE.Vector3(p1.x, p1.y, p1.z);
      const v2 = new THREE.Vector3(p2.x, p2.y, p2.z);
      const mid = v1.clone().add(v2).multiplyScalar(0.5);
      mid.y += Math.abs(v1.x - v2.x) > 8 ? 1.8 : 0.7;

      const curve = new THREE.QuadraticBezierCurve3(v1, mid, v2);
      const tubeGeo = new THREE.TubeGeometry(curve, 24, radius, 8, false);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: baseOpacity,
      });
      geometries.push(tubeGeo);
      materials.push(tubeMat);
      scene.add(new THREE.Mesh(tubeGeo, tubeMat));

      let coneMat: THREE.MeshBasicMaterial | undefined;
      if (directed) {
        const pt = curve.getPoint(0.84);
        const tangent = curve.getTangent(0.84).normalize();
        const coneGeo = new THREE.ConeGeometry(radius * 3.1, radius * 6.5, 10);
        coneMat = new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: baseOpacity });
        geometries.push(coneGeo);
        materials.push(coneMat);
        const cone = new THREE.Mesh(coneGeo, coneMat);
        cone.position.copy(pt);
        cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
        scene.add(cone);
      }

      edgeVisualRefs.current.push({
        u,
        v,
        isCausal,
        key: `${u}->${v}`,
        baseOpacity,
        tubeMat,
        coneMat,
      });

      if (emitPhotons) {
        const orbGeo = new THREE.SphereGeometry(radius * 2.1, 10, 10);
        const orbMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc, transparent: true, opacity: 0.92 });
        geometries.push(orbGeo);
        materials.push(orbMat);
        const orb = new THREE.Mesh(orbGeo, orbMat);
        scene.add(orb);
        pulsePackets.push({
          mesh: orb,
          curve,
          speed: 0.28 + Math.random() * 0.14,
          offset: Math.random(),
        });
      }

      if (badgeText) {
        const bEl = document.createElement("div");
        bEl.className = "rounded px-1.5 py-0.5 font-mono text-[9px] font-bold";
        bEl.style.background = "rgba(24, 16, 42, 0.9)";
        bEl.style.border = "1px solid rgba(251, 191, 36, 0.65)";
        bEl.style.color = "#fcd34d";
        bEl.textContent = badgeText;
        const bObj = new CSS2DObject(bEl);
        bObj.position.copy(curve.getPoint(0.5));
        scene.add(bObj);
      }
    };

    if (mode === "correlation" || mode === "traps") {
      const prunedPairSet = new Set(
        prunedEdges.flatMap((p) => [`${p.source}->${p.target}`, `${p.target}->${p.source}`])
      );
      correlationEdges.forEach((ce) => {
        if (mode === "traps" && !ce.is_spurious) return;
        if (
          mode === "traps" &&
          ce.source !== targetNode &&
          ce.target !== targetNode &&
          !prunedPairSet.has(`${ce.source}->${ce.target}`)
        ) {
          return;
        }
        const col = ce.is_spurious ? 0xf43f5e : 0xf59e0b;
        addEdgeCurve(ce.source, ce.target, col, 0.032, 0.65, false, false, false);
      });
    }

    if (mode === "causal" || mode === "traps") {
      causalEdges.forEach((e) => {
        const key = `${e.source}->${e.target}`;
        const isSev = severedSet.has(key);
        const isEm = emergingSet.has(key);
        const srcDelta = deltaMap[e.source];
        const waveActive =
          Object.keys(interventions).length > 0 &&
          !isSev &&
          srcDelta &&
          Math.abs(srcDelta.delta) > 1e-3;

        let col = 0x818cf8;
        if (isSev) col = 0xf59e0b;
        else if (isEm) col = 0xfbbf24;
        else if (waveActive) col = 0xc084fc;
        else if (e.is_direct_to_target) col = 0xfb7185;
        else if (e.weight < 0) col = 0x10b981;

        const baseOpacity = isSev ? 0.28 : mode === "traps" ? 0.3 : 0.85;
        const rad = waveActive ? 0.062 : Math.max(0.032, Math.min(0.056, Math.abs(e.weight) * 0.058));
        addEdgeCurve(
          e.source,
          e.target,
          col,
          rad,
          baseOpacity,
          true,
          !isSev && mode === "causal",
          true,
          isSev ? "✂ CUT" : undefined
        );
      });
    }

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos = { x: 0, y: 0 };

    const onDown = (ev: PointerEvent) => {
      downPos = { x: ev.clientX, y: ev.clientY };
    };
    const onUp = (ev: PointerEvent) => {
      const dist = Math.hypot(ev.clientX - downPos.x, ev.clientY - downPos.y);
      if (dist > 6) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickableMeshes, false);
      if (hits.length > 0 && hits[0].object.userData?.nodeId) {
        onSelectNodeRef.current(hits[0].object.userData.nodeId);
      } else {
        onSelectEdgeRef.current(null);
      }
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w < 10 || h < 10) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      labelRenderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(onResize) : null;
    ro?.observe(container);

    let animId = 0;
    const clock = new THREE.Clock();
    const tick = () => {
      animId = requestAnimationFrame(tick);
      const dt = Math.min(0.05, clock.getDelta());
      controls.autoRotate = autoOrbitRef.current;
      controls.autoRotateSpeed = 0.9;
      controls.update();

      animatedRings.forEach((r) => {
        r.rotation.z += dt * 1.1;
      });
      pulsePackets.forEach((p) => {
        p.offset = (p.offset + dt * p.speed) % 1;
        p.mesh.position.copy(p.curve.getPoint(p.offset));
      });

      renderer.render(scene, camera);
      labelRenderer.render(scene, camera);
    };
    tick();

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", onResize);
      ro?.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onDown);
      renderer.domElement.removeEventListener("pointerup", onUp);
      controls.dispose();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      renderer.dispose();
      container.innerHTML = "";
    };
  }, [
    nodes,
    causalEdges,
    correlationEdges,
    prunedEdges,
    targetNode,
    mode,
    posMap,
    interventions,
    severedSet,
    emergingSet,
    deltaMap,
  ]);

  if (webglError) {
    return (
      <div className="flex h-full min-h-[260px] flex-col items-center justify-center gap-2 bg-[#05060A] p-6 text-center text-xs text-zinc-400">
        <Box className="h-7 w-7 text-indigo-400" />
        <p className="font-semibold text-zinc-200">3D WebGL View Unavailable</p>
        <p>{webglError} Switch back to 2D Graph above to continue interacting cleanly.</p>
      </div>
    );
  }

  return (
    <div className="relative h-full min-h-[260px] w-full overflow-hidden bg-[#05060A]">
      <div ref={mountRef} className="h-full w-full" />

      {/* 3D Camera Exploration Controls */}
      <div className="absolute right-3 top-3 z-10 flex flex-wrap items-center gap-1 rounded-xl border border-white/10 bg-[#06070B]/85 p-1 text-[11px] backdrop-blur">
        {(
          [
            ["perspective", "Orbit"],
            ["top", "Top"],
            ["traps", "Z-Traps"],
          ] as ["perspective" | "top" | "traps", string][]
        ).map(([key, lbl]) => (
          <button
            key={key}
            onClick={() => applyCameraPreset(key)}
            className={`rounded-lg px-2 py-1 font-medium transition ${
              cameraPreset === key
                ? "bg-indigo-500/25 text-indigo-200"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            {lbl}
          </button>
        ))}

        <button
          onClick={() => setAutoOrbit((v) => !v)}
          className={`flex items-center gap-1 rounded-lg px-2 py-1 font-medium transition ${
            autoOrbit ? "bg-emerald-500/20 text-emerald-300" : "text-zinc-400 hover:text-zinc-200"
          }`}
        >
          {autoOrbit ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
          <span>Spin</span>
        </button>

        <button
          onClick={() => applyCameraPreset("perspective")}
          title="Reset 3D Camera"
          className="rounded-lg p-1 text-zinc-400 hover:text-white"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* 3D Interaction Hint */}
      <div className="pointer-events-none absolute bottom-3 left-3 z-10 flex items-center gap-2 rounded-lg border border-white/10 bg-[#06070B]/85 px-3 py-1.5 text-[11px] text-zinc-300 backdrop-blur">
        <Compass className="h-3.5 w-3.5 text-indigo-400" />
        <span>
          <strong>3D Spatial DAG</strong> · Drag to orbit 360° · Scroll to zoom · Right-drag to pan · Traps offset forward on Z-axis
        </span>
      </div>
    </div>
  );
};
