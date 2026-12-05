import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Box, Compass, Eye, Layers, Pause, Play, RotateCcw, Zap } from "lucide-react";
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
  pruneAnimStep?: number;
  isFullscreen?: boolean;
  rootCauseAttribution?: RootCauseAttribution[];
  structuralHealth?: StructuralHealthSummary | null;
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

const FLOOR_Y = -4.55;

function compute3DSpatialPositions(
  nodes: NodeMetadata[],
  edges: CausalEdge[],
  targetNode: string,
  explodeDepth: boolean
): { positions: Record<string, Vec3>; depths: Record<string, number>; maxDepth: number } {
  const nodeIds = nodes.map((n) => n.id);
  const metaMap = new Map(nodes.map((n) => [n.id, n]));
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

  const kindOrder = (id: string) => {
    const k = metaMap.get(id)?.kind;
    if (k === "exogenous") return 0;
    if (k === "event") return 1;
    if (k === "telemetry") return 2;
    if (k === "symptom") return 4;
    return 3;
  };

  const zScale = explodeDepth ? 1.55 : 1.0;
  const out: Record<string, Vec3> = {};

  sortedCols.forEach((c) => {
    const r = rank.get(c) ?? 0;
    const x = numCols === 0 ? 0 : -10.2 + (r / numCols) * 20.4;
    const group = [...(cols.get(c) || [])].sort((a, b) => kindOrder(a) - kindOrder(b));

    group.forEach((id, idx) => {
      const meta = metaMap.get(id);
      let y = 0.25;
      if (group.length === 1) {
        if (id === targetNode) y = 0.55;
        else if (meta?.kind === "symptom") y = -2.1;
        else y = r % 2 === 0 ? 1.55 : -0.35;
      } else {
        const ySpan = group.length === 2 ? 4.3 : Math.min(5.7, (group.length - 1) * 2.65);
        y =
          group.length === 2
            ? idx === 0
              ? ySpan / 2 + 0.3
              : -ySpan / 2 - 0.1
            : ySpan / 2 + 0.2 - (idx / (group.length - 1)) * ySpan;
        if (meta?.kind === "symptom") y -= 0.45;
      }

      // Three distinct Z tiers: Rear Input/Event Horizon | Center Physical Spine | Foreground Trap Quarantine Deck
      let z = 0.0;
      if (meta?.kind === "exogenous" || meta?.kind === "event") z = -2.15 * zScale;
      else if (meta?.kind === "telemetry") z = -0.35 * zScale;
      else if (meta?.kind === "symptom") z = 2.65 * zScale;
      else if (meta?.kind === "target") z = 0.1;

      // Subtle amphitheater concave wing curve
      z += Math.pow(Math.abs(x) / 11.0, 2) * 0.45;

      out[id] = { x, y, z };
    });
  });

  const depthObj: Record<string, number> = {};
  nodeIds.forEach((id) => {
    depthObj[id] = depth.get(id) ?? 0;
  });

  return { positions: out, depths: depthObj, maxDepth };
}

function createStarTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 32;
  c.height = 32;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(16, 16, 1, 16, 16, 15);
  g.addColorStop(0, "rgba(244,244,240,0.95)");
  g.addColorStop(0.45, "rgba(52,211,153,0.4)");
  g.addColorStop(1, "rgba(129,140,248,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 32, 32);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createHaloTexture(hexColor: string): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(64, 64, 4, 64, 64, 62);
  g.addColorStop(0, `${hexColor}E0`);
  g.addColorStop(0.32, `${hexColor}66`);
  g.addColorStop(0.7, `${hexColor}1C`);
  g.addColorStop(1, `${hexColor}00`);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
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
  pruneAnimStep = -1,
  isFullscreen = false,
  rootCauseAttribution = [],
  structuralHealth = null,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const labelDivRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [autoOrbit, setAutoOrbit] = useState<boolean>(false);
  const [explodeDepth, setExplodeDepth] = useState<boolean>(false);
  const [shockwaveActive, setShockwaveActive] = useState<boolean>(false);
  const [showHudTags, setShowHudTags] = useState<boolean>(true);
  const [camPreset, setCamPreset] = useState<"stage" | "angle" | "top" | "side">("stage");
  const [webglError, setWebglError] = useState<string | null>(null);
  const { isLight } = useTheme();

  const autoOrbitRef = useRef(autoOrbit);
  autoOrbitRef.current = autoOrbit;
  const shockwaveRef = useRef(shockwaveActive);
  shockwaveRef.current = shockwaveActive;
  const showHudTagsRef = useRef(showHudTags);
  showHudTagsRef.current = showHudTags;
  const onSelectNodeRef = useRef(onSelectNode);
  onSelectNodeRef.current = onSelectNode;
  const onSelectEdgeRef = useRef(onSelectEdge);
  onSelectEdgeRef.current = onSelectEdge;

  const spatialLayout = useMemo(
    () => compute3DSpatialPositions(nodes, causalEdges, targetNode, explodeDepth),
    [nodes, causalEdges, targetNode, explodeDepth]
  );
  const posMap = spatialLayout.positions;
  const depthMap = spatialLayout.depths;
  const maxTopoDepth = spatialLayout.maxDepth;

  const blameMap = useMemo(() => {
    const m: Record<string, RootCauseAttribution> = {};
    rootCauseAttribution.forEach((r) => (m[r.node_id] = r));
    return m;
  }, [rootCauseAttribution]);

  const driftMap = useMemo(() => {
    const m: Record<string, number> = {};
    (structuralHealth?.nodes || []).forEach((dn) => {
      if (dn.status !== "nominal") m[dn.node_id] = dn.z_score;
    });
    return m;
  }, [structuralHealth]);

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

  const hasInterventions = Object.keys(interventions).length > 0;
  const targetDelta = deltaMap[targetNode];
  const isTargetFixed = Boolean(hasInterventions && targetDelta && targetDelta.delta <= -0.015);

  const focusNode = hoveredNodeId || selectedNodeId;
  const connectedSet = useMemo(() => {
    if (!focusNode) return null;
    const s = new Set<string>([focusNode]);
    causalEdges.forEach((e) => {
      if (e.source === focusNode) s.add(e.target);
      if (e.target === focusNode) s.add(e.source);
    });
    return s;
  }, [focusNode, causalEdges]);

  const nodeVisualRefs = useRef<
    Record<
      string,
      {
        coreMat: THREE.MeshPhysicalMaterial;
        wireMat: THREE.LineBasicMaterial;
        glowMat: THREE.SpriteMaterial;
        stemMat: THREE.MeshBasicMaterial;
        beaconMat: THREE.MeshBasicMaterial;
        isTargetPayoff: boolean;
        kind: NodeMetadata["kind"];
        baseEmissive: number;
        depth: number;
      }
    >
  >({});

  const edgeVisualRefs = useRef<
    {
      u: string;
      v: string;
      isCausal: boolean;
      isSpurious: boolean;
      key: string;
      baseOpacity: number;
      coreMat: THREE.MeshBasicMaterial;
      sheathMat?: THREE.MeshBasicMaterial;
      coneMat?: THREE.MeshBasicMaterial;
      photonMats: THREE.MeshBasicMaterial[];
    }[]
  >([]);

  const getNodeTheme = (n: NodeMetadata) => {
    const isInt = n.id in interventions;
    const d = deltaMap[n.id];
    const inWave = Boolean(
      hasInterventions &&
        !isInt &&
        ((n.id === targetNode && isTargetFixed) ||
          (d && d.wave_depth >= 0 && Math.abs(d.delta) > 1e-3 && n.kind !== "symptom"))
    );
    const isTargetPayoff = n.id === targetNode && isTargetFixed;

    if (isTargetPayoff) {
      return {
        num: SEMANTIC.mitigator.numHex,
        accent: SEMANTIC.mitigator.hex,
        role: "VERIFIED FIX",
        borderClass: "border-emerald-400/75 bg-[#091A13]/95",
      };
    }
    if (n.kind === "target") {
      return {
        num: SEMANTIC.trap.numHex,
        accent: SEMANTIC.trap.hex,
        role: "OUTCOME",
        borderClass: "border-rose-400/75 bg-[#1D0E13]/95",
      };
    }
    if (isInt) {
      return {
        num: SEMANTIC.cause.numHex,
        accent: SEMANTIC.cause.hex,
        role: "DO(X) LEVER",
        borderClass: "border-indigo-400/80 bg-[#17193B]/95",
      };
    }
    if (n.kind === "symptom") {
      return {
        num: SEMANTIC.trap.numHex,
        accent: SEMANTIC.trap.hex,
        role: "CORR TRAP",
        borderClass: "border-rose-400/60 border-dashed bg-[#1A1014]/95",
      };
    }
    if (n.kind === "event") {
      return {
        num: SEMANTIC.event.numHex,
        accent: SEMANTIC.event.hex,
        role: "EVENT",
        borderClass: "border-amber-400/65 bg-[#1A150B]/95",
      };
    }
    if (inWave) {
      return {
        num: SEMANTIC.mitigator.numHex,
        accent: SEMANTIC.mitigator.hex,
        role: n.actionable ? "MITIGATOR" : "MITIGATED",
        borderClass: "border-emerald-400/65 bg-[#0C1C15]/95",
      };
    }
    if (n.kind === "exogenous") {
      return {
        num: SEMANTIC.neutral.numHex,
        accent: SEMANTIC.neutral.hex,
        role: "EXTERNAL",
        borderClass: "border-slate-500/55 bg-[#111314]/90",
      };
    }
    return {
      num: n.actionable ? SEMANTIC.cause.numHex : SEMANTIC.neutral.numHex,
      accent: n.actionable ? SEMANTIC.cause.hex : "#94A3B8",
      role: n.actionable ? "CAUSE LEVER" : "STATE",
      borderClass: n.actionable
        ? "border-indigo-400/60 bg-[#13152A]/95"
        : "border-[#383C3A] bg-[#121413]/95",
    };
  };

  const setCameraPreset = (preset: "stage" | "angle" | "top" | "side") => {
    setCamPreset(preset);
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    if (preset === "stage") {
      cam.position.set(0.4, 3.8, 22.8);
      ctrl.target.set(0, -0.35, 0.25);
    } else if (preset === "angle") {
      cam.position.set(-10.5, 6.2, 20.5);
      ctrl.target.set(0, -0.4, 0.25);
    } else if (preset === "top") {
      cam.position.set(0, 21.5, 4.2);
      ctrl.target.set(0, 0, 0.2);
    } else {
      cam.position.set(17.5, 3.8, 12.8);
      ctrl.target.set(0, -0.35, 0.25);
    }
    ctrl.update();
  };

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
    const height = container.clientHeight || 500;
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(isLight ? 0xf4f6f9 : 0x0b0c0b, 0);

    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(isLight ? 0xf4f6f9 : 0x0b0c0b, 0.009);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 160);
    camera.position.set(0.4, 3.8, 22.8);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 8;
    controls.maxDistance = 42;
    controls.target.set(0, -0.35, 0.25);
    controls.update();
    controlsRef.current = controls;

    // Rich Three-Point Holo Lighting
    scene.add(new THREE.AmbientLight(0xf4f4f0, 0.85));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.75);
    keyLight.position.set(9, 17, 14);
    scene.add(keyLight);
    const rimIndigo = new THREE.PointLight(0x818cf8, 4.2, 65);
    rimIndigo.position.set(-13, 8, -7);
    scene.add(rimIndigo);
    const rimEmerald = new THREE.PointLight(0x34d399, 3.4, 65);
    rimEmerald.position.set(13, -1, 7);
    scene.add(rimEmerald);
    const rimRose = new THREE.PointLight(0xfb7185, 2.2, 42);
    rimRose.position.set(0, -3, 12);
    scene.add(rimRose);

    const geometries: THREE.BufferGeometry[] = [];
    const materials: THREE.Material[] = [];
    const textures: THREE.Texture[] = [];

    // Main Horizon Spatial Coordinate Floor Grid + Polar Target Rings
    const floorGrid = new THREE.GridHelper(34, 34, isLight ? 0xcbd5e1 : 0x2c3230, isLight ? 0xe2e8f0 : 0x151817);
    floorGrid.position.set(0, FLOOR_Y, 0.2);
    scene.add(floorGrid);

    const polarGrid = new THREE.PolarGridHelper(11.8, 12, 4, 64, isLight ? 0xcbd5e1 : 0x2a312e, isLight ? 0xe2e8f0 : 0x1a1e1c);
    polarGrid.position.set(0, FLOOR_Y + 0.01, 0.2);
    scene.add(polarGrid);

    // 3 Architectural Translucent Depth Decks (Inputs Rear Deck | Core Spine | Foreground Traps Quarantine Shelf)
    const zScale = explodeDepth ? 1.55 : 1.0;
    const buildTierDeck = (w: number, d: number, y: number, z: number, colorHex: number, fillOp: number, edgeOp: number) => {
      const planeGeo = new THREE.PlaneGeometry(w, d);
      const planeMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: fillOp,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const plane = new THREE.Mesh(planeGeo, planeMat);
      plane.rotation.x = -Math.PI / 2;
      plane.position.set(0, y, z);
      scene.add(plane);

      const edgesGeo = new THREE.EdgesGeometry(planeGeo);
      const edgesMat = new THREE.LineBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: edgeOp,
      });
      const frame = new THREE.LineSegments(edgesGeo, edgesMat);
      frame.rotation.x = -Math.PI / 2;
      frame.position.set(0, y + 0.006, z);
      scene.add(frame);

      geometries.push(planeGeo, edgesGeo);
      materials.push(planeMat, edgesMat);
    };

    // Rear Inputs/Drivers Shelf
    buildTierDeck(24.0, 2.8, FLOOR_Y + 0.14, -2.1 * zScale, SEMANTIC.cause.numHex, 0.04, 0.24);
    // Center Physical Spine Stage Shelf
    buildTierDeck(24.8, 3.0, FLOOR_Y + 0.05, -0.1, SEMANTIC.mitigator.numHex, 0.03, 0.22);
    // Foreground Quarantined Traps Deck
    buildTierDeck(22.4, 2.5, FLOOR_Y + 0.14, 2.75 * zScale, SEMANTIC.trap.numHex, 0.06, 0.36);

    // Ambient volumetric particles
    const starTex = createStarTexture();
    textures.push(starTex);
    const pCount = 240;
    const pPos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {
      pPos[i * 3] = (Math.random() - 0.5) * 44;
      pPos[i * 3 + 1] = -3 + Math.random() * 18;
      pPos[i * 3 + 2] = -15 + Math.random() * 26;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      map: starTex,
      size: 0.25,
      transparent: true,
      opacity: isLight ? 0.14 : 0.45,
      depthWrite: false,
      blending: isLight ? THREE.NormalBlending : THREE.AdditiveBlending,
    });
    geometries.push(pGeo);
    materials.push(pMat);
    const dustField = new THREE.Points(pGeo, pMat);
    scene.add(dustField);

    nodeVisualRefs.current = {};
    edgeVisualRefs.current = [];

    const pickableMeshes: THREE.Object3D[] = [];
    const spinningParts: { mesh: THREE.Object3D; speed: number }[] = [];
    const gyroscopeRings: { mesh: THREE.Mesh; rx: number; ry: number }[] = [];
    const targetPulseWaves: { mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial; phase: number }[] = [];
    const pulsePackets: {
      mesh: THREE.Mesh;
      curve: THREE.QuadraticBezierCurve3;
      speed: number;
      offset: number;
    }[] = [];
    const hudNodes: { id: string; worldPos: THREE.Vector3; kind: NodeMetadata["kind"] }[] = [];

    const beaconGeo = new THREE.RingGeometry(0.42, 0.62, 32);
    const innerBeaconGeo = new THREE.CircleGeometry(0.18, 20);
    const pulseRingGeo = new THREE.RingGeometry(0.75, 0.92, 48);
    geometries.push(beaconGeo, innerBeaconGeo, pulseRingGeo);

    // Build Sculpted 3D Reactor Node Assemblies
    nodes.forEach((n) => {
      const p = posMap[n.id];
      if (!p) return;
      const th = getNodeTheme(n);
      const isInt = n.id in interventions;
      const d = deltaMap[n.id];
      const isTargetPayoff = n.id === targetNode && isTargetFixed;

      const nodeGroup = new THREE.Group();
      nodeGroup.position.set(p.x, p.y, p.z);

      let mainGeo: THREE.BufferGeometry;
      if (n.kind === "target") {
        mainGeo = new THREE.IcosahedronGeometry(0.84, 1);
      } else if (n.kind === "symptom") {
        mainGeo = new THREE.OctahedronGeometry(0.68, 0);
      } else if (n.kind === "event") {
        mainGeo = new THREE.BoxGeometry(0.9, 0.9, 0.9);
      } else if (n.actionable) {
        mainGeo = new THREE.CylinderGeometry(0.58, 0.64, 0.88, 6);
      } else {
        mainGeo = new THREE.DodecahedronGeometry(0.64, 0);
      }
      geometries.push(mainGeo);

      const coreMat = new THREE.MeshPhysicalMaterial({
        color: th.num,
        emissive: th.num,
        emissiveIntensity: isInt || isTargetPayoff || n.kind === "target" ? 0.62 : 0.34,
        metalness: 0.35,
        roughness: 0.14,
        clearcoat: 1.0,
        clearcoatRoughness: 0.1,
        transparent: true,
        opacity: 0.92,
      });
      materials.push(coreMat);

      const coreMesh = new THREE.Mesh(mainGeo, coreMat);
      coreMesh.userData = { nodeId: n.id };
      nodeGroup.add(coreMesh);
      pickableMeshes.push(coreMesh);
      spinningParts.push({
        mesh: coreMesh,
        speed: n.kind === "target" ? 0.32 : n.kind === "symptom" ? -0.45 : 0.24,
      });

      // Outer Wireframe Facet Cage
      const wireScale = n.kind === "target" ? 1.24 : 1.22;
      const edgesGeo = new THREE.EdgesGeometry(mainGeo);
      const wireMat = new THREE.LineBasicMaterial({
        color: isTargetPayoff ? 0x6ee7b7 : isInt ? 0xc7d2fe : th.num,
        transparent: true,
        opacity: 0.72,
      });
      geometries.push(edgesGeo);
      materials.push(wireMat);
      const wireMesh = new THREE.LineSegments(edgesGeo, wireMat);
      wireMesh.scale.setScalar(wireScale);
      nodeGroup.add(wireMesh);
      spinningParts.push({
        mesh: wireMesh,
        speed: n.kind === "target" ? -0.22 : -0.15,
      });

      // Inner Glowing Energy Core inside translucent shapes
      const innerOrbGeo = new THREE.SphereGeometry(n.kind === "target" ? 0.38 : 0.26, 16, 16);
      const innerOrbMat = new THREE.MeshBasicMaterial({
        color: isTargetPayoff ? 0xa7f3d0 : 0xffffff,
        transparent: true,
        opacity: isTargetPayoff || isInt ? 0.9 : 0.6,
      });
      geometries.push(innerOrbGeo);
      materials.push(innerOrbMat);
      nodeGroup.add(new THREE.Mesh(innerOrbGeo, innerOrbMat));

      // Orbital Gyroscope / Surgery Rings
      if (n.kind === "target" || isInt || n.actionable) {
        const ringGeo = new THREE.TorusGeometry(
          n.kind === "target" ? 1.32 : isInt ? 1.05 : 0.88,
          n.kind === "target" || isInt ? 0.036 : 0.02,
          12,
          56
        );
        const ringMat = new THREE.MeshBasicMaterial({
          color: th.num,
          transparent: true,
          opacity: n.kind === "target" || isInt ? 0.85 : 0.42,
        });
        geometries.push(ringGeo);
        materials.push(ringMat);
        const r1 = new THREE.Mesh(ringGeo, ringMat);
        r1.rotation.x = Math.PI / 2.4;
        nodeGroup.add(r1);
        gyroscopeRings.push({ mesh: r1, rx: 0.22, ry: n.kind === "target" ? 0.95 : 0.55 });

        if (n.kind === "target" || isInt) {
          const r2 = new THREE.Mesh(ringGeo, ringMat);
          r2.rotation.y = Math.PI / 3;
          nodeGroup.add(r2);
          gyroscopeRings.push({ mesh: r2, rx: -0.65, ry: 0.42 });
        }
        if (n.kind === "target") {
          const r3 = new THREE.Mesh(ringGeo, ringMat);
          r3.scale.setScalar(1.16);
          r3.rotation.z = Math.PI / 4;
          nodeGroup.add(r3);
          gyroscopeRings.push({ mesh: r3, rx: 0.4, ry: -0.7 });
        }
      }

      scene.add(nodeGroup);

      // Additive Halo Aura behind each 3D Core
      const haloTex = createHaloTexture(th.accent);
      textures.push(haloTex);
      const glowMat = new THREE.SpriteMaterial({
        map: haloTex,
        transparent: true,
        opacity: isInt || isTargetPayoff || n.kind === "target" ? 0.9 : 0.56,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      materials.push(glowMat);
      const glowSprite = new THREE.Sprite(glowMat);
      glowSprite.position.set(p.x, p.y, p.z);
      glowSprite.scale.set(n.kind === "target" ? 3.8 : 2.9, n.kind === "target" ? 3.8 : 2.9, 1);
      scene.add(glowSprite);

      // Vertical Drop Stem + Blame Leverage Pillar + Illuminated Deck Beacon
      const deckY = n.kind === "symptom" || n.kind === "exogenous" || n.kind === "event"
        ? FLOOR_Y + 0.14
        : FLOOR_Y + 0.05;
      const stemH = Math.max(0.25, p.y - deckY);
      const stemGeo = new THREE.CylinderGeometry(0.022, 0.022, stemH, 8);
      const stemMat = new THREE.MeshBasicMaterial({
        color: th.num,
        transparent: true,
        opacity: 0.44,
      });
      geometries.push(stemGeo);
      materials.push(stemMat);
      const stem = new THREE.Mesh(stemGeo, stemMat);
      stem.position.set(p.x, deckY + stemH / 2, p.z);
      scene.add(stem);

      // 3D Causal Blame / Risk Leverage Column (flat pedestal on 0.0pt correlation traps!)
      const blameInfo = blameMap[n.id];
      const blamePts = blameInfo?.blame_pts ?? 0;
      const colFactor =
        n.kind === "symptom"
          ? 0.02
          : n.kind === "target"
          ? isTargetPayoff
            ? 0.18
            : Math.max(0.25, Math.min(0.88, d ? d.after : n.current_value))
          : isInt
          ? 0.58
          : blamePts > 0.5
          ? Math.max(0.16, Math.min(0.84, blamePts / 48.0))
          : 0.05;
      const towerH = Math.max(0.08, stemH * colFactor);
      const towerGeo = new THREE.CylinderGeometry(
        n.kind === "symptom" ? 0.36 : 0.22,
        n.kind === "symptom" ? 0.42 : 0.32,
        towerH,
        6
      );
      const towerMat = new THREE.MeshBasicMaterial({
        color: th.num,
        transparent: true,
        opacity: n.kind === "symptom" ? 0.12 : isLight ? 0.24 : 0.3,
      });
      const towerEdges = new THREE.EdgesGeometry(towerGeo);
      const towerEdgeMat = new THREE.LineBasicMaterial({
        color: th.num,
        transparent: true,
        opacity: n.kind === "symptom" ? 0.28 : 0.52,
      });
      geometries.push(towerGeo, towerEdges);
      materials.push(towerMat, towerEdgeMat);
      const towerMesh = new THREE.Mesh(towerGeo, towerMat);
      towerMesh.position.set(p.x, deckY + towerH / 2, p.z);
      const towerCage = new THREE.LineSegments(towerEdges, towerEdgeMat);
      towerCage.position.copy(towerMesh.position);
      scene.add(towerMesh, towerCage);

      // Observed vs Counterfactual "Ghost Twin" Wireframe Core when do(X) saves the Target
      if (isTargetPayoff && d) {
        const gx = p.x - 1.55;
        const gy = p.y + 1.45;
        const gz = p.z - 0.95;
        const ghostGeo = new THREE.IcosahedronGeometry(0.76, 1);
        const ghostWireGeo = new THREE.EdgesGeometry(ghostGeo);
        const ghostMat = new THREE.LineBasicMaterial({
          color: SEMANTIC.trap.numHex,
          transparent: true,
          opacity: isLight ? 0.78 : 0.62,
        });
        const ghostFillMat = new THREE.MeshBasicMaterial({
          color: SEMANTIC.trap.numHex,
          transparent: true,
          opacity: isLight ? 0.14 : 0.12,
          depthWrite: false,
        });
        const ghostMesh = new THREE.LineSegments(ghostWireGeo, ghostMat);
        const ghostInner = new THREE.Mesh(ghostGeo, ghostFillMat);
        ghostMesh.position.set(gx, gy, gz);
        ghostInner.position.set(gx, gy, gz);
        spinningParts.push({ mesh: ghostMesh, speed: 0.22 }, { mesh: ghostInner, speed: 0.22 });

        const bridgeGeo = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(gx, gy, gz),
          new THREE.Vector3(p.x, p.y, p.z),
        ]);
        const bridgeMat = new THREE.LineBasicMaterial({
          color: SEMANTIC.mitigator.numHex,
          transparent: true,
          opacity: 0.78,
        });
        geometries.push(ghostGeo, ghostWireGeo, bridgeGeo);
        materials.push(ghostMat, ghostFillMat, bridgeMat);
        scene.add(ghostMesh, ghostInner, new THREE.Line(bridgeGeo, bridgeMat));
      }

      // Structural Drift Alert Ring in 3D when mechanism z >= 2.0 sigma
      if (driftMap[n.id]) {
        const dRingGeo = new THREE.TorusGeometry(1.06, 0.045, 10, 40);
        const dRingMat = new THREE.MeshBasicMaterial({
          color: SEMANTIC.event.numHex,
          transparent: true,
          opacity: 0.88,
        });
        geometries.push(dRingGeo);
        materials.push(dRingMat);
        const dRing = new THREE.Mesh(dRingGeo, dRingMat);
        dRing.rotation.x = Math.PI / 2;
        nodeGroup.add(dRing);
        gyroscopeRings.push({ mesh: dRing, rx: 0.5, ry: 1.1 });
      }

      const beaconMat = new THREE.MeshBasicMaterial({
        color: th.num,
        transparent: true,
        opacity: 0.75,
        side: THREE.DoubleSide,
      });
      materials.push(beaconMat);
      const beacon = new THREE.Mesh(beaconGeo, beaconMat);
      beacon.rotation.x = -Math.PI / 2;
      beacon.position.set(p.x, deckY + 0.02, p.z);
      const beaconCore = new THREE.Mesh(innerBeaconGeo, beaconMat);
      beaconCore.rotation.x = -Math.PI / 2;
      beaconCore.position.set(p.x, deckY + 0.025, p.z);
      scene.add(beacon, beaconCore);

      if (n.kind === "target" || isInt) {
        const waveMat = new THREE.MeshBasicMaterial({
          color: th.num,
          transparent: true,
          opacity: 0.55,
          side: THREE.DoubleSide,
        });
        materials.push(waveMat);
        const waveMesh = new THREE.Mesh(pulseRingGeo, waveMat);
        waveMesh.rotation.x = -Math.PI / 2;
        waveMesh.position.set(p.x, deckY + 0.03, p.z);
        scene.add(waveMesh);
        targetPulseWaves.push({
          mesh: waveMesh,
          mat: waveMat,
          phase: n.kind === "target" ? 0 : 0.5,
        });
      }

      // Register world-space anchor for crisp Retina HUD projection
      // Place Traps below diamond (-1.12), upper nodes cleanly above crystal (+1.28 / +1.48 Target)
      const labelOffsetY = n.kind === "symptom" ? -1.16 : n.kind === "target" ? 1.56 : 1.18;
      hudNodes.push({
        id: n.id,
        kind: n.kind,
        worldPos: new THREE.Vector3(p.x, p.y + labelOffsetY, p.z),
      });

      nodeVisualRefs.current[n.id] = {
        coreMat,
        wireMat,
        glowMat,
        stemMat,
        beaconMat,
        isTargetPayoff,
        kind: n.kind,
        baseEmissive: isInt || isTargetPayoff || n.kind === "target" ? 0.62 : 0.34,
        depth: depthMap[n.id] ?? 0,
      };
    });

    // Luminous Double-Sheath Energy Conduits & Multi-Photon Streamers
    const addEdgeCurve = (
      u: string,
      v: string,
      colorHex: number,
      radius: number,
      baseOpacity: number,
      directed: boolean,
      emitPhotons: boolean,
      isCausal: boolean,
      isSpurious = false,
      fanOffset = 0
    ) => {
      const pu = posMap[u];
      const pv = posMap[v];
      if (!pu || !pv) return;

      const v1 = new THREE.Vector3(pu.x, pu.y, pu.z);
      const v2 = new THREE.Vector3(pv.x, pv.y, pv.z);
      const mid = new THREE.Vector3().addVectors(v1, v2).multiplyScalar(0.5);
      const dist = v1.distanceTo(v2);
      mid.y += (dist > 7.5 ? 1.35 : 0.45) + fanOffset;
      mid.z += (Math.abs(pu.z - pv.z) < 0.2 ? 0.55 : 0) + fanOffset * 0.35;

      const curve = new THREE.QuadraticBezierCurve3(v1, mid, v2);
      const tubeGeo = new THREE.TubeGeometry(curve, 36, radius, 8, false);
      const coreMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: baseOpacity,
      });
      geometries.push(tubeGeo);
      materials.push(coreMat);
      scene.add(new THREE.Mesh(tubeGeo, coreMat));

      // Additive soft outer glow sheath on causal conduits
      let sheathMat: THREE.MeshBasicMaterial | undefined;
      if (isCausal && radius >= 0.04) {
        const sheathGeo = new THREE.TubeGeometry(curve, 32, radius * 2.35, 8, false);
        sheathMat = new THREE.MeshBasicMaterial({
          color: colorHex,
          transparent: true,
          opacity: baseOpacity * 0.22,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        geometries.push(sheathGeo);
        materials.push(sheathMat);
        scene.add(new THREE.Mesh(sheathGeo, sheathMat));
      }

      let coneMat: THREE.MeshBasicMaterial | undefined;
      if (directed) {
        const conePos = curve.getPoint(0.76);
        const tangent = curve.getTangent(0.76);
        const coneGeo = new THREE.ConeGeometry(Math.max(0.14, radius * 3.1), 0.36, 10);
        coneMat = new THREE.MeshBasicMaterial({
          color: colorHex,
          transparent: true,
          opacity: Math.min(1, baseOpacity + 0.08),
        });
        const cone = new THREE.Mesh(coneGeo, coneMat);
        cone.position.copy(conePos);
        cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
        geometries.push(coneGeo);
        materials.push(coneMat);
        scene.add(cone);
      }

      const photonMats: THREE.MeshBasicMaterial[] = [];
      if (emitPhotons) {
        const count = radius >= 0.06 ? 3 : 2;
        for (let k = 0; k < count; k++) {
          const pOrbGeo = new THREE.SphereGeometry(radius * 2.1, 10, 10);
          const pOrbMat = new THREE.MeshBasicMaterial({
            color: 0xf4f4f0,
            transparent: true,
            opacity: baseOpacity,
          });
          const pMesh = new THREE.Mesh(pOrbGeo, pOrbMat);
          geometries.push(pOrbGeo);
          materials.push(pOrbMat);
          photonMats.push(pOrbMat);
          scene.add(pMesh);
          pulsePackets.push({
            mesh: pMesh,
            curve,
            speed: radius >= 0.06 ? 0.56 : 0.36,
            offset: (k / count + Math.random() * 0.15) % 1,
          });
        }
      }

      edgeVisualRefs.current.push({
        u,
        v,
        isCausal,
        isSpurious,
        key: `${u}->${v}`,
        baseOpacity,
        coreMat,
        sheathMat,
        coneMat,
        photonMats,
      });
    };

    // Pre-build correlation filaments (faded in cleanly on Correlation/Traps modes or Prune Story with 0 rebuild flicker)
    correlationEdges.forEach((ce, idx) => {
      addEdgeCurve(
        ce.source,
        ce.target,
        ce.is_spurious ? SEMANTIC.trap.numHex : SEMANTIC.neutral.numHex,
        ce.is_spurious ? 0.036 : 0.02,
        0,
        false,
        false,
        false,
        ce.is_spurious,
        (idx % 3 - 1) * 0.48
      );
    });

    causalEdges.forEach((e) => {
      const key = `${e.source}->${e.target}`;
      const isSev = severedSet.has(key);
      const isEm = emergingSet.has(key);
      const srcDelta = deltaMap[e.source];
      const waveActive = hasInterventions && !isSev && srcDelta && Math.abs(srcDelta.delta) > 1e-3;

      let col: number =
        e.weight < 0
          ? SEMANTIC.mitigator.numHex
          : e.is_direct_to_target
          ? SEMANTIC.trap.numHex
          : SEMANTIC.cause.numHex;
      if (isSev) col = SEMANTIC.event.numHex;
      else if (isEm) col = SEMANTIC.event.numHex;
      else if (waveActive && isTargetFixed) col = SEMANTIC.mitigator.numHex;
      else if (waveActive) col = SEMANTIC.cause.numHex;

      const baseOpacity = isSev ? 0.32 : 0.92;
      const rad = waveActive
        ? 0.072
        : Math.max(0.04, Math.min(0.064, Math.abs(e.weight) * 0.064));
      addEdgeCurve(
        e.source,
        e.target,
        col,
        rad,
        baseOpacity,
        true,
        !isSev,
        true,
        false
      );
    });

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos = { x: 0, y: 0 };

    const onDown = (ev: PointerEvent) => {
      downPos = { x: ev.clientX, y: ev.clientY };
    };
    const onMove = (ev: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickableMeshes, false);
      const hitId = hits.length > 0 ? (hits[0].object.userData?.nodeId as string | null) : null;
      renderer.domElement.style.cursor = hitId ? "pointer" : "grab";
      setHoveredNodeId((prev) => (prev === hitId ? prev : hitId));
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
    renderer.domElement.addEventListener("pointermove", onMove);
    renderer.domElement.addEventListener("pointerup", onUp);

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w < 10 || h < 10) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(onResize) : null;
    ro?.observe(container);

    let animId = 0;
    const clock = new THREE.Clock();
    const projVec = new THREE.Vector3();

    const tick = () => {
      animId = requestAnimationFrame(tick);
      const dt = Math.min(0.05, clock.getDelta());
      const elapsed = clock.elapsedTime;

      controls.autoRotate = autoOrbitRef.current;
      controls.autoRotateSpeed = 0.7;
      controls.update();

      dustField.rotation.y += dt * 0.015;
      spinningParts.forEach((sp) => {
        sp.mesh.rotation.y += dt * sp.speed;
      });
      gyroscopeRings.forEach((gr) => {
        gr.mesh.rotation.x += dt * gr.rx;
        gr.mesh.rotation.y += dt * gr.ry;
      });
      targetPulseWaves.forEach((pw) => {
        const t = (elapsed * 0.55 + pw.phase) % 1;
        pw.mesh.scale.setScalar(0.85 + t * 1.9);
        pw.mat.opacity = (1 - t) * 0.55;
      });
      pulsePackets.forEach((p) => {
        p.offset = (p.offset + dt * p.speed) % 1;
        p.mesh.position.copy(p.curve.getPoint(p.offset));
      });

      if (shockwaveRef.current) {
        const waveDepth = (elapsed * 1.35) % (maxTopoDepth + 1.4);
        Object.entries(nodeVisualRefs.current).forEach(([nid, vr]) => {
          const hit = Math.max(0, 1 - Math.abs(waveDepth - vr.depth) / 0.85);
          const blocked = isTargetFixed && nid === targetNode;
          vr.coreMat.emissiveIntensity = blocked
            ? vr.baseEmissive
            : vr.baseEmissive + hit * 1.25;
        });
      }

      renderer.render(scene, camera);

      // Update pixel-sharp screen-projected HTML HUD tags directly via DOM refs (0 React re-renders)
      const w = container.clientWidth || 900;
      const h = container.clientHeight || 500;
      const showTags = showHudTagsRef.current;
      hudNodes.forEach(({ id, worldPos }) => {
        const el = labelDivRefs.current[id];
        if (!el) return;
        projVec.copy(worldPos).project(camera);
        if (!showTags || projVec.z > 1 || projVec.z < -1) {
          el.style.visibility = "hidden";
          return;
        }
        const sx = (projVec.x * 0.5 + 0.5) * w;
        const sy = (-projVec.y * 0.5 + 0.5) * h;
        const clampedX = Math.max(76, Math.min(w - 76, sx));
        const clampedY = Math.max(26, Math.min(h - 32, sy));
        el.style.visibility = "visible";
        el.style.transform = `translate3d(${clampedX.toFixed(1)}px, ${clampedY.toFixed(1)}px, 0) translate(-50%, -50%)`;
        el.style.zIndex = String(Math.round((1 - projVec.z) * 100));
      });
    };
    tick();

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", onResize);
      ro?.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onDown);
      renderer.domElement.removeEventListener("pointermove", onMove);
      renderer.domElement.removeEventListener("pointerup", onUp);
      controls.dispose();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      textures.forEach((t) => t.dispose());
      renderer.dispose();
    };
  }, [
    nodes,
    causalEdges,
    correlationEdges,
    prunedEdges,
    targetNode,
    posMap,
    deltaMap,
    severedSet,
    emergingSet,
    interventions,
    explodeDepth,
    isLight,
    depthMap,
    blameMap,
    driftMap,
    maxTopoDepth,
    isTargetFixed,
  ]);

  // Trigger resize smoothly when entering/exiting fullscreen
  useEffect(() => {
    window.dispatchEvent(new Event("resize"));
  }, [isFullscreen]);

  // Reactive opacity / highlight / pruning story transitions
  useEffect(() => {
    Object.entries(nodeVisualRefs.current).forEach(([nid, ref]) => {
      const pruneDimmed =
        pruneAnimStep >= 2 &&
        nid !== targetNode &&
        (ref.kind === "symptom" || ref.kind === "exogenous");

      const keepFull =
        !pruneDimmed &&
        (ref.isTargetPayoff ||
          !connectedSet ||
          connectedSet.has(nid) ||
          nid in interventions);

      ref.coreMat.opacity = keepFull ? 0.94 : 0.36;
      ref.wireMat.opacity = keepFull ? 0.72 : 0.2;
      ref.glowMat.opacity = keepFull ? 0.88 : 0.18;
      ref.stemMat.opacity = keepFull ? 0.44 : 0.14;
      ref.beaconMat.opacity = keepFull ? 0.75 : 0.25;

      const labelEl = labelDivRefs.current[nid];
      if (labelEl) {
        labelEl.style.opacity = keepFull ? "1" : "0.42";
      }
    });

    edgeVisualRefs.current.forEach((er) => {
      const isPairHi =
        highlightedPair &&
        ((highlightedPair[0] === er.u && highlightedPair[1] === er.v) ||
          (highlightedPair[1] === er.u && highlightedPair[0] === er.v));
      const touchesFocus = focusNode && (er.u === focusNode || er.v === focusNode);
      const isSel = selectedEdgeKey === er.key;

      let op = er.baseOpacity;

      if (pruneAnimStep >= 0) {
        if (!er.isCausal) {
          if (pruneAnimStep === 0) op = er.isSpurious ? 0.82 : 0.45;
          else if (pruneAnimStep === 1) op = er.isSpurious ? 0.62 : 0.1;
          else if (pruneAnimStep === 2) op = er.isSpurious ? 0.15 : 0.04;
          else op = 0.02;
        } else {
          if (pruneAnimStep === 0) op = 0.25;
          else if (pruneAnimStep === 1) op = 0.86;
          else op = 1.0;
        }
      } else if (!er.isCausal) {
        if (mode === "causal") {
          op = 0;
        } else if (highlightedPair) {
          op = isPairHi ? 0.95 : 0.08;
        } else if (mode === "traps") {
          op = er.isSpurious ? 0.65 : 0;
        } else {
          op = er.isSpurious ? 0.56 : 0.22;
        }
      } else {
        if (mode === "correlation") {
          op = 0.15;
        } else if (mode === "traps") {
          op = 0.34;
        } else if (highlightedPair) {
          op = isPairHi ? 1.0 : 0.14;
        } else if (focusNode) {
          const keepSurgeryFlow = !hoveredNodeId && hasInterventions;
          op = touchesFocus ? 1.0 : keepSurgeryFlow ? 0.86 : 0.24;
        } else if (isSel) {
          op = 1.0;
        }
      }

      er.coreMat.opacity = op;
      if (er.sheathMat) er.sheathMat.opacity = op * 0.24;
      if (er.coneMat) er.coneMat.opacity = Math.min(1, op);
      er.photonMats.forEach((pm) => {
        pm.opacity = op > 0.45 ? 0.96 : 0;
      });
    });
  }, [
    mode,
    focusNode,
    hoveredNodeId,
    connectedSet,
    highlightedPair,
    selectedEdgeKey,
    interventions,
    posMap,
    pruneAnimStep,
    hasInterventions,
    targetNode,
  ]);

  if (webglError) {
    return (
      <div className="flex h-full min-h-[380px] flex-col items-center justify-center rounded-md border border-[#262928] bg-[#0B0C0B] p-6 text-center">
        <Box className="mb-2 h-8 w-8 text-indigo-400" />
        <h3 className="text-sm font-bold text-[#F4F4F0]">WebGL 3D View Unavailable</h3>
        <p className="mt-1 max-w-md text-xs text-[#CBD5E1]">{webglError}</p>
      </div>
    );
  }

  return (
    <div
      className="relative h-full min-h-[380px] w-full overflow-hidden"
      style={{
        background: isLight
          ? "radial-gradient(circle at 50% 40%, rgba(224, 231, 255, 0.55) 0%, rgba(241, 245, 249, 0.96) 52%, #F4F6F9 85%)"
          : "radial-gradient(circle at 50% 40%, rgba(28, 36, 56, 0.44) 0%, rgba(14, 18, 17, 0.9) 48%, #0B0C0B 85%)",
      }}
    >
      <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

      {/* Crisp Retina DOM Projected Glass Tags Tracking Each 3D Reactor Core */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        {nodes.map((n) => {
          const th = getNodeTheme(n);
          const d = deltaMap[n.id];
          const displayVal = d ? d.after : n.current_value;
          const isTargetPayoff = n.id === targetNode && isTargetFixed;
          const isSelected = selectedNodeId === n.id;

          const valText =
            n.kind === "target"
              ? isTargetPayoff && d
                ? `${(d.before * 100).toFixed(0)}% → ${(d.after * 100).toFixed(0)}%`
                : `${(displayVal * 100).toFixed(1)}%`
              : `${displayVal.toFixed(Math.abs(displayVal) < 10 ? 2 : 1)} ${n.unit}`.trim();

          const deltaBadge =
            d && Math.abs(d.pct_change) >= 0.5
              ? `${d.delta >= 0 ? "+" : ""}${
                  n.kind === "target" ? `${(d.delta * 100).toFixed(0)}pt` : `${d.pct_change.toFixed(0)}%`
                }`
              : null;

          return (
            <button
              key={n.id}
              ref={(el) => {
                labelDivRefs.current[n.id] = el;
              }}
              type="button"
              onClick={() => onSelectNode(n.id)}
              onMouseEnter={() => setHoveredNodeId(n.id)}
              onMouseLeave={() => setHoveredNodeId(null)}
              style={{ visibility: "hidden" }}
              className={`pointer-events-auto absolute left-0 top-0 min-w-[126px] max-w-[162px] rounded-md border px-2.5 py-1 text-left shadow-xl backdrop-blur-md transition-opacity duration-300 ${
                th.borderClass
              } ${isSelected ? (isLight ? "ring-2 ring-indigo-500" : "ring-2 ring-white/55") : "hover:border-indigo-400/60"}`}
            >
              <div className="flex items-center justify-between gap-1.5">
                <span
                  className="truncate font-mono text-[9.5px] font-bold uppercase tracking-wider"
                  style={{ color: th.accent }}
                >
                  {th.role}
                </span>
                {n.id in interventions && (
                  <span className="shrink-0 font-mono text-[9.5px] font-bold text-indigo-200">
                    DO(X)
                  </span>
                )}
              </div>
              <div className="truncate text-[11.5px] font-semibold leading-tight text-[#F4F4F0]">
                {n.label}
              </div>
              <div className="mt-0.5 flex items-baseline justify-between gap-2 font-mono text-[11px]">
                <span className={isTargetPayoff ? "font-bold text-emerald-300" : "text-[#CBD5E1]"}>
                  {valText}
                </span>
                {deltaBadge && (
                  <span
                    className={`font-bold ${
                      d!.delta < 0 ? "text-emerald-400" : "text-indigo-300"
                    }`}
                  >
                    {deltaBadge}
                  </span>
                )}
              </div>
            </button>
          );
        })}
      </div>

      {/* Top Right Spatial Camera & Layer Controls (Rounded Pill Capsule) */}
      <div className="absolute right-3 top-3 flex flex-wrap items-center gap-1 rounded-full border border-[#262928] bg-[#131514]/95 p-1 shadow-xl backdrop-blur-md">
        {(
          [
            ["stage", "3D Stage"],
            ["angle", "Hero Angle"],
            ["top", "Top"],
            ["side", "Z-Depth"],
          ] as const
        ).map(([k, lbl]) => (
          <button
            key={k}
            type="button"
            onClick={() => setCameraPreset(k)}
            className={`rounded-full px-3 py-1 text-xs font-medium transition ${
              camPreset === k
                ? "bg-[#F4F4F0] text-[#0B0C0B] font-semibold"
                : "text-[#CBD5E1] hover:text-[#F4F4F0]"
            }`}
          >
            {lbl}
          </button>
        ))}

        <div className="mx-0.5 h-4 w-px bg-[#262928]" />

        <button
          type="button"
          onClick={() => setExplodeDepth((d) => !d)}
          className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium transition ${
            explodeDepth
              ? "bg-indigo-500/20 text-indigo-200"
              : "text-[#CBD5E1] hover:text-[#F4F4F0]"
          }`}
          title="Separate Trap Quarantine Deck further in Z depth"
        >
          <Layers className="h-3.5 w-3.5" />
          <span>Explode Z</span>
        </button>

        <button
          type="button"
          onClick={() => setShockwaveActive((s) => !s)}
          className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium transition ${
            shockwaveActive
              ? "bg-amber-500/25 text-amber-200"
              : "text-[#CBD5E1] hover:text-[#F4F4F0]"
          }`}
          title="Replay topological causal shockwave latency across layers"
        >
          <Zap className="h-3.5 w-3.5" />
          <span>Shockwave</span>
        </button>

        <button
          type="button"
          onClick={() => setShowHudTags((v) => !v)}
          className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium transition ${
            showHudTags ? "text-emerald-300" : "text-[#94A3B8] hover:text-[#F4F4F0]"
          }`}
          title="Toggle floating node badges"
        >
          <Eye className="h-3.5 w-3.5" />
          <span>Labels</span>
        </button>

        <button
          type="button"
          onClick={() => setAutoOrbit((a) => !a)}
          className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium transition ${
            autoOrbit
              ? "bg-emerald-500/20 text-emerald-300"
              : "text-[#CBD5E1] hover:text-[#F4F4F0]"
          }`}
        >
          {autoOrbit ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          <span>Spin</span>
        </button>

        <button
          type="button"
          onClick={() => setCameraPreset("stage")}
          className="rounded-full p-1.5 text-[#CBD5E1] hover:bg-[#1E2220] hover:text-[#F4F4F0]"
          title="Reset Camera"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Bottom Spatial Legend Pill */}
      <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-2 rounded-full border border-[#262928] bg-[#131514]/95 px-3.5 py-1.5 text-xs text-[#CBD5E1] backdrop-blur-md">
        <Compass className="h-3.5 w-3.5 text-indigo-400" />
        <span>
          {shockwaveActive ? (
            isTargetFixed ? (
              <strong className="text-emerald-300">
                Wavefront Active · Mitigated by do(X) Surgery + Ghost Twin Diff
              </strong>
            ) : (
              <strong className="text-amber-300">
                Shockwave Active · Tracing Causal Latency Across 3D Layers
              </strong>
            )
          ) : (
            <>
              <strong className="text-[#F4F4F0]">Spatial 3D Twin</strong> · Floor Towers = Blame · 0pt Traps = Foreground Deck
              {isTargetFixed ? " · Crimson Wireframe = Pre-Fix Ghost" : ""}
            </>
          )}
        </span>
      </div>
    </div>
  );
};
