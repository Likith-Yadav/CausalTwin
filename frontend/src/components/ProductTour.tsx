import React, { useLayoutEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Compass, Sparkles, X } from "lucide-react";

export interface TourStep {
  id: string;
  selector: string;
  badge: string;
  title: string;
  whatItIs: string;
  usedFor: string;
  preferredSide?: "bottom" | "top" | "left" | "right";
}

export const WORKSPACE_TOUR_STEPS: TourStep[] = [
  {
    id: "dataset-picker",
    selector: '[data-tour="dataset-picker"]',
    badge: "Datasets & Custom Upload",
    title: "System & Benchmark Switcher",
    whatItIs: "Selector for all built-in Digital Twins, the UCI AI4I 2020 Public Benchmark, and your own uploaded CSV/JSON files.",
    usedFor: "Switch between CNC Turbine, Cloud K8s, EV Battery, or upload any custom dataset to verify causal discovery across domains.",
    preferredSide: "bottom",
  },
  {
    id: "nav-tabs",
    selector: '[data-tour="nav-tabs"]',
    badge: "Navigation Routes",
    title: "Four Focused Views (/twin, /charts, /data, /how-it-works)",
    whatItIs: "Routed navigation bar across every major screen in CausalTwin.",
    usedFor: "Explore the 2D/3D Graph here in Twin Workspace, inspect Recharts comparisons in Charts & Traps, scrub timelines in Data & Upload, or audit math in How It Works.",
    preferredSide: "bottom",
  },
  {
    id: "risk-banner",
    selector: '[data-tour="risk-banner"]',
    badge: "Hero KPI & 3-Act Flow",
    title: "Live Incident Risk, Diagnosis Steps & Fix Status",
    whatItIs: "Top diagnostic banner showing unmitigated incident risk, 3-step story progress, and counterfactual fix verification once applied.",
    usedFor: "Follow 1. Spot Traps → 2. Trace Causes → 3. Minimal Fix without spoiling the answer beforehand, or launch 3D Explorer and Apply Minimal Fix.",
    preferredSide: "bottom",
  },
  {
    id: "graph-modes",
    selector: '[data-tour="graph-modes"]',
    badge: "Correlation vs. Causality",
    title: "Graph Modes & 3D Spatial Explorer",
    whatItIs: "Switch between Causal Graph, Pruned edges, and Raw Correlation—plus toggle between 2D Blueprint and 3D WebGL Explorer.",
    usedFor: "Compare the entangled Raw Correlation web (what naive ML sees) against the true pruned causal DAG, or orbit in 3D to see traps separated along Z-depth.",
    preferredSide: "bottom",
  },
  {
    id: "graph-actions",
    selector: '[data-tour="graph-actions"]',
    badge: "Live Streaming & Optimizer",
    title: "Stream, Shock & Find Minimal Fix",
    whatItIs: "Action controls for live simulation streaming, fault injection, and one-click optimal fix search.",
    usedFor: "Click Stream or Shock to watch causal edges adapt to new data batches live, or click Find Minimal Fix to compute and apply the smallest stabilizing action.",
    preferredSide: "bottom",
  },
  {
    id: "graph-canvas",
    selector: '[data-tour="graph-canvas"]',
    badge: "Interactive Causal Graph",
    title: "Structural Digital Twin Viewport",
    whatItIs: "Interactive DAG canvas where every node is shown at full brightness until hovered or clicked.",
    usedFor: "Click any node or edge to trace upstream causes and downstream ripples, drag nodes cleanly, or watch Pearl do(X) graph surgery cut incoming links (✂ CUT).",
    preferredSide: "right",
  },
  {
    id: "sidebar-tabs",
    selector: '[data-tour="sidebar-tabs"]',
    badge: "Workbench Controls",
    title: "Inspect & Act · Minimal Fix · Pruned edges",
    whatItIs: "Contextual right-hand panel paired with the graph canvas.",
    usedFor: "Use Inspect & Act for equations and do(X) sliders; Minimal Fix to lock levers and test why traps fail; Pruned edges to inspect Correlation Traps vs. ML ATE.",
    preferredSide: "left",
  },
  {
    id: "presenter-btn",
    selector: '[data-tour="presenter-btn"]',
    badge: "3-Minute Guided Pitch",
    title: "Dataset-Aware Presenter Mode",
    whatItIs: "Automated step-by-step narration bar synchronized to whichever dataset you currently have open.",
    usedFor: "Click anytime to step through the entire causal vs. correlation pitch automatically on CNC Turbine, Cloud K8s, EV Battery, or AI4I 2020.",
    preferredSide: "bottom",
  },
];

interface ProductTourProps {
  open: boolean;
  stepIndex: number;
  onChangeStep: (idx: number) => void;
  onClose: () => void;
}

interface BoxRect {
  top: number;
  left: number;
  width: number;
  height: number;
}

export const ProductTour: React.FC<ProductTourProps> = ({
  open,
  stepIndex,
  onChangeStep,
  onClose,
}) => {
  const [rect, setRect] = useState<BoxRect | null>(null);
  const step = WORKSPACE_TOUR_STEPS[stepIndex] || WORKSPACE_TOUR_STEPS[0];

  useLayoutEffect(() => {
    if (!open) return;
    let attempts = 0;
    let intervalId: number | null = null;
    let resizeObs: ResizeObserver | null = null;
    let mutObs: MutationObserver | null = null;
    let observedEl: HTMLElement | null = null;
    let didScroll = false;

    const attachObservers = (el: HTMLElement) => {
      if (observedEl === el) return;
      observedEl = el;
      resizeObs?.disconnect();
      mutObs?.disconnect();

      if (typeof ResizeObserver !== "undefined") {
        resizeObs = new ResizeObserver(() => {
          measure();
        });
        resizeObs.observe(el);
        if (document.body) resizeObs.observe(document.body);
      }

      if (typeof MutationObserver !== "undefined") {
        mutObs = new MutationObserver(() => {
          measure();
        });
        mutObs.observe(el, {
          attributes: true,
          childList: true,
          subtree: true,
        });
      }
    };

    const measure = () => {
      attempts += 1;
      const el = document.querySelector(step.selector) as HTMLElement | null;
      if (!el) {
        if (attempts === 1) setRect(null);
        return false;
      }
      attachObservers(el);
      const r = el.getBoundingClientRect();
      if (r.width < 4 || r.height < 4) {
        return false;
      }
      if (
        !didScroll &&
        (r.top < 0 ||
          r.bottom > window.innerHeight ||
          r.left < 0 ||
          r.right > window.innerWidth)
      ) {
        didScroll = true;
        el.scrollIntoView({ behavior: "auto", block: "nearest", inline: "nearest" });
      }
      const nr = el.getBoundingClientRect();
      const next: BoxRect = {
        top: Math.max(4, nr.top - 6),
        left: Math.max(4, nr.left - 6),
        width: Math.min(window.innerWidth - 8, nr.width + 12),
        height: Math.min(window.innerHeight - 8, nr.height + 12),
      };
      setRect((prev) =>
        prev &&
        Math.abs(prev.top - next.top) < 1 &&
        Math.abs(prev.left - next.left) < 1 &&
        Math.abs(prev.width - next.width) < 1 &&
        Math.abs(prev.height - next.height) < 1
          ? prev
          : next
      );
      return true;
    };

    const ok = measure();
    if (!ok) {
      intervalId = window.setInterval(() => {
        if (measure() || attempts >= 35) {
          if (intervalId !== null) window.clearInterval(intervalId);
          intervalId = null;
        }
      }, 80);
    }

    const settleA = window.setTimeout(() => measure(), 200);
    const settleB = window.setTimeout(() => measure(), 600);

    const onReflow = () => {
      measure();
    };
    window.addEventListener("resize", onReflow);
    window.addEventListener("scroll", onReflow, true);
    return () => {
      if (intervalId !== null) window.clearInterval(intervalId);
      window.clearTimeout(settleA);
      window.clearTimeout(settleB);
      resizeObs?.disconnect();
      mutObs?.disconnect();
      window.removeEventListener("resize", onReflow);
      window.removeEventListener("scroll", onReflow, true);
    };
  }, [open, stepIndex, step.selector]);

  if (!open) return null;

  const vw = typeof window !== "undefined" ? window.innerWidth : 1440;
  const vh = typeof window !== "undefined" ? window.innerHeight : 900;
  const cardW = Math.min(390, vw - 24);
  const cardH = 248;

  let cardTop = Math.max(16, (vh - cardH) / 2);
  let cardLeft = Math.max(12, (vw - cardW) / 2);

  if (rect) {
    const side = step.preferredSide ?? "bottom";
    if (side === "left" && rect.left - cardW - 18 > 12) {
      cardLeft = rect.left - cardW - 18;
      cardTop = Math.min(vh - cardH - 16, Math.max(16, rect.top + 20));
    } else if (side === "right" && rect.left + rect.width + cardW + 18 < vw - 12) {
      cardLeft = rect.left + rect.width + 18;
      cardTop = Math.min(vh - cardH - 16, Math.max(16, rect.top + 40));
    } else if (rect.top + rect.height + cardH + 18 < vh - 12) {
      cardTop = rect.top + rect.height + 14;
      cardLeft = Math.min(vw - cardW - 16, Math.max(16, rect.left));
    } else if (rect.top - cardH - 18 > 12) {
      cardTop = rect.top - cardH - 14;
      cardLeft = Math.min(vw - cardW - 16, Math.max(16, rect.left));
    } else {
      cardTop = vh - cardH - 20;
      cardLeft = Math.min(vw - cardW - 16, Math.max(16, rect.left));
    }
  }

  const isLast = stepIndex >= WORKSPACE_TOUR_STEPS.length - 1;

  return (
    <div className="fixed inset-0 z-50">
      {/* Dark backdrop with rounded spotlight cutout */}
      <svg className="fixed inset-0 h-full w-full pointer-events-auto" onClick={onClose}>
        <defs>
          <mask id="tourSpotlightMask">
            <rect width="100%" height="100%" fill="white" />
            {rect && (
              <rect
                x={rect.left}
                y={rect.top}
                width={rect.width}
                height={rect.height}
                rx="14"
                fill="black"
              />
            )}
          </mask>
        </defs>
        <rect
          width="100%"
          height="100%"
          fill="rgba(4, 6, 12, 0.76)"
          mask="url(#tourSpotlightMask)"
        />
      </svg>

      {/* Glowing focus ring around highlighted element */}
      {rect && (
        <div
          className="pointer-events-none fixed rounded-[14px] border-2 border-indigo-400 shadow-[0_0_28px_rgba(99,102,241,0.55)]"
          style={{
            top: rect.top,
            left: rect.left,
            width: rect.width,
            height: rect.height,
          }}
        />
      )}

      {/* Floating Tour Explanation Card */}
      <div
        className="fixed z-50 rounded-2xl border border-indigo-400/50 bg-[#0B0E1A] p-4 shadow-2xl shadow-black/90"
        style={{ top: cardTop, left: cardLeft, width: cardW }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="flex items-center gap-1 rounded-full bg-indigo-500/20 px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-indigo-300 ring-1 ring-indigo-400/35">
              <Compass className="h-3 w-3" /> Step {stepIndex + 1} / {WORKSPACE_TOUR_STEPS.length}
            </span>
            <span className="font-mono text-[10px] text-emerald-300">{step.badge}</span>
          </div>
          <button
            onClick={onClose}
            title="Skip Tour"
            className="rounded-lg border border-white/10 p-1 text-zinc-400 hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        <h3 className="font-display text-sm font-bold text-white">{step.title}</h3>

        <div className="mt-2 space-y-1.5 text-xs leading-relaxed">
          <p className="text-zinc-200">
            <span className="font-semibold text-indigo-300">What it is: </span>
            {step.whatItIs}
          </p>
          <p className="text-zinc-400">
            <span className="font-semibold text-emerald-300">Used for: </span>
            {step.usedFor}
          </p>
        </div>

        <div className="mt-4 flex items-center justify-between border-t border-white/[0.08] pt-3">
          <button
            onClick={onClose}
            className="text-[11px] font-medium text-zinc-400 hover:text-zinc-200"
          >
            Skip tour
          </button>

          <div className="flex items-center gap-2">
            <button
              disabled={stepIndex === 0}
              onClick={() => onChangeStep(Math.max(0, stepIndex - 1))}
              className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-xs font-medium text-zinc-200 disabled:opacity-40 hover:border-indigo-400/40"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Back
            </button>
            <button
              onClick={() => (isLast ? onClose() : onChangeStep(stepIndex + 1))}
              className="flex items-center gap-1 rounded-lg bg-gradient-to-r from-indigo-500 to-emerald-500 px-3 py-1 text-xs font-bold text-zinc-950 hover:brightness-110 transition"
            >
              {isLast ? (
                <>
                  <Sparkles className="h-3 w-3" /> Got It, Explore!
                </>
              ) : (
                <>
                  Next <ChevronRight className="h-3.5 w-3.5" />
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
