import React, { useCallback, useEffect, useLayoutEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Compass, X } from "lucide-react";

export interface TourStep {
  id: string;
  selector: string;
  areaLabel: string;
  title: string;
  whatItIs: string;
  usedFor: string;
}

export const WORKSPACE_TOUR_STEPS: TourStep[] = [
  {
    id: "dataset",
    selector: '[data-tour="dataset-picker"]',
    areaLabel: "Datasets & Custom Upload",
    title: "System & Benchmark Switcher",
    whatItIs:
      "Selector for built-in Digital Twins, the UCI AI4I 2020 Public Benchmark, and custom uploaded CSV/JSON files.",
    usedFor:
      "Switch cleanly between CNC Turbine, Cloud K8s, and EV Battery or jump into CSV upload via the adjacent tools menu.",
  },
  {
    id: "tabs",
    selector: '[data-tour="nav-tabs"]',
    areaLabel: "Left Navigation Rail",
    title: "Primary Route Views",
    whatItIs:
      "Persistent architectural rail switching across Twin Workspace, Charts & Traps, Data & Upload, and How It Works.",
    usedFor:
      "Inspect correlation traps, upload new telemetry, or audit every learned formula and 8-seed ablation.",
  },
  {
    id: "banner",
    selector: '[data-tour="risk-banner"]',
    areaLabel: "Incident Action Header",
    title: "Live Risk, Oracle Badge & Single Fix CTA",
    whatItIs:
      "Shows baseline vs. counterfactual failure risk, independent true-simulator Oracle validation, and the Apply Minimal Fix trigger.",
    usedFor:
      "Verify whether a recommendation truly cures incidents in the underlying simulator and execute surgery in one click.",
  },
  {
    id: "modes",
    selector: '[data-tour="graph-modes"]',
    areaLabel: "Discovery Modes & Depth Views",
    title: "Causal Graph, Pruned Shortcuts & 3D Depth",
    whatItIs:
      "Switches between the verified DAG, Pruned non-causal links, Raw Correlation web, Animate Pruning playback, and 2D/3D views.",
    usedFor:
      "Demonstrate how normal ML sees tangled correlations while CausalTwin isolates true physical drivers.",
  },
  {
    id: "actions",
    selector: '[data-tour="graph-actions"]',
    areaLabel: "Live Telemetry & Zoom Controls",
    title: "Stream, Inject Shock & Viewport Fit",
    whatItIs:
      "Real-time telemetry streaming, sudden structural shock injection, zoom controls, and one-click Fit View.",
    usedFor:
      "Demonstrate adaptive edge weights updating live as new operational incidents hit the digital twin.",
  },
  {
    id: "canvas",
    selector: '[data-tour="graph-canvas"]',
    areaLabel: "Interactive Structural Graph",
    title: "Pearl do(X) Surgery & Edge Tracer",
    whatItIs:
      "Auto-fitted causal canvas displaying causes (Indigo), mitigators (Emerald), traps (Rose), and discrete shocks (Amber).",
    usedFor:
      "Click any node or edge to simulate do(X = val), sever incoming parents, and trace downstream counterfactuals.",
  },
  {
    id: "sidebar",
    selector: '[data-tour="sidebar-tabs"]',
    areaLabel: "Mode-Reactive Inspector",
    title: "Inspect, Minimize Fix & Constraint Locks",
    whatItIs:
      "Switches automatically between root levers, pruned trap forensic reasons, Minimal Fix solver, and lockable constraints.",
    usedFor:
      "Lock a physical lever (e.g., Spindle Load) so CausalTwin automatically re-optimizes around remaining controls.",
  },
  {
    id: "presenter",
    selector: '[data-tour="presenter-btn"]',
    areaLabel: "3-Minute Guided Pitch",
    title: "Interactive Presenter Mode",
    whatItIs:
      "Synchronized 7-step demo bar aligned to live talking points—automatically switching modes and 3D depth planes as you speak.",
    usedFor:
      "Walk evaluators through the full 3-minute demonstration without losing place or hunting for controls.",
  },
];

interface ProductTourProps {
  open: boolean;
  stepIndex: number;
  onChangeStep: (idx: number) => void;
  onClose: () => void;
}

interface SpotRect {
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
  const [rect, setRect] = useState<SpotRect | null>(null);
  const step = WORKSPACE_TOUR_STEPS[stepIndex] || WORKSPACE_TOUR_STEPS[0];

  const measureTarget = useCallback(() => {
    if (!open || !step) return;
    const el = document.querySelector(step.selector) as HTMLElement | null;
    if (!el) {
      setRect(null);
      return;
    }
    const r = el.getBoundingClientRect();
    const pad = 6;
    setRect({
      top: Math.max(4, r.top - pad),
      left: Math.max(4, r.left - pad),
      width: Math.min(window.innerWidth - 8, r.width + pad * 2),
      height: Math.min(window.innerHeight - 8, r.height + pad * 2),
    });
  }, [open, step]);

  useLayoutEffect(() => {
    if (!open) return;
    measureTarget();
    const el = document.querySelector(step.selector) as HTMLElement | null;
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
    }
    const ro = new ResizeObserver(measureTarget);
    if (el) ro.observe(el);
    window.addEventListener("resize", measureTarget);
    window.addEventListener("scroll", measureTarget, true);
    const t = window.setTimeout(measureTarget, 240);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measureTarget);
      window.removeEventListener("scroll", measureTarget, true);
      window.clearTimeout(t);
    };
  }, [open, step, measureTarget]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === "ArrowRight") {
        if (stepIndex >= WORKSPACE_TOUR_STEPS.length - 1) onClose();
        else onChangeStep(stepIndex + 1);
      }
      if (e.key === "ArrowLeft" && stepIndex > 0) {
        onChangeStep(stepIndex - 1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, stepIndex, onChangeStep, onClose]);

  if (!open || !step) return null;

  const vw = typeof window !== "undefined" ? window.innerWidth : 1280;
  const vh = typeof window !== "undefined" ? window.innerHeight : 720;
  const cardW = Math.min(390, vw - 32);
  const cardH = 265;

  let cardTop = Math.max(16, vh / 2 - cardH / 2);
  let cardLeft = Math.max(16, vw / 2 - cardW / 2);

  if (rect) {
    const spaceBelow = vh - (rect.top + rect.height);
    const spaceAbove = rect.top;
    if (spaceBelow >= cardH + 20) {
      cardTop = rect.top + rect.height + 14;
      cardLeft = Math.min(Math.max(16, rect.left), vw - cardW - 16);
    } else if (spaceAbove >= cardH + 20) {
      cardTop = Math.max(16, rect.top - cardH - 14);
      cardLeft = Math.min(Math.max(16, rect.left), vw - cardW - 16);
    } else {
      const spaceRight = vw - (rect.left + rect.width);
      cardTop = Math.min(Math.max(16, rect.top), vh - cardH - 16);
      cardLeft =
        spaceRight >= cardW + 20
          ? rect.left + rect.width + 14
          : Math.max(16, rect.left - cardW - 14);
    }
  }

  return (
    <div className="fixed inset-0 z-[70]" role="dialog" aria-modal="true" aria-label="Guided Workspace Tour">
      {/* Dark Spotlight Backdrop with SVG Cutout */}
      <svg className="pointer-events-none fixed inset-0 h-full w-full">
        <defs>
          <mask id="tourSpotlightMask">
            <rect width="100%" height="100%" fill="white" />
            {rect && (
              <rect
                x={rect.left}
                y={rect.top}
                width={rect.width}
                height={rect.height}
                rx={8}
                fill="black"
              />
            )}
          </mask>
        </defs>
        <rect
          width="100%"
          height="100%"
          fill="rgba(7, 8, 8, 0.78)"
          mask="url(#tourSpotlightMask)"
        />
      </svg>

      {/* Highlight Frame */}
      {rect && (
        <div
          className="pointer-events-none fixed rounded-lg border-2 border-emerald-400 shadow-[0_0_0_4px_rgba(52,211,153,0.16)] transition-all duration-200"
          style={{
            top: rect.top,
            left: rect.left,
            width: rect.width,
            height: rect.height,
          }}
        />
      )}

      {/* Obsidian Callout Card */}
      <div
        className="fixed rounded-lg border border-[#2F3331] bg-[#131514] p-5 shadow-2xl transition-all duration-200"
        style={{
          top: cardTop,
          left: cardLeft,
          width: cardW,
        }}
      >
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="flex items-center gap-1 rounded border border-indigo-400/40 bg-[#141726] px-2 py-0.5 font-mono text-[11px] font-semibold text-indigo-300">
              <Compass className="h-3.5 w-3.5" />
              STEP {stepIndex + 1} / {WORKSPACE_TOUR_STEPS.length}
            </span>
            <span className="text-[12px] font-medium text-emerald-300">{step.areaLabel}</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close guide"
            className="rounded border border-[#262928] bg-[#0E100F] p-1 text-[#CBD5E1] transition hover:text-[#F4F4F0]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <h3 className="font-display text-base font-bold text-[#F4F4F0]">{step.title}</h3>

        <div className="mt-2 space-y-2 text-[13px] leading-relaxed text-[#CBD5E1]">
          <p>
            <span className="font-semibold text-indigo-300">What it is: </span>
            {step.whatItIs}
          </p>
          <p>
            <span className="font-semibold text-emerald-300">Used for: </span>
            {step.usedFor}
          </p>
        </div>

        <div className="mt-4 flex items-center justify-between border-t border-[#262928] pt-3">
          <button
            type="button"
            onClick={onClose}
            className="text-[12px] font-medium text-[#CBD5E1] underline-offset-2 hover:text-[#F4F4F0] hover:underline"
          >
            Skip tour
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={stepIndex === 0}
              onClick={() => onChangeStep(stepIndex - 1)}
              className="flex items-center gap-1 rounded-md border border-[#2F3331] bg-[#0E100F] px-3 py-1.5 text-[12px] font-medium text-[#CBD5E1] transition hover:border-[#4B5563] hover:text-[#F4F4F0] disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Back
            </button>
            <button
              type="button"
              onClick={() => {
                if (stepIndex >= WORKSPACE_TOUR_STEPS.length - 1) onClose();
                else onChangeStep(stepIndex + 1);
              }}
              className="flex items-center gap-1 rounded-md bg-emerald-500 px-3.5 py-1.5 text-[12px] font-bold text-[#0B0C0B] transition hover:bg-emerald-400"
            >
              <span>
                {stepIndex >= WORKSPACE_TOUR_STEPS.length - 1 ? "Done" : "Next"}
              </span>
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
