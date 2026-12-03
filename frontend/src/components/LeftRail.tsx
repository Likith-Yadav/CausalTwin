import React from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  GitFork,
  HelpCircle,
  Home,
} from "lucide-react";
import { CausalLogo } from "./CausalLogo";
import type { ActiveTab } from "./HeaderBar";

interface LeftRailProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  onGoHome: () => void;
  onOpenGuide: () => void;
  trapCount?: number;
}

const RAIL_ITEMS: {
  id: ActiveTab;
  label: string;
  title: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  {
    id: "twin",
    label: "Twin",
    title: "Twin Workspace — Causal DAG & do(X) Surgery",
    icon: GitFork,
  },
  {
    id: "analytics",
    label: "Charts",
    title: "Charts & Traps — Correlation vs Causal Effect",
    icon: BarChart3,
  },
  {
    id: "studio",
    label: "Data",
    title: "Data & Upload — Telemetry & CSV Wizard",
    icon: Activity,
  },
  {
    id: "whitebox",
    label: "Pipeline",
    title: "How It Works — Glass-Box Causal Pipeline",
    icon: Cpu,
  },
];

export const LeftRail: React.FC<LeftRailProps> = ({
  activeTab,
  onSelectTab,
  onGoHome,
  onOpenGuide,
}) => {
  return (
    <aside
      aria-label="Primary Workspace Navigation"
      className="sticky top-0 z-30 flex h-screen w-[76px] shrink-0 flex-col items-center justify-between bg-[#0B0C0B] py-3.5 select-none"
    >
      {/* Top Circular Brand Medallion + Floating Pill Nav Dock */}
      <div className="flex flex-col items-center gap-4">
        <CausalLogo iconOnly onClick={onGoHome} />

        {/* Vertical Pill Capsule */}
        <nav
          data-tour="nav-tabs"
          className="flex flex-col items-center gap-1.5 rounded-full border border-[#262928] bg-[#151817] p-1.5 shadow-[0_14px_30px_-10px_rgba(0,0,0,0.85)]"
        >
          <button
            type="button"
            onClick={onGoHome}
            title="Home — CausalTwin Overview"
            className="group relative flex h-10 w-10 items-center justify-center rounded-full text-[#94A3B8] transition hover:bg-[#222624] hover:text-[#F4F4F0]"
          >
            <Home className="h-[18px] w-[18px]" />
            <span className="sr-only">Home</span>
            <span className="pointer-events-none absolute left-14 z-50 whitespace-nowrap rounded-full border border-[#353937] bg-[#161918] px-2.5 py-1 text-[11px] font-semibold text-[#F4F4F0] opacity-0 shadow-lg transition group-hover:opacity-100">
              Home
            </span>
          </button>

          {RAIL_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                title={item.title}
                className={`group relative flex h-10 w-10 items-center justify-center rounded-full transition-all ${
                  active
                    ? "bg-[#F4F4F0] text-[#0B0C0B] shadow-[0_4px_14px_rgba(244,244,240,0.22)]"
                    : "text-[#CBD5E1] hover:bg-[#222624] hover:text-[#F4F4F0]"
                }`}
              >
                <Icon className="h-[18px] w-[18px]" />
                <span className="sr-only">{item.label}</span>
                <span className="pointer-events-none absolute left-14 z-50 whitespace-nowrap rounded-full border border-[#353937] bg-[#161918] px-2.5 py-1 text-[11px] font-semibold text-[#F4F4F0] opacity-0 shadow-lg transition group-hover:opacity-100">
                  {item.label}
                </span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom Secondary Utility Capsule (Matches Floating Pill Aesthetics) */}
      <div className="flex flex-col items-center gap-1.5 rounded-full border border-[#262928] bg-[#151817] p-1.5 shadow-[0_14px_30px_-10px_rgba(0,0,0,0.85)]">
        <button
          type="button"
          onClick={onOpenGuide}
          title="Replay Interactive Guided Tour"
          className="group relative flex h-10 w-10 items-center justify-center rounded-full text-emerald-400 transition hover:bg-[#222624] hover:text-emerald-300"
        >
          <HelpCircle className="h-[18px] w-[18px]" />
          <span className="sr-only">Guide</span>
          <span className="pointer-events-none absolute left-14 z-50 whitespace-nowrap rounded-full border border-[#353937] bg-[#161918] px-2.5 py-1 text-[11px] font-semibold text-[#F4F4F0] opacity-0 shadow-lg transition group-hover:opacity-100">
            Guide
          </span>
        </button>
      </div>
    </aside>
  );
};
