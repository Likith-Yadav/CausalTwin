import React from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  ChevronDown,
  Cpu,
  GitBranch,
  HelpCircle,
  Home,
  Presentation,
  Upload,
} from "lucide-react";
import type { DatasetOverview, PresetItem } from "../types/causal";
import { CausalLogo } from "./CausalLogo";

export type ActiveTab = "twin" | "analytics" | "studio" | "whitebox";

interface HeaderBarProps {
  presets: PresetItem[];
  activePresetId: string;
  overview: DatasetOverview | null;
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  onSelectPreset: (id: string) => void;
  onOpenCustomTab: () => void;
  onGoHome: () => void;
  onOpenGuide: () => void;
  presenterActive: boolean;
  onTogglePresenter: () => void;
  loading: boolean;
}

export const HeaderBar: React.FC<HeaderBarProps> = ({
  presets,
  activePresetId,
  overview,
  activeTab,
  onSelectTab,
  onSelectPreset,
  onOpenCustomTab,
  onGoHome,
  onOpenGuide,
  presenterActive,
  onTogglePresenter,
  loading,
}) => {
  const riskPct = overview ? overview.current_failure_prob * 100 : 0;
  const riskBadge =
    riskPct >= 60
      ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
      : riskPct >= 25
      ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
      : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";

  return (
    <header className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#06070B]/90 backdrop-blur-xl">
      <div className="mx-auto flex max-w-[1600px] flex-wrap xl:flex-nowrap items-center justify-between gap-2 px-4 py-2">
        {/* Left: Custom Brand + Home + Dataset Selector */}
        <div className="flex items-center gap-2">
          <CausalLogo compact onClick={onGoHome} />

          <button
            onClick={onGoHome}
            title="Home Overview (/)"
            className="hidden sm:flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.03] px-2 py-1.5 text-[11px] font-medium text-zinc-400 hover:border-indigo-400/40 hover:text-white transition"
          >
            <Home className="h-3.5 w-3.5" />
            <span>Home</span>
          </button>

          <div data-tour="dataset-picker" className="relative flex items-center">
            <select
              disabled={loading}
              value={overview?.kind === "custom" ? "__custom__" : activePresetId}
              onChange={(e) => {
                if (e.target.value === "__custom__") {
                  onOpenCustomTab();
                } else {
                  onSelectPreset(e.target.value);
                }
              }}
              className="min-w-[215px] max-w-[235px] truncate appearance-none rounded-lg border border-white/15 bg-[#0D101A] py-1.5 pl-2.5 pr-7 text-xs font-medium text-zinc-100 hover:border-indigo-400/50 focus:border-indigo-400 focus:outline-none cursor-pointer"
            >
              {presets.length === 0 && (
                <option value={activePresetId}>Twin Sim · Loading…</option>
              )}
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.kind === "benchmark" || p.kind === "real" ? "Benchmark · " : "Twin Sim · "}
                  {p.name}
                </option>
              ))}
              {overview?.kind === "custom" && (
                <option value="__custom__">Custom · {overview.name}</option>
              )}
            </select>
            <ChevronDown className="pointer-events-none absolute right-2 h-3.5 w-3.5 text-zinc-400" />
          </div>

          <button
            onClick={onOpenCustomTab}
            className="hidden 2xl:flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.03] px-2 py-1.5 text-xs text-zinc-300 hover:border-violet-400/40 hover:text-violet-200 transition"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>Upload</span>
          </button>
        </div>

        {/* Center: Clean Routed Workbench Tabs */}
        <nav
          data-tour="nav-tabs"
          className="flex items-center gap-0.5 rounded-xl border border-white/[0.08] bg-[#0B0D14] p-1"
        >
          {[
            { id: "twin" as ActiveTab, label: "Twin Workspace", icon: GitBranch },
            { id: "analytics" as ActiveTab, label: "Charts & Traps", icon: BarChart3 },
            { id: "studio" as ActiveTab, label: "Data & Upload", icon: Activity },
            { id: "whitebox" as ActiveTab, label: "How It Works", icon: Cpu },
          ].map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                onClick={() => onSelectTab(t.id)}
                className={`flex items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                  active
                    ? "bg-indigo-500/20 text-indigo-200 ring-1 ring-indigo-400/45"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{t.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Right: Risk Indicator + Presenter Mode + Guide */}
        <div className="flex items-center gap-1.5">
          {overview && (
            <div className={`flex items-center gap-1 whitespace-nowrap rounded-lg border px-2 py-1 font-mono text-xs font-semibold ${riskBadge}`}>
              <AlertTriangle className="h-3.5 w-3.5" />
              <span>{riskPct.toFixed(1)}% Risk</span>
            </div>
          )}

          <button
            data-tour="presenter-btn"
            onClick={onTogglePresenter}
            className={`flex items-center gap-1.5 whitespace-nowrap rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
              presenterActive
                ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-200"
                : "border-indigo-500/35 bg-indigo-500/10 text-indigo-200 hover:bg-indigo-500/20"
            }`}
          >
            <Presentation className="h-3.5 w-3.5" />
            <span>Presenter Mode</span>
          </button>

          <button
            onClick={onOpenGuide}
            className="flex items-center gap-1 whitespace-nowrap rounded-lg border border-white/10 bg-white/[0.03] px-2 py-1.5 text-xs font-medium text-zinc-300 hover:border-indigo-400/40 hover:text-white transition"
          >
            <HelpCircle className="h-3.5 w-3.5 text-indigo-400" />
            <span className="hidden sm:inline">Guide</span>
          </button>
        </div>
      </div>
    </header>
  );
};
