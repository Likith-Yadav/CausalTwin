import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  HelpCircle,
  Home,
  MoreHorizontal,
  Play,
  ShieldAlert,
  Upload,
} from "lucide-react";
import type { DatasetOverview, PresetItem } from "../types/causal";
import { ThemeToggle } from "../theme/ThemeContext";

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

const ROUTE_LABELS: Record<ActiveTab, string> = {
  twin: "Twin Workspace",
  analytics: "Charts & Traps",
  studio: "Data & Upload",
  whitebox: "How It Works",
};

export const HeaderBar: React.FC<HeaderBarProps> = ({
  presets,
  activePresetId,
  overview,
  activeTab,
  onSelectPreset,
  onOpenCustomTab,
  onGoHome,
  onOpenGuide,
  presenterActive,
  onTogglePresenter,
  loading,
}) => {
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const riskPct = overview ? Math.round(overview.current_failure_prob * 1000) / 10 : 0;
  const highRisk = riskPct >= 50;
  const modRisk = riskPct >= 25 && riskPct < 50;
  const isCustomActive = !presets.some((p) => p.id === activePresetId);

  return (
    <header className="sticky top-0 z-20 h-[52px] bg-[#0B0C0B]/95 px-4 backdrop-blur-md">
      <div className="mx-auto flex h-full max-w-[1520px] items-center justify-between gap-3">
        {/* Left: Two-Line Identity Hierarchy matching reference Bento header */}
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={onGoHome}
            className="flex flex-col text-left leading-tight group"
          >
            <span className="text-[11px] font-medium text-[#94A3B8] transition group-hover:text-emerald-300">
              {ROUTE_LABELS[activeTab]}
            </span>
            <span className="font-display text-[15px] font-bold tracking-tight text-[#F4F4F0]">
              Causal<span className="text-emerald-400">Twin</span>
            </span>
          </button>

          <span className="hidden items-center gap-1.5 rounded-full border border-[#262928] bg-[#151817] px-2.5 py-1 font-mono text-[11px] text-[#CBD5E1] xl:inline-flex">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                loading ? "animate-pulse bg-amber-400" : "bg-emerald-400"
              }`}
            />
            {loading ? "analyzing" : "scm ready"}
          </span>

          {overview && (
            <div className="hidden items-center gap-2 rounded-full border border-[#222524] bg-[#121413] px-3 py-1 font-mono text-[11.5px] text-[#CBD5E1] lg:flex">
              <span>{overview.feature_count} vars</span>
              <span className="text-slate-600">·</span>
              <span>{overview.rows.toLocaleString()} steps</span>
              {overview.event_count > 0 && (
                <>
                  <span className="text-slate-600">·</span>
                  <span className="text-amber-300">{overview.event_count} events</span>
                </>
              )}
            </div>
          )}
        </div>

        {/* Right: Circular & Rounded-Full Bento Action Capsules */}
        <div className="flex shrink-0 items-center gap-2">
          {/* Dataset Pill Picker */}
          <div className="relative flex items-center" data-tour="dataset-picker">
            <select
              aria-label="Active dataset scenario"
              value={activePresetId}
              disabled={loading}
              onChange={(e) => {
                if (e.target.value === "__custom__") {
                  onOpenCustomTab();
                } else {
                  onSelectPreset(e.target.value);
                }
              }}
              className="h-9 max-w-[265px] cursor-pointer appearance-none rounded-full border border-[#2A2E2C] bg-[#151817] pl-4 pr-8 text-[12px] font-medium text-[#F4F4F0] outline-none transition hover:border-[#4B5563] focus:border-emerald-400"
            >
              {presets.map((p) => (
                <option key={p.id} value={p.id} className="bg-[#151817] text-[#F4F4F0]">
                  {p.badge} · {p.name}
                </option>
              ))}
              {isCustomActive && overview && (
                <option value={activePresetId} className="bg-[#151817] text-[#F4F4F0]">
                  Custom · {overview.name}
                </option>
              )}
              <option value="__custom__" className="bg-[#151817] text-emerald-300">
                + Upload Custom CSV / JSON…
              </option>
            </select>
            <ChevronDown className="pointer-events-none absolute right-3 h-3.5 w-3.5 text-[#CBD5E1]" />
          </div>

          {/* Risk Status Pill */}
          {overview && (
            <div
              className={`flex h-9 items-center gap-1.5 rounded-full border px-3.5 font-mono text-[12px] font-semibold ${
                highRisk
                  ? "border-rose-400/40 bg-[#1B1215] text-rose-300"
                  : modRisk
                  ? "border-amber-400/40 bg-[#1A160D] text-amber-300"
                  : "border-emerald-400/40 bg-[#0E1A16] text-emerald-300"
              }`}
              title={`Baseline Failure Risk on ${overview.target_node}`}
            >
              {highRisk ? (
                <ShieldAlert className="h-3.5 w-3.5 text-rose-400" />
              ) : modRisk ? (
                <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
              )}
              <span>{riskPct.toFixed(1)}% Risk</span>
            </div>
          )}

          {/* Presenter Mode Capsule */}
          <button
            type="button"
            data-tour="presenter-btn"
            onClick={onTogglePresenter}
            className={`flex h-9 items-center gap-1.5 rounded-full border px-3.5 text-[12px] font-semibold transition ${
              presenterActive
                ? "border-emerald-400/60 bg-emerald-500/20 text-emerald-200"
                : "border-[#2A2E2C] bg-[#151817] text-[#F4F4F0] hover:border-emerald-400/50 hover:bg-[#1C201E]"
            }`}
            title="Start or exit interactive Presenter walkthrough"
          >
            <Play
              className={`h-3.5 w-3.5 ${
                presenterActive ? "fill-emerald-300 text-emerald-300" : "text-emerald-400"
              }`}
            />
            <span>{presenterActive ? "Presenting" : "Presenter Mode"}</span>
          </button>

          <ThemeToggle compact />

          {/* Circular Tools Overflow Menu */}
          <div className="relative" ref={menuRef}>
            <button
              type="button"
              onClick={() => setMenuOpen((v) => !v)}
              title="Workspace Tools"
              aria-label="Dataset and workspace tools"
              className="flex h-9 w-9 items-center justify-center rounded-full border border-[#2A2E2C] bg-[#151817] text-[#CBD5E1] transition hover:border-[#4B5563] hover:text-[#F4F4F0]"
            >
              <MoreHorizontal className="h-4 w-4" />
            </button>
            {menuOpen && (
              <div className="absolute right-0 top-11 z-50 w-52 rounded-2xl border border-[#2F3331] bg-[#151817] p-1.5 shadow-2xl">
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onOpenCustomTab();
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left text-[12px] text-[#F4F4F0] transition hover:bg-[#222624]"
                >
                  <Upload className="h-3.5 w-3.5 text-emerald-400" />
                  <span>Upload CSV / JSON</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onOpenGuide();
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left text-[12px] text-[#F4F4F0] transition hover:bg-[#222624]"
                >
                  <HelpCircle className="h-3.5 w-3.5 text-indigo-400" />
                  <span>Replay Guided Tour</span>
                </button>
                <div className="my-1 h-px bg-[#262928]" />
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    onGoHome();
                  }}
                  className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left text-[12px] text-[#CBD5E1] transition hover:bg-[#222624] hover:text-[#F4F4F0]"
                >
                  <Home className="h-3.5 w-3.5 text-slate-400" />
                  <span>Landing Page</span>
                </button>
              </div>
            )}
          </div>

          {/* Quick Upload CSV/JSON Circular Button */}
          <button
            type="button"
            onClick={onOpenCustomTab}
            title="Upload Custom CSV / JSON Telemetry"
            aria-label="Upload custom CSV or JSON"
            className="hidden h-9 w-9 items-center justify-center rounded-full border border-[#2A2E2C] bg-[#151817] text-[#CBD5E1] transition hover:border-emerald-400/50 hover:bg-[#1C201E] hover:text-emerald-300 sm:flex"
          >
            <Upload className="h-4 w-4" />
          </button>
        </div>
      </div>
    </header>
  );
};
