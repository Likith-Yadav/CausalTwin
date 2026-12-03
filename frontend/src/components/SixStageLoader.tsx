import React, { useEffect, useState } from "react";
import { Check, Cpu } from "lucide-react";

interface SixStageLoaderProps {
  label?: string;
  compact?: boolean;
}

const STAGES = [
  { id: "01", name: "Event Align", detail: "Impulse decay & alignment" },
  { id: "02", name: "Stationarity", detail: "ADF unit-root check" },
  { id: "03", name: "ML Baseline", detail: "Correlation vs predictive rank" },
  { id: "04", name: "Causal Prune", detail: "Partial corr + Granger trimming" },
  { id: "05", name: "Fit SCM", detail: "Bootstrap CI structural eqs" },
  { id: "06", name: "Verify Fixes", detail: "Minimal do(X) + Oracle check" },
];

export const SixStageLoader: React.FC<SixStageLoaderProps> = ({
  label = "Running causal discovery & counterfactual solver…",
  compact = false,
}) => {
  const [tick, setTick] = useState(0);

  useEffect(() => {
    const start = Date.now();
    const timer = window.setInterval(() => {
      const elapsedSec = (Date.now() - start) / 1000;
      setTick(elapsedSec);
    }, 150);
    return () => window.clearInterval(timer);
  }, []);

  // Advance stages smoothly (~0.85s per stage, capping at stage 5 until API returns)
  const activeIndex = Math.min(STAGES.length - 1, Math.floor(tick / 0.85));

  return (
    <div
      role="status"
      aria-live="polite"
      className={`w-full rounded-lg border border-[#2F3331] bg-[#131514] shadow-2xl ${
        compact ? "max-w-xl p-5" : "max-w-2xl p-6"
      }`}
    >
      <div className="mb-4 flex items-center justify-between gap-3 border-b border-[#262928] pb-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-md border border-emerald-400/40 bg-[#0E1A16]">
            <Cpu className="h-4 w-4 animate-pulse text-emerald-400" />
          </div>
          <div>
            <div className="text-[13px] font-semibold text-[#F4F4F0]">{label}</div>
            <div className="text-[12px] text-[#CBD5E1]">
              White-box pipeline executing stage {activeIndex + 1} of {STAGES.length}
            </div>
          </div>
        </div>
        <span className="rounded border border-[#2F3331] bg-[#0B0C0B] px-2.5 py-1 font-mono text-[12px] text-emerald-300">
          {tick.toFixed(1)}s
        </span>
      </div>

      {/* Horizontal Node Pipeline */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 md:grid-cols-6">
        {STAGES.map((stage, idx) => {
          const isDone = idx < activeIndex;
          const isActive = idx === activeIndex;
          return (
            <div
              key={stage.id}
              className={`flex flex-col justify-between rounded-md border p-2.5 transition ${
                isActive
                  ? "border-emerald-400/60 bg-[#0E1A16]"
                  : isDone
                  ? "border-indigo-400/40 bg-[#141726]"
                  : "border-[#262928] bg-[#0E100F] opacity-65"
              }`}
            >
              <div className="mb-1.5 flex items-center justify-between">
                <span
                  className={`font-mono text-[11px] font-semibold ${
                    isActive
                      ? "text-emerald-300"
                      : isDone
                      ? "text-indigo-300"
                      : "text-slate-400"
                  }`}
                >
                  {stage.id}
                </span>
                {isDone ? (
                  <Check className="h-3.5 w-3.5 text-indigo-300" />
                ) : isActive ? (
                  <span className="h-2 w-2 animate-ping rounded-full bg-emerald-400" />
                ) : (
                  <span className="h-1.5 w-1.5 rounded-full bg-slate-600" />
                )}
              </div>
              <div className="text-[12px] font-semibold text-[#F4F4F0]">
                {stage.name}
              </div>
              <div className="mt-0.5 text-[11px] leading-tight text-[#CBD5E1]">
                {stage.detail}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
