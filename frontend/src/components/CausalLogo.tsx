import React from "react";

interface CausalLogoProps {
  compact?: boolean;
  iconOnly?: boolean;
  onClick?: () => void;
}

export const CausalLogo: React.FC<CausalLogoProps> = ({
  compact = false,
  iconOnly = false,
  onClick,
}) => {
  const Inner = (
    <div className="group flex items-center gap-2.5 select-none">
      <div
        className={`flex shrink-0 items-center justify-center border border-[#2F3331] bg-[#161918] shadow-md transition group-hover:border-[#4B5563] ${
          iconOnly ? "h-11 w-11 rounded-full" : "h-9 w-9 rounded-full"
        }`}
      >
        <svg viewBox="0 0 32 32" className={iconOnly ? "h-6 w-6" : "h-5 w-5"}>
          {/* Cut spurious trap shortcut (Rose dashed) */}
          <path
            d="M 7 22 C 13 22, 14 16, 25 16"
            fill="none"
            stroke="#fb7185"
            strokeOpacity="0.65"
            strokeWidth="1.6"
            strokeDasharray="2.5 2.5"
          />
          {/* Cut X (Amber) */}
          <path
            d="M 12.2 18.2 L 15 21 M 15 18.2 L 12.2 21"
            stroke="#fbbf24"
            strokeWidth="1.6"
            strokeLinecap="round"
          />
          {/* Verified causal mechanism path (Indigo -> Emerald) */}
          <path
            d="M 7 10 C 13 10, 15 16, 25 16"
            fill="none"
            stroke="#818cf8"
            strokeWidth="2.2"
            strokeLinecap="round"
          />
          <circle cx="7" cy="10" r="2.8" fill="#818cf8" stroke="#0E100F" strokeWidth="1" />
          <circle cx="7" cy="22" r="2.5" fill="#fb7185" stroke="#0E100F" strokeWidth="1" />
          <circle cx="25" cy="16" r="3" fill="#34d399" stroke="#0E100F" strokeWidth="1" />
        </svg>
      </div>

      {!iconOnly && (
        <div className="flex flex-col text-left leading-none">
          <div className="flex items-baseline gap-1.5">
            <span className="font-display text-base font-bold tracking-tight text-[#F4F4F0]">
              Causal<span className="text-emerald-400">Twin</span>
            </span>
            {!compact && (
              <span className="rounded border border-[#2F3331] bg-[#0E100F] px-1.5 py-0.5 font-mono text-[10px] font-semibold tracking-wider text-indigo-300">
                DO·SCM
              </span>
            )}
          </div>
          {!compact && (
            <span className="mt-0.5 text-[11px] tracking-wide text-[#94A3B8]">
              Structural Digital Twin
            </span>
          )}
        </div>
      )}
    </div>
  );

  if (onClick) {
    return (
      <button
        onClick={onClick}
        className="flex items-center rounded-lg text-left transition hover:opacity-95 focus:outline-none"
        title="CausalTwin Home (/)"
      >
        {Inner}
      </button>
    );
  }
  return Inner;
};
