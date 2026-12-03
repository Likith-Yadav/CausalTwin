import React from "react";

interface CausalLogoProps {
  compact?: boolean;
  onClick?: () => void;
}

export const CausalLogo: React.FC<CausalLogoProps> = ({ compact = false, onClick }) => {
  const Inner = (
    <div className="group flex items-center gap-2.5 select-none">
      <div className="relative flex h-9 w-9 shrink-0 items-center justify-center">
        <div className="absolute inset-0 rounded-full bg-gradient-to-tr from-indigo-500/30 via-violet-500/20 to-emerald-400/30 blur-md transition-opacity duration-300 group-hover:opacity-100 opacity-75" />
        <svg viewBox="0 0 40 40" className="relative h-9 w-9 overflow-visible">
          <defs>
            <linearGradient id="ctMarkGrad" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#818cf8" />
              <stop offset="50%" stopColor="#a855f7" />
              <stop offset="100%" stopColor="#10b981" />
            </linearGradient>
          </defs>

          {/* Outer segmented telemetry orbit */}
          <circle
            cx="20"
            cy="20"
            r="17.5"
            fill="rgba(9, 11, 19, 0.92)"
            stroke="url(#ctMarkGrad)"
            strokeWidth="1.4"
            strokeDasharray="24 6 8 6"
          />

          {/* Severed spurious shortcut (coral dashed) */}
          <path
            d="M 11 27 C 16 27, 17 20, 29 20"
            fill="none"
            stroke="#f43f5e"
            strokeOpacity="0.55"
            strokeWidth="1.4"
            strokeDasharray="2.5 2.5"
          />
          {/* Cut mark on trap branch */}
          <path d="M 15.5 22 L 18.5 25 M 18.5 22 L 15.5 25" stroke="#fbbf24" strokeWidth="1.5" strokeLinecap="round" />

          {/* Active causal lever path */}
          <path
            d="M 11 13 C 17 13, 19 20, 29 20"
            fill="none"
            stroke="url(#ctMarkGrad)"
            strokeWidth="2.3"
            strokeLinecap="round"
          />

          {/* Root lever & Trap node */}
          <circle cx="11" cy="13" r="3.1" fill="#818cf8" stroke="#06070B" strokeWidth="1.2" />
          <circle cx="11" cy="27" r="2.6" fill="#f43f5e" stroke="#06070B" strokeWidth="1.1" />

          {/* Target outcome node with emerald aura */}
          <circle cx="29" cy="20" r="4.8" fill="#10b981" fillOpacity="0.22" />
          <circle cx="29" cy="20" r="3.2" fill="#10b981" stroke="#06070B" strokeWidth="1.2" />

          {/* Animated causal photon */}
          <circle r="1.7" fill="#e0e7ff">
            <animateMotion
              dur="2.4s"
              repeatCount="indefinite"
              path="M 11 13 C 17 13, 19 20, 29 20"
            />
          </circle>
        </svg>
      </div>

      <div className="flex flex-col text-left leading-none">
        <div className="flex items-baseline gap-1.5">
          <span className="font-display text-[17px] font-extrabold tracking-tight text-white">
            Causal
            <span className="bg-gradient-to-r from-indigo-400 via-violet-300 to-emerald-400 bg-clip-text text-transparent">
              Twin
            </span>
          </span>
          {!compact && (
            <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[9px] font-bold tracking-widest text-indigo-300 ring-1 ring-indigo-400/30">
              DO·SCM
            </span>
          )}
        </div>
        {!compact && (
          <span className="mt-0.5 font-mono text-[9.5px] tracking-wider text-zinc-400">
            CAUSAL GRAPH SURGERY
          </span>
        )}
      </div>
    </div>
  );

  if (onClick) {
    return (
      <button
        onClick={onClick}
        className="flex items-center rounded-xl py-0.5 pr-1 text-left transition hover:opacity-95 focus:outline-none"
        title="Return to CausalTwin Home (/)"
      >
        {Inner}
      </button>
    );
  }
  return Inner;
};
