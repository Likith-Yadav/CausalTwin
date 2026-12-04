import React, { createContext, useContext, useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";

export type AppTheme = "dark" | "light";

const THEME_STORAGE_KEY = "causaltwin_theme_v1";

interface ThemeContextValue {
  theme: AppTheme;
  isLight: boolean;
  toggleTheme: () => void;
  setTheme: (theme: AppTheme) => void;
}

const ThemeContext = createContext<ThemeContextValue>({
  theme: "dark",
  isLight: false,
  toggleTheme: () => {},
  setTheme: () => {},
});

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [theme, setTheme] = useState<AppTheme>(() => {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "light" || saved === "dark") return saved;
    } catch {
      // ignore storage failure
    }
    return "dark";
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  const toggleTheme = () => setTheme((prev) => (prev === "dark" ? "light" : "dark"));

  return (
    <ThemeContext.Provider value={{ theme, isLight: theme === "light", toggleTheme, setTheme }}>
      {children}
    </ThemeContext.Provider>
  );
};

export function useTheme(): ThemeContextValue {
  return useContext(ThemeContext);
}

export const ThemeToggle: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const { isLight, toggleTheme } = useTheme();
  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={`Switch to ${isLight ? "dark" : "light"} mode`}
      title={`Switch to ${isLight ? "Dark" : "Light"} mode`}
      className="flex h-9 items-center gap-1.5 rounded-full border border-[#2A2E2C] bg-[#151817] px-3 text-[12px] font-semibold text-[#F4F4F0] transition hover:border-indigo-400/60"
    >
      {isLight ? (
        <Moon className="h-3.5 w-3.5 text-indigo-400" />
      ) : (
        <Sun className="h-3.5 w-3.5 text-amber-300" />
      )}
      {!compact && <span>{isLight ? "Dark" : "Light"}</span>}
    </button>
  );
};
