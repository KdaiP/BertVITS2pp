import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

export type ThemeMode = "system" | "light" | "dark";
type Ctx = { mode: ThemeMode; resolved: "light" | "dark"; setMode: (m: ThemeMode) => void; cycle: () => void };

const KEY = "bv2-theme";
const Theme = createContext<Ctx>(null as unknown as Ctx);
const media = () => window.matchMedia("(prefers-color-scheme: dark)");

function initial(): ThemeMode {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "light" || saved === "dark" || saved === "system") return saved;
  } catch {
    /* storage unavailable */
  }
  return "system";
}

// Applied synchronously (not in an effect) so components reading CSS variables on re-render see the new values.
function apply(mode: ThemeMode) {
  const root = document.documentElement;
  if (mode === "system") root.removeAttribute("data-theme");
  else root.setAttribute("data-theme", mode);
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [mode, setModeState] = useState<ThemeMode>(() => {
    const m = initial();
    apply(m);
    return m;
  });
  const [systemDark, setSystemDark] = useState(() => media().matches);
  useEffect(() => {
    const mq = media();
    const onChange = () => setSystemDark(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);
  const resolved = mode === "system" ? (systemDark ? "dark" : "light") : mode;
  const setMode = useCallback((m: ThemeMode) => {
    apply(m);
    setModeState(m);
    try {
      localStorage.setItem(KEY, m);
    } catch {
      /* ignore */
    }
  }, []);
  const cycle = useCallback(() => setMode(mode === "system" ? "light" : mode === "light" ? "dark" : "system"), [mode, setMode]);
  const value = useMemo(() => ({ mode, resolved, setMode, cycle }), [mode, resolved, setMode, cycle]);
  return <Theme.Provider value={value}>{children}</Theme.Provider>;
}

export const useTheme = () => useContext(Theme);
