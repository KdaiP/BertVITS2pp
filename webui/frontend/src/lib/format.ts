export function bytes(n?: number | null): string {
  if (n === undefined || n === null || !isFinite(n)) return "—";
  const units = ["B", "KB", "MB", "GB", "TB", "PB"];
  let i = 0;
  let v = n;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v >= 100 || i === 0 ? v.toFixed(0) : v.toFixed(1)} ${units[i]}`;
}

export function secs(s?: number | null, digits = 1): string {
  if (s === undefined || s === null || !isFinite(s)) return "—";
  return `${s.toFixed(digits)}s`;
}

export function hms(s?: number | null): string {
  if (s === undefined || s === null || !isFinite(s)) return "—";
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(sec).padStart(2, "0")}s` : `${(s % 60).toFixed(1)}s`;
}

export function ago(t?: number | null, lang = "zh"): string {
  if (!t) return "—";
  const d = Date.now() / 1000 - t;
  const zh = lang === "zh";
  if (d < 60) return zh ? "刚刚" : "just now";
  if (d < 3600) return zh ? `${Math.floor(d / 60)} 分钟前` : `${Math.floor(d / 60)}m ago`;
  if (d < 86400) return zh ? `${Math.floor(d / 3600)} 小时前` : `${Math.floor(d / 3600)}h ago`;
  return new Date(t * 1000).toLocaleString(zh ? "zh-CN" : "en-US", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}

export function clock(t?: number | null): string {
  if (!t) return "—";
  return new Date(t * 1000).toLocaleString(undefined, { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function elapsed(start?: number | null, end?: number | null): string {
  if (!start) return "—";
  return hms((end || Date.now() / 1000) - start);
}

export function pct(a: number, b: number): number {
  return b > 0 ? Math.min(100, Math.max(0, (a / b) * 100)) : 0;
}

export function debounce<T extends (...args: any[]) => void>(fn: T, ms: number) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return (...args: Parameters<T>) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

/** A speaker name not yet in `taken`: "name", else "name_1", "name_2", … (blank names are left alone). */
export function uniqueName(name: string, taken: Iterable<string>): string {
  const used = new Set(Array.from(taken, (n) => n.trim()).filter(Boolean));
  const base = name.trim();
  if (!base || !used.has(base)) return name;
  let i = 1;
  while (used.has(`${base}_${i}`)) i++;
  return `${base}_${i}`;
}
