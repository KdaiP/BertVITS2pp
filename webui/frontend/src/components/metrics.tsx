/**
 * TensorBoard-style training scalars: one small chart per tag, EMA smoothing with the raw curve faint behind it,
 * log / outlier-robust y scaling, per-chart zoom (drag: x; Alt + wheel: both axes, unbounded), checkpoint markers, and
 * incremental fetching so a long run never re-downloads (or re-renders) its whole history.
 */
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronRight, Download, Maximize2, Minimize2, RotateCcw } from "lucide-react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { api, saveBlob } from "../lib/api";
import { useT } from "../lib/i18n";
import { useLocal } from "../lib/store";
import { HelpButton } from "./ui";
import { useTheme } from "../lib/theme";

type Series = { steps: number[]; values: (number | null)[] };
type Scalars = Record<string, Series>;
type MetricsResponse = { scalars: Record<string, [number, number | null][]>; run: string | null; last: number | null; live: boolean };
type Range = [number, number];
/** x window, plus a manual y window once Alt + wheel has zoomed (null: y fits the visible data). */
type Zoom = { x: Range; y: Range | null };

/* ---------------- data ---------------- */

/**
 * Scalars for a project's training run. Fetches everything once, then only points after the last step seen,
 * whenever `step` (the live progress) moves, plus a slow fallback poll. A different `run` reloads from scratch.
 */
function useScalars(base: string, run: string | null | undefined, live: boolean, step: number | undefined) {
  const data = useRef<Scalars>({});
  const meta = useRef<{ run: string | null; last: number | null }>({ run: null, last: null });
  const busy = useRef(false);
  const again = useRef(false);
  const [version, setVersion] = useState(0);

  const fetchAll = useCallback(async () => {
    const res = await api<MetricsResponse>(`${base}/metrics`);
    const next: Scalars = {};
    for (const [tag, points] of Object.entries(res.scalars)) next[tag] = { steps: points.map((p) => p[0]), values: points.map((p) => p[1]) };
    data.current = next;
    meta.current = { run: res.run, last: res.last };
    setVersion((v) => v + 1);
  }, [base]);

  const fetchNew = useCallback(async () => {
    if (meta.current.last === null) return fetchAll();
    const res = await api<MetricsResponse>(`${base}/metrics?since=${meta.current.last}`);
    if (res.run !== meta.current.run) return fetchAll();
    let added = false;
    for (const [tag, points] of Object.entries(res.scalars)) {
      const series = (data.current[tag] ??= { steps: [], values: [] });
      const tail = series.steps.length ? series.steps[series.steps.length - 1] : -Infinity;
      for (const [s, v] of points) {
        if (s <= tail) continue;
        series.steps.push(s);
        series.values.push(v);
        added = true;
      }
    }
    if (res.last !== null) meta.current.last = res.last;
    if (added) setVersion((v) => v + 1);
  }, [base, fetchAll]);

  // One request at a time; a trigger that arrives meanwhile runs once the current one finishes.
  const pull = useCallback(
    async (full: boolean) => {
      if (busy.current) {
        again.current = true;
        return;
      }
      busy.current = true;
      try {
        await (full ? fetchAll() : fetchNew());
      } catch {
        /* transient; the next trigger retries */
      } finally {
        busy.current = false;
        if (again.current) {
          again.current = false;
          void pull(false);
        }
      }
    },
    [fetchAll, fetchNew],
  );

  // Full load on open, on a new run, and once more when the run ends (TensorBoard has flushed by then).
  useEffect(() => void pull(true), [pull, run, live]);
  // New points exist exactly when the reported step moves.
  const lastPull = useRef(0);
  useEffect(() => {
    if (!live || step === undefined || document.hidden) return;
    const wait = Math.max(0, 1500 - (Date.now() - lastPull.current));
    const id = setTimeout(() => {
      lastPull.current = Date.now();
      void pull(false);
    }, wait);
    return () => clearTimeout(id);
  }, [live, step, pull]);
  useEffect(() => {
    if (!live) return;
    const id = setInterval(() => !document.hidden && pull(false), 15000);
    const onShow = () => !document.hidden && pull(false);
    document.addEventListener("visibilitychange", onShow);
    return () => {
      clearInterval(id);
      document.removeEventListener("visibilitychange", onShow);
    };
  }, [live, pull]);

  return { data: data.current, version };
}

/** TensorBoard's smoothing: exponential moving average, debiased so the start isn't pulled toward zero. */
function smooth(values: (number | null)[], weight: number): (number | null)[] {
  const out: (number | null)[] = new Array(values.length);
  let last = 0;
  let n = 0;
  const constant = values.every((v) => v === values[0]);
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null || !Number.isFinite(v)) {
      out[i] = v;
      continue;
    }
    if (constant) {
      out[i] = v;
      continue;
    }
    last = last * weight + (1 - weight) * v;
    n++;
    out[i] = weight === 1 ? v : last / (1 - Math.pow(weight, n));
  }
  return out;
}

function quantile(sorted: number[], q: number) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (pos - lo);
}

/* ---------------- formatting ---------------- */
export const fmtValue = (v: number | null | undefined, digits = 4) => {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  return a < 1e-3 || a >= 1e5 ? v.toExponential(digits - 2).replace(/\.?0+e/, "e") : String(+v.toPrecision(digits));
};
const fmtTick = (v: number) => fmtValue(v, 3);
const fmtStep = (v: number) => (Math.abs(v) >= 1000 ? `${+(v / 1000).toFixed(v % 1000 ? 1 : 0)}k` : String(v));

/** Hex color with alpha; other color syntaxes are returned unchanged. */
function alpha(color: string, a: number) {
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(color.trim());
  if (!m) return color;
  const hex = m[1].length === 3 ? [...m[1]].map((c) => c + c).join("") : m[1];
  return `#${hex}${Math.round(a * 255).toString(16).padStart(2, "0")}`;
}

/* ---------------- chart ---------------- */
type ChartProps = {
  tag: string; series: Series; version: number; smoothing: number; logScale: boolean; ignoreOutliers: boolean;
  markers: number[]; expanded: boolean; onExpand: (tag: string) => void;
};

const ScalarChart = memo(function ScalarChart({ tag, series, version, smoothing, logScale, ignoreOutliers, markers, expanded, onExpand }: ChartProps) {
  const t = useT();
  const box = useRef<HTMLDivElement>(null);
  const readout = useRef<HTMLSpanElement>(null);
  const chart = useRef<uPlot | null>(null);
  const { resolved: theme } = useTheme();
  const height = expanded ? 340 : 190;
  // Each chart zooms on its own.
  const [zoom, onZoom] = useState<Zoom | null>(null);
  useEffect(() => onZoom(null), [logScale]);
  // Live values read from inside uPlot callbacks, so they never force the chart to be rebuilt.
  const live = useRef({ ignoreOutliers, logScale, markers, zoom, onZoom });
  live.current = { ignoreOutliers, logScale, markers, zoom, onZoom };

  const data = useMemo((): uPlot.AlignedData => {
    const raw = logScale ? series.values.map((v) => (v !== null && v > 0 ? v : null)) : series.values;
    return [series.steps, raw, smooth(raw, smoothing)];
    // `version` marks in-place appends to `series`.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [series, version, smoothing, logScale]);
  const dataRef = useRef(data);
  dataRef.current = data;

  const showReadout = useCallback((u: uPlot | null, idx: number | null | undefined) => {
    const el = readout.current;
    if (!el) return;
    const d = dataRef.current;
    const i = idx ?? d[0].length - 1;
    const [value, detail] = el.children as unknown as [HTMLElement, HTMLElement];
    if (i < 0 || i >= d[0].length) {
      value.textContent = detail.textContent = "";
      return;
    }
    value.textContent = fmtValue(d[2][i] as number | null);
    detail.textContent = `${t("metrics_raw")} ${fmtValue(d[1][i] as number | null)} · @${d[0][i]}`;
    el.classList.toggle("hover", idx !== null && idx !== undefined && u !== null);
  }, [t]);
  const readoutRef = useRef(showReadout);
  readoutRef.current = showReadout;

  // (Re)build only for things uPlot can't change in place: theme colors, y distribution.
  useEffect(() => {
    if (!box.current) return;
    const style = getComputedStyle(document.documentElement);
    const grid = style.getPropertyValue("--line").trim();
    const text = style.getPropertyValue("--muted").trim();
    const color = style.getPropertyValue("--accent").trim() || "#5b5bd6";
    const font = "11px system-ui";
    const axis = { stroke: text, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1, size: 4 }, font, gap: 4 };
    const u = new uPlot(
      {
        width: Math.max(200, box.current.clientWidth), height,
        padding: [6, 8, 0, 0],
        legend: { show: false },
        scales: {
          x: { time: false },
          y: {
            distr: logScale ? 3 : 1,
            log: 10,
            range: (self, dmin, dmax) => {
              let lo = dmin;
              let hi = dmax;
              const opts = live.current;
              if (opts.zoom?.y) return opts.zoom.y;
              if (opts.ignoreOutliers) {
                // Like TensorBoard: scale to the 5th–95th percentile of the visible raw values.
                const [xs, ys] = self.data as unknown as [number[], (number | null)[]];
                const xmin = self.scales.x.min ?? -Infinity;
                const xmax = self.scales.x.max ?? Infinity;
                const vis: number[] = [];
                for (let i = 0; i < xs.length; i++) {
                  const v = ys[i];
                  if (xs[i] >= xmin && xs[i] <= xmax && v !== null && Number.isFinite(v)) vis.push(v);
                }
                if (vis.length >= 8) {
                  vis.sort((a, b) => a - b);
                  lo = quantile(vis, 0.05);
                  hi = quantile(vis, 0.95);
                }
              }
              if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
              if (opts.logScale) return uPlot.rangeLog(Math.max(lo, 1e-12), Math.max(hi, 1e-12), 10, false) as Range;
              const span = hi - lo || Math.abs(hi) * 0.1 || 1;
              return [lo - span * 0.08, hi + span * 0.08];
            },
          },
        },
        axes: [
          { ...axis, size: 28, values: (_u, vals) => vals.map(fmtStep) },
          { ...axis, size: 52, values: (_u, vals) => vals.map(fmtTick) },
        ],
        cursor: {
          drag: { x: true, y: true, setScale: false },
          points: { size: 6 },
          bind: {
            dblclick: () => () => {
              live.current.onZoom(null);
              return null;
            },
          },
        },
        series: [
          {},
          { stroke: alpha(color, 0.2), width: 1, spanGaps: true, points: { show: false } },
          { stroke: color, width: 1.8, spanGaps: true, points: { show: false } },
        ],
        hooks: {
          setSelect: [
            (self) => {
              // Rectangle zoom like TensorBoard; a flat horizontal swipe zooms x only and lets y fit the data.
              const { left, top, width, height } = self.select;
              if (width > 4) {
                const x: Range = [self.posToVal(left, "x"), self.posToVal(left + width, "x")];
                const y: Range | null = height > 4 ? [self.posToVal(top + height, "y"), self.posToVal(top, "y")] : null;
                live.current.onZoom({ x, y });
              }
              self.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
            },
          ],
          setCursor: [(self) => readoutRef.current(self, self.cursor.idx)],
          draw: [
            (self) => {
              // Checkpoint markers: where an export is possible.
              const { ctx, bbox } = self;
              const xmin = self.scales.x.min ?? 0;
              const xmax = self.scales.x.max ?? 0;
              ctx.save();
              ctx.strokeStyle = alpha(text, 0.45);
              ctx.lineWidth = 1;
              ctx.setLineDash([3, 3]);
              for (const s of live.current.markers) {
                if (s < xmin || s > xmax) continue;
                const x = Math.round(self.valToPos(s, "x", true)) + 0.5;
                ctx.beginPath();
                ctx.moveTo(x, bbox.top);
                ctx.lineTo(x, bbox.top + bbox.height);
                ctx.stroke();
              }
              ctx.restore();
            },
          ],
        },
      },
      dataRef.current,
      box.current,
    );
    chart.current = u;
    const z = live.current.zoom;
    if (z) u.setScale("x", { min: z.x[0], max: z.x[1] });
    showReadout(null, null);
    // Alt + wheel zooms both axes around the cursor, without bounds (like TensorBoard): zooming out past the data
    // reveals what outlier-robust scaling clips, e.g. the high early loss. A plain wheel keeps scrolling the page.
    const onWheel = (e: WheelEvent) => {
      if (!e.altKey) return;
      e.preventDefault();
      const { min: x0, max: x1 } = u.scales.x;
      const { min: y0, max: y1 } = u.scales.y;
      if (x0 == null || x1 == null || y0 == null || y1 == null || x1 <= x0 || y1 <= y0) return;
      const delta = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
      let k = Math.exp(Math.max(-0.5, Math.min(0.5, delta * 0.002)));
      const xs = u.data[0];
      const minSpan = xs.length > 1 ? ((xs[xs.length - 1] - xs[0]) / xs.length) * 2 : 1;
      if ((x1 - x0) * k < minSpan) k = minSpan / (x1 - x0);
      const rect = u.over.getBoundingClientRect();
      const fx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      const fy = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
      const ax = x0 + (x1 - x0) * fx;
      // y scales in log space on a log axis, so the point under the cursor stays put.
      const log = live.current.logScale;
      const to = (v: number) => (log ? Math.log10(v) : v);
      const from = (v: number) => (log ? 10 ** v : v);
      const b0 = to(y0);
      const b1 = to(y1);
      const ay = b1 - (b1 - b0) * fy;
      live.current.onZoom({
        x: [ax - (ax - x0) * k, ax + (x1 - ax) * k],
        y: [from(ay - (ay - b0) * k), from(ay + (b1 - ay) * k)],
      });
    };
    u.over.addEventListener("wheel", onWheel, { passive: false });
    const ro = new ResizeObserver(([entry]) => {
      const w = Math.max(200, Math.floor(entry.contentRect.width));
      if (w !== u.width) u.setSize({ width: w, height: u.height });
    });
    ro.observe(box.current);
    return () => {
      ro.disconnect();
      u.over.removeEventListener("wheel", onWheel);
      u.destroy();
      chart.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [theme, logScale]);

  // New points: keep the zoom window instead of snapping back to the full range.
  useEffect(() => {
    const u = chart.current;
    if (!u) return;
    const z = live.current.zoom;
    if (z) {
      u.setData(data, false);
      u.setScale("x", { min: z.x[0], max: z.x[1] });
    } else u.setData(data, true);
    if (u.cursor.idx === null || u.cursor.idx === undefined) showReadout(null, null);
  }, [data, showReadout]);

  useEffect(() => {
    const u = chart.current;
    if (!u) return;
    const xs = u.data[0];
    if (zoom) u.setScale("x", { min: zoom.x[0], max: zoom.x[1] });
    else if (xs.length) u.setScale("x", { min: xs[0], max: xs[xs.length - 1] });
  }, [zoom]);

  // Settings that only affect drawing or y scaling.
  useEffect(() => {
    const u = chart.current;
    const { min, max } = u?.scales.x ?? {};
    if (u && min != null && max != null) u.setScale("x", { min, max });
  }, [ignoreOutliers, markers]);

  useEffect(() => {
    const u = chart.current;
    if (u && u.height !== height) u.setSize({ width: u.width, height });
  }, [height]);

  return (
    <div className={`metric-card ${expanded ? "expanded" : ""}`}>
      <div className="metric-head">
        <span className="metric-tag" title={tag}>{tag.replace(/^train\//, "")}</span>
        <span ref={readout} className="metric-readout" title={t("metrics_readout_hint")}><b /><span /></span>
        <button className="btn ghost icon sm" title={t("metrics_reset_view")} disabled={!zoom} onClick={() => onZoom(null)}>
          <RotateCcw size={12} />
        </button>
        <button className="btn ghost icon sm" title={expanded ? t("metrics_collapse") : t("metrics_expand")} onClick={() => onExpand(tag)}>
          {expanded ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
        </button>
      </div>
      <div ref={box} className="metric-plot" style={{ height }} />
    </div>
  );
});

/* ---------------- panel ---------------- */
const GROUPS: { id: string; match: (name: string) => boolean; order?: string[] }[] = [
  { id: "loss", match: (n) => !/^(grad_|lr$)/.test(n), order: ["g_total", "d_total", "mel", "kl", "duration", "feature", "adversarial"] },
  { id: "grad", match: (n) => n.startsWith("grad_") },
  { id: "lr", match: (n) => n === "lr" },
];

function toCsv(data: Scalars, tags: string[]) {
  const steps = Array.from(new Set(tags.flatMap((tag) => data[tag].steps))).sort((a, b) => a - b);
  const lookup = tags.map((tag) => new Map(data[tag].steps.map((s, i) => [s, data[tag].values[i]])));
  const rows = [["step", ...tags].join(",")];
  for (const s of steps) rows.push([s, ...lookup.map((m) => m.get(s) ?? "")].join(","));
  return rows.join("\n") + "\n";
}

export type TrainMetricsProps = {
  base: string; project: string; run: string | null | undefined; live: boolean; step: number | undefined; checkpoints: string;
};

/** `checkpoints` is a comma-separated list of steps (a string, so the memoized panel ignores unrelated renders). */
export const TrainMetrics = memo(function TrainMetrics({ base, project, run, live, step, checkpoints }: TrainMetricsProps) {
  const t = useT();
  const { data, version } = useScalars(base, run, live, step);
  const [smoothing, setSmoothing] = useLocal("metrics-smoothing", 0.6);
  const [logScale, setLogScale] = useLocal("metrics-log", false);
  const [ignoreOutliers, setIgnoreOutliers] = useLocal("metrics-outliers", true);
  const [collapsed, setCollapsed] = useLocal<string[]>("metrics-collapsed", ["grad"]);
  const [folded, setFolded] = useLocal("metrics-folded", false);
  const [expanded, setExpanded] = useState<string | null>(null);
  const toggleExpanded = useCallback((tag: string) => setExpanded((e) => (e === tag ? null : tag)), []);
  const markers = useMemo(() => (checkpoints ? checkpoints.split(",").map(Number) : []), [checkpoints]);

  const tags = Object.keys(data);
  const groups = GROUPS.map((g) => {
    const names = tags.map((tag) => tag.replace(/^train\//, "")).filter(g.match);
    const rank = (n: string) => (g.order?.includes(n) ? g.order.indexOf(n) : 100);
    names.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
    return { id: g.id, tags: names.map((n) => tags.find((tag) => tag.replace(/^train\//, "") === n)!) };
  }).filter((g) => g.tags.length);
  const lastStep = tags.reduce((m, tag) => Math.max(m, data[tag].steps[data[tag].steps.length - 1] ?? 0), 0);

  if (!tags.length) {
    return live ? <div className="card faint small" style={{ textAlign: "center", padding: 22 }}>{t("metrics_waiting")}</div> : null;
  }

  return (
    <div className="card stack metrics" style={{ gap: 10 }}>
      <div className="row wrap metrics-toolbar">
        <button
          className="card-title metrics-fold" style={{ margin: 0 }} aria-expanded={!folded}
          title={folded ? t("expand") : t("collapse")} onClick={() => setFolded(!folded)}
        >
          <ChevronRight size={14} className={folded ? "" : "rot90"} />
          {live && <span className="dot run" />}
          {t("metrics_title")}
          <span className="faint small num" style={{ fontWeight: 400 }}>step {lastStep}</span>
        </button>
        <span className="grow" />
        {!folded && <>
        <label className="metrics-smooth small muted" title={t("metrics_smoothing_hint")}>
          {t("metrics_smoothing")}
          <input type="range" min={0} max={0.99} step={0.01} value={smoothing} onChange={(e) => setSmoothing(parseFloat(e.target.value))} onDoubleClick={() => setSmoothing(0.6)} />
          <span className="mono">{smoothing.toFixed(2)}</span>
        </label>
        <button className={`btn sm ${logScale ? "on" : ""}`} onClick={() => setLogScale(!logScale)}>{t("metrics_log")}</button>
        <button className={`btn sm ${ignoreOutliers ? "on" : ""}`} title={t("metrics_outliers_hint")} onClick={() => setIgnoreOutliers(!ignoreOutliers)}>{t("metrics_outliers")}</button>
        <button className="btn ghost icon sm" title={t("metrics_csv")} onClick={() => saveBlob(new Blob([toCsv(data, tags)], { type: "text/csv" }), `${project}_metrics.csv`)}>
          <Download size={13} />
        </button>
        <HelpButton title={t("help")}>
          <ul>{t("metrics_hint").split(/[；;]\s*/).filter(Boolean).map((line) => <li key={line}>{line}</li>)}</ul>
        </HelpButton>
        </>}
      </div>
      {!folded && groups.map((g) => {
        const closed = collapsed.includes(g.id);
        return (
          <div key={g.id} className="stack" style={{ gap: 6 }}>
            <button className="btn ghost sm metrics-group" onClick={() => setCollapsed(closed ? collapsed.filter((x) => x !== g.id) : [...collapsed, g.id])}>
              <ChevronRight size={13} className={closed ? "" : "rot90"} /> {t(`metrics_group_${g.id}`)}
              <span className="faint">{g.tags.length}</span>
            </button>
            {!closed && (
              <div className="metric-grid">
                {g.tags.map((tag) => (
                  <ScalarChart
                    key={`${run}:${tag}`} tag={tag} series={data[tag]} version={version} smoothing={smoothing} logScale={logScale}
                    ignoreOutliers={ignoreOutliers} markers={markers}
                    expanded={expanded === tag} onExpand={toggleExpanded}
                  />
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
});
