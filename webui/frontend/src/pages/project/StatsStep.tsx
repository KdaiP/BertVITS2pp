import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import {
  AlertTriangle, ArrowDown, ArrowRight, ArrowUp, Ban, CheckCircle2, ExternalLink, RotateCcw, RotateCw, Search, Undo2, XCircle,
} from "lucide-react";
import { api, pathAudioUrl, post, q } from "../../lib/api";
import { hms, pct } from "../../lib/format";
import { useT } from "../../lib/i18n";
import { PlayButton } from "../../components/audio";
import { NumberInput, Seg, errorText, useToast } from "../../components/ui";
import type { ProjectInfo } from "../Project";

type Amount = { count: number; duration: number };
type Quantiles = { min: number; p10: number; median: number; mean: number; p90: number; max: number };
type Speaker = {
  id: number; name?: string | null; total: number; kept: number; duration: number; usable: number; usable_duration: number;
  filtered: number; languages: Record<string, number>;
};
type Suspect = { audio_path: string; text: string; duration: number; speaker_id: number; language: string; rate: number; ratio: number; kind: "fast" | "slow" };
type Issue = "unreadable" | "too_short_train" | "too_short" | "too_long" | "letters";
type Stats = {
  total: number; kept: number; discarded: number; duration: number; usable: Amount;
  groups: Record<"usable" | "filtered" | "empty" | "discarded", Amount>; issues: Partial<Record<Issue, Amount>>;
  durations: Quantiles | null; histogram: { width: number; bins: number[]; seconds: number[] };
  speakers: Speaker[]; languages: Record<string, Amount & { chars: number; rate: { p10: number; median: number; p90: number } | null }>;
  suspects: { count: number; fast_count: number; fast: number; slow: number; default_fast: number; default_slow: number; rows: Suspect[] };
  rules: { min_duration: number; max_duration: number; min_train_duration: number };
  origin: "review" | "labels" | null; stale: boolean;
};

// Rough guidance for fine-tuning; shown as advice, never enforced.
const MIN_TOTAL = 3 * 60;
const MIN_SPEAKER = 30;
const IMBALANCE = 5;
const SUSPECTS_SHOWN = 10;

type ReviewLink = { speaker?: number; status?: "warn" | "discarded" | "kept"; min?: number; max?: number; focus?: string };
type Check = { level: "bad" | "warn" | "ok"; title: string; detail?: ReactNode; action?: { label: string; run: () => void } };

const fmtNum = (n: number) => n.toLocaleString();
const fmtSec = (s: number) => (s >= 100 ? s.toFixed(0) : s >= 10 ? s.toFixed(1) : s.toFixed(2)).replace(/\.?0+$/, "") + "s";

export default function StatsStep({ info, next }: { info: ProjectInfo; next: () => void }) {
  const t = useT();
  const nav = useNavigate();
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const suspectsRef = useRef<HTMLDivElement>(null);
  const seq = useRef(0);

  // Thresholds are remembered by the server, so a plain reload keeps the last ones used.
  const load = useCallback(async (thresholds?: { fast: number; slow: number }) => {
    const id = ++seq.current;
    setLoading(true);
    setError(null);
    try {
      const data = await api<Stats>(`/api/projects/${encodeURIComponent(info.name)}/stats${thresholds ? `?${q(thresholds)}` : ""}`);
      if (id === seq.current) setStats(data);
    } catch (e) {
      if (id === seq.current) setError(errorText(e));
    } finally {
      if (id === seq.current) setLoading(false);
    }
  }, [info.name]);
  const reload = useCallback(() => void load(), [load]);
  useEffect(() => void load(), [load]);

  const review = useCallback(
    (link: ReviewLink = {}) => {
      const query = q({ ...link });
      nav(`/train/${encodeURIComponent(info.name)}/review${query ? `?${query}` : ""}`);
    },
    [info.name, nav],
  );
  const speakerName = useCallback((s: { id: number; name?: string | null }) => s.name || info.speakers[String(s.id)] || "", [info.speakers]);

  if (!stats) {
    if (error)
      return (
        <div className="card empty">
          <XCircle size={22} className="bad-text" />
          <span>{error}</span>
          <button className="btn sm" onClick={reload}><RotateCw size={13} /> {t("review_retry")}</button>
        </div>
      );
    return <div className="card empty"><span className="dot run" /><span className="small">{t("stats_loading")}</span></div>;
  }
  if (!stats.total)
    return (
      <div className="card empty">
        <span>{t("no_labels")}</span>
        <button className="btn sm" onClick={() => review()}>{t("step_review")} <ArrowRight size={13} /></button>
      </div>
    );

  return (
    <div className="stack stats">
      <Overview stats={stats} loading={loading} reload={reload} next={next} />
      <Checks stats={stats} review={review} speakerName={speakerName} showSuspects={() => suspectsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" })} />
      <div className="split-wide">
        <DurationCard stats={stats} review={review} />
        <LanguageCard stats={stats} />
      </div>
      <SpeakerCard stats={stats} review={review} speakerName={speakerName} />
      {Object.values(stats.languages).some((l) => l.rate) && (
        <div ref={suspectsRef} style={{ scrollMarginTop: 12 }}>
          <SuspectCard stats={stats} project={info.name} load={load} review={review} speakerName={speakerName} />
        </div>
      )}
    </div>
  );
}

/* ---------------- overview ---------------- */
const GROUPS = [
  { key: "usable", color: "var(--accent)" },
  { key: "filtered", color: "var(--warn)" },
  { key: "empty", color: "var(--line-strong)" },
  { key: "discarded", color: "var(--faint)" },
] as const;

function Overview({ stats, loading, reload, next }: { stats: Stats; loading: boolean; reload: () => void; next: () => void }) {
  const t = useT();
  const { tip, show, hide, host } = useTip();
  const all = GROUPS.reduce((a, g) => a + stats.groups[g.key].duration, 0);
  const usable = stats.usable;
  const kpis = [
    { k: t("stats_usable_clips"), v: fmtNum(usable.count), sub: t("stats_of_total", { n: fmtNum(stats.total) }) },
    { k: t("speakers"), v: fmtNum(stats.speakers.filter((s) => s.usable > 0).length) },
    { k: t("stats_median_clip"), v: stats.durations ? fmtSec(stats.durations.median) : "—" },
    { k: t("stats_kept_duration"), v: hms(stats.duration), sub: t("stats_usable_share", { p: pct(usable.duration, stats.duration).toFixed(0) }) },
  ];
  return (
    <div className="card stats-overview">
      <div className="stats-hero">
        <div>
          <div className="small muted">{t("stats_usable_duration")}</div>
          <div className="hero-v num">{hms(usable.duration)}</div>
        </div>
        <div className="kpis">
          {kpis.map((x) => (
            <div key={x.k} className="stat">
              <span className="v num">{x.v}</span>
              <span className="k">{x.k}{x.sub && <span className="faint"> · {x.sub}</span>}</span>
            </div>
          ))}
        </div>
        <div className="row">
          <button className="btn icon" onClick={reload} disabled={loading} title={t("refresh")}><RotateCw size={14} className={loading ? "spin" : ""} /></button>
          <button className="btn primary" onClick={next}>{t("next")} <ArrowRight size={14} /></button>
        </div>
      </div>
      <div className="chart-wrap" ref={host}>
        <div className="compo" onMouseLeave={hide}>
          {GROUPS.map((g) => {
            const a = stats.groups[g.key];
            if (!a.duration && !a.count) return null;
            return (
              <i
                key={g.key}
                style={{ flexGrow: Math.max(a.duration, all * 0.004), background: g.color }}
                onMouseMove={(e) => show(e, <><b>{t(`stats_group_${g.key}`)}</b><br />{hms(a.duration)} · {fmtNum(a.count)} {t("stats_clips")} · {pct(a.duration, all).toFixed(1)}%</>)}
              />
            );
          })}
        </div>
        {tip}
      </div>
      <div className="legend">
        {GROUPS.map((g) => {
          const a = stats.groups[g.key];
          if (!a.count) return null;
          return (
            <span key={g.key} title={t(`stats_group_${g.key}_hint`)}>
              <i className="swatch" style={{ background: g.color }} />
              {t(`stats_group_${g.key}`)} <span className="num">{hms(a.duration)}</span> <span className="faint num">· {fmtNum(a.count)}</span>
            </span>
          );
        })}
      </div>
    </div>
  );
}

/* ---------------- health checks ---------------- */
function Checks({ stats, review, speakerName, showSuspects }: {
  stats: Stats; review: (l?: ReviewLink) => void; speakerName: (s: Speaker) => string; showSuspects: () => void;
}) {
  const t = useT();
  const { rules, issues } = stats;
  const open = t("stats_view_in_review");
  const checks: Check[] = [];
  const amount = (a?: Amount) => (a ? t("stats_amount", { n: fmtNum(a.count), d: hms(a.duration) }) : "");

  if (stats.stale) checks.push({ level: "warn", title: t("labels_newer"), detail: t("stats_stale_detail"), action: { label: open, run: () => review() } });
  if (issues.unreadable) checks.push({ level: "bad", title: t("stats_check_unreadable", { n: fmtNum(issues.unreadable.count) }), detail: t("stats_check_unreadable_detail"), action: { label: open, run: () => review({ status: "warn" }) } });
  const empty = stats.speakers.filter((s) => s.total > 0 && s.usable === 0);
  if (empty.length)
    checks.push({ level: "bad", title: t("stats_check_speaker_empty", { n: empty.length }), detail: empty.map((s) => `${s.id} ${speakerName(s)}`.trim()).join("、"), action: { label: open, run: () => review({ speaker: empty[0].id }) } });
  if (stats.usable.duration < MIN_TOTAL)
    checks.push({ level: "warn", title: t("stats_check_total_low", { d: hms(stats.usable.duration) }), detail: t("stats_check_total_low_detail", { m: MIN_TOTAL / 60 }) });
  if (issues.too_long)
    checks.push({ level: "warn", title: t("stats_check_too_long", { max: rules.max_duration }), detail: `${amount(issues.too_long)} · ${t("stats_check_range_detail")}`, action: { label: open, run: () => review({ min: rules.max_duration }) } });
  const short = [issues.too_short, issues.too_short_train].filter(Boolean) as Amount[];
  if (short.length) {
    const a = short.reduce((x, y) => ({ count: x.count + y.count, duration: x.duration + y.duration }));
    checks.push({ level: "warn", title: t("stats_check_too_short", { min: rules.min_duration }), detail: `${amount(a)} · ${t("stats_check_range_detail")}`, action: { label: open, run: () => review({ max: rules.min_duration }) } });
  }
  if (issues.letters) checks.push({ level: "warn", title: t("stats_check_letters", { n: fmtNum(issues.letters.count) }), detail: t("warn_letters"), action: { label: open, run: () => review({ status: "warn" }) } });
  if (stats.groups.empty.count) checks.push({ level: "warn", title: t("stats_check_empty", { n: fmtNum(stats.groups.empty.count) }), detail: t("stats_check_empty_detail"), action: { label: open, run: () => review({ status: "warn" }) } });
  const thin = stats.speakers.filter((s) => s.usable > 0 && s.usable_duration < MIN_SPEAKER);
  if (thin.length)
    checks.push({ level: "warn", title: t("stats_check_speaker_thin", { n: thin.length, s: MIN_SPEAKER }), detail: thin.slice(0, 8).map((s) => `${speakerName(s) || s.id} ${hms(s.usable_duration)}`).join("、") + (thin.length > 8 ? " …" : ""), action: thin.length === 1 ? { label: open, run: () => review({ speaker: thin[0].id }) } : undefined });
  const active = stats.speakers.filter((s) => s.usable_duration > 0);
  if (active.length > 1) {
    const most = active.reduce((a, b) => (b.usable_duration > a.usable_duration ? b : a));
    const least = active.reduce((a, b) => (b.usable_duration < a.usable_duration ? b : a));
    if (most.usable_duration / least.usable_duration >= IMBALANCE)
      checks.push({ level: "warn", title: t("stats_check_imbalance", { x: (most.usable_duration / least.usable_duration).toFixed(0) }), detail: t("stats_check_imbalance_detail", { a: speakerName(most) || most.id, ad: hms(most.usable_duration), b: speakerName(least) || least.id, bd: hms(least.usable_duration) }) });
  }
  if (stats.suspects.count) checks.push({ level: "warn", title: t("stats_check_suspects", { n: fmtNum(stats.suspects.count) }), detail: t("stats_check_suspects_detail"), action: { label: t("stats_show_list"), run: showSuspects } });
  const order = { bad: 0, warn: 1, ok: 2 };
  checks.sort((a, b) => order[a.level] - order[b.level]);
  const bad = checks.filter((c) => c.level === "bad").length;

  return (
    <div className="card">
      <div className="card-title">
        {t("stats_checks")}
        {checks.length ? (
          <span className={`chip ${bad ? "bad" : "warn"}`}>{t("stats_n_issues", { n: checks.length })}</span>
        ) : (
          <span className="chip ok">{t("stats_all_good")}</span>
        )}
        <span className="grow" />
        <span className="small faint">{t("stats_rules", { min: rules.min_duration, max: rules.max_duration })}</span>
      </div>
      {checks.length === 0 ? (
        <div className="row small muted"><CheckCircle2 size={15} className="ok-text" /> {t("stats_all_good_detail")}</div>
      ) : (
        <div className="checks">
          {checks.map((c, i) => (
            <div key={i} className="check-item">
              {c.level === "bad" ? <XCircle size={15} className="bad-text" /> : <AlertTriangle size={15} className="warn-text" />}
              <div style={{ minWidth: 0 }}>
                <div className="check-title">{c.title}</div>
                {c.detail && <div className="small muted">{c.detail}</div>}
              </div>
              {c.action ? <button className="btn sm" onClick={c.action.run}>{c.action.label} <ArrowRight size={12} /></button> : <span />}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/* ---------------- duration histogram ---------------- */
function DurationCard({ stats, review }: { stats: Stats; review: (l?: ReviewLink) => void }) {
  const t = useT();
  const [mode, setMode] = useState<"count" | "duration">("count");
  const d = stats.durations;
  return (
    <div className="card">
      <div className="card-title">
        {t("duration_histogram")}
        <span className="grow" />
        <Seg value={mode} onChange={setMode} options={[{ value: "count", label: t("stats_by_count") }, { value: "duration", label: t("stats_by_duration") }]} />
      </div>
      <Histogram stats={stats} mode={mode} onPick={(min, max) => review({ min, max })} />
      <div className="legend" style={{ marginTop: 6 }}>
        <span><i className="swatch" style={{ background: "var(--accent)" }} />{t("stats_in_range")}</span>
        <span><i className="swatch" style={{ background: "var(--warn)" }} />{t("stats_out_range")}</span>
        <span className="faint">{t("stats_click_bin")}</span>
      </div>
      {d && (
        <div className="quantiles">
          {(["min", "p10", "median", "mean", "p90", "max"] as const).map((k) => (
            <div key={k}><span className="small muted">{t(`stats_q_${k}`)}</span><span className="mono">{fmtSec(d[k])}</span></div>
          ))}
        </div>
      )}
    </div>
  );
}

function niceTicks(max: number, count = 4): number[] {
  if (max <= 0) return [0];
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const ticks = [];
  for (let v = 0; v <= max + step * 1e-9; v += step) ticks.push(v);
  if (ticks[ticks.length - 1] < max) ticks.push(ticks[ticks.length - 1] + step);
  return ticks;
}

function Histogram({ stats, mode, onPick }: { stats: Stats; mode: "count" | "duration"; onPick: (min: number, max: number) => void }) {
  const t = useT();
  const { tip, show, hide, host } = useTip();
  const width = useWidth(host);
  const { width: bw, bins, seconds } = stats.histogram;
  const values = mode === "count" ? bins : seconds;
  const total = values.reduce((a, b) => a + b, 0);
  const H = 190, L = 44, R = 8, T = 10, B = 22;
  const ticks = niceTicks(Math.max(1, ...values));
  const yMax = ticks[ticks.length - 1] || 1;
  const span = bins.length * bw || 1;
  const plotW = Math.max(10, width - L - R);
  const plotH = H - T - B;
  const x = (s: number) => L + (s / span) * plotW;
  const y = (v: number) => T + plotH - (v / yMax) * plotH;
  const colW = plotW / Math.max(1, bins.length);
  const gap = colW > 6 ? 2 : 1;
  const { min_duration: lo, max_duration: hi } = stats.rules;
  const yLabel = (v: number) => (mode === "count" ? fmtNum(v) : v >= 3600 ? `${(v / 3600).toFixed(v % 3600 ? 1 : 0)}h` : v >= 60 ? `${Math.round(v / 60)}m` : `${v}s`);
  const xTicks = niceTicks(span, Math.max(2, Math.min(8, Math.floor(plotW / 70)))).filter((v) => v <= span);

  return (
    <div className="chart-wrap" ref={host} onMouseLeave={hide}>
      {width > 0 && (
        <svg width={width} height={H} role="img" aria-label={t("duration_histogram")}>
          {ticks.map((v) => (
            <g key={v}>
              <line x1={L} x2={width - R} y1={y(v)} y2={y(v)} stroke="var(--line)" />
              <text x={L - 6} y={y(v)} dy="0.32em" textAnchor="end" className="axis-label">{yLabel(v)}</text>
            </g>
          ))}
          {xTicks.map((v) => (
            <text key={v} x={x(v)} y={H - 6} textAnchor="middle" className="axis-label">{fmtSec(v)}</text>
          ))}
          {[lo, hi].filter((v) => v > 0 && v < span).map((v) => (
            <g key={v}>
              <line x1={x(v)} x2={x(v)} y1={T} y2={T + plotH} stroke="var(--warn)" strokeWidth={1} opacity={0.7} />
              <text x={x(v) + 4} y={T + 9} className="axis-label" fill="var(--warn)">{fmtSec(v)}</text>
            </g>
          ))}
          {values.map((v, i) => {
            const a = i * bw, b = a + bw;
            const out = b <= lo || a >= hi;
            const bx = L + i * colW + gap / 2, w = Math.max(1, colW - gap), top = y(v), h = T + plotH - top;
            const r = Math.min(3, w / 2, h);
            const path = h > 0 ? `M${bx},${T + plotH}V${top + r}Q${bx},${top} ${bx + r},${top}H${bx + w - r}Q${bx + w},${top} ${bx + w},${top + r}V${T + plotH}Z` : "";
            return (
              <g
                key={i}
                className="bin"
                onClick={() => bins[i] && onPick(a, b)}
                onMouseMove={(e) => show(e, <><b>{fmtSec(a)} – {fmtSec(b)}</b><br />{fmtNum(bins[i])} {t("stats_clips")} · {hms(seconds[i])}<br /><span className="faint">{pct(v, total).toFixed(1)}%{out ? ` · ${t("stats_out_range")}` : ""}</span></>)}
              >
                <rect x={L + i * colW} y={T} width={colW} height={plotH} fill="transparent" />
                {path && <path d={path} fill={out ? "var(--warn)" : "var(--accent)"} />}
              </g>
            );
          })}
          <line x1={L} x2={width - R} y1={T + plotH} y2={T + plotH} stroke="var(--line-strong)" />
        </svg>
      )}
      {tip}
    </div>
  );
}

/* ---------------- languages ---------------- */
function LanguageCard({ stats }: { stats: Stats }) {
  const t = useT();
  const entries = Object.entries(stats.languages).sort((a, b) => b[1].duration - a[1].duration);
  const total = entries.reduce((a, [, e]) => a + e.duration, 0);
  return (
    <div className="card">
      <div className="card-title">{t("stats_languages")}</div>
      {entries.length === 0 && <div className="small faint">—</div>}
      {entries.map(([lang, e]) => (
        <div key={lang} className="lang-row">
          <div className="row">
            <span className="lang-name">{t(`lang_${lang}`)}</span>
            <span className="grow" />
            <span className="small muted num">{fmtNum(e.count)} {t("stats_clips")} · {hms(e.duration)} · {pct(e.duration, total).toFixed(0)}%</span>
          </div>
          <div className="bar" style={{ height: 8 }}><i style={{ width: `${pct(e.duration, total)}%` }} /></div>
          <div className="small faint num">
            {e.rate ? t("stats_rate", { m: e.rate.median.toFixed(1), lo: e.rate.p10.toFixed(1), hi: e.rate.p90.toFixed(1) }) : "—"}
            {" · "}{t("stats_avg_chars", { n: (e.chars / Math.max(1, e.count)).toFixed(1) })}
          </div>
        </div>
      ))}
      {entries.length > 0 && <div className="small faint" style={{ marginTop: 8 }}>{t("stats_rate_hint")}</div>}
    </div>
  );
}

/* ---------------- speakers ---------------- */
type SortKey = "id" | "usable_duration" | "usable" | "mean" | "filtered";

function SpeakerCard({ stats, review, speakerName }: { stats: Stats; review: (l?: ReviewLink) => void; speakerName: (s: Speaker) => string }) {
  const t = useT();
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean }>({ key: "usable_duration", desc: true });
  const [query, setQuery] = useState("");
  const total = stats.speakers.reduce((a, s) => a + s.usable_duration, 0);
  const top = Math.max(1, ...stats.speakers.map((s) => s.usable_duration));
  const rows = useMemo(() => {
    const ql = query.trim().toLowerCase();
    const list = stats.speakers.filter((s) => !ql || String(s.id) === ql || speakerName(s).toLowerCase().includes(ql));
    const value = (s: Speaker) => (sort.key === "mean" ? s.usable_duration / Math.max(1, s.usable) : s[sort.key]);
    return list.sort((a, b) => (value(a) - value(b)) * (sort.desc ? -1 : 1) || a.id - b.id);
  }, [stats.speakers, sort, query, speakerName]);
  const head = (key: SortKey, label: string, align: "left" | "right" = "right") => (
    <th style={{ textAlign: align }}>
      <button className="th-sort" onClick={() => setSort((s) => ({ key, desc: s.key === key ? !s.desc : key !== "id" }))}>
        {label}
        {sort.key === key && (sort.desc ? <ArrowDown size={11} /> : <ArrowUp size={11} />)}
      </button>
    </th>
  );

  return (
    <div className="card flush">
      <div className="card-title" style={{ padding: "14px 14px 0" }}>
        {t("speaker_distribution")}
        <span className="chip num">{stats.speakers.length}</span>
        <span className="grow" />
        {stats.speakers.length > 8 && (
          <div className="row" style={{ position: "relative", width: 200 }}>
            <Search size={13} className="faint" style={{ position: "absolute", left: 8 }} />
            <input className="input sm" style={{ paddingLeft: 26 }} placeholder={t("search")} value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
        )}
      </div>
      <div style={{ maxHeight: 460, overflow: "auto" }}>
        <table className="table spk-table">
          <thead>
            <tr>
              {head("id", t("speaker"), "left")}
              {head("usable_duration", t("stats_usable_duration"), "left")}
              {head("usable", t("stats_usable_clips"))}
              {head("mean", t("stats_mean_clip"))}
              {head("filtered", t("stats_group_filtered"))}
              <th>{t("language")}</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => {
              const thin = s.usable_duration < MIN_SPEAKER;
              return (
                <tr key={s.id} className="clickable" onClick={() => review({ speaker: s.id })}>
                  <td style={{ maxWidth: 220 }}>
                    <div className="row" style={{ gap: 6 }}>
                      <span className="mono faint">{s.id}</span>
                      <span className="ellipsis">{speakerName(s)}</span>
                    </div>
                  </td>
                  <td style={{ width: "34%", minWidth: 200 }}>
                    <div className="row" style={{ gap: 10 }}>
                      <div className="bar" style={{ height: 8, flex: 1 }}><i style={{ width: `${pct(s.usable_duration, top)}%` }} /></div>
                      <span className={`small num ${thin ? "warn-text" : ""}`} style={{ width: 64, textAlign: "right" }} title={thin ? t("stats_check_speaker_thin", { n: 1, s: MIN_SPEAKER }) : undefined}>
                        {hms(s.usable_duration)}
                      </span>
                      <span className="small faint num" style={{ width: 38, textAlign: "right" }}>{pct(s.usable_duration, total).toFixed(0)}%</span>
                    </div>
                  </td>
                  <td className="num" style={{ textAlign: "right" }}>{fmtNum(s.usable)}<span className="faint"> / {fmtNum(s.total)}</span></td>
                  <td className="num" style={{ textAlign: "right" }}>{s.usable ? fmtSec(s.usable_duration / s.usable) : "—"}</td>
                  <td className={`num ${s.filtered ? "warn-text" : "faint"}`} style={{ textAlign: "right" }}>{fmtNum(s.filtered)}</td>
                  <td>
                    <div className="row" style={{ gap: 4 }}>
                      {Object.entries(s.languages).sort((a, b) => b[1] - a[1]).map(([l, n]) => <span key={l} className="chip" style={{ height: 20 }}>{t(`lang_${l}`)} {fmtNum(n)}</span>)}
                    </div>
                  </td>
                  <td className="actions"><ExternalLink size={13} className="faint" /></td>
                </tr>
              );
            })}
            {rows.length === 0 && <tr><td colSpan={7} className="faint" style={{ textAlign: "center", padding: 20 }}>{t("review_no_match")}</td></tr>}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* ---------------- suspicious clips ---------------- */
type Kind = "all" | "fast" | "slow";

function SuspectCard({ stats, project, load, review, speakerName }: {
  stats: Stats; project: string; load: (thresholds?: { fast: number; slow: number }) => Promise<void>;
  review: (l?: ReviewLink) => void; speakerName: (s: { id: number }) => string;
}) {
  const t = useT();
  const toast = useToast();
  const { suspects } = stats;
  const [kind, setKind] = useState<Kind>("all");
  const [expanded, setExpanded] = useState(false);
  const [fast, setFast] = useState<number | null>(suspects.fast);
  const [slow, setSlow] = useState<number | null>(suspects.slow);
  const [hidden, setHidden] = useState<Set<string>>(new Set()); // removed but not yet gone from the reloaded stats
  const [removed, setRemoved] = useState<string[]>([]); // last removal, for undo
  const [busy, setBusy] = useState(false);

  // Follow the server when it reports other thresholds (first load, another tab, reset).
  useEffect(() => setFast(suspects.fast), [suspects.fast]);
  useEffect(() => setSlow(suspects.slow), [suspects.slow]);
  useEffect(() => setHidden(new Set()), [stats]);

  const valid = fast !== null && slow !== null && fast > 1 && fast <= 100 && slow > 0 && slow < 1;
  const changed = valid && (fast !== suspects.fast || slow !== suspects.slow);
  useEffect(() => {
    if (!changed) return;
    const id = setTimeout(() => void load({ fast: fast!, slow: slow! }), 400);
    return () => clearTimeout(id);
  }, [changed, fast, slow, load]);
  const isDefault = suspects.fast === suspects.default_fast && suspects.slow === suspects.default_slow;

  const discard = async (body: object, paths?: string[]) => {
    setBusy(true);
    if (paths) setHidden((h) => new Set([...h, ...paths]));
    try {
      const res = await post<{ changed: number; audio_paths: string[] }>(`/api/projects/${encodeURIComponent(project)}/review/discard`, body);
      setRemoved((prev) => [...new Set([...prev, ...res.audio_paths])]);
      toast(t("stats_removed", { n: res.changed }), "ok");
      await load();
    } catch (e) {
      if (paths) setHidden((h) => new Set([...h].filter((p) => !paths.includes(p))));
      toast(errorText(e), "error");
    } finally {
      setBusy(false);
    }
  };
  const removeOne = (r: Suspect) => void discard({ audio_paths: [r.audio_path] }, [r.audio_path]);
  const kindCount = kind === "all" ? suspects.count : kind === "fast" ? suspects.fast_count : suspects.count - suspects.fast_count;
  const removeAll = () => void discard({ suspects: { fast: suspects.fast, slow: suspects.slow, kind } }, matching.map((r) => r.audio_path));
  const undo = async () => {
    setBusy(true);
    try {
      const res = await post<{ changed: number }>(`/api/projects/${encodeURIComponent(project)}/review/discard`, { audio_paths: removed, discarded: false });
      setRemoved([]);
      toast(t("review_undone", { n: res.changed }), "ok");
      await load();
    } catch (e) {
      toast(errorText(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const matching = suspects.rows.filter((r) => (kind === "all" || r.kind === kind) && !hidden.has(r.audio_path));
  const rows = expanded ? matching : matching.slice(0, SUSPECTS_SHOWN);
  return (
    <div className="card">
      <div className="card-title">
        {t("stats_suspects")}
        <span className={`chip ${suspects.count ? "warn" : "ok"} num`}>{fmtNum(suspects.count)}</span>
        <div className="suspect-controls">
          <label className="row small" title={t("stats_fast_hint")}>
            {t("stats_fast_at")}
            <NumberInput className="input sm num ratio-input" autoWidth value={fast} onChange={setFast} step={0.1} min={1.1} max={100} />
            {t("stats_times")}
          </label>
          <label className="row small" title={t("stats_slow_hint")}>
            {t("stats_slow_at")}
            <NumberInput className="input sm num ratio-input" autoWidth value={slow} onChange={setSlow} step={0.05} min={0.05} max={0.95} />
            {t("stats_times")}
          </label>
          {!isDefault && (
            <button className="btn ghost sm" title={`${suspects.default_fast} / ${suspects.default_slow}`} onClick={() => void load({ fast: suspects.default_fast, slow: suspects.default_slow })}>
              <RotateCcw size={12} /> {t("stats_reset_default")}
            </button>
          )}
          {(fast !== null || slow !== null) && !valid && <span className="small bad-text">{t("stats_threshold_invalid")}</span>}
        </div>
        <span className="grow" />
        {removed.length > 0 && (
          <button className="btn ghost sm" onClick={undo} disabled={busy}><Undo2 size={12} /> {t("stats_undo_remove", { n: removed.length })}</button>
        )}
        {kindCount > 0 && (
          <button className="btn sm danger" onClick={removeAll} disabled={busy || changed}><Ban size={12} /> {t("stats_remove_all", { n: fmtNum(kindCount) })}</button>
        )}
        <Seg value={kind} onChange={setKind} options={[{ value: "all", label: t("all") }, { value: "fast", label: t("stats_fast") }, { value: "slow", label: t("stats_slow") }]} />
      </div>
      {suspects.count > suspects.rows.length && <div className="small muted" style={{ marginBottom: 8 }}>{t("stats_top_n", { n: suspects.rows.length })}</div>}
      <div>
        {rows.map((r) => (
          <div key={r.audio_path} className="suspect">
            <PlayButton url={pathAudioUrl(r.audio_path)} />
            <span className="ellipsis" title={r.text}>{r.text}</span>
            <span className="small muted ellipsis">{speakerName({ id: r.speaker_id }) || r.speaker_id}</span>
            <span className="small muted num" style={{ textAlign: "right" }}>{fmtSec(r.duration)}</span>
            <span className={`chip ${r.kind === "fast" ? "warn" : "accent"} num`} title={t("stats_rate_value", { r: r.rate.toFixed(1) })}>
              {t(r.kind === "fast" ? "stats_fast" : "stats_slow")} {t("stats_ratio", { r: r.ratio >= 1 ? r.ratio.toFixed(1) : r.ratio.toFixed(2) })}
            </span>
            <button className="btn ghost icon sm" title={t("stats_view_in_review")} onClick={() => review({ focus: r.audio_path })}><ExternalLink size={13} /></button>
            <button className="btn icon sm danger suspect-remove" title={t("stats_remove_hint")} disabled={busy} onClick={() => removeOne(r)}><Ban size={13} /></button>
          </div>
        ))}
        {rows.length === 0 && <div className="small faint" style={{ padding: "10px 0" }}>{suspects.count ? t("review_no_match") : t("stats_no_suspects")}</div>}
      </div>
      {matching.length > SUSPECTS_SHOWN && (
        <button className="btn sm ghost" style={{ marginTop: 6 }} onClick={() => setExpanded((v) => !v)}>
          {expanded ? t("stats_show_less") : t("stats_show_more", { n: matching.length - SUSPECTS_SHOWN })}
        </button>
      )}
    </div>
  );
}

/* ---------------- chart helpers ---------------- */
function useTip() {
  const host = useRef<HTMLDivElement>(null);
  const [state, setState] = useState<{ x: number; y: number; content: ReactNode } | null>(null);
  const show = useCallback((e: React.MouseEvent, content: ReactNode) => {
    const box = host.current?.getBoundingClientRect();
    if (!box) return;
    const x = Math.min(Math.max(e.clientX - box.left, 70), box.width - 70);
    setState({ x, y: e.clientY - box.top, content });
  }, []);
  const hide = useCallback(() => setState(null), []);
  const tip = state && <div className="chart-tip" style={{ left: state.x, top: state.y }}>{state.content}</div>;
  return { tip, show, hide, host };
}

function useWidth(ref: React.RefObject<HTMLElement | null>) {
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(el.clientWidth);
    const observer = new ResizeObserver(() => setWidth(el.clientWidth));
    observer.observe(el);
    return () => observer.disconnect();
  }, [ref]);
  return width;
}
