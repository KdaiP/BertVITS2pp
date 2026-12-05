import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ArrowUp, ChevronDown, ChevronUp, File as FileIcon, Folder, FolderPlus, Loader2, Square } from "lucide-react";
import { ApiError, api, post, q } from "../lib/api";
import { bytes, clock, hms } from "../lib/format";
import { useT } from "../lib/i18n";
import { isActive, useStore, type ModelInfo, type Task } from "../lib/store";
import { Modal, Progress, Slider, errorText, useAction, useCopyPathMenu } from "./ui";

export const LANGUAGES = ["chinese", "english", "japanese", "korean"] as const;

export type SynthParams = {
  noise_scale: number; noise_scale_w: number; sdp_ratio: number; length_scale: number; sentence_pause: number; clause_pause: number;
};
export const DEFAULT_PARAMS: SynthParams = { noise_scale: 0.6, noise_scale_w: 0.8, sdp_ratio: 0.5, length_scale: 1.0, sentence_pause: 0.2, clause_pause: 0.1 };

/* ---------------- model / voice / language ---------------- */
export function modelLabel(m: ModelInfo) {
  return m.name;
}

// Anything with a slash, a leading ~ or a checkpoint suffix is treated as a server path rather than a search term.
const looksLikePath = (s: string) => /[\\/]|^~|\.(pt|pth|ckpt)$/i.test(s);
/** A row of the picker. `section` / `group` are headings drawn above it; `fold` shows (hidden > 0) or hides the
 * older steps of one model. */
type ComboOpt = (
  | { kind: "path" }
  | { kind: "empty" }
  | { kind: "model"; m: ModelInfo; latest?: boolean }
  | { kind: "fold"; series: string; hidden: number }
) & { section?: string; group?: string };

const RECENT_KEY = "bv2:model-recent";
const RECENT_MAX = 5;
const QUICK_OVER = 8; // the "loaded" / "recent" shortcuts only pay off once the list no longer fits at a glance
const FOLD_OVER = 3; // a model's steps fold away once it has more checkpoints than this

// Shared by every picker on the page; read whenever a list opens so pickers stay in sync.
function readRecent(): string[] {
  try {
    const v = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]");
    return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
  } catch {
    return [];
  }
}
function pushRecent(id: string) {
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify([id, ...readRecent().filter((x) => x !== id)].slice(0, RECENT_MAX)));
  } catch {
    /* ignore */
  }
}

/** checkpoint_<step>.pt files of one folder are one model (same name) at different steps; any other file is a
 * model of its own, even when it shares a folder with others, so it never folds. */
const seriesOf = (m: ModelInfo) => (m.step !== null ? `steps:${m.group}` : `file:${m.id}`);

/** Whitespace-separated terms must all match the name, path or folder; "12k" also finds step 12000. */
function modelMatcher(text: string) {
  const terms = text.toLowerCase().split(/\s+/).filter(Boolean).map((term) => {
    const k = /^(\d+(?:\.\d+)?)k$/.exec(term);
    return { term, step: k ? Math.round(parseFloat(k[1]) * 1000) : null };
  });
  return (m: ModelInfo) => {
    const hay = `${m.name}\n${m.path}\n${m.group}`.toLowerCase();
    return terms.every(({ term, step }) => hay.includes(term) || (step !== null && m.step === step));
  };
}

/** Model picker: pick from the list, type to filter, or type/paste a checkpoint (or folder) path and press Enter.
 * Loaded and recently picked models are listed first; older steps of a training run are folded behind one row. */
/** `emptyLabel` names what the empty choice means (e.g. "last loaded model"); it also implies `allowEmpty`. */
export function ModelSelect({ value, onChange, className = "select", allowEmpty, emptyLabel }: { value: string; onChange: (id: string) => void; className?: string; allowEmpty?: boolean; emptyLabel?: string }) {
  const { models, pool, refreshModels } = useStore();
  const t = useT();
  const loaded = new Set(pool?.models.map((m) => m.id));
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState<string | null>(null); // null: not typing, the input shows the current model
  const [active, setActive] = useState(0);
  const [busy, setBusy] = useState(false);
  const [unfolded, setUnfolded] = useState<Set<string>>(new Set());
  const [refocus, setRefocus] = useState<string | null>(null); // fold row to keep the keyboard cursor on after collapsing
  const recent = useMemo(() => (open ? readRecent() : []), [open]);
  allowEmpty ||= !!emptyLabel;
  const [error, setError] = useState<string | null>(null);
  const [rect, setRect] = useState<DOMRect | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const pathMenu = useCopyPathMenu();

  // Usable models, grouped by folder in first-seen order.
  const usable = useMemo(() => {
    const map = new Map<string, ModelInfo[]>();
    for (const m of models) if (!(m.meta && m.meta.ok === false)) map.set(m.group, [...(map.get(m.group) || []), m]);
    return [...map.values()].flat();
  }, [models]);
  const current = models.find((m) => m.id === value);
  const text = (query ?? "").trim();
  const needle = text.toLowerCase();
  const offerPath = !!text && looksLikePath(text) && !usable.some((m) => m.path === text || m.id === text);

  const opts: ComboOpt[] = [];
  {
    let section: string | undefined;
    let lastGroup: string | null = null;
    const add = (o: ComboOpt, group?: string) => {
      if (section !== undefined) (o.section = section), (section = undefined), (lastGroup = null);
      if (group !== undefined && group !== lastGroup) (o.group = group), (lastGroup = group);
      opts.push(o);
    };
    if (offerPath) add({ kind: "path" });
    if (needle) {
      // Searching: every match, by folder, nothing folded.
      const match = modelMatcher(needle);
      for (const m of usable) if (match(m)) add({ kind: "model", m }, m.group);
    } else {
      if (allowEmpty) add({ kind: "empty" });
      // Folders in first-seen order; within each, one entry per model with its steps newest first.
      const folders = new Map<string, Map<string, ModelInfo[]>>();
      const stepsOf = new Map<string, ModelInfo[]>();
      for (const m of usable) {
        const series = folders.get(m.group) ?? folders.set(m.group, new Map()).get(m.group)!;
        const key = seriesOf(m);
        const items = series.get(key) ?? series.set(key, []).get(key)!;
        items.push(m);
        stepsOf.set(key, items);
      }
      for (const items of stepsOf.values()) items.sort((a, b) => (b.step ?? 0) - (a.step ?? 0));
      const isLatest = (items: ModelInfo[], m: ModelInfo) => items.length > 1 && m === items[0] && m.step !== null;

      if (usable.length > QUICK_OVER) {
        const byId = new Map(usable.map((m) => [m.id, m]));
        const loadedModels = (pool?.models || []).map((p) => byId.get(p.id)).filter((m): m is ModelInfo => !!m);
        const recentModels = recent.map((id) => byId.get(id)).filter((m): m is ModelInfo => !!m && !loaded.has(m.id));
        // A shortcut lists the picked steps of each model together; its other steps unfold in place, to compare
        // steps without scrolling down to the model's folder. Each section unfolds independently.
        const shortcuts = (tag: string, picked: ModelInfo[]) => {
          const bySeries = new Map<string, ModelInfo[]>();
          for (const m of picked) bySeries.set(seriesOf(m), [...(bySeries.get(seriesOf(m)) || []), m]);
          for (const [series, mine] of bySeries) {
            const items = stepsOf.get(series) || mine;
            const key = `${tag}:${series}`;
            const unfold = unfolded.has(key);
            for (const m of unfold ? items : mine) add({ kind: "model", m, latest: isLatest(items, m) });
            if (items.length > mine.length) add({ kind: "fold", series: key, hidden: unfold ? 0 : items.length - mine.length });
          }
        };
        section = loadedModels.length ? t("model_section_loaded") : undefined;
        shortcuts("loaded", loadedModels);
        if (recentModels.length) section = t("model_section_recent");
        shortcuts("recent", recentModels);
        section = loadedModels.length || recentModels.length ? t("model_section_all") : undefined;
      }

      for (const [group, series] of folders) {
        for (const [key, items] of series) {
          const foldable = items.length > FOLD_OVER;
          // Folded: the newest step, plus whatever is loaded or currently selected.
          const keep = foldable && !unfolded.has(key) ? items.filter((m, i) => i === 0 || loaded.has(m.id) || m.id === value) : items;
          for (const m of keep) add({ kind: "model", m, latest: isLatest(items, m) }, group);
          if (foldable && keep.length < items.length) add({ kind: "fold", series: key, hidden: items.length - keep.length });
          else if (foldable) add({ kind: "fold", series: key, hidden: 0 });
        }
      }
    }
  }

  const place = () => box.current && setRect(box.current.getBoundingClientRect());
  const show = () => {
    if (open) return;
    place();
    setOpen(true);
  };
  const close = () => (setOpen(false), setQuery(null), setError(null), setUnfolded(new Set()));
  // On opening, put the keyboard cursor on the current choice (its first appearance, i.e. a shortcut if it has one).
  useEffect(() => {
    if (open) setActive(Math.max(0, opts.findIndex((o) => (o.kind === "model" ? o.m.id === value : o.kind === "empty" && !value))));
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (refocus === null) return;
    const i = opts.findIndex((o) => o.kind === "fold" && o.series === refocus);
    if (i >= 0) setActive(i);
    setRefocus(null);
  }, [refocus]); // eslint-disable-line react-hooks/exhaustive-deps
  const toggleFold = (series: string, collapse: boolean) => {
    setUnfolded((s) => {
      const n = new Set(s);
      if (collapse) n.delete(series);
      else n.add(series);
      return n;
    });
    // Expanding keeps the cursor where it is, now among the revealed steps; collapsing follows the row up.
    if (collapse) setRefocus(series);
  };
  // Like a native select: clicking the field (or the caret) again folds the list. While typing, clicks just move the caret.
  const toggle = () => (open ? query === null && !busy && close() : show());

  useEffect(() => {
    if (!open) return;
    const onScroll = (e: Event) => !list.current?.contains(e.target as Node) && place();
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", place);
    return () => (window.removeEventListener("scroll", onScroll, true), window.removeEventListener("resize", place));
  }, [open]);
  useEffect(() => {
    list.current?.querySelector('[data-active="true"]')?.scrollIntoView({ block: "nearest" });
  }, [active, open]);

  const usePath = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await post<{ models: string[] }>("/api/models/dirs", { path: text });
      await refreshModels();
      if (r.models[0]) pushRecent(r.models[0]), onChange(r.models[0]);
      close();
    } catch (e) {
      const key = e instanceof ApiError && e.code ? `add_err_${e.code}` : "";
      const msg = key ? t(key, { path: (e as ApiError).detail?.path || text }) : "";
      setError(msg && msg !== key ? msg : errorText(e));
      setTimeout(() => input.current?.focus());
    } finally {
      setBusy(false);
    }
  };
  const choose = (o: ComboOpt | undefined) => {
    if (!o || busy) return;
    if (o.kind === "path") return void usePath();
    if (o.kind === "fold") return toggleFold(o.series, !o.hidden);
    if (o.kind === "model") pushRecent(o.m.id);
    onChange(o.kind === "model" ? o.m.id : "");
    close();
    (document.activeElement as HTMLElement | null)?.blur();
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!open) return show();
      const step = e.key === "ArrowDown" ? 1 : -1;
      setActive((a) => Math.min(opts.length - 1, Math.max(0, a + step)));
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (open) choose(opts[active]);
      else show();
    } else if (e.key === "Escape" && open) {
      e.stopPropagation();
      close();
    }
  };

  const shown = query ?? (current ? `${loaded.has(current.id) ? "● " : ""}${current.name}` : value);
  const below = rect ? window.innerHeight - rect.bottom : 0;
  const up = !!rect && below < 220 && rect.top > below;

  return (
    <div className="combo" ref={box} onContextMenu={(e) => query === null && pathMenu.onContextMenu(e, current?.path)}>
      <input
        ref={input}
        className={className}
        role="combobox"
        aria-expanded={open}
        spellCheck={false}
        value={shown}
        title={current?.path || value || undefined}
        placeholder={!value && emptyLabel ? emptyLabel : t("model_combo_placeholder")}
        onFocus={(e) => (show(), e.target.select())}
        onMouseDown={(e) => (e.button === 0 ? toggle() : e.preventDefault()) /* right-click: copy-path menu, no focus / list */}
        onBlur={() => !busy && close()}
        onChange={(e) => (show(), setQuery(e.target.value), setActive(0), setError(null))}
        onKeyDown={onKey}
      />
      <button
        type="button"
        className={`combo-caret ${open ? "open" : ""}`}
        tabIndex={-1}
        aria-label={t("select_model")}
        onMouseDown={(e) => (e.preventDefault(), open ? !busy && close() : (input.current?.focus(), show()))}
      >
        {busy ? <Loader2 size={13} className="spin" /> : <ChevronDown size={14} />}
      </button>
      {open && rect && createPortal(
        <div
          ref={list}
          className="menu combo-list"
          role="listbox"
          onMouseDown={(e) => e.preventDefault()}
          style={{
            left: rect.left, width: Math.max(rect.width, 300),
            ...(up ? { bottom: window.innerHeight - rect.top + 4, maxHeight: Math.min(360, rect.top - 16) } : { top: rect.bottom + 4, maxHeight: Math.min(360, below - 16) }),
          }}
        >
          {opts.map((o, i) => {
            const props = { role: "option", "data-active": i === active, "aria-selected": i === active, className: "menu-item combo-item", onMouseEnter: () => setActive(i), onClick: () => choose(o) };
            let row: React.ReactNode;
            if (o.kind === "path") row = (
              <div {...props}>
                <span className="row" style={{ gap: 6 }}>{busy ? <Loader2 size={13} className="spin" /> : <FolderPlus size={13} />} {t("model_use_path")}</span>
                <span className="mono small ellipsis-start" title={text}><bdi>{text}</bdi></span>
                <span className="small faint">{t("model_use_path_hint")}</span>
              </div>
            );
            else if (o.kind === "empty") row = <div {...props}>{emptyLabel ?? t("select_model")}</div>;
            else if (o.kind === "fold") row = (
              <div {...props} className="menu-item combo-item combo-fold">
                <span className="row" style={{ gap: 4 }}>
                  {o.hidden ? <ChevronDown size={13} /> : <ChevronUp size={13} />}
                  {o.hidden ? t("model_more_steps", { n: o.hidden }) : t("model_fold_steps")}
                </span>
              </div>
            );
            else row = (
              <div {...props} className={`menu-item combo-item ${o.m.id === value ? "current" : ""}`} title={o.m.path} onContextMenu={(e) => pathMenu.onContextMenu(e, o.m.path)}>
                <span className="row" style={{ gap: 6, minWidth: 0 }}>
                  <span className="ellipsis">{loaded.has(o.m.id) ? "● " : ""}{o.m.name}</span>
                  {o.latest && <span className="combo-tag">{t("latest")}</span>}
                </span>
              </div>
            );
            return (
              <Fragment key={i}>
                {o.section && <div className="menu-label combo-section">{o.section}</div>}
                {o.group && <div className="menu-label ellipsis-start" title={o.group}><bdi>{o.group}</bdi></div>}
                {row}
              </Fragment>
            );
          })}
          {!opts.length && <div className="small muted" style={{ padding: "6px 8px", whiteSpace: "normal" }}>{t("model_no_match")}</div>}
          {error && <div className="small bad-text" style={{ padding: "4px 8px 6px", whiteSpace: "normal" }}>{error}</div>}
        </div>,
        document.body,
      )}
      {pathMenu.menu}
    </div>
  );
}

/** Speakers of a model: from the pool if loaded, else cached metadata (fetched on demand). */
export function useSpeakers(modelId: string): { count: number; names: Record<string, string> } | null {
  const { pool, models } = useStore();
  const [meta, setMeta] = useState<{ count: number; names: Record<string, string> } | null>(null);
  const loaded = pool?.models.find((m) => m.id === modelId);
  const info = models.find((m) => m.id === modelId);
  useEffect(() => {
    setMeta(null);
    if (!modelId || loaded) return;
    if (info?.meta?.ok) {
      setMeta({ count: info.meta.num_speakers || 1, names: info.meta.speakers || {} });
      return;
    }
    let cancel = false;
    post("/api/models/meta", { id: modelId })
      .then((m) => !cancel && m.ok && setMeta({ count: m.num_speakers || 1, names: m.speakers || {} }))
      .catch(() => undefined);
    return () => {
      cancel = true;
    };
  }, [modelId, !!loaded, info?.meta?.ok]); // eslint-disable-line react-hooks/exhaustive-deps
  if (loaded) return { count: loaded.num_speakers, names: loaded.speakers };
  return meta;
}

export function VoiceSelect({ modelId, value, onChange, allowRef = true, className = "select" }: { modelId: string; value: string; onChange: (v: string) => void; allowRef?: boolean; className?: string }) {
  const t = useT();
  const speakers = useSpeakers(modelId);
  const { voices } = useStore();
  const count = speakers?.count ?? 0;
  const many = count > 300;
  const options = useMemo(() => Array.from({ length: many ? 0 : count }, (_, i) => i), [count, many]);
  const named = Object.entries(speakers?.names || {});
  const isSpeaker = !value.startsWith("voice:") && value !== "ref";
  return (
    <div className="row" style={{ gap: 6 }}>
      <select className={className} value={many && isSpeaker && !speakers?.names[value] ? "__id" : value} onChange={(e) => onChange(e.target.value === "__id" ? "0" : e.target.value)}>
        <optgroup label={t("speakers")}>
          {many && <option value="__id">{t("speaker_id_input")}</option>}
          {many && named.map(([id, name]) => <option key={id} value={id}>{id} · {name}</option>)}
          {options.map((i) => (
            <option key={i} value={String(i)}>
              {i}
              {speakers?.names[String(i)] ? ` · ${speakers.names[String(i)]}` : ""}
            </option>
          ))}
          {!speakers && isSpeaker && <option value={value}>{value}</option>}
        </optgroup>
        {voices.length > 0 && (
          <optgroup label={t("voice_presets")}>
            {voices.map((v) => <option key={v.name} value={`voice:${v.name}`}>voice:{v.name}</option>)}
          </optgroup>
        )}
        {allowRef && <option value="ref">{t("reference_audio")}</option>}
      </select>
      {many && isSpeaker && !speakers?.names[value] && (
        <input className={className.replace("select", "input")} style={{ width: 90 }} value={value} onChange={(e) => onChange(e.target.value.replace(/\D/g, "") || "0")} />
      )}
    </div>
  );
}

export function LanguageSelect({ value, onChange, auto = true, className = "select" }: { value: string; onChange: (v: string) => void; auto?: boolean; className?: string }) {
  const t = useT();
  return (
    <select className={className} value={value} onChange={(e) => onChange(e.target.value)}>
      {auto && <option value="auto">{t("lang_auto")}</option>}
      {LANGUAGES.map((l) => <option key={l} value={l}>{t(`lang_${l}`)}</option>)}
    </select>
  );
}

/** Languages that auto detection must never pick. At least one language has to remain detectable. */
const DETECTABLE = [["zh", "chinese"], ["en", "english"], ["ja", "japanese"], ["ko", "korean"]] as const;
export function ExcludeLanguages({ value, onChange }: { value: string[]; onChange: (excluded: string[]) => void }) {
  const t = useT();
  const remaining = DETECTABLE.filter(([code]) => !value.includes(code)).length;
  return (
    <div className="field">
      <span className="label">{t("exclude_languages")}</span>
      <div className="row wrap" style={{ gap: "4px 14px" }}>
        {DETECTABLE.map(([code, name]) => {
          const excluded = value.includes(code);
          const blocked = !excluded && remaining === 1;
          return (
            <label key={code} className="check" title={blocked ? t("exclude_last") : undefined} style={blocked ? { cursor: "not-allowed" } : undefined}>
              <input type="checkbox" checked={excluded} disabled={blocked} onChange={() => onChange(excluded ? value.filter((x) => x !== code) : [...value, code])} />
              {t(`lang_${name}`)}
            </label>
          );
        })}
      </div>
    </div>
  );
}

export function ParamsPanel({ value, onChange, pauses = true }: { value: SynthParams; onChange: (p: SynthParams) => void; pauses?: boolean }) {
  const t = useT();
  const set = (k: keyof SynthParams) => (v: number) => onChange({ ...value, [k]: v });
  return (
    <div className="stack" style={{ gap: 10 }}>
      <Slider label={t("p_speed")} value={1 / value.length_scale} min={0.5} max={2} step={0.05} onChange={(v) => onChange({ ...value, length_scale: +(1 / v).toFixed(4) })} />
      <Slider label="noise_scale" value={value.noise_scale} min={0} max={1.5} step={0.01} onChange={set("noise_scale")} />
      <Slider label="noise_scale_w" value={value.noise_scale_w} min={0} max={1.5} step={0.01} onChange={set("noise_scale_w")} />
      <Slider label="sdp_ratio" value={value.sdp_ratio} min={0} max={1} step={0.01} onChange={set("sdp_ratio")} />
      {pauses && (
        <div className="grid-2">
          <Slider label={t("p_sentence_pause")} value={value.sentence_pause} min={0} max={2} step={0.05} onChange={set("sentence_pause")} />
          <Slider label={t("p_clause_pause")} value={value.clause_pause} min={0} max={1} step={0.05} onChange={set("clause_pause")} />
        </div>
      )}
    </div>
  );
}

/* ---------------- inference device ---------------- */
export type DeviceOption = { value: string; label: string };

/** cuda:N (with free memory and task hints) followed by cpu. */
export function useDeviceOptions(): DeviceOption[] {
  const { system, tasks } = useStore();
  const t = useT();
  const busy = new Set(tasks.filter((x) => x.status === "running").flatMap((x) => x.devices));
  return [
    ...(system?.gpus || []).map((g) => ({
      value: `cuda:${g.index}`,
      label: `cuda:${g.index} · ${t("gpu_free", { v: bytes(g.total - g.used) })}${busy.has(g.index) ? " · " + t("gpu_busy") : ""}`,
    })),
    { value: "cpu", label: "cpu" },
  ];
}

/** Inference device for a synthesis request: "" = automatic (keep where the model is loaded, else the freest GPU). */
export function DeviceSelect({ value, onChange, className = "select", emptyLabel, title }: {
  value: string; onChange: (v: string) => void; className?: string; emptyLabel?: string; title?: string;
}) {
  const t = useT();
  const options = useDeviceOptions();
  return (
    <select className={className} value={value} onChange={(e) => onChange(e.target.value)} title={title ?? t("device_auto_hint")}>
      <option value="">{emptyLabel ?? t("device_auto")}</option>
      {options.map((d) => <option key={d.value} value={d.value}>{d.label}</option>)}
      {value && !options.some((d) => d.value === value) && <option value={value}>{t("device_unavailable", { device: value })}</option>}
    </select>
  );
}

/* ---------------- GPU picker ---------------- */
export function GpuPicker({ value, onChange, single, lockedCount }: { value: number[]; onChange: (v: number[]) => void; single?: boolean; lockedCount?: number | null }) {
  const { system, pool, tasks } = useStore();
  const t = useT();
  const gpus = system?.gpus || [];
  const poolDevices = new Set(pool?.models.map((m) => m.device));
  const busy = new Set(tasks.filter((x) => x.status === "running").flatMap((x) => x.devices));
  if (!gpus.length) return <span className="chip">CPU</span>;
  return (
    <div className="row wrap" style={{ gap: 6 }}>
      {gpus.map((g) => {
        const on = value.includes(g.index);
        const used = g.used / g.total;
        return (
          <button
            key={g.index}
            type="button"
            className={`btn sm ${on ? "on" : ""}`}
            style={{ height: 34, flexDirection: "column", gap: 2, alignItems: "stretch", minWidth: 64 }}
            title={`${g.name} · ${bytes(g.used)} / ${bytes(g.total)}${poolDevices.has(`cuda:${g.index}`) ? " · " + t("gpu_has_models") : ""}${busy.has(g.index) ? " · " + t("gpu_busy") : ""}`}
            onClick={() => onChange(single ? (on ? [] : [g.index]) : on ? value.filter((x) => x !== g.index) : [...value, g.index].sort((a, b) => a - b))}
          >
            <span className="row" style={{ gap: 4, justifyContent: "center" }}>
              GPU {g.index}
              {poolDevices.has(`cuda:${g.index}`) && <span className="dot warn" />}
              {busy.has(g.index) && <span className="dot run" />}
            </span>
            <div className={`bar ${used > 0.85 ? "bad" : used > 0.6 ? "warn" : ""}`} style={{ height: 3 }}><i style={{ width: `${used * 100}%` }} /></div>
          </button>
        );
      })}
      {lockedCount ? <span className={`chip ${value.length === lockedCount ? "ok" : "bad"}`}>{t("gpu_count_locked", { n: lockedCount })}</span> : null}
    </div>
  );
}

/* ---------------- server path picker ---------------- */
export function PathPicker({
  title, onPick, onClose, start, files = false, dirs = true, onPickMany, accept, audioOnly = true,
}: {
  title: string; onPick?: (path: string) => void; onClose: () => void; start?: string; files?: boolean; dirs?: boolean;
  /** Ask the server to list only audio files; turn off (with `accept`) to pick other file types. */
  audioOnly?: boolean;
  /** Multi-select mode: files get checkboxes (kept across folders) and are returned together. */
  onPickMany?: (paths: string[]) => void; accept?: (name: string) => boolean;
}) {
  const t = useT();
  const [path, setPath] = useState(start || "");
  const [selected, setSelected] = useState<string[]>([]);
  const multi = !!onPickMany;
  const [data, setData] = useState<{ path: string; parent: string; entries: { name: string; path: string; dir: boolean }[] } | null>(null);
  const [typed, setTyped] = useState("");
  const { run } = useAction();
  // Enter on a typed file path picks that file (the server lists its folder and reports the file).
  const typedFile = useRef(false);
  useEffect(() => {
    run(async () => {
      const d = await api(`/api/files/browse?${q({ path, audio_only: audioOnly })}`);
      const file: string | null = d.file;
      if (file && typedFile.current && files && onPick && (!accept || accept(file.split(/[\\/]/).pop() || ""))) {
        onPick(file);
        onClose();
        return;
      }
      typedFile.current = false;
      setData(d);
      setTyped(file || d.path);
    });
  }, [path, audioOnly, run]); // eslint-disable-line react-hooks/exhaustive-deps
  const entries = data?.entries.filter((e) => e.dir || !accept || accept(e.name)) || [];
  const pickable = multi ? entries.filter((e) => !e.dir).map((e) => e.path) : [];
  const allOn = pickable.length > 0 && pickable.every((p) => selected.includes(p));
  const toggle = (p: string) => setSelected((s) => (s.includes(p) ? s.filter((x) => x !== p) : [...s, p]));
  const toggleAll = () => setSelected((s) => (allOn ? s.filter((x) => !pickable.includes(x)) : [...s, ...pickable.filter((p) => !s.includes(p))]));
  return (
    <Modal
      title={title}
      onClose={onClose}
      wide
      footer={
        <>
          {multi && selected.length > 0 && <span className="small muted grow">{t("selected_n", { n: selected.length })}</span>}
          <button className="btn" onClick={onClose}>{t("cancel")}</button>
          {multi && <button className="btn primary" disabled={!selected.length} onClick={() => { onPickMany!(selected); onClose(); }}>{t("add_selected", { n: selected.length })}</button>}
          {dirs && !multi && onPick && <button className="btn primary" disabled={!data} onClick={() => { onPick(typed || data!.path); onClose(); }}>{t("select_this_folder")}</button>}
        </>
      }
    >
      <div className="row" style={{ marginBottom: 8 }}>
        <button className="btn icon" onClick={() => data && setPath(data.parent)}><ArrowUp size={15} /></button>
        <input className="input mono" value={typed} onChange={(e) => setTyped(e.target.value)} onKeyDown={(e) => e.key === "Enter" && ((typedFile.current = true), setPath(typed.trim().replace(/^["']|["']$/g, "")))} />
      </div>
      {multi && pickable.length > 0 && (
        <label className="path-entry select-all">
          <input type="checkbox" checked={allOn} onChange={toggleAll} />
          <span className="small">{t("select_all_files", { n: pickable.length })}</span>
        </label>
      )}
      <div style={{ height: 380, overflow: "auto" }}>
        {entries.map((e) => {
          const on = multi && selected.includes(e.path);
          return (
            <div
              key={e.path}
              className={`path-entry ${e.dir ? "dir" : ""} ${on ? "selected" : ""}`}
              onClick={() => (e.dir ? setPath(e.path) : multi ? toggle(e.path) : files && onPick && (onPick(e.path), onClose()))}
              style={{ opacity: !e.dir && !files && !multi ? 0.5 : 1 }}
            >
              {multi && !e.dir && <input type="checkbox" checked={on} readOnly style={{ pointerEvents: "none" }} />}
              {e.dir ? <Folder size={15} className="muted" /> : <FileIcon size={15} className="faint" />}
              <span className="ellipsis">{e.name}</span>
            </div>
          );
        })}
      </div>
    </Modal>
  );
}

/* ---------------- task progress + log ---------------- */
export function taskTone(status: string) {
  return status === "done" ? "ok" : status === "failed" ? "bad" : status === "running" ? "run" : status === "queued" ? "warn" : "";
}

export function TaskStatus({ task }: { task: Task }) {
  const t = useT();
  return (
    <span className="row" style={{ gap: 6 }}>
      <span className={`dot ${taskTone(task.status)}`} />
      {t(`status_${task.status}`)}
    </span>
  );
}

/** Re-render every second while `on`, so elapsed / remaining time keep moving between progress events. */
export function useTick(on: boolean) {
  const [, setTick] = useState(0);
  useEffect(() => {
    if (!on) return;
    const id = setInterval(() => setTick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [on]);
}

/**
 * Seconds left for a running task, from the rate observed since the first progress event of the current stage
 * that this view saw (so model loading and earlier stages don't skew it). Null until the rate is measurable.
 */
export function useEta(task: Task, total: number | null | undefined): number | null {
  const p = task.progress || {};
  const done: number | undefined = p.completed;
  const anchor = useRef<{ stage: string; time: number; done: number } | null>(null);
  const now = Date.now() / 1000;
  if (!isActive(task) || typeof done !== "number") {
    anchor.current = null;
    return null;
  }
  const stage = p.stage ?? "";
  if (!anchor.current || anchor.current.stage !== stage || done < anchor.current.done) anchor.current = { stage, time: now, done };
  const a = anchor.current;
  if (!total || done <= a.done) return null;
  const rate = (done - a.done) / Math.max(1e-3, now - a.time);
  return Math.max(0, (total - done) / rate);
}

export function TaskProgress({ task }: { task: Task }) {
  const t = useT();
  const p = task.progress || {};
  const total = p.total ?? (task.kind === "train" ? task.meta?.max_steps : null);
  const active = isActive(task);
  useTick(active && !!task.started);
  const eta = useEta(task, total);
  const running = task.status === "running" && p.completed !== undefined && !!total;
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="row small">
        <TaskStatus task={task} />
        {p.stage && <span className="chip">{t(`stage_${p.stage}`)}</span>}
        {p.completed !== undefined && (
          <span className="mono muted">
            {p.completed}
            {total ? ` / ${total}` : ""}
            {p.clips !== undefined ? ` · ${p.clips} clips` : ""}
          </span>
        )}
        <span className="grow" />
        {task.started && <span className="muted small num">{t("task_elapsed", { t: hms((task.ended || Date.now() / 1000) - task.started) })}</span>}
        {active && running && <span className="small num">· {eta !== null ? t("task_eta", { t: hms(eta) }) : t("task_eta_pending")}</span>}
      </div>
      {active && <Progress value={p.completed} total={total} indeterminate={task.status === "queued"} tone={task.status === "queued" ? "warn" : ""} />}
      {task.error && <div className="small bad-text">{task.error}</div>}
    </div>
  );
}

const LOG_LINES = 4000;

/** Append streamed text like a terminal: "\r" rewinds the current line (tqdm redraws its bar in place). */
function appendTerminal(lines: string[], text: string) {
  for (const part of text.split(/(\r\n|\n|\r)/)) {
    if (part === "\n" || part === "\r\n") lines.push("");
    else if (part === "\r") lines[lines.length - 1] = "";
    else if (part) lines[lines.length - 1] += part;
  }
  if (lines.length > LOG_LINES) lines.splice(0, lines.length - LOG_LINES);
}

export function TaskLog({ taskId, height = 300 }: { taskId: string; height?: number }) {
  const box = useRef<HTMLPreElement>(null);
  const stick = useRef(true);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const lines = [""];
    let frame = 0;
    let retry: ReturnType<typeof setTimeout> | undefined;
    el.textContent = " ";
    // Written straight to the DOM at most once per frame (never while the tab is hidden), bypassing React.
    const render = () => {
      frame = 0;
      const sel = window.getSelection();
      if (sel && !sel.isCollapsed && sel.anchorNode && el.contains(sel.anchorNode)) {
        retry = setTimeout(schedule, 800); // don't wipe out text the user is selecting
        return;
      }
      el.textContent = lines.join("\n") || " ";
      if (stick.current) el.scrollTop = el.scrollHeight;
    };
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(render);
    };
    const source = new EventSource(`/api/tasks/${taskId}/stream`);
    source.addEventListener("log", (e) => {
      appendTerminal(lines, JSON.parse((e as MessageEvent).data));
      schedule();
    });
    source.addEventListener("end", () => source.close());
    return () => {
      source.close();
      cancelAnimationFrame(frame);
      clearTimeout(retry);
    };
  }, [taskId]);
  return (
    <pre
      ref={box}
      className="log"
      style={{ maxHeight: height, minHeight: Math.min(height, 120) }}
      onScroll={(e) => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 30;
      }}
    />
  );
}

export function TaskCard({ task, log = true, height }: { task: Task; log?: boolean; height?: number }) {
  const t = useT();
  const { run } = useAction();
  return (
    <div className="card stack">
      <div className="row">
        <span className="card-title" style={{ margin: 0 }}>{task.title}</span>
        <span className="faint small">{clock(task.created)}</span>
        <span className="grow" />
        {isActive(task) && (
          <button className="btn sm danger" onClick={() => run(() => post(`/api/tasks/${task.id}/cancel`))}>
            <Square size={12} /> {task.meta?.cancelling ? t("stopping") : t("stop")}
          </button>
        )}
      </div>
      <TaskProgress task={task} />
      {log && <TaskLog taskId={task.id} height={height} />}
    </div>
  );
}
