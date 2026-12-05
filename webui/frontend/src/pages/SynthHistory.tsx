import { useCallback, useEffect, useLayoutEffect, useMemo, useReducer, useRef, useState } from "react";
import { ChevronDown, ChevronUp, Copy, Download, Loader2, Lock, RotateCcw, Search, Star, Trash2, Type, Undo2 } from "lucide-react";
import { api, copyText, del } from "../lib/api";
import { ago, clock, secs } from "../lib/format";
import { useI18n } from "../lib/i18n";
import { useLocal } from "../lib/store";
import { audio, PlayButton, usePlaying, WavePlayer, type WaveHandle } from "../components/audio";
import { DEFAULT_PARAMS, type SynthParams } from "../components/controls";
import { useDialog, useToast } from "../components/ui";
import type { RefClip } from "./Synth";

export type HistoryEntry = {
  id: string; created: number; model: string; model_name: string; text: string; voice: string; voice_label?: string | null;
  language: string; exclude_languages: string[]; params: SynthParams; seed: number; refs: RefClip[]; duration: number;
  starred?: boolean;
};

const PAGE = 100;
const UNDO_MS = 6000;
export const entryAudio = (id: string, download = false) => `/api/history/${id}/audio${download ? "?download=true" : ""}`;
const byNewest = (a: HistoryEntry, b: HistoryEntry) => (a.id < b.id ? 1 : a.id > b.id ? -1 : 0);

/** History list state: paging, starring, and deletes that stay undoable for a few seconds before hitting the server. */
export function useSynthHistory() {
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const trash = useRef<HistoryEntry[]>([]);
  const [trashCount, setTrashCount] = useState(0);
  const trashTimer = useRef<number>(undefined);
  const latest = useRef(entries);
  latest.current = entries;

  const load = useCallback(async (offset = 0) => {
    const rows = await api<HistoryEntry[]>(`/api/history?limit=${PAGE}&offset=${offset}`);
    setEntries((h) => {
      if (!offset) return rows;
      const seen = new Set(h.map((e) => e.id));
      return [...h, ...rows.filter((e) => !seen.has(e.id))];
    });
    setHasMore(rows.length === PAGE);
  }, []);
  useEffect(() => void load().catch(() => undefined), [load]);

  const flushTrash = useCallback(() => {
    window.clearTimeout(trashTimer.current);
    const items = trash.current;
    trash.current = [];
    setTrashCount(0);
    // keepalive lets the request finish even if the page is being closed
    for (const e of items) void fetch(`/api/history/${e.id}`, { method: "DELETE", credentials: "same-origin", keepalive: true }).catch(() => undefined);
  }, []);
  useEffect(() => {
    window.addEventListener("pagehide", flushTrash);
    return () => {
      window.removeEventListener("pagehide", flushTrash);
      flushTrash();
    };
  }, [flushTrash]);

  const add = useCallback((e: HistoryEntry) => {
    setEntries((h) => [e, ...h.filter((x) => x.id !== e.id)]);
    setSelectedId(e.id);
  }, []);

  /** Remove now (undoable); `next` is the entry to select afterwards (defaults to its neighbour). */
  const remove = useCallback((e: HistoryEntry, next?: HistoryEntry | null) => {
    if (next === undefined) {
      const list = latest.current;
      const i = list.findIndex((x) => x.id === e.id);
      next = list[i + 1] ?? list[i - 1] ?? null;
    }
    if (audio.current === entryAudio(e.id)) audio.stop();
    trash.current = [...trash.current, e];
    setTrashCount(trash.current.length);
    setEntries((h) => h.filter((x) => x.id !== e.id));
    setSelectedId((s) => (s === e.id ? next?.id ?? null : s));
    window.clearTimeout(trashTimer.current);
    trashTimer.current = window.setTimeout(flushTrash, UNDO_MS);
  }, [flushTrash]);

  const undo = useCallback(() => {
    window.clearTimeout(trashTimer.current);
    const items = trash.current;
    if (!items.length) return;
    trash.current = [];
    setTrashCount(0);
    setEntries((h) => [...h, ...items].sort(byNewest));
    setSelectedId(items[items.length - 1].id);
  }, []);

  const star = useCallback(async (e: HistoryEntry) => {
    const starred = !e.starred;
    const apply = (v: boolean) => setEntries((h) => h.map((x) => (x.id === e.id ? { ...x, starred: v } : x)));
    apply(starred);
    try {
      await api(`/api/history/${e.id}`, { method: "PATCH", body: { starred } });
    } catch (err) {
      apply(!starred);
      throw err;
    }
  }, []);

  const clear = useCallback(async () => {
    flushTrash();
    await del("/api/history?keep_starred=true");
    await load();
  }, [flushTrash, load]);

  const loadMore = useCallback(() => load(entries.length + trash.current.length), [load, entries.length]);

  return { entries, hasMore, loadMore, selectedId, setSelectedId, add, remove, undo, trashCount, star, clear };
}

export type SynthHistory = ReturnType<typeof useSynthHistory>;

export function useVoiceLabel() {
  const { t } = useI18n();
  return (e: Pick<HistoryEntry, "voice" | "voice_label">) =>
    e.voice === "ref" ? t("reference_audio") : e.voice.startsWith("voice:") ? e.voice.slice(6) : e.voice_label ? `${e.voice_label} #${e.voice}` : `#${e.voice}`;
}

function useMinuteTick() {
  const [, tick] = useReducer((x: number) => x + 1, 0);
  useEffect(() => {
    const id = window.setInterval(tick, 30_000);
    return () => window.clearInterval(id);
  }, []);
}

const PARAM_LABELS: [keyof SynthParams, string][] = [
  ["length_scale", "p_speed"], ["noise_scale", "noise_scale"], ["noise_scale_w", "noise_scale_w"], ["sdp_ratio", "sdp_ratio"],
  ["sentence_pause", "p_sentence_pause"], ["clause_pause", "p_clause_pause"],
];

/* ---------------- selected entry ---------------- */
export function ResultCard({
  entry, handle, autoplay, seedKept, onRefill, onUseText, onKeepSeed, history,
}: {
  entry: HistoryEntry; handle: React.MutableRefObject<WaveHandle | null>; autoplay: boolean; seedKept: boolean;
  onRefill: (e: HistoryEntry, lockSeed?: boolean) => void; onUseText: (e: HistoryEntry) => void; onKeepSeed: (seed: number) => void;
  history: SynthHistory;
}) {
  const { t, lang } = useI18n();
  const toast = useToast();
  const voiceLabel = useVoiceLabel();
  useMinuteTick();
  const changed = PARAM_LABELS.filter(([k]) => entry.params?.[k] !== undefined && Math.abs(entry.params[k] - DEFAULT_PARAMS[k]) > 1e-6);
  const fmt = (k: keyof SynthParams) => (k === "length_scale" ? `${(1 / entry.params[k]).toFixed(2)}×` : entry.params[k].toFixed(2));
  return (
    <div className="card result-card">
      <WavePlayer key={entry.id} url={entryAudio(entry.id)} height={56} handle={handle} autoplay={autoplay} downloadUrl={entryAudio(entry.id, true)} />
      <ResultText text={entry.text} />
      <div className="row small muted wrap" style={{ gap: 6 }}>
        <span className="chip">{voiceLabel(entry)}</span>
        <span className="chip" title={entry.model}>{entry.model_name}</span>
        <span className="chip">{t(`lang_${entry.language}`)}</span>
        {changed.map(([k, label]) => (
          <span key={k} className="chip accent" title={t("parameters")}>{t(label)} {fmt(k)}</span>
        ))}
        <span className="grow" />
        <span className="num">{secs(entry.duration, 2)}</span>
        <span title={clock(entry.created)}>{ago(entry.created, lang)}</span>
      </div>
      <div className="row wrap" style={{ gap: 6 }}>
        <button className="btn sm" onClick={() => onRefill(entry)} title={t("refill")}><RotateCcw size={13} /> {t("refill")}</button>
        <button className="btn sm" onClick={() => onUseText(entry)}><Type size={13} /> {t("use_text")}</button>
        <span className="mono small muted" style={{ marginLeft: 4 }}>{t("seed_value", { seed: entry.seed })}</span>
        {seedKept ? (
          <span className="chip accent"><Lock size={11} /> {t("seed_kept")}</span>
        ) : (
          <button className="btn ghost sm" onClick={() => onKeepSeed(entry.seed)} title={t("seed_keep_hint")}><Lock size={12} /> {t("seed_keep")}</button>
        )}
        <span className="grow" />
        <button className={`btn ghost icon sm star-btn ${entry.starred ? "starred" : ""}`} title={entry.starred ? t("unstar") : t("star")} aria-pressed={!!entry.starred} onClick={() => history.star(entry).catch(() => toast(t("action_failed"), "error"))}>
          <Star size={14} />
        </button>
        <button className="btn ghost icon sm" title={t("copy_text")} onClick={() => copyText(entry.text).then(() => toast(t("copied"), "ok"))}><Copy size={13} /></button>
        <a className="btn ghost icon sm" title={t("download")} href={entryAudio(entry.id, true)}><Download size={13} /></a>
        <button className="btn ghost icon sm danger" title={t("delete")} onClick={() => history.remove(entry)}><Trash2 size={13} /></button>
      </div>
    </div>
  );
}

const COLLAPSED_LINES = 5;

/** Full text by default; long texts can be folded to a few lines. The choice is remembered. */
function ResultText({ text }: { text: string }) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useLocal("synth-result-expanded", true);
  const box = useRef<HTMLDivElement>(null);
  const [long, setLong] = useState(false);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => {
      const line = parseFloat(getComputedStyle(el).lineHeight) || 20;
      setLong(el.scrollHeight > line * COLLAPSED_LINES + 2);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [text]);
  const folded = long && !expanded;
  return (
    <div>
      <div ref={box} className={`result-text ${folded ? "folded" : ""}`} style={{ ["--lines" as string]: COLLAPSED_LINES }}>{text}</div>
      {long && (
        <button className="btn ghost sm result-toggle" onClick={() => setExpanded(!expanded)}>
          {expanded ? <><ChevronUp size={13} /> {t("collapse")}</> : <><ChevronDown size={13} /> {t("expand_text")}</>}
        </button>
      )}
    </div>
  );
}

/* ---------------- list ---------------- */
export function HistoryPanel({
  history, pendingText, onRefill,
}: {
  history: SynthHistory; pendingText: string | null; onRefill: (e: HistoryEntry, lockSeed?: boolean) => void;
}) {
  const { t, lang } = useI18n();
  const toast = useToast();
  const dialog = useDialog();
  const voiceLabel = useVoiceLabel();
  const playing = usePlaying();
  const [query, setQuery] = useState("");
  const [starredOnly, setStarredOnly] = useState(false);
  const list = useRef<HTMLDivElement>(null);
  useMinuteTick();

  const { entries, selectedId, setSelectedId } = history;
  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return entries.filter((e) => {
      if (starredOnly && !e.starred) return false;
      if (!q) return true;
      return [e.text, e.model_name, voiceLabel(e), String(e.seed)].some((s) => s?.toLowerCase().includes(q));
    });
  }, [entries, query, starredOnly]); // eslint-disable-line react-hooks/exhaustive-deps
  const index = visible.findIndex((e) => e.id === selectedId);
  const selected = index >= 0 ? visible[index] : null;

  useEffect(() => {
    if (!selectedId) return;
    list.current?.querySelector(`[data-id="${CSS.escape(selectedId)}"]`)?.scrollIntoView({ block: "nearest" });
  }, [selectedId]);

  const star = (e: HistoryEntry) => history.star(e).catch(() => toast(t("action_failed"), "error"));
  const remove = (e: HistoryEntry) => {
    const i = visible.findIndex((x) => x.id === e.id);
    history.remove(e, visible[i + 1] ?? visible[i - 1] ?? null);
    list.current?.focus();
  };

  const onKey = (ev: React.KeyboardEvent) => {
    if (ev.target !== list.current) return; // buttons inside rows keep their own keys
    const move = (d: number) => {
      ev.preventDefault();
      const next = visible[index < 0 ? (d > 0 ? 0 : visible.length - 1) : Math.min(visible.length - 1, Math.max(0, index + d))];
      if (next) setSelectedId(next.id);
    };
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
      ev.preventDefault();
      history.undo();
      return;
    }
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (ev.key === "ArrowDown" || ev.key === "j") move(1);
    else if (ev.key === "ArrowUp" || ev.key === "k") move(-1);
    else if (ev.key === "Home") move(-Infinity);
    else if (ev.key === "End") move(Infinity);
    else if (!selected) return;
    else if (ev.key === "Enter") {
      ev.preventDefault();
      onRefill(selected, ev.shiftKey);
    } else if (ev.key === "s" || ev.key === "S") star(selected);
    else if (ev.key === "Delete" || ev.key === "Backspace") {
      ev.preventDefault();
      remove(selected);
    }
  };

  const clearAll = async () => {
    if (await dialog.confirm({ title: t("clear_history"), body: t("clear_history_body"), ok: t("clear_history_ok"), danger: true })) {
      history.clear().catch(() => toast(t("action_failed"), "error"));
    }
  };

  return (
    <div className="card flush history-card">
      <div className="history-head">
        <span className="card-title" style={{ margin: 0 }}>{t("history")}</span>
        <span className="faint small num">{t("history_count", { n: visible.length })}</span>
        <span className="grow" />
        <div className="search-box">
          <Search size={13} />
          <input
            className="input sm"
            value={query}
            placeholder={t("history_search")}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") setQuery("");
              if (e.key === "ArrowDown" || e.key === "Enter") {
                e.preventDefault();
                if (!selected && visible[0]) setSelectedId(visible[0].id);
                list.current?.focus();
              }
            }}
          />
        </div>
        <button className={`btn sm icon star-btn ${starredOnly ? "on starred" : ""}`} aria-pressed={starredOnly} title={t("history_starred_only")} onClick={() => setStarredOnly(!starredOnly)}>
          <Star size={13} />
        </button>
        {entries.length > 0 && (
          <button className="btn sm ghost icon danger" title={t("clear_history")} onClick={clearAll}><Trash2 size={13} /></button>
        )}
      </div>

      {history.trashCount > 0 && (
        <div className="history-undo">
          <span className="grow">{t("history_deleted", { n: history.trashCount })}</span>
          <button className="btn sm" onClick={history.undo}><Undo2 size={13} /> {t("undo")}</button>
        </div>
      )}

      <div ref={list} className="history-list" tabIndex={0} onKeyDown={onKey} aria-label={t("history")} role="listbox" aria-activedescendant={selectedId ? `h-${selectedId}` : undefined}>
        {pendingText !== null && (
          <div className="history-item pending">
            <span className="btn icon sm" aria-hidden><Loader2 size={14} className="spin" /></span>
            <div style={{ minWidth: 0 }}>
              <div className="h-text">{pendingText}</div>
              <div className="small faint">{t("history_pending")}</div>
            </div>
            <span />
          </div>
        )}
        {visible.length === 0 && pendingText === null && (
          <div className="empty" style={{ padding: 28 }}>{entries.length ? t("history_no_match") : t("history_empty")}</div>
        )}
        {visible.map((e) => {
          const url = entryAudio(e.id);
          return (
            <div
              key={e.id}
              id={`h-${e.id}`}
              data-id={e.id}
              role="option"
              aria-selected={e.id === selectedId}
              className={`history-item ${e.id === selectedId ? "selected" : ""} ${playing === url ? "playing" : ""}`}
              onClick={() => {
                setSelectedId(e.id);
                list.current?.focus({ preventScroll: true });
              }}
              onDoubleClick={() => onRefill(e)}
            >
              <PlayButton url={url} />
              <div style={{ minWidth: 0 }}>
                <div className="h-text" title={e.text}>{e.text}</div>
                <div className="h-meta small faint">
                  <span className="h-voice">{voiceLabel(e)}</span>
                  <span className="ellipsis">{e.model_name}</span>
                  <span className="mono">#{e.seed}</span>
                  <span className="num">{secs(e.duration)}</span>
                  <span title={clock(e.created)}>{ago(e.created, lang)}</span>
                </div>
              </div>
              <div className="actions">
                <button className="btn ghost icon sm" title={`${t("refill")} (Enter)`} onClick={(ev) => { ev.stopPropagation(); onRefill(e); }}><RotateCcw size={13} /></button>
                <button className="btn ghost icon sm" title={`${t("lock_seed")} (Shift+Enter)`} onClick={(ev) => { ev.stopPropagation(); onRefill(e, true); }}><Lock size={13} /></button>
                <button className="btn ghost icon sm danger" title={`${t("delete")} (Del)`} onClick={(ev) => { ev.stopPropagation(); remove(e); }}><Trash2 size={13} /></button>
                <button className={`btn ghost icon sm star-btn ${e.starred ? "starred" : ""}`} title={`${e.starred ? t("unstar") : t("star")} (S)`} aria-pressed={!!e.starred} onClick={(ev) => { ev.stopPropagation(); star(e); }}>
                  <Star size={13} />
                </button>
              </div>
            </div>
          );
        })}
        {history.hasMore && !starredOnly && !query && (
          <div style={{ padding: 10, textAlign: "center" }}>
            <button className="btn sm ghost" onClick={() => history.loadMore().catch(() => toast(t("action_failed"), "error"))}>{t("history_load_more")}</button>
          </div>
        )}
      </div>

      <div className="history-foot small faint">
        <span className="grow">{t("history_keys")}</span>
      </div>
    </div>
  );
}
