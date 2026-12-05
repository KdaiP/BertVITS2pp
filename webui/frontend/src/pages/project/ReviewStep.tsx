import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useBlocker, useSearchParams } from "react-router-dom";
import {
  AlertTriangle, ArrowRight, Check, Pause, Play, Redo2, RotateCcw, Save, Search, Trash2, Undo2,
} from "lucide-react";
import { ApiError, api, pathAudioUrl, put } from "../../lib/api";
import { secs } from "../../lib/format";
import { useT } from "../../lib/i18n";
import { Waveform, type WaveHandle } from "../../components/audio";
import { LANGUAGES } from "../../components/controls";
import { NumberInput, Switch, errorText, useDialog, useToast } from "../../components/ui";
import type { ProjectInfo } from "../Project";

type Row = { audio_path: string; text: string; language: string; speaker_id: number; duration: number | null; discarded: boolean; _i: number };
type Rules = { min_duration: number; max_duration: number; min_train_duration: number; letters: string; languages: string[] };
type Filters = { speaker: string; status: "all" | "kept" | "discarded" | "warn"; min: number | null; max: number | null; search: string };

const ROW_H = 40;
// checkbox · # · play · text · language · speaker · duration · warnings · keep
const GRID = "22px 44px 28px minmax(0, 1fr) 84px 64px 50px 44px 36px";
const AUTOSAVE_MS = 1500;
const HISTORY_LIMIT = 200;
const NO_FILTERS: Filters = { speaker: "", status: "all", min: null, max: null, search: "" };

/** Filters and a row to focus, passed in the URL by links from other steps (e.g. statistics). */
function linkedState(params: URLSearchParams): { filters: Filters; focus: string | null } {
  const num = (key: string) => {
    const v = params.get(key);
    return v !== null && v !== "" && isFinite(Number(v)) ? Number(v) : null;
  };
  const status = params.get("status");
  return {
    filters: {
      speaker: params.get("speaker") ?? "",
      status: status === "kept" || status === "discarded" || status === "warn" ? status : "all",
      min: num("min"), max: num("max"), search: params.get("search") ?? "",
    },
    focus: params.get("focus"),
  };
}

const regexCache = new Map<string, RegExp>();
const compiled = (source: string) => {
  let re = regexCache.get(source);
  if (!re) regexCache.set(source, (re = new RegExp(source)));
  return re;
};
const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export function rowWarnings(r: Row, rules: Rules): string[] {
  const w: string[] = [];
  if (!r.text.trim()) w.push("empty");
  if (r.duration === null || r.duration === undefined) w.push("unreadable");
  else {
    if (r.duration <= rules.min_train_duration) w.push("too_short_train");
    if (r.duration < rules.min_duration || r.duration > rules.max_duration) w.push("duration_range");
  }
  if (r.language !== "english" && compiled(rules.letters).test(r.text)) w.push("letters");
  return w;
}

/**
 * Per-row warnings plus the counts shown in the toolbar, updated incrementally: an edit replaces only the touched
 * row objects, so comparing identities finds them without re-checking every row (50k rows: regex per row).
 */
type Derived = { rows: Row[]; rules: Rules; warn: string[][]; kept: number; warned: number; speakers: Map<number, number>; speakerIds: number[] };

function derive(rows: Row[], rules: Rules, prev: Derived | null): Derived {
  if (!prev || prev.rules !== rules || prev.rows.length !== rows.length) {
    const warn: string[][] = new Array(rows.length);
    const speakers = new Map<number, number>();
    let kept = 0;
    let warned = 0;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      const w = (warn[i] = rowWarnings(r, rules));
      if (w.length) warned++;
      if (!r.discarded) kept++;
      speakers.set(r.speaker_id, (speakers.get(r.speaker_id) ?? 0) + 1);
    }
    return { rows, rules, warn, kept, warned, speakers, speakerIds: [...speakers.keys()].sort((a, b) => a - b) };
  }
  if (prev.rows === rows) return prev;
  const { warn, speakers } = prev;
  let { kept, warned } = prev;
  let idsChanged = false;
  const count = (id: number, delta: number) => {
    const n = (speakers.get(id) ?? 0) + delta;
    if (n > 0) speakers.set(id, n);
    else speakers.delete(id);
    if (n === 0 || (n === 1 && delta > 0)) idsChanged = true;
  };
  for (let i = 0; i < rows.length; i++) {
    const old = prev.rows[i];
    const r = rows[i];
    if (old === r) continue;
    if (warn[i].length) warned--;
    const w = (warn[i] = rowWarnings(r, rules));
    if (w.length) warned++;
    kept += (r.discarded ? 0 : 1) - (old.discarded ? 0 : 1);
    if (old.speaker_id !== r.speaker_id) {
      count(old.speaker_id, -1);
      count(r.speaker_id, 1);
    }
  }
  const speakerIds = idsChanged ? [...speakers.keys()].sort((a, b) => a - b) : prev.speakerIds;
  return { rows, rules, warn, kept, warned, speakers, speakerIds };
}

function highlight(text: string, query: string): ReactNode {
  if (!query) return text;
  const parts = text.split(new RegExp(`(${escapeRe(query)})`, "gi"));
  if (parts.length === 1) return text;
  return parts.map((p, i) => (i % 2 ? <mark key={i}>{p}</mark> : <Fragment key={i}>{p}</Fragment>));
}

/** Character offset within `el`'s text at a click position (null if the browser cannot tell). */
function textOffsetAt(el: HTMLElement, x: number, y: number): number | null {
  const doc = document as Document & {
    caretPositionFromPoint?: (x: number, y: number) => { offsetNode: Node; offset: number } | null;
    caretRangeFromPoint?: (x: number, y: number) => Range | null;
  };
  let node: Node | null = null;
  let offset = 0;
  const pos = doc.caretPositionFromPoint?.(x, y);
  if (pos) [node, offset] = [pos.offsetNode, pos.offset];
  else {
    const range = doc.caretRangeFromPoint?.(x, y);
    if (range) [node, offset] = [range.startContainer, range.startOffset];
  }
  if (!node || !el.contains(node)) return null;
  // Text before the caret, across <mark> search highlights.
  const before = document.createRange();
  before.setStart(el, 0);
  before.setEnd(node, offset);
  return before.toString().length;
}

const isTyping = (el: EventTarget | null) => {
  const tag = (el as HTMLElement | null)?.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || !!(el as HTMLElement | null)?.isContentEditable;
};

function readPos(name: string): string | null {
  try {
    return localStorage.getItem(`bv2-review-pos:${name}`);
  } catch {
    return null;
  }
}
function writePos(name: string, path: string) {
  try {
    localStorage.setItem(`bv2-review-pos:${name}`, path);
  } catch {
    /* storage unavailable */
  }
}

export default function ReviewStep({ info, next, onSaved }: { info: ProjectInfo; next: () => void; onSaved: (kept: number) => void }) {
  const t = useT();
  const toast = useToast();
  const dialog = useDialog();
  const base = `/api/projects/${encodeURIComponent(info.name)}`;

  const [rows, setRows] = useState<Row[] | null>(null);
  // Bumped on every (re)load: the filtered row list must be rebuilt for a new set of rows.
  const [loadCount, setLoadCount] = useState(0);
  const [rules, setRules] = useState<Rules | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [stale, setStale] = useState(false);
  const [speakers, setSpeakers] = useState<Record<string, string>>({});
  const [params, setParams] = useSearchParams();
  const linked = useRef(linkedState(params));
  const [filters, setFilters] = useState<Filters>(linked.current.filters);
  // Rows edited since the filters last changed stay visible, so fixing a row never makes it jump away.
  const [pinned, setPinned] = useState<Set<number>>(new Set());
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [curId, setCurId] = useState<number | null>(null);
  const [replace, setReplace] = useState("");
  const [autoplay, setAutoplay] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [showKeys, setShowKeys] = useState(false);
  // Row whose text is being edited in place in the list (single click on the text).
  const [editingId, setEditingId] = useState<number | null>(null);
  // Caret position for the inline editor about to open (null: end of the text).
  const editCaret = useRef<number | null>(null);

  // Save state: every edit bumps `version`; the page is dirty until that version is written.
  const [version, setVersion] = useState(0);
  const [savedVersion, setSavedVersion] = useState(0);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<{ version: number; text: string } | null>(null);
  const dirty = version !== savedVersion;
  const versionRef = useRef(0);
  // Mirrors of the save state that are current within the same tick (the navigation blocker reads them).
  const savedRef = useRef(0);
  const markSaved = (v: number) => {
    savedRef.current = v;
    setSavedVersion(v);
  };
  const bump = () => {
    versionRef.current += 1;
    setVersion(versionRef.current);
    return versionRef.current;
  };

  const rowsRef = useRef<Row[] | null>(null);
  rowsRef.current = rows;
  // Saving sends only the rows edited since the last save, as a patch to the server's file version `revision`.
  // A full copy is written instead when there is no such version yet (rows loaded from labels.jsonl) or the
  // file changed on the server in the meantime.
  const revision = useRef<string | null>(null);
  const edited = useRef<Set<number>>(new Set());
  const history = useRef<{ past: Row[][]; future: Row[][]; key: string | null }>({ past: [], future: [], key: null });
  const [historySize, setHistorySize] = useState({ past: 0, future: 0 });
  const wave = useRef<WaveHandle | null>(null);
  const textRef = useRef<HTMLTextAreaElement>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const pendingPlay = useRef<number | null>(null);
  const pendingScroll = useRef(false);
  const anchor = useRef<number | null>(null);

  const load = useCallback(
    async (source = "auto") => {
      setLoadError(null);
      try {
        const data = await api(`${base}/review?source=${source}`);
        const list: Row[] = data.rows.map((r: any, i: number) => ({ ...r, text: r.text ?? "", discarded: !!r.discarded, _i: i }));
        setRows(list);
        setLoadCount((n) => n + 1);
        revision.current = data.origin === "review" ? data.revision ?? null : null;
        edited.current = new Set();
        setRules(data.rules);
        setStale(data.stale);
        setSpeakers(data.speakers);
        setPinned(new Set());
        setSelected(new Set());
        history.current = { past: [], future: [], key: null };
        setHistorySize({ past: 0, future: 0 });
        const last = linked.current.focus ?? readPos(info.name);
        linked.current.focus = null;
        setCurId(list.find((r) => r.audio_path === last)?._i ?? list[0]?._i ?? null);
        pendingScroll.current = true;
        // Reloading from labels.jsonl replaces the review progress, so it must be written back.
        const v = bump();
        markSaved(source === "labels" ? v - 1 : v);
      } catch (e) {
        setLoadError(errorText(e));
      }
    },
    [base, info.name],
  );
  useEffect(() => void load(), [load]);
  // The linked state is consumed once; drop it from the URL so a reload starts clean.
  useEffect(() => {
    if ([...params.keys()].length) setParams({}, { replace: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const derivedRef = useRef<Derived | null>(null);
  const derived = useMemo(() => {
    if (!rows || !rules) return null;
    return (derivedRef.current = derive(rows, rules, derivedRef.current));
  }, [rows, rules]);
  const warnOf = (i: number): string[] => derived?.warn[i] ?? [];

  const rowSpeakerIds = derived?.speakerIds;
  const speakerIds = useMemo(() => {
    const ids = new Set<number>(Object.keys(speakers).map(Number));
    rowSpeakerIds?.forEach((id) => ids.add(id));
    return [...ids].sort((a, b) => a - b);
  }, [rowSpeakerIds, speakers]);

  // Which rows pass the filters. Every edit pins the rows it touches (pinned rows always pass), so edits never
  // change the outcome for the other rows: the list is recomputed only when filters, pins or the loaded rows change.
  const visibleIds = useMemo(() => {
    if (!rows || !derived) return [];
    const f = filters;
    const q = f.search.toLowerCase();
    const speaker = f.speaker === "" ? null : Number(f.speaker);
    const ids: number[] = [];
    for (const r of rows) {
      if (!pinned.has(r._i)) {
        if (speaker !== null && r.speaker_id !== speaker) continue;
        if (f.status === "kept" && r.discarded) continue;
        if (f.status === "discarded" && !r.discarded) continue;
        if (f.status === "warn" && !derived.warn[r._i].length) continue;
        if (f.min !== null && (r.duration ?? 0) < f.min) continue;
        if (f.max !== null && (r.duration ?? 0) > f.max) continue;
        if (q && !r.text.toLowerCase().includes(q) && !r.audio_path.toLowerCase().includes(q)) continue;
      }
      ids.push(r._i);
    }
    return ids;
  }, [filters, pinned, rules, rows?.length, loadCount]); // eslint-disable-line react-hooks/exhaustive-deps
  const visible = useMemo(() => (rows ? visibleIds.map((i) => rows[i]) : []), [visibleIds, rows]);

  const indexOf = useMemo(() => new Map(visibleIds.map((id, i) => [id, i])), [visibleIds]);
  const curIndex = curId !== null && indexOf.has(curId) ? indexOf.get(curId)! : 0;
  const cur: Row | undefined = visible[curIndex];

  const virtual = useVirtualizer({ count: visible.length, getScrollElement: () => scroller.current, estimateSize: () => ROW_H, overscan: 8 });

  /* ---------------- editing + undo ---------------- */
  const commit = (ids: number[], change: (r: Row) => Row, key: string | null = null) => {
    const prev = rowsRef.current;
    if (!prev || !ids.length) return;
    const set = new Set(ids);
    const h = history.current;
    // Consecutive keystrokes in the same row's text collapse into one undo step.
    if (key === null || key !== h.key) {
      h.past.push(prev);
      if (h.past.length > HISTORY_LIMIT) h.past.shift();
    }
    h.key = key;
    h.future = [];
    const nextRows = prev.slice(); // rows[i]._i === i
    set.forEach((i) => {
      nextRows[i] = change(prev[i]);
      edited.current.add(i);
    });
    rowsRef.current = nextRows;
    setRows(nextRows);
    // Same Set when nothing new is pinned (typing in a row), so the filtered list is not rebuilt per keystroke.
    setPinned((p) => {
      if (ids.every((i) => p.has(i))) return p;
      const n = new Set(p);
      ids.forEach((i) => n.add(i));
      return n;
    });
    setHistorySize({ past: h.past.length, future: 0 });
    bump();
  };
  const edit = (id: number, patch: Partial<Row>, key: string | null = null) => commit([id], (r) => ({ ...r, ...patch }), key);

  const travel = (dir: "undo" | "redo") => {
    const h = history.current;
    const now = rowsRef.current;
    const target = dir === "undo" ? h.past.pop() : h.future.pop();
    if (!target || !now) return;
    (dir === "undo" ? h.future : h.past).push(now);
    h.key = null;
    // Keep every row that the undo/redo touches visible.
    const changed = target.filter((r, i) => now[i] !== r).map((r) => r._i);
    changed.forEach((i) => edited.current.add(i));
    rowsRef.current = target;
    setRows(target);
    setPinned((p) => new Set([...p, ...changed]));
    setHistorySize({ past: h.past.length, future: h.future.length });
    bump();
    toast(t(dir === "undo" ? "review_undone" : "review_redone", { n: changed.length }));
  };

  /* ---------------- navigation + playback ---------------- */
  const go = (index: number, play = autoplay) => {
    if (!visible.length) return;
    const n = Math.max(0, Math.min(visible.length - 1, index));
    const r = visible[n];
    history.current.key = null;
    if (r._i === cur?._i) {
      if (play) wave.current?.play();
    } else {
      pendingPlay.current = play ? r._i : null;
      setCurId(r._i);
    }
    virtual.scrollToIndex(n, { align: "auto" });
  };

  // Start playback once the detail waveform for the new row has mounted (child effects run first).
  useEffect(() => {
    if (cur && pendingPlay.current === cur._i) {
      pendingPlay.current = null;
      wave.current?.play();
    }
  });

  useEffect(() => {
    if (cur) writePos(info.name, cur.audio_path);
  }, [cur?.audio_path, info.name]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (pendingScroll.current && visible.length && scroller.current) {
      pendingScroll.current = false;
      virtual.scrollToIndex(curIndex, { align: "center" });
    }
  });

  /* ---------------- saving ---------------- */
  const inflight = useRef<Promise<boolean> | null>(null);
  const lastError = useRef("");
  /** Write `snapshot`: a patch of the edited rows when the server still has our version, else the full copy. */
  const write = async (b: string, snapshot: Row[], ids: number[]): Promise<{ kept: number; revision: string | null }> => {
    if (revision.current !== null) {
      try {
        const changes = ids.map((index) => ({ index, row: snapshot[index] }));
        return await api(`${b}/review`, { method: "PATCH", body: { revision: revision.current, changes } });
      } catch (e) {
        if (!(e instanceof ApiError && e.status === 409)) throw e;
        // Someone else wrote the file (e.g. discarding from the statistics page): fall back to a full save.
      }
    }
    return put(`${b}/review`, { rows: snapshot });
  };
  /** Write the current rows. A save already running is awaited first, so callers always get a real outcome. */
  const save = async (manual: boolean): Promise<boolean> => {
    while (inflight.current) await inflight.current;
    const snapshot = rowsRef.current;
    if (!snapshot) return false;
    const v = versionRef.current;
    // Edits made while this save runs go into a new set; on failure these ids are put back.
    const ids = [...edited.current];
    edited.current = new Set();
    const attempt = (async () => {
      setSaving(true);
      try {
        const res = await write(base, snapshot, ids);
        revision.current = res.revision;
        markSaved(v);
        setSaveError(null);
        onSaved(res.kept);
        if (manual) toast(t("saved"), "ok");
        return true;
      } catch (e) {
        ids.forEach((i) => edited.current.add(i));
        lastError.current = errorText(e);
        setSaveError({ version: v, text: lastError.current });
        if (manual) toast(lastError.current, "error");
        return false;
      } finally {
        setSaving(false);
      }
    })();
    inflight.current = attempt;
    try {
      return await attempt;
    } finally {
      if (inflight.current === attempt) inflight.current = null;
    }
  };

  // Autosave shortly after the last edit (a failed attempt is retried after the next edit or manually).
  useEffect(() => {
    if (!dirty || saving || saveError?.version === version) return;
    const id = setTimeout(() => void save(false), AUTOSAVE_MS);
    return () => clearTimeout(id);
  }, [dirty, saving, saveError, version]); // eslint-disable-line react-hooks/exhaustive-deps

  // Leaving the page (sidebar, step tabs, back) with unsaved edits: hold the navigation, save, and only then go.
  // If the save fails the user decides whether to stay (edits kept) or leave and drop them.
  const discardOnLeave = useRef(false);
  const blocker = useBlocker(
    useCallback(
      ({ currentLocation, nextLocation }: { currentLocation: { pathname: string }; nextLocation: { pathname: string } }) =>
        !discardOnLeave.current && versionRef.current !== savedRef.current && currentLocation.pathname !== nextLocation.pathname,
      [],
    ),
  );
  useEffect(() => {
    if (blocker.state !== "blocked") return;
    let alive = true;
    void (async () => {
      let ok = await save(false);
      while (ok && alive && versionRef.current !== savedRef.current) ok = await save(false); // edited while saving
      if (!alive) return;
      if (ok) return blocker.proceed();
      const leave = await dialog.confirm({
        title: t("review_leave_failed_q"),
        body: t("review_leave_failed_body", { error: lastError.current || "—" }),
        ok: t("review_leave_discard"),
        danger: true,
      });
      if (!alive) return;
      if (leave) {
        discardOnLeave.current = true;
        blocker.proceed();
      } else blocker.reset();
    })();
    return () => {
      alive = false;
    };
  }, [blocker.state]); // eslint-disable-line react-hooks/exhaustive-deps

  // Last resort if the page unmounts some other way with unsaved edits: write them, and report a failure.
  const latest = useRef({ base, toast, t });
  latest.current = { base, toast, t };
  useEffect(
    () => () => {
      const { base: b, toast: notify, t: tr } = latest.current;
      if (discardOnLeave.current || versionRef.current === savedRef.current || !rowsRef.current) return;
      write(b, rowsRef.current, [...edited.current]).catch((e) => notify(`${tr("review_save_failed_left")}: ${errorText(e)}`, "error"));
    },
    [],
  );

  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => {
      if (dirty) e.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  const goNext = async () => {
    if ((dirty || !info.files["reviewed.jsonl"]) && !(await save(false))) return;
    next();
  };

  /* ---------------- keyboard ---------------- */
  const focusText = () => {
    const el = textRef.current;
    if (!el) return;
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (document.querySelector(".modal-back")) return;
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "s") {
        e.preventDefault();
        void save(true);
        return;
      }
      if (isTyping(e.target)) return;
      if (mod && e.key.toLowerCase() === "z") {
        e.preventDefault();
        travel(e.shiftKey ? "redo" : "undo");
        return;
      }
      if (mod && e.key.toLowerCase() === "y") {
        e.preventDefault();
        travel("redo");
        return;
      }
      if (mod || e.altKey || !cur) return;
      const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
      if (key === " ") {
        e.preventDefault();
        wave.current?.toggle();
      } else if (key === "Enter" || key === "ArrowDown" || key === "j") {
        e.preventDefault();
        go(curIndex + (e.shiftKey ? -1 : 1), key === "Enter" ? autoplay : false);
      } else if (key === "ArrowUp" || key === "k") {
        e.preventDefault();
        go(curIndex - 1, false);
      } else if (key === "d") {
        edit(cur._i, { discarded: !cur.discarded });
      } else if (/^[1-9]$/.test(key)) {
        const id = speakerIds[Number(key) - 1];
        if (id !== undefined) edit(cur._i, { speaker_id: id });
      } else if (key === "e" || key === "F2") {
        e.preventDefault();
        focusText();
      } else if (key === "?") {
        setShowKeys((s) => !s);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const onTextKey = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter while an IME is composing confirms the candidate; it must not move to the next row.
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter" && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      go(curIndex + (e.shiftKey ? -1 : 1));
    } else if (e.key === "Tab" && !e.shiftKey) {
      e.preventDefault();
      wave.current?.toggle();
    } else if (e.key === "Escape") {
      e.currentTarget.blur();
    }
  };

  const onCellKey = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter" && !e.ctrlKey && !e.metaKey && !e.altKey) {
      // Save and continue editing the next (Shift: previous) row.
      e.preventDefault();
      const n = Math.max(0, Math.min(visible.length - 1, curIndex + (e.shiftKey ? -1 : 1)));
      if (n !== curIndex) {
        setEditingId(visible[n]._i);
        go(n);
      }
    } else if (e.key === "Tab" && !e.shiftKey) {
      e.preventDefault();
      wave.current?.toggle();
    } else if (e.key === "Escape") {
      e.preventDefault();
      setEditingId(null);
    }
  };

  /* ---------------- render ---------------- */
  if (loadError) {
    return (
      <div className="card row" style={{ gap: 10 }}>
        <AlertTriangle size={15} className="bad-text" />
        <span className="grow small">{loadError}</span>
        <button className="btn sm" onClick={() => void load()}><RotateCcw size={13} /> {t("review_retry")}</button>
      </div>
    );
  }
  if (!rows || !rules) return <div className="card empty muted">{t("review_loading")}</div>;
  if (!rows.length) return <div className="card empty">{t("no_labels")}</div>;

  const updateFilters = (patch: Partial<Filters>) => {
    setFilters((f) => ({ ...f, ...patch }));
    setPinned(new Set());
  };
  const filtered = JSON.stringify(filters) !== JSON.stringify(NO_FILTERS);
  const targets = selected.size ? [...selected] : visibleIds;
  const kept = derived?.kept ?? 0;
  const warnCount = derived?.warned ?? 0;
  const allSelected = visible.length > 0 && visible.every((r) => selected.has(r._i));

  const bulk = async (patch: Partial<Row>) => {
    if (!targets.length) return;
    if (!selected.size && targets.length > 1) {
      const ok = await dialog.confirm({ title: t("review_bulk_title", { n: targets.length }), body: t("review_bulk_body"), ok: t("ok") });
      if (!ok) return;
    }
    commit(targets, (r) => ({ ...r, ...patch }));
  };

  const doReplace = () => {
    if (!filters.search) return;
    const q = filters.search.toLowerCase();
    const re = new RegExp(escapeRe(filters.search), "gi");
    const ids = targets.filter((i) => rows[i].text.toLowerCase().includes(q));
    commit(ids, (r) => ({ ...r, text: r.text.replace(re, () => replace) }));
    toast(t("review_replaced", { n: ids.length }), ids.length ? "ok" : "info");
  };

  const toggleSelect = (index: number, shift: boolean) => {
    const id = visible[index]._i;
    const from = anchor.current;
    setSelected((s) => {
      const n = new Set(s);
      const on = !s.has(id);
      if (shift && from !== null) {
        const [a, b] = [Math.min(from, index), Math.max(from, index)];
        for (let i = a; i <= b && i < visible.length; i++) on ? n.add(visible[i]._i) : n.delete(visible[i]._i);
      } else on ? n.add(id) : n.delete(id);
      return n;
    });
    anchor.current = index;
  };

  const speakerLabel = (id: number) => `${id}${speakers[String(id)] ? ` · ${speakers[String(id)]}` : ""}`;
  const curWarnings = cur ? warnOf(cur._i) : [];

  const saveState = saving ? (
    <span className="small faint">{t("review_saving")}</span>
  ) : saveError && dirty ? (
    <span className="small bad-text" title={saveError.text}>{t("review_save_failed")}</span>
  ) : dirty ? (
    <span className="small warn-text">{t("review_unsaved")}</span>
  ) : (
    <span className="small faint row" style={{ gap: 3 }}><Check size={12} /> {t("review_all_saved")}</span>
  );

  return (
    <div className="stack review">
      {stale && (
        <div className="card row" style={{ background: "var(--warn-soft)", borderColor: "transparent" }}>
          <AlertTriangle size={15} className="warn-text" />
          <span className="grow small">{t("labels_newer")}</span>
          <button className="btn sm" onClick={async () => (await dialog.confirm({ title: t("reload_from_labels"), danger: true })) && load("labels")}><RotateCcw size={13} /> {t("reload_from_labels")}</button>
        </div>
      )}

      <div className="card row wrap" style={{ gap: 8, padding: 10 }}>
        <select className="select sm" style={{ width: 130 }} value={filters.speaker} onChange={(e) => updateFilters({ speaker: e.target.value })}>
          <option value="">{t("all_speakers")}</option>
          {speakerIds.map((id) => <option key={id} value={id}>{speakerLabel(id)}</option>)}
        </select>
        <select className="select sm" style={{ width: 120 }} value={filters.status} onChange={(e) => updateFilters({ status: e.target.value as Filters["status"] })}>
          <option value="all">{t("all")} ({rows.length})</option>
          <option value="kept">{t("kept")} ({kept})</option>
          <option value="discarded">{t("discarded")} ({rows.length - kept})</option>
          <option value="warn">{t("warnings")} ({warnCount})</option>
        </select>
        <div style={{ width: 76 }}><NumberInput className="input sm" value={filters.min} placeholder="min s" step={0.5} onChange={(v) => updateFilters({ min: v })} /></div>
        <div style={{ width: 76 }}><NumberInput className="input sm" value={filters.max} placeholder="max s" step={0.5} onChange={(v) => updateFilters({ max: v })} /></div>
        <div className="row" style={{ gap: 4, flex: "1 1 300px" }}>
          <Search size={14} className="faint" />
          <input className="input sm" placeholder={t("review_search_ph")} value={filters.search} onChange={(e) => updateFilters({ search: e.target.value })} />
          <input className="input sm" placeholder={t("replace_with")} value={replace} onChange={(e) => setReplace(e.target.value)} onKeyDown={(e) => e.key === "Enter" && !e.nativeEvent.isComposing && doReplace()} />
          <button className="btn sm" disabled={!filters.search} onClick={doReplace} title={t(selected.size ? "review_scope_selected" : "review_scope_filtered", { n: targets.length })}>{t("replace")}</button>
        </div>
        {filtered && <button className="btn sm ghost" onClick={() => updateFilters(NO_FILTERS)}>{t("review_clear_filters")}</button>}
      </div>

      <div className="row wrap small" style={{ gap: 6 }}>
        <span className={`chip num ${selected.size ? "accent" : ""}`}>{t(selected.size ? "review_scope_selected" : "review_scope_filtered", { n: targets.length })}</span>
        <select className="select sm" style={{ width: 120 }} value="" onChange={(e) => e.target.value !== "" && bulk({ speaker_id: Number(e.target.value) })}>
          <option value="">{t("set_speaker")}</option>
          {speakerIds.map((id) => <option key={id} value={id}>{speakerLabel(id)}</option>)}
        </select>
        <select className="select sm" style={{ width: 110 }} value="" onChange={(e) => e.target.value && bulk({ language: e.target.value })}>
          <option value="">{t("set_language")}</option>
          {LANGUAGES.map((l) => <option key={l} value={l}>{t(`lang_${l}`)}</option>)}
        </select>
        <button className="btn sm" onClick={() => bulk({ discarded: true })}>{t("discard")}</button>
        <button className="btn sm" onClick={() => bulk({ discarded: false })}>{t("keep")}</button>
        {selected.size > 0 && <button className="btn sm ghost" onClick={() => setSelected(new Set())}>{t("clear_selection")}</button>}
        <span className="grow" />
        <button className="btn sm ghost icon" disabled={!historySize.past} onClick={() => travel("undo")} title={`${t("undo")} (Ctrl+Z)`}><Undo2 size={14} /></button>
        <button className="btn sm ghost icon" disabled={!historySize.future} onClick={() => travel("redo")} title={`${t("redo")} (Ctrl+Shift+Z)`}><Redo2 size={14} /></button>
        {saveState}
        <span className="chip num" title={t("kept")}>{kept}/{rows.length}</span>
        <button className="btn sm" disabled={!dirty || saving} onClick={() => void save(true)}><Save size={13} /> {t("save")}</button>
        <button className="btn sm primary" disabled={saving} onClick={goNext}>{t("next")} <ArrowRight size={13} /></button>
      </div>

      <div className="review-layout">
        <div className="card flush">
          <div className="vrow head" style={{ gridTemplateColumns: GRID, position: "relative" }}>
            <input type="checkbox" checked={allSelected} onChange={() => setSelected(allSelected ? new Set() : new Set(visibleIds))} />
            <span>#</span>
            <span />
            <span>{t("text")}</span>
            <span>{t("language")}</span>
            <span>{t("speaker")}</span>
            <span>{t("duration")}</span>
            <span />
            <span>{t("keep")}</span>
          </div>
          <div ref={scroller} className="vlist" style={{ height: "calc(100vh - 290px)", minHeight: 320 }}>
            {!visible.length && <div className="empty muted small" style={{ padding: 24 }}>{t("review_no_match")}</div>}
            <div style={{ height: virtual.getTotalSize(), position: "relative" }}>
              {virtual.getVirtualItems().map((item) => {
                const r = visible[item.index];
                const w = warnOf(r._i);
                const isCur = item.index === curIndex;
                return (
                  <div
                    key={r._i}
                    data-row={r._i}
                    className={`vrow ${isCur ? "current" : ""} ${selected.has(r._i) ? "selected" : ""} ${r.discarded ? "discarded" : ""} ${w.length ? "warned" : ""}`}
                    style={{ gridTemplateColumns: GRID, height: ROW_H, transform: `translateY(${item.start}px)` }}
                    onMouseDown={(e) => {
                      if (isCur) return;
                      const control = (e.target as HTMLElement).closest("input, select, button");
                      go(item.index, autoplay && !control);
                    }}
                    onDoubleClick={(e) => editingId === null && !(e.target as HTMLElement).closest("input, select, button, .cell-text") && setTimeout(focusText)}
                  >
                    <input type="checkbox" checked={selected.has(r._i)} onChange={() => undefined} onClick={(e) => toggleSelect(item.index, e.shiftKey)} />
                    <span className="faint small num">{r._i + 1}</span>
                    <button
                      className={`btn ghost icon sm ${isCur && playing ? "on" : ""}`}
                      onClick={() => (isCur ? wave.current?.toggle() : go(item.index, true))}
                      aria-label="play"
                    >
                      {isCur && playing ? <Pause size={13} /> : <Play size={13} />}
                    </button>
                    {editingId === r._i ? (
                      <input
                        className="cell-input"
                        autoFocus
                        value={r.text}
                        placeholder={t("review_empty_text")}
                        spellCheck={false}
                        onFocus={(e) => {
                          const el = e.currentTarget;
                          const at = Math.min(editCaret.current ?? el.value.length, el.value.length);
                          editCaret.current = null;
                          el.setSelectionRange(at, at);
                        }}
                        onChange={(e) => edit(r._i, { text: e.target.value }, `text:${r._i}`)}
                        onKeyDown={onCellKey}
                        onBlur={() => setEditingId((id) => (id === r._i ? null : id))}
                      />
                    ) : (
                      <span
                        className={`cell-text ${r.text ? "" : "faint"}`}
                        title={r.text || r.audio_path}
                        onClick={(e) => {
                          history.current.key = null;
                          editCaret.current = r.text ? textOffsetAt(e.currentTarget, e.clientX, e.clientY) : 0;
                          setEditingId(r._i);
                        }}
                      >
                        {r.text ? highlight(r.text, filters.search) : t("review_empty_text")}
                      </span>
                    )}
                    <select className="cell-select small" value={r.language} onChange={(e) => edit(r._i, { language: e.target.value })}>
                      {LANGUAGES.map((l) => <option key={l} value={l}>{t(`lang_${l}`)}</option>)}
                    </select>
                    <select className="cell-select small" value={r.speaker_id} onChange={(e) => edit(r._i, { speaker_id: Number(e.target.value) })}>
                      {speakerIds.map((id) => <option key={id} value={id}>{id}</option>)}
                    </select>
                    <span className={`small num ${w.includes("duration_range") || w.includes("too_short_train") ? "warn-text" : "muted"}`}>{secs(r.duration)}</span>
                    <span title={w.map((x) => t(`warn_${x}`)).join("\n")}>
                      {w.length > 0 && <span className="chip warn" style={{ height: 20, padding: "0 6px" }}><AlertTriangle size={11} /> {w.length}</span>}
                    </span>
                    <span className="keep-cell"><input type="checkbox" checked={!r.discarded} onChange={() => edit(r._i, { discarded: !r.discarded })} /></span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {cur && (
          <div className={`card review-detail ${cur.discarded ? "is-discarded" : ""}`}>
            <div className="row" style={{ gap: 6 }}>
              <span className="chip num">#{cur._i + 1}</span>
              <span className="small muted num">{t("review_position", { i: curIndex + 1, n: visible.length })}</span>
              <span className="grow" />
              <button className="btn sm" disabled={curIndex === 0} onClick={() => go(curIndex - 1)} title="↑ / K">{t("review_prev")}</button>
              <button className="btn sm" disabled={curIndex >= visible.length - 1} onClick={() => go(curIndex + 1)} title="↓ / J / Enter">{t("review_next")}</button>
            </div>
            <div className="progress-line"><span style={{ width: `${((curIndex + 1) / Math.max(1, visible.length)) * 100}%` }} /></div>

            <div className="row" style={{ gap: 8 }}>
              <button className={`btn icon ${playing ? "on" : ""}`} onClick={() => wave.current?.toggle()} title="Space / Tab">
                {playing ? <Pause size={15} /> : <Play size={15} />}
              </button>
              <div className="grow" style={{ minWidth: 0 }}>
                <Waveform url={pathAudioUrl(cur.audio_path)} height={64} handle={wave} onPlayState={setPlaying} />
              </div>
            </div>
            <div className="mono faint small ellipsis" title={cur.audio_path}>{cur.audio_path}</div>

            <textarea
              ref={textRef}
              className={`textarea review-text ${curWarnings.includes("empty") || curWarnings.includes("letters") ? "invalid" : ""}`}
              rows={3}
              value={cur.text}
              placeholder={t("review_empty_text")}
              onChange={(e) => edit(cur._i, { text: e.target.value }, `text:${cur._i}`)}
              onKeyDown={onTextKey}
              spellCheck={false}
            />

            <div className="row wrap" style={{ gap: 8 }}>
              <select className="select sm" style={{ width: 110 }} value={cur.language} onChange={(e) => edit(cur._i, { language: e.target.value })}>
                {LANGUAGES.map((l) => <option key={l} value={l}>{t(`lang_${l}`)}</option>)}
              </select>
              <span className={`small num ${curWarnings.includes("duration_range") || curWarnings.includes("too_short_train") ? "warn-text" : "muted"}`}>{secs(cur.duration)}</span>
              <span className="grow" />
              <button className={`btn sm ${cur.discarded ? "danger solid" : ""}`} onClick={() => edit(cur._i, { discarded: !cur.discarded })} title="D">
                {cur.discarded ? <><Trash2 size={13} /> {t("discarded")}</> : <><Check size={13} /> {t("kept")}</>}
              </button>
            </div>

            <div className="speaker-pick">
              {speakerIds.map((id, k) => (
                <button key={id} className={`chip ${cur.speaker_id === id ? "active" : ""}`} onClick={() => edit(cur._i, { speaker_id: id })}>
                  {k < 9 && <span className="kbd">{k + 1}</span>}
                  {speakerLabel(id)}
                </button>
              ))}
            </div>

            {curWarnings.length > 0 && (
              <div className="stack" style={{ gap: 4 }}>
                {curWarnings.map((w) => (
                  <div key={w} className="row small warn-text" style={{ gap: 6 }}><AlertTriangle size={12} /> {t(`warn_${w}`)}</div>
                ))}
              </div>
            )}

            <div className="row" style={{ gap: 8 }}>
              <Switch checked={autoplay} onChange={setAutoplay} label={<span className="small muted">{t("autoplay")}</span>} />
              <span className="grow" />
              <button className="btn sm ghost" onClick={() => setShowKeys((s) => !s)}>{t("review_shortcuts")} <span className="kbd">?</span></button>
            </div>
            {showKeys && (
              <div className="shortcut-grid small">
                <span className="section-title" style={{ gridColumn: "1 / -1" }}>{t("review_keys_list")}</span>
                <span><span className="kbd">Space</span></span><span>{t("review_key_play")}</span>
                <span><span className="kbd">Enter</span> <span className="kbd">↓</span> <span className="kbd">J</span></span><span>{t("review_key_next")}</span>
                <span><span className="kbd">↑</span> <span className="kbd">K</span></span><span>{t("review_key_prev")}</span>
                <span><span className="kbd">D</span></span><span>{t("review_key_discard")}</span>
                <span><span className="kbd">1</span>–<span className="kbd">9</span></span><span>{t("review_key_speaker")}</span>
                <span><span className="kbd">E</span> / {t("review_dblclick")}</span><span>{t("review_key_edit")}</span>
                <span><span className="kbd">Ctrl+Z</span></span><span>{t("review_key_undo")}</span>
                <span><span className="kbd">Ctrl+S</span></span><span>{t("save")}</span>
                <span className="section-title" style={{ gridColumn: "1 / -1" }}>{t("review_keys_editor")}</span>
                <span><span className="kbd">Enter</span></span><span>{t("review_key_next")}</span>
                <span><span className="kbd">Shift+Enter</span></span><span>{t("review_key_prev")}</span>
                <span><span className="kbd">Tab</span></span><span>{t("review_key_play")}</span>
                <span><span className="kbd">Esc</span></span><span>{t("review_key_exit")}</span>
                <span className="faint" style={{ gridColumn: "1 / -1" }}>{t("review_shift_select")}</span>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
