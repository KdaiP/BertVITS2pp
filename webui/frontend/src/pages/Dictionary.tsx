import { memo as memoize, useCallback, useDeferredValue, useEffect, useMemo, useReducer, useRef, useState, type InputHTMLAttributes, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { AlertCircle, Check, Copy, FileDown, FileUp, ListPlus, LocateFixed, Plus, Redo2, RotateCcw, Search, Trash2, Undo2, Volume2 } from "lucide-react";
import { api, copyText, post, put, saveBlob } from "../lib/api";
import { debounce } from "../lib/format";
import { useT } from "../lib/i18n";
import { useLocal, useStore } from "../lib/store";
import { audio } from "../components/audio";
import { ModelSelect, VoiceSelect } from "../components/controls";
import { Empty, Modal, errorText, useAction, useDialog, useToast } from "../components/ui";

/** `auto`: pinyin was never typed by hand, so it follows the default reading of the word. `norm`: normalized syllables of `pinyin` (undefined until checked). */
type Entry = { key: number; word: string; pinyin: string; auto?: boolean; norm?: string[]; default?: string[]; candidates?: string[][]; errors?: string[] };
type Checked = { word: string; pinyin: string[]; default: string[]; candidates: string[][]; errors: string[] };
type Match = { start: number; end: number; word: string };
type TestResult = { normalized: string; chars: string[]; before: string[]; after: string[]; matches?: Match[] };
type Item = { word: string; pinyin: string };
type Translate = ReturnType<typeof useT>;
type Field = "word" | "pinyin";

type History = { past: Entry[][]; future: Entry[][] };

let seq = 0;
let memo: { rows: Entry[]; saved: string; history: History } | null = null; // unsaved edits and their history survive in-app navigation
const HISTORY_LIMIT = 200;
const MERGE_MS = 1200; // keystrokes in the same field closer than this form one undo step
const AUTOSAVE_MS = 1200; // save this long after the last edit once every row is checked and valid
const CHECK_MS = 250; // server check debounce (only word edits and tone-mark pinyin need the server)
const RETRY_MS = 3000; // a failed check is retried, otherwise autosave would wait forever
const MOD = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘" : "Ctrl";
const ROW = 44;
const GRID = "minmax(100px, 0.7fr) minmax(160px, 1fr) minmax(240px, 1.8fr) minmax(110px, 0.8fr) 30px";
const HAN = /[㐀-鿿豈-﫿]/;
const SYLLABLE = /^[a-zv]+[1-5]$/;

const chars = (word: string) => Array.from(word.trim());
const syllables = (r: Entry) => r.norm ?? r.pinyin.split(/\s+/).filter(Boolean);
/**
 * Per-entry derived facts, cached by object identity. Entries are immutable (every edit makes a new object), so a keystroke
 * recomputes them for the edited row only instead of re-splitting and re-joining every row of a large dictionary.
 * `line` is the row's part of the signature; `valid` means checked and error-free (what the preview and synthesizer use).
 */
type Facts = { word: string; line: string; valid: boolean };
const factsCache = new WeakMap<Entry, Facts>();
function facts(r: Entry): Facts {
  let f = factsCache.get(r);
  if (!f) {
    const word = r.word.trim();
    f = { word, line: word ? `${word}\t${syllables(r).join(" ")}` : "", valid: !!word && !!r.norm && !r.errors?.length };
    factsCache.set(r, f);
  }
  return f;
}
/** What would be saved; equal signatures mean no unsaved changes (also after undoing back to the saved state). Rows without a word are not saved. */
const signature = (list: Entry[]) => list.map(facts).filter((f) => f.word).map((f) => f.line).join("\n");
const fromServer = (c: Checked): Entry => ({ key: seq++, word: c.word, pinyin: c.pinyin.join(" "), norm: c.pinyin, default: c.default, candidates: c.candidates, errors: c.errors });
const composing = (e: { nativeEvent: Event }) => (e.nativeEvent as KeyboardEvent).isComposing || (e.nativeEvent as KeyboardEvent).keyCode === 229;

/* ---------------- local pinyin validation ---------------- */
// Mirrors parse_pinyin + validate in webui/dictionary.py for numbered pinyin, so typing pinyin needs no round trip.
// Tone marks (and anything non-ASCII besides ü) still go to the server, which owns the authoritative conversion.
let stems: Set<string> | null = null;
let stemsRequest: Promise<void> | null = null;
const loadStems = () =>
  (stemsRequest ??= api<string[]>("/api/dictionary/syllables")
    .then((list) => void (stems = new Set(list)))
    .catch(() => void (stemsRequest = null)));
const SPLIT = /[\s,，、;；/|'’]+/;
const RUN = /[a-zv]+[1-5]/g;
const LOCAL_TOKEN = /^[\x21-\x7eü]+$/;

function localCheck(word: string, pinyin: string): { norm: string[]; errors: string[] } | null {
  if (!stems) return null;
  const norm: string[] = [];
  for (const raw of pinyin.split(SPLIT)) {
    let token = raw.trim().toLowerCase().replace(/[１-５]/g, (d) => String.fromCharCode(d.charCodeAt(0) - 0xfee0)).replaceAll("u:", "v");
    if (!token) continue;
    if (!LOCAL_TOKEN.test(token)) return null;
    token = token.replaceAll("ü", "v");
    const runs = token.match(RUN) || [];
    norm.push(...(runs.length > 1 && runs.join("") === token ? runs : [token]));
  }
  const w = word.trim();
  const errors: string[] = [];
  if (!w) errors.push("empty");
  if (norm.length !== Array.from(w).length) errors.push("count");
  for (const s of norm) {
    const tone = s.slice(-1);
    if (!"12345".includes(tone) || !tone) errors.push(`tone:${s}`);
    else if (!stems.has(s.slice(0, -1))) errors.push(`spell:${s}`);
  }
  return { norm, errors };
}

/** One entry per line: JSONL objects, a JSON array, or "词 pin1 yin1" / "词\tpīn yīn" / "词,pin1 yin1" (pinyin optional). */
function parseItems(text: string): { items: Item[]; skipped: number } {
  const items: Item[] = [];
  let skipped = 0;
  const push = (r: any) => {
    const word = String(r?.word ?? "").trim();
    if (!word) return void skipped++;
    items.push({ word, pinyin: Array.isArray(r.pinyin) ? r.pinyin.join(" ") : String(r.pinyin ?? "") });
  };
  const trimmed = text.trim();
  if (trimmed.startsWith("[")) {
    try {
      const list = JSON.parse(trimmed);
      if (Array.isArray(list)) {
        list.forEach(push);
        return { items, skipped };
      }
    } catch {
      /* fall through to line parsing */
    }
  }
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    if (line.startsWith("{")) {
      try {
        push(JSON.parse(line));
      } catch {
        skipped++;
      }
      continue;
    }
    const m = /^([^\s,，:：=\t]+)(?:[\s,，:：=\t]+(.*))?$/.exec(line);
    if (m) items.push({ word: m[1], pinyin: (m[2] || "").trim() });
    else skipped++;
  }
  return { items, skipped };
}

/**
 * A text input that reports a value only once it is committed: while an IME composes (typing 重庆 as "chongqing"),
 * the half-typed letters stay local instead of triggering checks, auto-filled pinyin, searches and preview requests.
 */
function CommitInput({ value, onCommit, ...rest }: Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange"> & { value: string; onCommit: (value: string) => void }) {
  const [draft, setDraft] = useState<string | null>(null); // non-null while composing
  return (
    <input
      {...rest}
      value={draft ?? value}
      onCompositionStart={(e) => setDraft(e.currentTarget.value)}
      onCompositionEnd={(e) => {
        setDraft(null);
        onCommit(e.currentTarget.value);
      }}
      onChange={(e) => (draft !== null || (e.nativeEvent as InputEvent).isComposing ? setDraft(e.target.value) : onCommit(e.target.value))}
    />
  );
}

type RowActions = {
  editWord: (key: number, word: string) => void;
  editPinyin: (key: number, pinyin: string) => void;
  pick: (key: number, index: number, value: string) => void;
  tidy: (key: number) => void;
  remove: (key: number) => void;
  move: (key: number, field: Field, delta: number) => void;
};

export default function Dictionary() {
  const t = useT();
  const toast = useToast();
  const dialog = useDialog();
  const { run, busy } = useAction();
  const { pool } = useStore();
  const [rows, setRows] = useState<Entry[]>(() => memo?.rows ?? []);
  const [saved, setSaved] = useState(() => memo?.saved ?? "");
  // Everything derived from all rows, in one pass over the cached per-row facts.
  const { current, effectiveKey, counts, byWord, unchecked, errorCount } = useMemo(() => {
    const sig: string[] = [];
    const effective: string[] = [];
    const counts = new Map<string, number>();
    const byWord = new Map<string, Entry>();
    let unchecked = false;
    for (const r of rows) {
      const f = facts(r);
      if (!f.word) continue;
      sig.push(f.line);
      if (f.valid) effective.push(f.line);
      if (!r.norm) unchecked = true;
      counts.set(f.word, (counts.get(f.word) || 0) + 1);
      byWord.set(f.word, r);
    }
    let errorCount = 0;
    for (const r of rows) {
      const f = facts(r);
      if (f.word && (r.errors?.length || counts.get(f.word)! > 1)) errorCount++;
    }
    return { current: sig.join("\n"), effectiveKey: effective.join("\n"), counts, byWord, unchecked, errorCount };
  }, [rows]);
  const dirty = current !== saved;
  const [checking, setChecking] = useState(0); // /check requests in flight
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<{ sig: string; text: string } | null>(null);
  const inflight = useRef<Promise<void> | null>(null);
  const history = useRef<History>(memo?.history ?? { past: [], future: [] });
  const lastStep = useRef<{ tag: string; time: number } | null>(null);
  const [, rerender] = useReducer((n: number) => n + 1, 0);
  const restored = useRef(memo !== null);
  const [search, setSearch] = useState("");
  const [onlyErrors, setOnlyErrors] = useState(false);
  const [sentence, setSentence] = useLocal("dict-sentence", "银行行长说重庆的重量单位是公斤。");
  const [test, setTest] = useState<TestResult | null>(null);
  const [selection, setSelection] = useState<{ anchor: number; a: number; b: number } | null>(null);
  const [voice, setVoice] = useLocal("dict-voice", { model: "", voice: "0" });
  const [focus, setFocus] = useState<{ key: number; field?: Field; quiet?: boolean } | null>(null);
  const [flash, setFlash] = useState<number | null>(null);
  const [bulk, setBulk] = useState<string | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const rowsRef = useRef(rows);
  rowsRef.current = rows;

  useEffect(() => void loadStems(), []);

  /** Record the current rows as an undo step before a user edit. Steps with the same tag in quick succession are merged. */
  const commit = (tag?: string) => {
    const now = Date.now();
    const last = lastStep.current;
    lastStep.current = tag ? { tag, time: now } : null;
    if (tag && last?.tag === tag && now - last.time < MERGE_MS) return;
    history.current = { past: [...history.current.past.slice(1 - HISTORY_LIMIT), rowsRef.current], future: [] };
    rerender();
  };

  const load = useCallback(
    (keepHistory: boolean) =>
      run(async () => {
        const data = (await api<Checked[]>("/api/dictionary")).map(fromServer);
        if (keepHistory) commit();
        else history.current = { past: [], future: [] };
        setRows(data);
        setSaved(signature(data));
      }),
    [run], // eslint-disable-line react-hooks/exhaustive-deps
  );
  useEffect(() => {
    if (!restored.current) load(false);
  }, [load]);
  useEffect(() => {
    memo = dirty ? { rows, saved, history: history.current } : null;
  });
  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  useEffect(() => {
    if (!voice.model && pool?.models[0]) setVoice({ ...voice, model: pool.models[0].id });
  }, [pool]); // eslint-disable-line react-hooks/exhaustive-deps

  // Server-side check (default reading, per-character candidates, and normalization the client cannot do) for edited rows.
  // Keys accumulate between debounced flushes so quick edits across rows are all checked.
  const pending = useRef(new Set<number>());
  const flush = useMemo(
    () =>
      debounce(() => {
        const keys = pending.current;
        pending.current = new Set();
        const sent = rowsRef.current.filter((r) => keys.has(r.key) && r.word.trim()).map((r) => ({ key: r.key, word: r.word.trim(), pinyin: r.pinyin }));
        if (!sent.length) return rerender(); // let autosave re-evaluate now that nothing is pending
        setChecking((n) => n + 1);
        post<Checked[]>("/api/dictionary/check", sent.map(({ word, pinyin }) => ({ word, pinyin })))
          .then((res) => {
            const byKey = new Map(sent.map((s, i) => [s.key, { s, c: res[i] }]));
            const refill: number[] = [];
            setRows((rs) =>
              rs.map((r) => {
                const hit = byKey.get(r.key);
                if (!hit || r.word.trim() !== hit.s.word) return r;
                const next: Entry = { ...r, default: hit.c.default, candidates: hit.c.candidates };
                const fill = hit.c.default.join(" ");
                // Rows whose pinyin still follows the default get it filled in (checked locally when possible).
                if (r.auto && r.pinyin !== fill) {
                  const local = localCheck(r.word, fill);
                  if (!local) refill.push(r.key);
                  return { ...next, pinyin: fill, norm: local?.norm, errors: local?.errors };
                }
                return r.pinyin === hit.s.pinyin ? { ...next, norm: hit.c.pinyin, errors: hit.c.errors } : next;
              }),
            );
            if (refill.length) queue(refill);
          })
          .catch(() => {
            sent.forEach((s) => pending.current.add(s.key));
            setTimeout(flush, RETRY_MS);
          })
          .finally(() => setChecking((n) => n - 1));
      }, CHECK_MS),
    [], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const queue = useCallback((keys: number[]) => {
    keys.forEach((k) => pending.current.add(k));
    flush();
  }, [flush]);
  // Edits restored from an earlier visit may have lost their pending check; re-check them so autosave can proceed.
  useEffect(() => {
    if (restored.current) queue(rowsRef.current.filter((r) => r.word.trim() && !r.norm).map((r) => r.key));
  }, [queue]);

  // Sentence preview. Only checked, valid entries affect it (the server ignores the rest), so it is re-requested only when
  // the effective dictionary changes, not on every keystroke; an older response never overwrites a newer one.
  const testAbort = useRef<AbortController | null>(null);
  const runTest = useMemo(
    () =>
      debounce((text: string) => {
        testAbort.current?.abort();
        if (!text.trim()) return setTest(null);
        const controller = (testAbort.current = new AbortController());
        const entries = rowsRef.current.filter((r) => facts(r).valid).map((r) => ({ word: facts(r).word, pinyin: r.norm!.join(" ") }));
        api<TestResult>("/api/dictionary/test", { method: "POST", body: { text, entries }, signal: controller.signal })
          .then((res) => !controller.signal.aborted && setTest(res))
          .catch(() => undefined);
      }, 300),
    [],
  );
  useEffect(() => runTest(sentence), [sentence, effectiveKey, runTest]);
  useEffect(() => () => testAbort.current?.abort(), []);
  useEffect(() => setSelection(null), [test?.normalized]);

  const update = (key: number, patch: (r: Entry) => Partial<Entry>) => setRows((rs) => rs.map((r) => (r.key === key ? { ...r, ...patch(r) } : r)));
  const find = (key: number) => rowsRef.current.find((r) => r.key === key);

  const editWord = (key: number, word: string) => {
    const r = find(key);
    if (!r || r.word === word) return;
    commit(`${key}:word`);
    // Hand-typed pinyin is re-validated against the new length right away; auto pinyin waits for the new default.
    const local = r.auto ? null : localCheck(word, r.pinyin);
    update(key, () => ({ word, ...(local ?? { norm: undefined, errors: r.auto ? undefined : r.errors }) }));
    queue([key]);
  };
  const editPinyin = (key: number, pinyin: string, tag: string | undefined = `${key}:pinyin`) => {
    const r = find(key);
    if (!r || r.pinyin === pinyin) return;
    commit(tag);
    const local = localCheck(r.word, pinyin);
    update(key, () => ({ pinyin, auto: false, ...(local ?? { norm: undefined }) }));
    if (!local) queue([key]);
  };
  const pick = (key: number, index: number, value: string) => {
    const r = find(key);
    if (!r) return;
    const list = syllables(r).slice();
    const n = chars(r.word).length;
    while (list.length < n) list.push("?");
    list[index] = value;
    editPinyin(key, list.join(" "), undefined);
  };
  /** On leaving the pinyin field, show it in canonical form ("chong2qing4" → "chong2 qing4"). */
  const tidy = (key: number) => {
    const r = find(key);
    if (r?.norm && !r.errors?.length && r.norm.join(" ") !== r.pinyin) update(key, () => ({ pinyin: r.norm!.join(" ") }));
  };

  const errorsOf = useCallback((r: Entry) => (r.word.trim() ? [...(r.errors || []), ...((counts.get(r.word.trim()) || 0) > 1 ? ["duplicate"] : [])] : []), [counts]);

  const matchesFilter = useCallback(
    (r: Entry, q: string, errorsOnly: boolean) => {
      if (errorsOnly && !errorsOf(r).length) return false;
      if (!q) return true;
      const needle = q.toLowerCase().replace(/\s+/g, "");
      return r.word.includes(q) || r.pinyin.toLowerCase().replace(/\s+/g, "").includes(needle) || (r.norm || []).join("").includes(needle);
    },
    [errorsOf],
  );
  const query = search.trim();
  const deferredQuery = useDeferredValue(query); // keeps the search box responsive on large dictionaries
  const visible = useMemo(() => (deferredQuery || onlyErrors ? rows.filter((r) => matchesFilter(r, deferredQuery, onlyErrors)) : rows), [rows, deferredQuery, onlyErrors, matchesFilter]);
  const visibleRef = useRef(visible);
  visibleRef.current = visible;
  const virtual = useVirtualizer({ count: visible.length, getScrollElement: () => scroller.current, estimateSize: () => ROW, overscan: 8, getItemKey: (i) => visible[i].key });

  // Scroll to a row, flash it (unless just navigating with the arrow keys) and focus one of its inputs once it is rendered.
  useEffect(() => {
    if (!focus) return;
    const index = visible.findIndex((r) => r.key === focus.key);
    if (index < 0) return setFocus(null);
    virtual.scrollToIndex(index, { align: focus.quiet ? "auto" : "center" });
    if (!focus.quiet) setFlash(focus.key);
    const select = () => {
      const input = focus.field && (document.querySelector(`[data-key="${focus.key}"] [data-field="${focus.field}"]`) as HTMLInputElement | null);
      if (input) {
        input.focus();
        if (focus.quiet) input.select();
      }
      setFocus(null);
    };
    if (focus.quiet && document.querySelector(`[data-key="${focus.key}"]`)) return select();
    const id = setTimeout(select, 60);
    return () => clearTimeout(id);
  }, [focus, visible]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (flash === null) return;
    const id = setTimeout(() => setFlash(null), 1500);
    return () => clearTimeout(id);
  }, [flash]);

  const clearFilters = () => {
    setSearch("");
    setOnlyErrors(false);
  };
  const reveal = (r: Entry, field: Field = "pinyin") => {
    if (!matchesFilter(r, query, onlyErrors)) clearFilters();
    setFocus({ key: r.key, field });
  };

  const addEntry = (word = "", pinyin = "") => {
    const w = word.trim();
    const existing = w ? byWord.get(w) : undefined;
    if (existing) {
      toast(t("dict_exists", { w }));
      return reveal(existing);
    }
    const local = pinyin ? localCheck(w, pinyin) : null;
    const row: Entry = { key: seq++, word: w, pinyin, auto: !pinyin, ...local };
    commit();
    setRows((rs) => [row, ...rs]);
    if (w) queue([row.key]);
    if (!matchesFilter(row, query, onlyErrors)) clearFilters();
    setFocus({ key: row.key, field: w ? "pinyin" : "word" });
  };

  const remove = (key: number) => {
    commit();
    setRows((rs) => rs.filter((x) => x.key !== key));
  };

  const move = (key: number, field: Field, delta: number) => {
    const list = visibleRef.current;
    const target = list[list.findIndex((r) => r.key === key) + delta];
    if (target) setFocus({ key: target.key, field, quiet: true });
  };

  // Rows are memoized; they get stable callbacks that always reach the latest handlers.
  const live = useRef<RowActions>(null!);
  live.current = { editWord, editPinyin: (key, pinyin) => editPinyin(key, pinyin), pick, tidy, remove, move };
  const actions = useMemo<RowActions>(
    () => ({
      editWord: (...a) => live.current.editWord(...a),
      editPinyin: (...a) => live.current.editPinyin(...a),
      pick: (...a) => live.current.pick(...a),
      tidy: (...a) => live.current.tidy(...a),
      remove: (...a) => live.current.remove(...a),
      move: (...a) => live.current.move(...a),
    }),
    [],
  );

  /** Undo / redo: swap the current rows with the nearest snapshot, then re-check and highlight what changed. */
  const travel = (direction: "undo" | "redo") => {
    const { past, future } = history.current;
    const source = direction === "undo" ? past : future;
    if (!source.length) return;
    const target = source[source.length - 1];
    const current = rowsRef.current;
    history.current =
      direction === "undo" ? { past: past.slice(0, -1), future: [...future, current] } : { past: [...past, current], future: future.slice(0, -1) };
    lastStep.current = null;
    rowsRef.current = target;
    setRows(target);
    rerender();
    const before = new Map(current.map((r) => [r.key, r]));
    const changed = target.filter((r) => before.get(r.key)?.word !== r.word || before.get(r.key)?.pinyin !== r.pinyin);
    queue(changed.map((r) => r.key));
    if (changed.length) setFocus({ key: changed[0].key });
  };
  const canUndo = history.current.past.length > 0;
  const canRedo = history.current.future.length > 0;

  const mergeIn = (items: Item[]) => {
    const current = rowsRef.current;
    const existing = new Map(current.filter((r) => r.word.trim()).map((r) => [r.word.trim(), r]));
    const updates = new Map<number, string>();
    const fresh = new Map<string, Entry>();
    for (const item of items) {
      const word = item.word.trim();
      const pinyin = item.pinyin.trim();
      const hit = existing.get(word);
      if (hit) {
        if (pinyin) updates.set(hit.key, pinyin);
      } else if (fresh.has(word)) {
        if (pinyin) Object.assign(fresh.get(word)!, { pinyin, auto: false });
      } else fresh.set(word, { key: seq++, word, pinyin, auto: !pinyin });
    }
    const added = [...fresh.values()];
    if (!added.length && !updates.size) return { added: 0, updated: 0 };
    commit();
    setRows([...added, ...current.map((r) => (updates.has(r.key) ? { ...r, pinyin: updates.get(r.key)!, auto: false, norm: undefined } : r))]);
    queue([...added.map((r) => r.key), ...updates.keys()]);
    clearFilters();
    return { added: added.length, updated: updates.size };
  };

  const importText = (text: string) => {
    const { items, skipped } = parseItems(text);
    const { added, updated } = mergeIn(items);
    toast(t("dict_import_summary", { a: added, u: updated }) + (skipped ? t("dict_import_skipped", { s: skipped }) : ""), skipped ? "info" : "ok");
  };
  const importFile = async (input: HTMLInputElement) => {
    const file = input.files?.[0];
    input.value = "";
    if (file) importText(await file.text());
  };
  const exportFile = () =>
    saveBlob(
      new Blob([rows.filter((r) => r.word.trim()).map((r) => JSON.stringify({ word: r.word.trim(), pinyin: syllables(r) })).join("\n") + "\n"], { type: "application/jsonl" }),
      "dictionary.jsonl",
    );

  /** Write the dictionary (and hot-reload it). Saves are serialized so concurrent writes never race on the server. */
  const persist = () => {
    const write = async () => {
      const list = rowsRef.current.filter((r) => r.word.trim());
      const sig = signature(list);
      setSaving(true);
      try {
        await put("/api/dictionary", list.map((r) => ({ word: r.word.trim(), pinyin: r.pinyin })));
        setSaved(sig);
        setSaveError(null);
        if (memo) memo = { ...memo, saved: sig }; // also when the page is already gone
      } catch (e) {
        setSaveError({ sig, text: errorText(e) });
        throw e;
      } finally {
        setSaving(false);
      }
    };
    const attempt = (inflight.current ?? Promise.resolve()).catch(() => undefined).then(write);
    inflight.current = attempt;
    attempt.finally(() => inflight.current === attempt && (inflight.current = null)).catch(() => undefined);
    return attempt;
  };
  const save = () => run(persist, t("dictionary_saved"));

  // Autosave shortly after the last edit, once every row has been checked and is valid.
  // A failed attempt is not repeated for the same content; it is retried after the next edit or by clicking the status.
  const settled = checking === 0 && pending.current.size === 0 && !unchecked;
  const autosave = dirty && errorCount === 0 && settled && !saving && saveError?.sig !== current;
  useEffect(() => {
    if (!autosave) return;
    const id = setTimeout(() => void persist().catch(() => undefined), AUTOSAVE_MS);
    return () => clearTimeout(id);
  }, [autosave, current]); // eslint-disable-line react-hooks/exhaustive-deps
  // Leaving the page within the autosave delay: save right away (the edits stay in memory if it fails).
  const leave = useRef(() => {});
  leave.current = () => {
    if (dirty && errorCount === 0) persist().catch((e) => toast(`${t("save_failed")}: ${errorText(e)}`, "error"));
  };
  useEffect(() => () => leave.current(), []);
  const keys = useRef<{ save: () => void; travel: typeof travel }>({ save, travel });
  keys.current = { save: dirty && errorCount === 0 ? save : () => void (errorCount > 0 && toast(t("dict_save_blocked", { n: errorCount }), "error")), travel };
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "s") {
        e.preventDefault();
        keys.current.save();
      } else if (k === "z" || k === "y") {
        // The sentence box, search box and dialogs keep their native text undo; everything else uses the dictionary history.
        const target = e.target as HTMLElement;
        if (document.querySelector(".modal")) return;
        if (/^(INPUT|TEXTAREA)$/.test(target.tagName) && !target.closest(".dict-table")) return;
        e.preventDefault();
        keys.current.travel(k === "y" || e.shiftKey ? "redo" : "undo");
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  const revert = async () => {
    if (await dialog.confirm({ title: t("dict_revert_q"), ok: t("dict_revert"), danger: true })) {
      load(true);
    }
  };

  const listen = () =>
    run(async () => {
      if (dirty) await persist();
      const entry = await post("/api/synth", { model: voice.model, text: sentence, voice: voice.voice, language: "chinese", save: false });
      audio.play(`/api/history/${entry.id}/audio`);
    });

  // Sentence preview: per-character readings, entries that matched, and a character selection to add/locate entries.
  const aligned = !!test && test.chars.length === test.after.length;
  // The entry covers the selection minus punctuation/latin at its ends (selecting 小明。 adds 小明).
  const span = useMemo(() => {
    if (!aligned || !selection) return null;
    let { a, b } = selection;
    while (a <= b && !HAN.test(test!.chars[a])) a++;
    while (b >= a && !HAN.test(test!.chars[b])) b--;
    return a <= b ? { a, b } : null;
  }, [aligned, selection, test]);
  const selected = span ? test!.chars.slice(span.a, span.b + 1).join("") : "";
  const selectedEntry = selected ? byWord.get(selected) : undefined;
  // First click picks a character, second click on another one selects everything in between (大 → 好 selects 大家好).
  // Any further click (or clicking the lone selected character again) clears the selection; Shift+click keeps extending.
  const clickCell = useCallback(
    (i: number, shift: boolean) =>
      setSelection((selection) => {
        if (!selection) return { anchor: i, a: i, b: i };
        const single = selection.a === selection.b;
        if (shift || (single && i !== selection.anchor)) return { ...selection, a: Math.min(selection.anchor, i), b: Math.max(selection.anchor, i) };
        return null;
      }),
    [],
  );
  const addSelection = () => {
    if (!span || !test) return;
    if (selectedEntry) return reveal(selectedEntry);
    const context = test.after.slice(span.a, span.b + 1);
    addEntry(selected, context.every((s) => SYLLABLE.test(s)) ? context.join(" ") : "");
    setSelection(null);
  };

  const bulkParsed = useMemo(() => (bulk === null ? null : parseItems(bulk)), [bulk]);

  return (
    <div className="page">
      <div className="page-head">
        <h1>{t("nav_dictionary")}</h1>
        <span className="chip num">{byWord.size}</span>
        {errorCount > 0 && (
          <button className={`chip bad toggle-bad ${onlyErrors ? "on" : ""}`} onClick={() => setOnlyErrors(!onlyErrors)} title={t("dict_only_errors")}>
            <AlertCircle size={12} /> {t("n_errors", { n: errorCount })}
          </button>
        )}
        <span title={t("dict_save_hint", { k: MOD })}>
          {saving ? (
            <span className="small faint">{t("saving")}</span>
          ) : saveError && saveError.sig === current ? (
            <button className="chip bad" onClick={save} disabled={busy} title={saveError.text}><AlertCircle size={12} /> {t("dict_save_failed")}</button>
          ) : dirty ? (
            <span className="chip warn">{errorCount > 0 ? t("dict_unsaved_errors") : t("dict_unsaved")}</span>
          ) : (
            <span className="small faint row" style={{ gap: 3 }}><Check size={12} /> {t("dict_all_saved")}</span>
          )}
        </span>
        <span className="grow" />
        <div className="row" style={{ gap: 2 }}>
          <button className="btn ghost icon sm" disabled={!canUndo} onClick={() => travel("undo")} title={t("dict_undo", { k: MOD })} aria-label={t("dict_undo", { k: MOD })}><Undo2 size={14} /></button>
          <button className="btn ghost icon sm" disabled={!canRedo} onClick={() => travel("redo")} title={t("dict_redo", { k: MOD })} aria-label={t("dict_redo", { k: MOD })}><Redo2 size={14} /></button>
        </div>
        {dirty && <button className="btn sm ghost" onClick={revert} disabled={busy}><RotateCcw size={13} /> {t("dict_revert")}</button>}
        <label className="btn sm"><FileUp size={13} /> {t("import")}<input type="file" accept=".jsonl,.json,.txt,.tsv,.csv" hidden onChange={(e) => importFile(e.target)} /></label>
        <button className="btn sm" onClick={exportFile}><FileDown size={13} /> {t("export")}</button>
      </div>

      <div className="card stack" style={{ marginBottom: 16 }}>
        <div className="card-title" style={{ margin: 0 }}>
          {t("dict_test_title")}
          <span className="grow" />
          <span className="faint small" style={{ fontWeight: 400 }}>{t("dict_test_hint")}</span>
        </div>
        <div className="row">
          <CommitInput className="input" value={sentence} placeholder={t("dict_test_ph")} onCommit={setSentence} />
          <div style={{ width: 200, flex: "none" }}><ModelSelect className="select" value={voice.model} onChange={(v) => setVoice({ ...voice, model: v })} /></div>
          <div style={{ width: 150, flex: "none" }}><VoiceSelect modelId={voice.model} value={voice.voice} onChange={(v) => setVoice({ ...voice, voice: v })} allowRef={false} /></div>
          <button
            className="btn"
            style={{ flex: "none" }}
            disabled={!voice.model || busy || !sentence.trim() || (dirty && errorCount > 0)}
            onClick={listen}
            title={dirty ? t("dict_save_listen_hint") : t("dict_listen")}
          >
            <Volume2 size={14} /> {dirty ? t("dict_save_listen") : t("dict_listen")}
          </button>
        </div>
        {test && (
          <div className="row wrap" style={{ alignItems: "flex-end", gap: 12 }}>
            <PinyinGrid test={test} aligned={aligned} selection={selection} onCell={clickCell} t={t} />
            {selected && (
              <div className="row" style={{ flex: "none" }}>
                <button className="btn primary sm" onClick={addSelection}>
                  {selectedEntry ? <><LocateFixed size={13} /> {t("dict_locate", { w: selected })}</> : <><Plus size={13} /> {t("dict_add_selection", { w: selected })}</>}
                </button>
                <button className="btn ghost sm" onClick={() => setSelection(null)}>{t("cancel")}</button>
              </div>
            )}
          </div>
        )}
      </div>

      <div className="row" style={{ marginBottom: 8 }}>
        <Search size={14} className="faint" />
        <CommitInput
          className="input sm"
          style={{ maxWidth: 260 }}
          placeholder={t("dict_search_ph")}
          value={search}
          onCommit={setSearch}
          onKeyDown={(e) => e.key === "Enter" && !composing(e) && visible.length === 0 && HAN.test(query) && addEntry(query)}
        />
        {(query || onlyErrors) && <span className="small muted num">{visible.length} / {rows.length}</span>}
        <span className="grow" />
        <button className="btn sm" onClick={() => setBulk("")}><ListPlus size={13} /> {t("dict_bulk_add")}</button>
        <button className="btn sm" onClick={() => addEntry(HAN.test(query) && !byWord.has(query) ? query : "")}>
          <Plus size={13} /> {HAN.test(query) && !byWord.has(query) ? t("dict_add_word", { w: query }) : t("add_entry")}
        </button>
      </div>
      <div className="card flush dict-table">
        <div className="vrow head" style={{ gridTemplateColumns: GRID, position: "relative" }}>
          <span>{t("word")}</span>
          <span>{t("pinyin")}</span>
          <span>{t("dict_col_readings")}</span>
          <span>{t("dict_col_status")}</span>
          <span />
        </div>
        <div ref={scroller} className="vlist" style={{ height: "calc(100vh - 440px)", minHeight: 260 }}>
          {visible.length === 0 ? (
            <Empty>{rows.length === 0 ? t("dict_empty") : t("dict_no_match")}</Empty>
          ) : (
            <div style={{ height: virtual.getTotalSize(), position: "relative" }}>
              {virtual.getVirtualItems().map((item) => {
                const r = visible[item.index];
                const word = r.word.trim();
                return (
                  <DictRow
                    key={r.key}
                    entry={r}
                    duplicate={!!word && (counts.get(word) || 0) > 1}
                    flash={flash === r.key}
                    top={item.start}
                    actions={actions}
                    t={t}
                  />
                );
              })}
            </div>
          )}
        </div>
      </div>

      {bulk !== null && (
        <Modal
          title={t("dict_bulk_add")}
          onClose={() => setBulk(null)}
          footer={
            <>
              <span className="small muted grow">{bulkParsed && bulkParsed.items.length ? t("dict_bulk_count", { n: bulkParsed.items.length }) : ""}</span>
              <button className="btn" onClick={() => setBulk(null)}>{t("cancel")}</button>
              <button
                className="btn primary"
                disabled={!bulkParsed?.items.length}
                onClick={() => {
                  importText(bulk);
                  setBulk(null);
                }}
              >
                {t("dict_add")}
              </button>
            </>
          }
        >
          <div className="stack" style={{ paddingBottom: 6 }}>
            <div className="row" style={{ alignItems: "flex-start" }}>
              <div className="small muted grow">{t("dict_bulk_hint")}</div>
              <button className="btn sm" title={t("dict_copy_example_hint")} onClick={() => copyText(t("dict_bulk_ph")).then(() => toast(t("copied"), "ok"))}><Copy size={13} /> {t("dict_copy_example")}</button>
            </div>
            <textarea className="textarea mono" rows={10} autoFocus value={bulk} placeholder={t("dict_bulk_ph")} onChange={(e) => setBulk(e.target.value)} />
          </div>
        </Modal>
      )}
    </div>
  );
}

/** One table row. Memoized: typing in one row re-renders only that row, not every visible one. */
const DictRow = memoize(function DictRow({ entry: r, duplicate, flash, top, actions, t }: { entry: Entry; duplicate: boolean; flash: boolean; top: number; actions: RowActions; t: Translate }) {
  const errors = r.word.trim() ? [...(r.errors || []), ...(duplicate ? ["duplicate"] : [])] : [];
  const count = syllables(r).length;
  const messages = errors.map((e) => t(`dict_err_${e.split(":")[0]}`, { n: count, w: chars(r.word).length, s: e.split(":")[1] || "" }));
  // ↑/↓ move to the same field of the neighbouring row, like a spreadsheet.
  // While the pinyin is still the auto-filled default, keep it selected in a focused field so typing replaces it
  // (the default usually arrives just after Enter moved the cursor here).
  const element = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const input = element.current?.querySelector<HTMLInputElement>('[data-field="pinyin"]');
    if (r.auto && r.pinyin && input && document.activeElement === input) input.select();
  }, [r.auto, r.pinyin]);
  const arrows = (e: ReactKeyboardEvent<HTMLInputElement>, field: Field) => {
    if ((e.key === "ArrowDown" || e.key === "ArrowUp") && !composing(e) && !e.altKey && !e.shiftKey) {
      e.preventDefault();
      actions.move(r.key, field, e.key === "ArrowDown" ? 1 : -1);
    }
  };
  return (
    <div
      ref={element}
      data-key={r.key}
      className={`vrow dict-row ${errors.length ? "invalid" : ""} ${flash ? "flash" : ""}`}
      style={{ gridTemplateColumns: GRID, height: ROW, transform: `translateY(${top}px)` }}
    >
      <CommitInput
        data-field="word"
        className={`dict-input dict-word ${errors.includes("empty") || errors.includes("duplicate") ? "bad-text" : ""}`}
        value={r.word}
        placeholder={t("word")}
        onCommit={(v) => actions.editWord(r.key, v)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !composing(e)) actions.move(r.key, "pinyin", 0);
          else arrows(e, "word");
        }}
      />
      <CommitInput
        data-field="pinyin"
        className={`dict-input mono ${errors.some((e) => e !== "duplicate") ? "bad-text" : ""}`}
        value={r.pinyin}
        placeholder={r.default?.join(" ") || t("dict_pinyin_ph")}
        spellCheck={false}
        autoComplete="off"
        onCommit={(v) => actions.editPinyin(r.key, v)}
        onFocus={(e) => r.auto && e.currentTarget.select()}
        onBlur={() => actions.tidy(r.key)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !composing(e)) {
            actions.tidy(r.key);
            actions.move(r.key, "pinyin", 1); // Enter confirms and goes on to the next entry
          } else arrows(e, "pinyin");
        }}
      />
      <Readings entry={r} onPick={(i, v) => actions.pick(r.key, i, v)} t={t} />
      <span className="small ellipsis dict-status" title={messages.join("\n")}>
        {errors.length ? (
          <span className="bad-text"><AlertCircle size={12} /> {messages[0]}{messages.length > 1 ? ` +${messages.length - 1}` : ""}</span>
        ) : !r.word.trim() ? null : r.norm ? (
          <span className="ok-text"><Check size={12} /></span>
        ) : (
          <span className="faint">…</span>
        )}
      </span>
      <button className="btn ghost icon sm" title={t("delete")} onClick={() => actions.remove(r.key)}><Trash2 size={13} /></button>
    </div>
  );
});

/** Per-character readings of the test sentence. Memoized so editing the table does not re-render it. */
const PinyinGrid = memoize(function PinyinGrid({ test, aligned, selection, onCell, t }: {
  test: TestResult; aligned: boolean; selection: { a: number; b: number } | null; onCell: (i: number, shift: boolean) => void; t: Translate;
}) {
  const matchAt = useMemo(() => {
    const out: (Match | undefined)[] = [];
    if (aligned) for (const m of test.matches || []) for (let i = m.start; i < m.end; i++) out[i] = m;
    return out;
  }, [test, aligned]);
  return (
    <div className="pinyin-grid" style={{ flex: "1 1 auto" }}>
      {test.after.map((after, i) => {
        const before = test.before[i];
        const changed = before !== after;
        const match = matchAt[i];
        const isSelected = !!selection && i >= selection.a && i <= selection.b;
        return (
          <div
            key={i}
            className={`cell ${aligned ? "pickable" : ""} ${changed ? "changed" : ""} ${match ? "in-match" : ""} ${match?.start === i ? "m-start" : ""} ${match?.end === i + 1 ? "m-end" : ""} ${isSelected ? "selected" : ""}`}
            title={match ? t("dict_matched", { w: match.word }) : undefined}
            onMouseDown={(e) => e.shiftKey && e.preventDefault()}
            onClick={(e) => aligned && onCell(i, e.shiftKey)}
          >
            <span className={`py ${changed ? "before" : "spacer"}`}>{changed ? before : " "}</span>
            <span className={`py ${changed ? "after" : ""}`}>{after}</span>
            <span className="ch">{aligned ? test.chars[i] : ""}</span>
          </div>
        );
      })}
    </div>
  );
});

/** One chip per character; polyphonic characters get a dropdown of their readings. Readings that override the default are highlighted. */
function Readings({ entry, onPick, t }: { entry: Entry; onPick: (index: number, value: string) => void; t: Translate }) {
  const list = chars(entry.word);
  const current = syllables(entry);
  if (!list.length) return <span />;
  return (
    <div className="readings">
      {list.map((ch, i) => {
        const value = current[i] && current[i] !== "?" ? current[i] : "";
        const fallback = entry.default?.[i];
        const options = entry.candidates?.[i] ?? [];
        const all = value && !options.includes(value) ? [value, ...options] : options;
        const changed = !!fallback && !!value && value !== fallback;
        return (
          <span
            key={i}
            className={`reading ${changed ? "changed" : ""} ${!value ? "missing" : ""}`}
            title={fallback ? t("dict_default_is", { p: fallback }) : undefined}
          >
            <span className="ch">{ch}</span>
            {all.length > 1 ? (
              <select value={value} onChange={(e) => onPick(i, e.target.value)}>
                {!value && <option value="">?</option>}
                {all.map((o) => (
                  <option key={o} value={o}>{o === fallback && value !== o ? `${o} (${t("dict_default_tag")})` : o}</option>
                ))}
              </select>
            ) : (
              <span className="py">{value || "?"}</span>
            )}
          </span>
        );
      })}
    </div>
  );
}
