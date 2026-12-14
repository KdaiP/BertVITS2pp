import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { defaultRangeExtractor, useVirtualizer } from "@tanstack/react-virtual";
import { Check, ChevronDown, ChevronRight, Dices, Download, Unlink, FileDown, FileUp, ListMusic, Pause, Play, Plus, Redo2, RefreshCw, SkipBack, SkipForward, Sparkles, Square, Trash2, Undo2, X } from "lucide-react";
import { api, ApiError, copyText, del, download, post, put, saveBlob } from "../lib/api";
import { debounce, hms, secs } from "../lib/format";
import { useI18n, useT } from "../lib/i18n";
import { useConsumeParam } from "../lib/nav";
import { isActive, useLocal, useStore, type ModelInfo } from "../lib/store";
import { audio, usePlaying } from "../components/audio";
import { DeviceSelect, LanguageSelect, ModelSelect, TaskProgress, VoiceSelect } from "../components/controls";
import { AddModelButton, RefreshModelsButton } from "../components/AddModel";
import { ScriptEditor, type EditorHandle, type LineOp } from "../components/ScriptEditor";
import { errorText, NumberInput, Switch, useAction, useDialog, useToast } from "../components/ui";
import { cleanRole, cleanText, computeGaps, formatLine, identities, parseScript, renameRoleInLine, splitLine, type Item, type ScriptError, type SpeechItem } from "../lib/script";
import { playlist, usePlayState, usePlayTime, type Clip } from "../lib/playlist";

/** `auto`: bound by random assignment, so a later roll may replace it; picking a model or voice by hand clears it. */
type Role = { model?: string; device?: string; voice?: string; auto?: boolean; language?: string; pause?: number | null; seed?: number | null; params?: Record<string, number> };
type Project = { script: string; roles: Record<string, Role>; takes: Record<string, number>; settings: { normalize?: boolean; device?: string } };
type ServerLine = {
  index: number; kind: "speech" | "pause"; line: number; role?: string; text?: string; params?: Record<string, unknown>; seconds?: number;
  take_key?: string; key?: string; cached?: boolean; duration?: number | null; error?: string; seed?: number;
};
/** Server status plus the project snapshot it was computed for. */
type Status = { lines: ServerLine[]; unbound: string[]; task: string | null; script: string; rolesKey: string; takesKey: string };
type LineState = "cached" | "missing" | "checking" | "rendering" | "queued" | "error" | "pause";
type Invalid = { kind: "invalid"; line: number; message: string };
type View = { index: number; id: string; item: Item | Invalid; key?: string; duration?: number | null; error?: string; state: LineState; gap: number; dup: boolean };
type Filter = "all" | "missing" | "error";
type SaveState = "saved" | "dirty" | "saving" | "error";

const EMPTY: Project = { script: "", roles: {}, takes: {}, settings: { normalize: true } };
const SAMPLE = "@pause 0.4\n[旁白] 那天晚上，雨下得很大。\n[小明] 你听到了吗？\n[pause 1.5]\n[小红] 嗯……好像有人在敲门。\n[Tom lang=en] Who's there?\n";
const ROW = 34;
const enc = encodeURIComponent;

/**
 * Random voices for unbound roles: one candidate per model folder (its newest checkpoint; older checkpoints of the
 * same voice sound alike), spread over different models first, then over a model's speakers, skipping voices
 * other roles already use. Voices repeat only once every speaker is taken.
 */
function randomVoices(roles: string[], models: ModelInfo[], bound: Role[]): Record<string, { model: string; voice: string }> {
  const seen = new Set<string>();
  const picks: { id: string; n: number; taken: Set<number> }[] = [];
  for (const m of models) {
    if (seen.has(m.group) || (m.meta && m.meta.ok === false)) continue;
    seen.add(m.group);
    picks.push({ id: m.id, n: Math.max(1, m.meta?.num_speakers || 1), taken: new Set() });
  }
  if (!picks.length) return {};
  for (const r of bound) {
    const p = picks.find((x) => x.id === r.model);
    if (p && /^\d+$/.test(r.voice || "0")) p.taken.add(Number(r.voice || "0"));
  }
  const rand = (n: number) => Math.floor(Math.random() * n);
  const out: Record<string, { model: string; voice: string }> = {};
  for (const role of roles) {
    let free = picks.filter((p) => p.taken.size < p.n);
    if (!free.length) {
      picks.forEach((p) => p.taken.clear());
      free = picks;
    }
    const least = Math.min(...free.map((p) => p.taken.size));
    const options = free.filter((p) => p.taken.size === least);
    const p = options[rand(options.length)];
    let speaker = rand(p.n);
    if (p.taken.has(speaker)) {
      const rest = Array.from({ length: p.n }, (_, i) => i).filter((i) => !p.taken.has(i));
      speaker = rest[rand(rest.length)];
    }
    p.taken.add(speaker);
    out[role] = { model: p.id, voice: String(speaker) };
  }
  return out;
}

function clock(s: number) {
  const total = Math.max(0, Math.floor(s));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const sec = String(total % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}

/** Debounced, ordered project saves that can be flushed (project switch, tab close). */
function useSaver(setState: (s: SaveState) => void) {
  return useMemo(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let pending: [string, Project] | null = null;
    let chain: Promise<unknown> = Promise.resolve();
    const flush = (keepalive = false) => {
      clearTimeout(timer);
      if (!pending) return;
      const [name, p] = pending;
      pending = null;
      const body = JSON.stringify(p);
      const send = () =>
        fetch(`/api/dialogues/${enc(name)}`, {
          method: "PUT", body, headers: { "Content-Type": "application/json" }, credentials: "same-origin",
          keepalive: keepalive && body.length < 60000,
        }).then((r) => {
          if (!r.ok) throw new Error(String(r.status));
        });
      setState("saving");
      // Chain saves so an older body can never land after a newer one.
      chain = (keepalive ? send() : chain.then(send)).then(
        () => setState(pending ? "dirty" : "saved"),
        () => {
          if (!pending) pending = [name, p];
          setState("error");
        },
      );
    };
    return {
      schedule(name: string, p: Project) {
        pending = [name, p];
        setState("dirty");
        clearTimeout(timer);
        timer = setTimeout(() => flush(), 600);
      },
      flush,
      hasPending: () => !!pending,
    };
  }, [setState]);
}

export default function Dialogue() {
  const { t, lang } = useI18n();
  const toast = useToast();
  const dialog = useDialog();
  const { run, busy } = useAction();
  const { tasks, pool, system, models } = useStore();
  const [names, setNames] = useState<{ name: string }[]>([]);
  const [current, setCurrent] = useLocal<string>("dialogue-current", "");
  useConsumeParam("book", setCurrent); // opened from the task list
  const [project, setProject] = useState<Project | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [rendering, setRendering] = useState<Set<string>>(new Set());
  const [expanded, setExpanded] = useState<string | null>(null);
  const [cursorLine, setCursorLine] = useState(1);
  const [filter, setFilter] = useLocal<Filter>("dialogue-filter", "all");
  const [autoplay, setAutoplay] = useLocal<boolean>("dialogue-autoplay", true);
  const autoplayRef = useRef(autoplay);
  autoplayRef.current = autoplay;
  const [exporting, setExporting] = useState<string | null>(null);
  const [saveState, setSaveState] = useState<SaveState>("saved");
  const editor = useRef<EditorHandle>(null);
  const projectRef = useRef(project);
  projectRef.current = project;
  const currentRef = useRef(current);
  currentRef.current = current;
  const play = usePlayState();
  const single = usePlaying();
  const saver = useSaver(setSaveState);
  const poolRef = useRef(pool);
  poolRef.current = pool;

  const listNames = useCallback(() => api("/api/dialogues").then(setNames), []);
  useEffect(() => void listNames().catch(() => undefined), [listNames]);

  // Flush unsaved edits when leaving the page or closing the tab.
  useEffect(() => {
    const onHide = () => saver.flush(true);
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      if (!saver.hasPending()) return;
      saver.flush(true);
      e.preventDefault();
    };
    window.addEventListener("pagehide", onHide);
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => {
      window.removeEventListener("pagehide", onHide);
      window.removeEventListener("beforeunload", onBeforeUnload);
      saver.flush(true);
      playlist.stop();
      playlist.setClips([]);
    };
  }, [saver]);

  useEffect(() => {
    saver.flush();
    playlist.stop();
    setStatus(null);
    setProject(null);
    setTaskId(null);
    setSaveState("saved");
    if (!current) return;
    let alive = true;
    api<Project>(`/api/dialogues/${enc(current)}`)
      .then((p) => alive && setProject({ ...EMPTY, ...p, settings: { ...EMPTY.settings, ...p.settings } }))
      .catch((e) => {
        // Forget missing projects so recreating the same name triggers a fresh load.
        if (alive && e instanceof ApiError && e.status === 404) setCurrent("");
      });
    return () => {
      alive = false;
    };
  }, [current, saver, setCurrent]);

  const update = useCallback(
    (fn: (p: Project) => Project) =>
      setProject((p) => {
        if (!p) return p;
        const next = fn(p);
        saver.schedule(currentRef.current, next);
        return next;
      }),
    [saver],
  );

  const editorMessages = useMemo(
    () => ({ unbound: (r: string) => t("role_unbound", { role: r }), error: (e: ScriptError) => t(`err_${e.code}`, e.vars) }),
    [t],
  );

  // ---- parsing (local, instant) and cache status (server, debounced, latest response wins) ----
  const script = project?.script ?? "";
  const parsed = useMemo(() => parseScript(script), [script]);
  const ids = useMemo(() => identities(parsed.items), [parsed]);
  const rolesKey = useMemo(() => JSON.stringify(project?.roles ?? {}), [project?.roles]);
  const takesKey = useMemo(() => JSON.stringify(project?.takes ?? {}), [project?.takes]);

  const statusSeq = useRef(0);
  const statusAbort = useRef<AbortController | null>(null);
  const fetchStatus = useCallback(() => {
    const p = projectRef.current;
    const name = currentRef.current;
    if (!p || !name) return;
    const seq = ++statusSeq.current;
    statusAbort.current?.abort();
    const ctl = new AbortController();
    statusAbort.current = ctl;
    api<Omit<Status, "script" | "rolesKey" | "takesKey">>(`/api/dialogues/${enc(name)}/status`, { method: "POST", body: p, signal: ctl.signal })
      .then((s) => {
        if (seq !== statusSeq.current || name !== currentRef.current) return;
        setStatus({ ...s, script: p.script, rolesKey: JSON.stringify(p.roles), takesKey: JSON.stringify(p.takes) });
        if (s.task) setTaskId((id) => id ?? s.task);
      })
      .catch(() => undefined);
  }, []);
  const fetchStatusSoon = useMemo(() => debounce(fetchStatus, 250), [fetchStatus]);
  useEffect(() => {
    if (project) fetchStatusSoon();
  }, [script, rolesKey, takesKey, current, !!project]); // eslint-disable-line react-hooks/exhaustive-deps

  // Render-all task: found again after navigating away and back.
  const task = useMemo(
    () => tasks.find((x) => x.kind === "dialogue" && x.meta?.dialogue === current && (isActive(x) || x.id === taskId)),
    [tasks, current, taskId],
  );
  const renderingAll = isActive(task);
  useEffect(() => {
    if (task) fetchStatusSoon();
  }, [task?.progress?.completed, task?.status]); // eslint-disable-line react-hooks/exhaustive-deps

  // A status is "fresh" when it was computed with the current role bindings and takes; script edits alone keep
  // matching by line identity, so typing never makes the list flicker.
  const fresh = !!status && status.rolesKey === rolesKey && status.takesKey === takesKey;
  const serverById = useMemo(() => {
    const map = new Map<string, ServerLine>();
    if (!status) return map;
    const sids = identities(status.lines);
    status.lines.forEach((l, i) => sids[i] && map.set(sids[i]!, l));
    return map;
  }, [status]);
  const { gaps } = useMemo(() => computeGaps(parsed, (r) => project?.roles[r]?.pause), [parsed, rolesKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const taskLine = renderingAll ? (task?.progress?.line as number | undefined) : undefined;
  const views: View[] = useMemo(() => {
    const out: View[] = parsed.items.map((item, index): View => {
        if (item.kind === "pause") return { index, id: `p${item.line}`, item, state: "pause", gap: 0, dup: false };
        const id = ids[index]!;
        const s = serverById.get(id);
        const bound = !!project?.roles[item.role]?.model;
        let state: LineState;
        if (!bound) state = "error";
        else if (rendering.has(id)) state = "rendering";
        else if (!s || !fresh) state = "checking";
        else if (s.error) state = "error";
        else if (s.cached) state = "cached";
        else if (renderingAll) state = taskLine === item.line ? "rendering" : "queued";
        else state = "missing";
        return {
          index, id, item, key: s?.key, duration: s?.duration, state, gap: gaps.get(index) ?? 0, dup: !id.endsWith("\u00010"),
          error: !bound ? t("role_unbound", { role: item.role }) : s?.error,
        };
      });
    if (!parsed.errors.length) return out;
    // Syntax errors are listed too, so the "problems" filter shows every line that will not be spoken.
    const invalid = parsed.errors.map((e): View => ({
      index: -1, id: `e${e.line}`, item: { kind: "invalid", line: e.line, message: editorMessages.error(e) }, state: "error", gap: 0, dup: false,
    }));
    return [...out, ...invalid].sort((a, b) => a.item.line - b.item.line);
  }, [parsed, ids, serverById, fresh, rendering, renderingAll, taskLine, gaps, rolesKey, t]); // eslint-disable-line react-hooks/exhaustive-deps

  const speech = views.filter((v) => v.item.kind === "speech");
  const cachedCount = speech.filter((v) => v.state === "cached").length;
  const pendingCount = speech.length - cachedCount;
  const renderable = speech.filter((v) => v.state !== "cached" && !!project?.roles[(v.item as SpeechItem).role]?.model).length;
  const totalDuration = speech.reduce((a, v) => a + (v.state === "cached" ? v.duration || 0 : 0), 0);
  const unbound = parsed.roles.filter((r) => !project?.roles[r]?.model);
  const autoCount = parsed.roles.filter((r) => project?.roles[r]?.model && project.roles[r]!.auto).length;
  const rollable = unbound.length + autoCount > 0;
  const boundCount = Object.values(project?.roles || {}).filter((r) => r.model).length;
  const normalize = !!project?.settings.normalize;
  const urlFor = useCallback((key: string) => `/api/dialogues/${enc(current)}/cache/${key}.wav${normalize ? "?normalize=1" : ""}`, [current, normalize]);

  // ---- continuous playback ----
  const clips: Clip[] = useMemo(
    () => views.filter((v) => v.state === "cached" && v.key).map((v) => ({ id: v.id, line: v.item.line, url: urlFor(v.key!), duration: v.duration || 0, gap: v.gap })),
    [views, urlFor],
  );
  useEffect(() => playlist.setClips(clips), [clips]);

  // ---- actions ----
  const renderLine = useCallback(
    async (id: string, opts: { regenerate?: boolean; play?: boolean } = {}) => {
      const p = projectRef.current;
      const name = currentRef.current;
      if (!p || !name) return;
      // Index into the same script snapshot that is sent, so the server can never pick a shifted line.
      const items = parseScript(p.script).items;
      const index = identities(items).indexOf(id);
      if (index < 0) return toast(t("line_changed"), "error");
      const item = items[index] as SpeechItem;
      const model = p.roles[item.role]?.model;
      if (!model) return toast(t("role_unbound", { role: item.role }), "error");
      const loaded = poolRef.current;
      if (loaded && !loaded.models.some((m) => m.id === model) && !loaded.loading?.includes(model)) toast(t("first_render_loads"));
      setRendering((s) => new Set(s).add(id));
      try {
        const res = await post<{ key: string; take_key: string; duration: number; seed: number; takes: Record<string, number> }>(
          `/api/dialogues/${enc(name)}/line`, { project: p, index, regenerate: !!opts.regenerate },
        );
        if (name !== currentRef.current) return;
        // Patch the status right away instead of waiting for the next refresh.
        setStatus((s) => {
          if (!s) return s;
          const sids = identities(s.lines);
          const at = sids.indexOf(id);
          const lines = at < 0 ? s.lines : s.lines.map((l, i) => (i === at ? { ...l, key: res.key, take_key: res.take_key, cached: true, duration: res.duration, seed: res.seed, error: undefined } : l));
          return { ...s, lines, takesKey: opts.regenerate ? JSON.stringify(res.takes) : s.takesKey };
        });
        if (opts.regenerate) update((q) => ({ ...q, takes: res.takes }));
        else fetchStatusSoon();
        if (opts.play !== false && autoplayRef.current) audio.play(`/api/dialogues/${enc(name)}/cache/${res.key}.wav${p.settings.normalize ? "?normalize=1" : ""}`);
        return res.key;
      } catch (e) {
        toast(errorText(e), "error");
      } finally {
        setRendering((s) => {
          const n = new Set(s);
          n.delete(id);
          return n;
        });
      }
    },
    [t, toast, update, fetchStatusSoon],
  );

  const viewsRef = useRef(views);
  viewsRef.current = views;
  const previewLine = useCallback(
    (v: View) => {
      if (v.item.kind !== "speech") return;
      if (v.state === "cached" && v.key) audio.play(urlFor(v.key));
      else void renderLine(v.id);
    },
    [renderLine, urlFor],
  );
  const playFrom = useCallback((v: View) => {
    if (v.state === "cached") playlist.playFrom(v.id);
    else playlist.playFromLine(v.item.line);
  }, []);
  const speechAt = (line: number) => viewsRef.current.find((v) => v.item.kind === "speech" && v.item.line === line);
  const onRunLine = useCallback((line: number) => {
    const v = speechAt(line);
    if (v) previewLine(v);
  }, [previewLine]);
  const onPlayFrom = useCallback((line: number) => playlist.playFromLine(line), []);
  const regenerate = useCallback((v: View) => void renderLine(v.id, { regenerate: true }), [renderLine]);
  // Download one line (rendering it first if needed), loudness-normalized like the full export when enabled.
  const downloadLine = useCallback(
    async (v: View) => {
      if (v.item.kind !== "speech") return;
      const name = currentRef.current;
      const key = v.state === "cached" && v.key ? v.key : await renderLine(v.id, { play: false });
      if (!key || name !== currentRef.current) return;
      const clean = (x: string) => x.replace(/[\\/:*?"<>|\s]+/g, "_").replace(/^_+|_+$/g, "");
      const file = `${clean(name)}_${String(v.item.line).padStart(4, "0")}_${clean(v.item.role)}_${clean(v.item.text).slice(0, 24)}.wav`;
      try {
        await download(urlFor(key), undefined, file);
      } catch (e) {
        toast(errorText(e), "error");
      }
    },
    [renderLine, urlFor, toast],
  );
  const previewRole = useCallback(
    (role: string) => {
      const v = viewsRef.current.find((x) => x.item.kind === "speech" && x.item.role === role);
      if (v) previewLine(v);
    },
    [previewLine],
  );
  const gotoLine = useCallback((line: number) => editor.current?.goto(line), []);

  // Space toggles continuous playback when typing focus is elsewhere.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      const el = e.target as HTMLElement;
      if (el.closest("input, textarea, select, button, [contenteditable=true], .cm-editor")) return;
      e.preventDefault();
      playlist.toggle();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const create = async () => {
    const name = await dialog.prompt({ title: t("new_project"), placeholder: t("project_name") });
    if (!name) return;
    const saved = await run(() => put(`/api/dialogues/${enc(name)}`, { ...EMPTY, script: SAMPLE }));
    if (!saved) return;
    await listNames();
    setCurrent(name);
  };
  const remove = async () => {
    if (!(await dialog.confirm({ title: t("delete_project_q", { name: current }), danger: true, ok: t("delete") }))) return;
    await run(() => del(`/api/dialogues/${enc(current)}`));
    setCurrent("");
    listNames();
  };

  // The pool keeps one instance per model, so roles sharing a model share its device: picking a device updates
  // every role bound to that model, and binding a model picks up the device its other roles already use.
  const setRole = useCallback(
    (name: string, patch: Partial<Role>) =>
      update((p) => {
        const prev = p.roles[name] || {};
        const next: Role = { voice: "0", language: "chinese", ...prev, ...patch };
        if ("model" in patch || "voice" in patch) delete next.auto;
        const roles = { ...p.roles, [name]: next };
        if ("model" in patch && patch.model !== prev.model) {
          const sibling = Object.entries(p.roles).find(([k, r]) => k !== name && r.model && r.model === next.model);
          next.device = sibling?.[1].device;
        }
        if ("device" in patch && next.model) {
          for (const [k, r] of Object.entries(roles)) if (k !== name && r.model === next.model) roles[k] = { ...r, device: next.device };
        }
        if (!next.device) delete next.device;
        return { ...p, roles };
      }),
    [update],
  );
  // Rolls voices for unbound roles and re-rolls earlier random picks; roles bound by hand are kept.
  const assignRandom = () => {
    const p = projectRef.current;
    if (!p) return;
    const todo = parsed.roles.filter((r) => !p.roles[r]?.model || p.roles[r]?.auto);
    if (!todo.length) return;
    const kept = Object.entries(p.roles).filter(([k, r]) => r.model && !todo.includes(k)).map(([, r]) => r);
    // A few tries, keeping the one that changes the most re-rolled roles, so a re-roll rarely looks like a no-op.
    const before = (r: string) => (p.roles[r]?.model ? `${p.roles[r]!.model}\u0001${p.roles[r]!.voice || "0"}` : "");
    let picked: ReturnType<typeof randomVoices> = {};
    let best = -1;
    for (let i = 0; i < 24 && best < todo.length; i++) {
      const tryPick = randomVoices(todo, models, kept);
      const changed = todo.filter((r) => tryPick[r] && `${tryPick[r].model}\u0001${tryPick[r].voice}` !== before(r)).length;
      if (changed > best) [picked, best] = [tryPick, changed];
    }
    const n = Object.keys(picked).length;
    if (!n) return toast(t("no_models_to_assign"), "error");
    update((q) => {
      const roles = { ...q.roles };
      // Drop the old picks first so their stale devices are not inherited below.
      for (const name of Object.keys(picked)) roles[name] = { ...roles[name], model: undefined, device: undefined };
      for (const [name, { model, voice }] of Object.entries(picked)) {
        // Keep roles sharing a model on one device, as setRole does.
        const device = Object.values(roles).find((r) => r.model === model && r.device)?.device;
        const next: Role = { language: "chinese", ...roles[name], model, voice, auto: true };
        if (device) next.device = device;
        else delete next.device;
        roles[name] = next;
      }
      return { ...q, roles };
    });
    toast(t("random_assigned", { n }), "ok");
  };
  const unbindAll = async () => {
    if (!(await dialog.confirm({ title: t("unbind_all_q"), body: t("unbind_all_body"), danger: true, ok: t("unbind_all") }))) return;
    update((q) => {
      const roles: Record<string, Role> = {};
      for (const [name, r] of Object.entries(q.roles)) {
        const { model: _m, voice: _v, device: _d, auto: _a, ...rest } = r;
        roles[name] = rest;
      }
      return { ...q, roles };
    });
  };
  const removeRole = useCallback(
    (name: string) =>
      update((p) => {
        const next = { ...p.roles };
        delete next[name];
        return { ...p, roles: next };
      }),
    [update],
  );
  // Renaming rewrites the role on every line of the script (one undo step in the editor) and moves the role's
  // settings and saved takes along. Renaming onto an existing role merges into it and keeps that role's settings.
  const parsedRef = useRef(parsed);
  parsedRef.current = parsed;
  const renameRole = useCallback(
    async (from: string, raw: string) => {
      const to = cleanRole(raw);
      if (!to) return void toast(t("role_required"), "error");
      const p = projectRef.current;
      if (to === from || !p) return;
      if (parsedRef.current.roles.includes(to) || to in p.roles) {
        if (!(await dialog.confirm({ title: t("role_merge_q", { to }), body: t("role_merge_body", { from, to }), ok: t("role_merge") }))) return;
      }
      const q = projectRef.current;
      if (!q) return;
      const lines = q.script.split(/\r\n|\r|\n/);
      const ops: LineOp[] = [];
      lines.forEach((text, i) => {
        const next = renameRoleInLine(text, from, to);
        if (next !== null) ops.push({ line: i + 1, expected: text, lines: [next] });
      });
      let takes = q.takes;
      if (ops.length && Object.keys(q.takes).length) {
        const after = lines.map((text, i) => ops.find((o) => o.line === i + 1)?.lines[0] ?? text).join("\n");
        try {
          takes = (await post<{ takes: Record<string, number> }>("/api/dialogues/remap-takes", { before: q.script, after, takes: q.takes })).takes;
        } catch {
          // Keep the old takes: the renamed lines fall back to their default seeds, which only costs a re-render.
        }
        if (projectRef.current?.script !== q.script) return void toast(t("line_changed"), "error");
      }
      if (ops.length && !editor.current?.applyLines(ops)) return void toast(t("line_changed"), "error");
      update((x) => {
        const roles = { ...x.roles };
        const settings = roles[from];
        delete roles[from];
        if (settings && !roles[to]) roles[to] = settings;
        return { ...x, roles, takes: JSON.stringify(x.takes) === JSON.stringify(q.takes) ? takes : x.takes };
      });
      setExpanded((e) => (e === from ? to : e));
      if (ops.length) toast(t("role_renamed", { n: ops.length, to }), "ok");
    },
    [update, dialog, toast, t],
  );
  const bound = useCallback((role: string) => !!projectRef.current?.roles[role]?.model, []);
  const allRoles = useMemo(() => {
    const extra = Object.keys(project?.roles || {}).filter((r) => !parsed.roles.includes(r));
    return [...parsed.roles, ...extra];
  }, [parsed.roles, project?.roles]);
  const roleCounts = useMemo(() => {
    const counts = new Map<string, { total: number; done: number }>();
    for (const v of views) {
      if (v.item.kind !== "speech") continue;
      const c = counts.get(v.item.role) || { total: 0, done: 0 };
      c.total += 1;
      if (v.state === "cached") c.done += 1;
      counts.set(v.item.role, c);
    }
    return counts;
  }, [views]);

  const renderAll = () =>
    run(async () => {
      const res = await post(`/api/dialogues/${enc(current)}/render`, project);
      setTaskId(res.id);
    });
  const cancelRender = () => task && run(() => post(`/api/tasks/${task.id}/cancel`));
  const exportAs = async (format: string) => {
    setExporting(format);
    await run(() => download(`/api/dialogues/${enc(current)}/export`, { project, format, normalize }, `${current}.${format}`));
    setExporting(null);
  };

  const prompt = () => {
    const list = allRoles.join(lang === "zh" ? "、" : ", ") || (lang === "zh" ? "旁白、角色A、角色B" : "Narrator, A, B");
    const text =
      lang === "zh"
        ? `请把下面的内容改写成多人对话（有声书）脚本，严格遵守格式：\n- 一行一句：[角色名] 台词\n- 需要停顿时，单独一行写 [pause 秒数]，例如 [pause 1.5]\n- 可在角色名后加参数：lang=en（英文台词）、speed=1.1（语速）\n- 只能使用这些角色：${list}\n- 不要输出任何解释、标题或空行以外的内容\n\n示例：\n[旁白] 那天晚上，雨下得很大。\n[小明] 你听到了吗？\n[pause 1.2]\n[小红] 嗯……好像有人在敲门。\n\n内容：\n`
        : `Rewrite the content below as a multi-speaker script. Follow the format exactly:\n- One utterance per line: [Role] line\n- For a silence, put [pause seconds] on its own line, e.g. [pause 1.5]\n- Optional options after the role name: lang=zh|en|ja|ko, speed=1.1\n- Use only these roles: ${list}\n- Output the script only, without explanations or headings\n\nExample:\n[Narrator] It was raining hard that night.\n[Tom lang=en] Who's there?\n[pause 1.2]\n\nContent:\n`;
    copyText(text).then(() => toast(t("prompt_copied"), "ok"));
  };

  const importJson = async (file?: File) => {
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (typeof data.script !== "string") throw new Error("missing script");
      const name = (await dialog.prompt({ title: t("import_as"), value: file.name.replace(/\.json$/i, "") })) || "";
      if (!name) return;
      await put(`/api/dialogues/${enc(name)}`, { ...EMPTY, ...data });
      await listNames();
      setCurrent(name);
    } catch (e: any) {
      toast(e.message, "error");
    }
  };

  const bindingKey = JSON.stringify([lang, Object.entries(project?.roles || {}).map(([k, v]) => [k, !!v.model])]);
  const onScript = useCallback((s: string) => update((p) => ({ ...p, script: s })), [update]);
  const playingLine = play.active ? play.line : single ? views.find((v) => v.key && single.includes(v.key))?.item.line ?? null : null;
  const ffmpeg = !!system?.env?.ffmpeg?.ok;
  const exportBlocked = !fresh || pendingCount > 0 || !speech.length;

  return (
    <div className="page" style={{ maxWidth: 1680 }}>
      <div className="page-head">
        <select className="select" style={{ width: 220 }} value={current} onChange={(e) => setCurrent(e.target.value)}>
          <option value="">{t("select_project")}</option>
          {names.map((n) => <option key={n.name} value={n.name}>{n.name}</option>)}
        </select>
        <button className="btn icon" onClick={create} title={t("new_project")}><Plus size={15} /></button>
        {current && <button className="btn icon danger" onClick={remove} title={t("delete")}><Trash2 size={14} /></button>}
        {project && <SaveBadge state={saveState} onRetry={() => saver.flush()} />}
        <span className="grow" />
        <button className="btn sm" onClick={prompt}><Sparkles size={13} /> {t("copy_ai_prompt")}</button>
        <label className="btn sm"><FileUp size={13} /> {t("import")} JSON<input type="file" accept=".json" hidden onChange={(e) => importJson(e.target.files?.[0])} /></label>
        {project && (
          <button className="btn sm" title={t("export")} onClick={() => saveBlob(new Blob([JSON.stringify(project, null, 2)], { type: "application/json" }), `${current}.json`)}>
            <FileDown size={13} /> {t("export")} JSON
          </button>
        )}
      </div>

      {!project ? (
        <div className="card empty">
          <button className="btn primary" onClick={create}><Plus size={15} /> {t("new_project")}</button>
        </div>
      ) : (
        <div className="split-wide">
          <div className="stack">
            <div style={{ height: "calc(100vh - 400px)", minHeight: 320 }}>
              <ScriptEditor
                value={project.script}
                onChange={onScript}
                isBound={bound}
                bindingKey={bindingKey}
                placeholder={SAMPLE}
                messages={editorMessages}
                onCursorLine={setCursorLine}
                playing={playingLine}
                onRunLine={onRunLine}
                onPlayFrom={onPlayFrom}
                handle={editor}
              />
            </div>
            <div className="small faint" style={{ marginTop: -6 }}>{t("editor_hint")}</div>
            <div className="card flush">
              <div className="row line-filter" style={{ gap: 8 }}>
                <b className="small">{t("role")}</b>
                <span className="small faint num">
                  {parsed.roles.length}
                  {unbound.length > 0 && <span className="warn-text"> · {t("unbound_roles")} {unbound.length}</span>}
                </span>
                <span className="grow" />
                <button className="btn sm" disabled={!rollable} title={t("random_assign_hint")} onClick={assignRandom}>
                  <Dices size={13} style={rollable ? { color: "var(--accent)" } : undefined} />{" "}
                  {unbound.length ? t("random_assign", { n: unbound.length }) : autoCount ? t("random_reroll", { n: autoCount }) : t("all_roles_manual")}
                </button>
                <button className="btn sm ghost" disabled={!boundCount} title={t("unbind_all_hint")} onClick={unbindAll}>
                  <Unlink size={12} /> {t("unbind_all")}
                </button>
              </div>
              <table className="table">
                <thead>
                  <tr>
                    <th>{t("role")}</th>
                    <th><span className="row" style={{ gap: 4 }}>{t("model")}<RefreshModelsButton className="btn ghost icon sm" /></span></th>
                    <th>{t("voice")}</th>
                    <th style={{ width: 120 }}>{t("device")}</th>
                    <th style={{ width: 110 }}>{t("language")}</th>
                    <th style={{ width: 80 }}>{t("pause")}</th>
                    <th style={{ width: 60 }} />
                  </tr>
                </thead>
                <tbody>
                  {allRoles.map((name) => {
                    const counts = roleCounts.get(name);
                    const r = project.roles[name] || {};
                    return (
                      <RoleRow
                        key={name}
                        name={name}
                        role={r}
                        done={counts?.done ?? 0}
                        total={counts?.total ?? 0}
                        unbound={!r.model && !!counts}
                        unused={!counts}
                        expanded={expanded === name}
                        onExpand={setExpanded}
                        onChange={setRole}
                        onRemove={removeRole}
                        onRename={renameRole}
                        onPreview={previewRole}
                      />
                    );
                  })}
                  {allRoles.length === 0 && <tr><td colSpan={7} className="faint">—</td></tr>}
                </tbody>
              </table>
            </div>
          </div>

          <div className="stack">
            <div className="card stack" style={{ gap: 10 }}>
              <div className="row wrap">
                {renderingAll ? (
                  <button className="btn danger" onClick={cancelRender}><Square size={13} /> {task?.meta?.cancelling ? t("stopping") : t("stop_render")}</button>
                ) : (
                  <button
                    className="btn primary"
                    disabled={busy || !speech.length || (fresh && renderable === 0)}
                    onClick={renderAll}
                  >
                    <RefreshCw size={14} /> {fresh && renderable === 0 && speech.length ? t("all_rendered") : fresh ? t("render_missing", { n: renderable }) : t("render_all")}
                  </button>
                )}
                <span className="small muted num">{t("rendered_of", { done: cachedCount, total: speech.length })} · {hms(totalDuration)}</span>
                <span className="grow" />
                <span style={{ width: 150 }}>
                  <DeviceSelect className="select sm" value={project.settings.device || ""} onChange={(v) => update((p) => ({ ...p, settings: { ...p.settings, device: v || undefined } }))} />
                </span>
                <Switch checked={normalize} onChange={(v) => update((p) => ({ ...p, settings: { ...p.settings, normalize: v } }))} label={<span className="small">{t("loudness_norm")}</span>} />
                <Switch checked={autoplay} onChange={setAutoplay} label={<span className="small">{t("autoplay")}</span>} />
              </div>
              {task && (isActive(task) || task.status === "failed") && <TaskProgress task={task} />}
              {task && !isActive(task) && task.result?.failed > 0 && (
                <div className="small warn-text">{t("batch_result", { ok: task.result.lines - task.result.failed, failed: task.result.failed })}</div>
              )}
              {unbound.length > 0 && (
                <div className="row small warn-text" style={{ gap: 8 }}>
                  <span className="ellipsis">{t("unbound_roles")}: {unbound.join(", ")}</span>
                  <button className="btn sm" style={{ flex: "none" }} title={t("random_assign_hint")} onClick={assignRandom}>
                    <Dices size={12} /> {t("random_assign_short")}
                  </button>
                </div>
              )}
              <PlayerBar views={views} clips={clips} skipped={speech.length - clips.length} onLocate={gotoLine} />
              <div className="row wrap" style={{ gap: 6 }}>
                {["wav", ...(ffmpeg ? ["mp3"] : []), "zip", "srt", "lrc"].map((f) => (
                  <button key={f} className="btn sm" disabled={exportBlocked || !!exporting} title={pendingCount ? t("export_missing", { n: pendingCount }) : undefined} onClick={() => exportAs(f)}>
                    {exporting === f ? <span className="dot run" /> : <Download size={12} />} {f.toUpperCase()}
                  </button>
                ))}
                {exporting && <span className="small muted">{t("exporting")}</span>}
              </div>
            </div>
            <LineList
              views={views}
              filter={filter}
              setFilter={setFilter}
              cursorLine={cursorLine}
              playingId={play.active ? play.id : null}
              single={single}
              urlFor={urlFor}
              onPreview={previewLine}
              onRegenerate={regenerate}
              onPlayFrom={playFrom}
              onDownload={downloadLine}
              editor={editor}
              roles={allRoles}
            />
          </div>
        </div>
      )}
    </div>
  );
}

function SaveBadge({ state, onRetry }: { state: SaveState; onRetry: () => void }) {
  const t = useT();
  if (state === "error") return <button className="chip bad" onClick={onRetry}>{t("save_failed")} · ↻</button>;
  const label = state === "saved" ? t("saved") : state === "saving" ? t("saving") : t("unsaved");
  return <span className={`chip ${state === "saved" ? "" : "accent"}`}>{label}</span>;
}

function PlayerBar({ views, clips, skipped, onLocate }: { views: View[]; clips: Clip[]; skipped: number; onLocate: (line: number) => void }) {
  const t = useT();
  const state = usePlayState();
  const time = usePlayTime();
  const current = state.active ? views.find((v) => v.id === state.id) : undefined;
  const item = current?.item.kind === "speech" ? current.item : null;
  const disabled = !clips.length;
  return (
    <div className={`player ${state.active ? "active" : ""}`}>
      <div className="row" style={{ gap: 4 }}>
        <button className="btn icon sm ghost" disabled={disabled} title={t("player_prev")} onClick={() => playlist.step(-1)}><SkipBack size={13} /></button>
        <button className={`btn icon ${state.playing ? "on" : ""}`} disabled={disabled} title={state.playing ? t("player_pause") : t("player_play")} onClick={() => playlist.toggle()}>
          {state.playing ? <Pause size={15} /> : <Play size={15} />}
        </button>
        <button className="btn icon sm ghost" disabled={disabled} title={t("player_next")} onClick={() => playlist.step(1)}><SkipForward size={13} /></button>
        <button className="btn icon sm ghost" disabled={!state.active} title={t("player_stop")} onClick={() => playlist.stop()}><Square size={12} /></button>
        <div className="player-now ellipsis" onClick={() => item && onLocate(item.line)} style={{ cursor: item ? "pointer" : "default" }}>
          {item ? (
            <>
              <span className="faint num">{item.line}</span> <b>{item.role}</b> <span className="muted now-text">{item.text}</span>
            </>
          ) : (
            <span className="faint now-text">{disabled ? t("player_idle") : skipped > 0 ? t("player_skips", { n: skipped }) : <><ListMusic size={12} /> {t("player_play")}</>}</span>
          )}
        </div>
        <span className="small muted num" style={{ flex: "none" }}>{clock(time.elapsed)} / {clock(time.total)}</span>
      </div>
      <div
        className="player-track"
        onClick={(e) => {
          if (disabled || !time.total) return;
          const box = e.currentTarget.getBoundingClientRect();
          playlist.seek(((e.clientX - box.left) / box.width) * time.total);
        }}
      >
        <i style={{ width: `${time.total ? Math.min(100, (time.elapsed / time.total) * 100) : 0}%` }} />
      </div>
    </div>
  );
}

/** Field values of an inline edit; `original` is the script line as read when editing started. */
type Edit =
  | { kind: "speech"; line: number; original: string; role: string; options: string[]; text: string }
  | { kind: "pause"; line: number; original: string; seconds: string }
  | { kind: "raw"; line: number; original: string; raw: string }
  | { kind: "new"; after: number; role: string; text: string };
/** What the list is editing. `token` tells edits apart, so a late blur cannot commit a finished one again.
 * `caret`: where the text cursor starts (default: the end). */
type Target = { token: number; edit: Edit; field: "role" | "text"; caret?: number };
/** split: Shift+Enter at the cursor; join: Backspace at the start of the text; paste: text with line breaks. */
type Action = { kind: "split"; start: number; end: number } | { kind: "join" } | { kind: "paste"; pieces: string[]; start: number; end: number };
/** exit: Enter; blur: focus left the row; below: save and add a line under it; prev/next: save and edit the neighbour. */
type Move = "exit" | "blur" | "below" | "prev" | "next";
type Row = View | { draft: true };
/** A row being dragged: its script line, the slot it would drop into (0 = above the first row) and the pointer's y in the list. */
type Drag = { line: number; label: string; slot: number; y: number };
const ROLE_LIST = "dialogue-role-list";
let editTokens = 0;

/** Read a script line into edit fields (speech: role + text; pause: seconds; anything else: the raw line). */
function readLine(line: number, raw: string): Edit {
  const item = parseScript(raw).items[0];
  const parts = item?.kind === "speech" ? splitLine(raw) : null;
  if (parts) return { kind: "speech", line, original: raw, ...parts };
  if (item?.kind === "pause") return { kind: "pause", line, original: raw, seconds: String(item.seconds) };
  return { kind: "raw", line, original: raw, raw: raw.trim() };
}

function LineList({ views, filter, setFilter, cursorLine, playingId, single, urlFor, onPreview, onRegenerate, onPlayFrom, onDownload, editor, roles }: {
  views: View[]; filter: Filter; setFilter: (f: Filter) => void; cursorLine: number; playingId: string | null; single: string | null;
  urlFor: (key: string) => string; onPreview: (v: View) => void; onRegenerate: (v: View) => void; onPlayFrom: (v: View) => void;
  onDownload: (v: View) => void; editor: React.RefObject<EditorHandle | null>; roles: string[];
}) {
  const t = useT();
  const toast = useToast();
  const scroller = useRef<HTMLDivElement>(null);
  const [target, setTargetState] = useState<Target | null>(null);
  const targetRef = useRef<Target | null>(null);
  const setTarget = useCallback((x: Target | null) => {
    targetRef.current = x;
    setTargetState(x);
  }, []);
  const visible = useMemo(
    () => (filter === "all" ? views : views.filter((v) => (filter === "error" ? v.state === "error" : v.item.kind === "speech" && v.state !== "cached"))),
    [views, filter],
  );
  const draftAfter = target?.edit.kind === "new" ? target.edit.after : null;
  // The draft of a new line sits right after the line it will be inserted after.
  const rows: Row[] = useMemo(() => {
    if (draftAfter === null) return visible;
    const at = visible.findIndex((v) => v.item.line > draftAfter);
    const out: Row[] = [...visible];
    out.splice(at < 0 ? out.length : at, 0, { draft: true });
    return out;
  }, [visible, draftAfter]);
  const rowsRef = useRef(rows);
  rowsRef.current = rows;
  const inner = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  const endDrag = useRef<(() => void) | null>(null);
  useEffect(() => () => endDrag.current?.(), []);
  const editLine = target && target.edit.kind !== "new" ? target.edit.line : null;
  const editIndex = draftAfter !== null ? rows.findIndex((r) => "draft" in r) : editLine !== null ? rows.findIndex((r) => !("draft" in r) && r.item.line === editLine) : -1;
  const counts = useMemo(() => ({
    missing: views.filter((v) => v.item.kind === "speech" && v.state !== "cached").length,
    error: views.filter((v) => v.state === "error").length,
  }), [views]);
  // The row being edited grows with its text; the list measures it again whenever its height changes.
  const [editHeight, setEditHeight] = useState(ROW);
  const virtual = useVirtualizer({
    count: rows.length, getScrollElement: () => scroller.current, estimateSize: (i) => (i === editIndex ? editHeight : ROW), overscan: 10,
    // Keep the row being edited mounted while it is scrolled away, so its input keeps focus and text.
    rangeExtractor: (range) => {
      const out = defaultRangeExtractor(range);
      return editIndex >= 0 && !out.includes(editIndex) ? [...out, editIndex].sort((a, b) => a - b) : out;
    },
  });

  // The row under the editor cursor: the last row starting at or before the cursor line.
  const cursorIndex = useMemo(() => {
    let found = -1;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if ("draft" in r) continue;
      if (r.item.line > cursorLine) break;
      found = i;
    }
    return found;
  }, [rows, cursorLine]);
  const playingIndex = useMemo(
    () => rows.findIndex((r) => !("draft" in r) && (playingId ? r.id === playingId : !!single && !!r.key && single.includes(r.key))),
    [rows, playingId, single],
  );
  useEffect(() => {
    if (cursorIndex >= 0 && editIndex < 0) virtual.scrollToIndex(cursorIndex, { align: "auto" });
  }, [cursorIndex]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (playingIndex >= 0 && editIndex < 0) virtual.scrollToIndex(playingIndex, { align: "auto" });
  }, [playingIndex]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (editIndex >= 0) virtual.scrollToIndex(editIndex, { align: "auto" });
  }, [editIndex, target?.token]); // eslint-disable-line react-hooks/exhaustive-deps
  useLayoutEffect(() => virtual.measure(), [editIndex, editHeight]); // eslint-disable-line react-hooks/exhaustive-deps

  /** Select a line without taking focus away from the list: moves the editor cursor (and so the highlight). */
  const locate = useCallback((line: number) => editor.current?.goto(line, false), [editor]);
  const focusList = () => scroller.current?.focus({ preventScroll: true });

  /** Role for a line added after `line`: the closest speech line at or before it, else the first role. */
  const viewsRef = useRef(views);
  viewsRef.current = views;
  const roleBefore = useCallback(
    (line: number) => {
      let role = "";
      for (const v of viewsRef.current) {
        if (v.item.line > line) break;
        if (v.item.kind === "speech") role = v.item.role;
      }
      return role || roles[0] || "";
    },
    [roles],
  );
  const beginEdit = useCallback(
    (line: number, field: "role" | "text" = "text", caret?: number) => {
      const raw = editor.current?.lineText(line);
      if (raw == null) return;
      locate(line);
      setTarget({ token: ++editTokens, edit: readLine(line, raw), field, caret });
    },
    [editor, locate, setTarget],
  );
  const addAfter = useCallback(
    (line: number, role?: string) => setTarget({ token: ++editTokens, edit: { kind: "new", after: line, role: role ?? roleBefore(line), text: "" }, field: "text" }),
    [roleBefore, setTarget],
  );
  const onEdit = useCallback((v: View, field: "role" | "text", caret?: number) => beginEdit(v.item.line, field, caret), [beginEdit]);
  const onAddAfter = useCallback((line: number) => addAfter(line), [addAfter]);
  const remove = useCallback(
    (v: View) => {
      const h = editor.current;
      const raw = h?.lineText(v.item.line);
      if (raw == null || !h!.deleteLine(v.item.line, raw)) return toast(t("line_changed"), "error");
      const cur = targetRef.current?.edit;
      if (cur && cur.kind !== "new" && cur.line === v.item.line) setTarget(null);
      toast(t("line_deleted", { n: v.item.line }));
    },
    [editor, toast, t, setTarget],
  );
  const cancel = useCallback(() => {
    setTarget(null);
    focusList();
  }, [setTarget]);

  /** Move a script line right before line `before`; the moved line becomes the selected one. */
  const moveTo = useCallback(
    (line: number, raw: string, before: number) => {
      if (editor.current?.moveLine(line, raw, before) == null) return toast(t("line_changed"), "error");
      focusList();
    },
    [editor, toast, t],
  );
  /** Dropping into slot `slot` (0 = above the first row) puts the line right after the row above the slot, so
   * with a filter on it lands next to the line it was dropped under, whatever hidden lines lie between. */
  const dropAt = useCallback(
    (line: number, raw: string, slot: number) => {
      const rs = rowsRef.current.filter((r): r is View => !("draft" in r));
      const from = rs.findIndex((r) => r.item.line === line);
      if (from < 0 || slot < 0 || slot > rs.length || slot === from || slot === from + 1) return;
      moveTo(line, raw, slot === 0 ? rs[0].item.line : rs[slot - 1].item.line + 1);
    },
    [moveTo],
  );
  // Rows drag with the mouse from anywhere that is not a button (after a few pixels, so clicks still edit and
  // select); touch drags only by the line number, so swiping still scrolls the list. Near the edges the list scrolls.
  const startDrag = useCallback(
    (v: View, e: React.PointerEvent) => {
      const el = e.target as HTMLElement;
      if (e.button !== 0 || targetRef.current || endDrag.current || el.closest("button, input, .insert-zone")) return;
      if (e.pointerType !== "mouse" && !el.closest(".line-num")) return;
      const line = v.item.line;
      const raw = editor.current?.lineText(line);
      if (raw == null) return;
      const label = v.item.kind === "speech" ? `${v.item.role} · ${v.item.text}` : raw.trim();
      const x0 = e.clientX;
      const y0 = e.clientY;
      let lastY = y0;
      let started = false;
      let slot = -1;
      let raf = 0;
      const place = () => {
        const box = inner.current?.getBoundingClientRect();
        if (!box) return;
        const n = rowsRef.current.length;
        const y = Math.min(Math.max(lastY - box.top, ROW / 2), n * ROW - ROW / 2);
        slot = Math.min(Math.max(Math.round((lastY - box.top) / ROW), 0), n);
        setDrag((d) => (d ? { ...d, slot, y } : { line, label, slot, y }));
      };
      const tick = () => {
        const box = scroller.current?.getBoundingClientRect();
        if (box) {
          const edge = 40;
          const over = lastY < box.top + edge ? lastY - box.top - edge : lastY > box.bottom - edge ? lastY - box.bottom + edge : 0;
          if (over) {
            scroller.current!.scrollTop += Math.sign(over) * Math.min(24, Math.ceil(Math.abs(over) / 3));
            place();
          }
        }
        raf = requestAnimationFrame(tick);
      };
      const onMove = (ev: PointerEvent) => {
        lastY = ev.clientY;
        if (!started) {
          if (Math.abs(ev.clientX - x0) < 5 && Math.abs(ev.clientY - y0) < 5) return;
          started = true;
          window.getSelection()?.removeAllRanges();
          document.body.classList.add("line-dragging");
          raf = requestAnimationFrame(tick);
        }
        ev.preventDefault();
        place();
      };
      const finish = (drop: boolean) => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onCancel);
        window.removeEventListener("keydown", onKey, true);
        cancelAnimationFrame(raf);
        document.body.classList.remove("line-dragging");
        endDrag.current = null;
        setDrag(null);
        if (!started) return;
        // The click that ends a drag must not also select or edit the row under the pointer.
        const swallow = (ev: Event) => {
          ev.stopPropagation();
          ev.preventDefault();
        };
        window.addEventListener("click", swallow, true);
        setTimeout(() => window.removeEventListener("click", swallow, true), 0);
        if (drop && slot >= 0) dropAt(line, raw, slot);
      };
      const onUp = () => finish(true);
      const onCancel = () => finish(false);
      const onKey = (ev: KeyboardEvent) => {
        if (ev.key !== "Escape" || !started) return;
        ev.preventDefault();
        ev.stopPropagation();
        finish(false);
      };
      window.addEventListener("pointermove", onMove, { passive: false });
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onCancel);
      window.addEventListener("keydown", onKey, true);
      endDrag.current = () => finish(false);
    },
    [editor, dropAt],
  );

  const commit = useCallback(
    (e: Edit, move: Move, token: number, caret?: number) => {
      if (targetRef.current?.token !== token) return;
      const h = editor.current;
      if (!h) return;
      const fail = (message: string) => {
        toast(message, "error");
        if (move === "blur") setTarget(null); // focus is gone; keep the script as it was
      };
      let line: number; // where the edited line now is
      let inserted = false;
      let role = "";
      if (e.kind === "new") {
        role = cleanRole(e.role);
        const text = cleanText(e.text);
        if (!text) {
          // An empty draft is simply dropped; arrows still move on from where it was.
          if (move !== "prev" && move !== "next") return cancel();
          line = e.after;
        } else {
          if (!role) return fail(t("role_required"));
          if (!h.insertAfter(e.after, formatLine(role, [], text))) return fail(t("line_changed"));
          line = e.after + 1;
          inserted = true;
        }
      } else {
        let next: string;
        if (e.kind === "speech") {
          role = cleanRole(e.role);
          if (!role) return fail(t("role_required"));
          if (!cleanText(e.text)) return fail(t("text_required"));
          next = formatLine(role, e.options, e.text);
        } else if (e.kind === "pause") {
          const n = Number(e.seconds.replace(/[s秒]+$/, ""));
          if (!e.seconds.trim() || !(n >= 0 && n <= 60)) return fail(t("err_pause_range"));
          next = `[pause ${n}]`;
        } else next = cleanText(e.raw);
        if (next !== e.original.trim() && !h.replaceLine(e.line, e.original, next)) {
          setTarget(null);
          return toast(t("line_changed"), "error");
        }
        line = e.line;
      }
      if (move === "blur") return setTarget(null);
      if (move === "exit") {
        setTarget(null);
        locate(line);
        return focusList();
      }
      if (move === "below") return addAfter(line, role || undefined);
      // prev/next among the rows on screen (shifted by one below an inserted line).
      const shifted = visible.map((v) => (inserted && v.item.line >= line ? v.item.line + 1 : v.item.line));
      const from = e.kind === "new" && !inserted ? line + 0.5 : line;
      const neighbour = move === "prev" ? [...shifted].reverse().find((l) => l < from) : shifted.find((l) => l > from);
      if (neighbour === undefined) {
        setTarget(null);
        locate(line);
        return focusList();
      }
      beginEdit(neighbour, targetRef.current?.field ?? "text", caret);
    },
    [editor, toast, t, setTarget, cancel, locate, addAfter, beginEdit, visible],
  );

  /** Ops that write `lines` in place of the edited line, or for a draft after the line it follows; `first` is
   * where the first of them lands. */
  const place = useCallback(
    (e: Edit, lines: string[]): { ops: LineOp[]; first: number } | null => {
      const h = editor.current;
      if (!h) return null;
      if (e.kind !== "new") {
        const same = lines.length === 1 && lines[0] === e.original.trim();
        return { ops: same ? [] : [{ line: e.line, expected: e.original, lines }], first: e.line };
      }
      if (!lines.length) return { ops: [], first: e.after + 1 };
      if (e.after === 0) {
        const top = h.lineText(1) ?? "";
        const empty = top === "" && h.lineText(2) == null;
        return { ops: [{ line: 1, expected: top, lines: empty ? lines : [...lines, top] }], first: 1 };
      }
      const prev = h.lineText(e.after);
      return prev == null ? null : { ops: [{ line: e.after, expected: prev, lines: [prev, ...lines] }], first: e.after + 1 };
    },
    [editor],
  );
  const write = useCallback(
    (ops: LineOp[] | undefined) => {
      if (ops && (!ops.length || editor.current?.applyLines(ops))) return true;
      toast(t("line_changed"), "error");
      setTarget(null);
      return false;
    },
    [editor, toast, t, setTarget],
  );

  const act = useCallback(
    (e: Edit, a: Action, token: number) => {
      if (targetRef.current?.token !== token || (e.kind !== "speech" && e.kind !== "new")) return;
      const h = editor.current;
      if (!h) return;
      const role = cleanRole(e.role);
      const options = e.kind === "speech" ? e.options : [];
      const from = e.kind === "new" ? e.after + 0.5 : e.line;
      const above = [...visible].reverse().find((v) => v.item.line < from);

      if (a.kind === "split") {
        const head = cleanText(e.text.slice(0, a.start));
        const tail = cleanText(e.text.slice(a.end));
        // At the end of the text this is "add a line below"; in the middle the text after the cursor moves to it.
        if (!tail || (!head && e.kind === "new")) return commit(e, "below", token);
        if (!role) return toast(t("role_required"), "error");
        if (!head) {
          // At the start: keep the line and open a new one above it.
          const p = place(e, [formatLine(role, options, tail)]);
          if (p && write(p.ops)) addAfter(p.first - 1, role);
          return;
        }
        const p = place(e, [formatLine(role, options, head), formatLine(role, options, tail)]);
        if (p && write(p.ops)) beginEdit(p.first + 1, "text", 0);
        return;
      }

      if (a.kind === "join") {
        const text = cleanText(e.text);
        if (!text) {
          // Backspace in an empty line removes it and carries on at the end of the line above.
          if (e.kind === "speech" && !write([{ line: e.line, expected: e.original, lines: [] }])) return;
          if (above) beginEdit(above.item.line);
          else cancel();
          return;
        }
        // Otherwise it joins the line above when that is the same role's speech.
        if (above?.item.kind !== "speech") return;
        const prevRaw = h.lineText(above.item.line);
        const prev = prevRaw != null ? splitLine(prevRaw) : null;
        if (!prev || cleanRole(prev.role) !== role) return;
        const glue = /[\x21-\x7e]$/.test(prev.text) && /^[A-Za-z0-9]/.test(text) ? " " : "";
        const ops: LineOp[] = [{ line: above.item.line, expected: prevRaw!, lines: [formatLine(prev.role, prev.options, prev.text + glue + text)] }];
        if (e.kind === "speech") ops.push({ line: e.line, expected: e.original, lines: [] });
        if (write(ops)) beginEdit(above.item.line, "text", prev.text.length + glue.length);
        return;
      }

      // Pasting several lines: the first joins the text at the cursor, the rest become lines of the same role
      // (lines already written as script lines, like "[role] text" or "[pause 1]", are kept as they are).
      const scripty = (x: string) => /^([[【［@＠#]|\/\/)/.test(x);
      const pieces = [...a.pieces];
      let head = e.text.slice(0, a.start);
      if (!scripty(pieces[0])) head += pieces.shift();
      const tail = e.text.slice(a.end);
      const out: string[] = [];
      let plain = false;
      const speech = (opts: string[], text: string) => {
        plain = true;
        return formatLine(role, opts, text);
      };
      let focus = { at: 0, caret: undefined as number | undefined };
      if (cleanText(head)) {
        out.push(speech(options, head));
        focus = { at: 0, caret: cleanText(head).length };
      }
      let rest = tail;
      pieces.forEach((x, i) => {
        if (scripty(x)) out.push(x);
        else if (i === pieces.length - 1 && cleanText(rest)) {
          out.push(speech([], x + rest));
          rest = "";
        } else out.push(speech([], x));
        focus = { at: out.length - 1, caret: scripty(x) ? undefined : x.length };
      });
      if (cleanText(rest)) {
        // The last pasted line was a script line: the text after the cursor follows it on a line of its own.
        out.push(speech([], rest));
        focus = { at: out.length - 1, caret: 0 };
      }
      if (!role && plain) return toast(t("role_required"), "error");
      const p = place(e, out);
      if (p && write(p.ops)) beginEdit(p.first + focus.at, "text", focus.caret);
    },
    [editor, toast, t, visible, place, write, commit, addAfter, beginEdit, cancel],
  );

  // List keys (when the list itself has focus): arrows select, Enter edits, Shift+Enter adds below, Delete removes.
  const onListKey = (e: React.KeyboardEvent) => {
    if (e.target !== e.currentTarget || e.ctrlKey || e.metaKey) return;
    const current = cursorIndex >= 0 ? (rows[cursorIndex] as View) : null;
    // Alt+↑/↓ moves the selected line past its neighbour on screen, like dragging it one row.
    if (e.altKey) {
      if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
      e.preventDefault();
      const raw = current && !target ? editor.current?.lineText(current.item.line) : null;
      if (current && raw != null) dropAt(current.item.line, raw, e.key === "ArrowUp" ? cursorIndex - 1 : cursorIndex + 2);
      return;
    }
    const step = (d: number) => {
      let i = cursorIndex < 0 ? (d > 0 ? -1 : rows.length) : cursorIndex;
      do i += d;
      while (i >= 0 && i < rows.length && "draft" in rows[i]);
      const r = rows[i];
      if (r && !("draft" in r)) locate(r.item.line);
    };
    if (e.key === "ArrowDown" || e.key === "ArrowUp") step(e.key === "ArrowDown" ? 1 : -1);
    else if ((e.key === "Enter" || e.key === "F2") && e.shiftKey) addAfter(current ? current.item.line : 0);
    else if (e.key === "Enter" || e.key === "F2") {
      if (current) beginEdit(current.item.line);
      else addAfter(0);
    } else if (e.key === "Delete" && current) remove(current);
    else return;
    e.preventDefault();
  };

  return (
    <div className="card flush">
      <datalist id={ROLE_LIST}>{roles.map((r) => <option key={r} value={r} />)}</datalist>
      <div className="row line-filter" style={{ gap: 6 }}>
        <div className="seg">
          {(["all", "missing", "error"] as Filter[]).map((f) => (
            <button key={f} className={filter === f ? "active" : ""} onClick={() => setFilter(f)}>
              {t(`filter_${f}`)}
              {f !== "all" && counts[f] > 0 ? ` ${counts[f]}` : ""}
            </button>
          ))}
        </div>
        <span className="grow" />
        <button className="btn ghost icon sm" title={`${t("undo")} (Ctrl+Z)`} onClick={() => editor.current?.undo()}><Undo2 size={13} /></button>
        <button className="btn ghost icon sm" title={`${t("redo")} (Ctrl+Shift+Z)`} onClick={() => editor.current?.redo()}><Redo2 size={13} /></button>
        <button className="btn sm" title={t("add_line_hint")} onClick={() => addAfter(views.length ? Math.max(...views.map((v) => v.item.line)) : 0)}>
          <Plus size={13} /> {t("add_line")}
        </button>
      </div>
      <div
        ref={scroller}
        className={`vlist line-list ${drag ? "drag-active" : ""}`}
        tabIndex={0}
        onKeyDown={onListKey}
        onKeyDownCapture={(e) => {
          // Ctrl+Z inside the list (not in a field) undoes script edits too.
          if (e.target !== e.currentTarget || !(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "z") return;
          e.preventDefault();
          if (e.shiftKey) editor.current?.redo();
          else editor.current?.undo();
        }}
        style={{ height: "calc(100vh - 444px)", minHeight: 220 }}
      >
        {rows.length === 0 ? (
          <div className="empty small faint" style={{ padding: 24 }}>{views.length ? t("no_matching_lines") : t("no_lines")}</div>
        ) : (
          <div ref={inner} style={{ height: virtual.getTotalSize(), position: "relative" }}>
            {drag && (() => {
              const from = rows.findIndex((r) => !("draft" in r) && r.item.line === drag.line);
              const still = drag.slot === from || drag.slot === from + 1;
              return (
                <>
                  {!still && <div className="drop-line" style={{ transform: `translateY(${drag.slot * ROW - 1}px)` }} />}
                  <div className="line-ghost small" style={{ transform: `translateY(${Math.round(drag.y - ROW / 2)}px)` }}>
                    <span className="ellipsis">{drag.label}</span>
                  </div>
                </>
              );
            })()}
            {virtual.getVirtualItems().map((row) => {
              const r = rows[row.index];
              if ("draft" in r || (editLine !== null && r.item.line === editLine)) {
                if (!target) return null;
                return <LineEditor key={target.token} target={target} top={row.start} onCommit={commit} onAction={act} onCancel={cancel} onHeight={setEditHeight} />;
              }
              const prev = row.index > 0 ? rows[row.index - 1] : null;
              return (
                <LineRow
                  key={r.id}
                  v={r}
                  top={row.start}
                  insertAfter={prev && !("draft" in prev) ? prev.item.line : null}
                  cursor={row.index === cursorIndex}
                  playing={row.index === playingIndex}
                  singleOn={!!single && !!r.key && single === urlFor(r.key)}
                  onLocate={locate}
                  onPreview={onPreview}
                  onRegenerate={onRegenerate}
                  onPlayFrom={onPlayFrom}
                  onDownload={onDownload}
                  onEdit={onEdit}
                  onAddAfter={onAddAfter}
                  onDelete={remove}
                  dragging={drag?.line === r.item.line}
                  onDragStart={startDrag}
                />
              );
            })}
          </div>
        )}
      </div>
      <div className="line-keys small faint">{target ? t("line_keys_editing") : t("line_keys")}</div>
    </div>
  );
}

/** Text offset under a click in a row's text, so editing starts with the cursor there. */
function caretAt(e: React.MouseEvent): number | undefined {
  const d = document as Document & {
    caretPositionFromPoint?: (x: number, y: number) => { offsetNode: Node; offset: number } | null;
    caretRangeFromPoint?: (x: number, y: number) => Range | null;
  };
  const pos = d.caretPositionFromPoint?.(e.clientX, e.clientY);
  const at = pos ? { node: pos.offsetNode, offset: pos.offset } : (() => {
    const r = d.caretRangeFromPoint?.(e.clientX, e.clientY);
    return r ? { node: r.startContainer, offset: r.startOffset } : null;
  })();
  return at && at.node.nodeType === Node.TEXT_NODE && e.currentTarget.contains(at.node) ? at.offset : undefined;
}

/** Top of the cursor at `pos` in a wrapping textarea, measured on a hidden copy with the same box and font. */
let mirror: HTMLDivElement | null = null;
function caretTop(el: HTMLTextAreaElement, pos: number): number {
  if (!mirror) {
    mirror = document.createElement("div");
    mirror.setAttribute("aria-hidden", "true");
    document.body.appendChild(mirror);
  }
  const cs = getComputedStyle(el);
  Object.assign(mirror.style, {
    position: "absolute", visibility: "hidden", left: "-9999px", top: "0", boxSizing: "border-box", width: `${el.offsetWidth}px`,
    whiteSpace: "pre-wrap", overflowWrap: "break-word", wordBreak: cs.wordBreak, font: cs.font, letterSpacing: cs.letterSpacing,
    lineHeight: cs.lineHeight, padding: cs.padding, border: cs.border,
  });
  mirror.textContent = el.value.slice(0, pos);
  const mark = mirror.appendChild(document.createElement("span"));
  mark.textContent = "\u200b";
  return mark.offsetTop;
}
/** Where the cursor is among the wrapped lines of a textarea: on the first / last one, and its column there. */
function caretLines(el: HTMLTextAreaElement) {
  const pos = el.selectionStart;
  const line = parseFloat(getComputedStyle(el).lineHeight) || 16;
  if (el.clientHeight < line * 1.5 + 8) return { first: true, last: true, column: pos }; // a single line
  const top = caretTop(el, pos);
  const first = top === caretTop(el, 0);
  const last = top === caretTop(el, el.value.length);
  // The column is counted from the start of the wrapped line the cursor is on.
  let lo = 0;
  let hi = pos;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (caretTop(el, mid) < top) lo = mid + 1;
    else hi = mid;
  }
  return { first, last, column: pos - lo };
}

/** One row in edit mode. Field values live here, so typing re-renders only this row. The text field wraps and
 * the row grows with it, so long lines can be read in full while editing. */
function LineEditor({ target, top, onCommit, onAction, onCancel, onHeight }: {
  target: Target; top: number; onCommit: (e: Edit, move: Move, token: number, caret?: number) => void;
  onAction: (e: Edit, a: Action, token: number) => void; onCancel: () => void; onHeight: (h: number) => void;
}) {
  const t = useT();
  const [edit, setEdit] = useState(target.edit);
  const [height, setHeight] = useState(ROW);
  const box = useRef<HTMLDivElement>(null);
  const roleInput = useRef<HTMLInputElement>(null);
  const textInput = useRef<HTMLTextAreaElement>(null);
  const value = edit.kind === "pause" ? edit.seconds : edit.kind === "raw" ? edit.raw : edit.text;
  const setValue = (v: string) =>
    setEdit((x) => (x.kind === "pause" ? { ...x, seconds: v } : x.kind === "raw" ? { ...x, raw: v } : { ...x, text: v }));
  useEffect(() => {
    const el = target.field === "role" && roleInput.current ? roleInput.current : textInput.current;
    el?.focus({ preventScroll: true });
    if (el === textInput.current && el) {
      const at = Math.min(target.caret ?? el.value.length, el.value.length);
      el.setSelectionRange(at, at);
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useLayoutEffect(() => {
    const el = textInput.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${el.scrollHeight + el.offsetHeight - el.clientHeight}px`;
    const h = Math.max(ROW, el.offsetHeight + ROW - 26);
    setHeight(h);
    onHeight(h);
  }, [value, onHeight]);
  const done = (move: Move, caret?: number) => onCommit(edit, move, target.token, caret);
  const speech = edit.kind === "speech" || edit.kind === "new";
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.nativeEvent.isComposing || e.keyCode === 229) return; // IME candidate selection
    // In the role field, arrows and Enter belong to its suggestion list; Enter then moves on to the text.
    const inRole = e.target === roleInput.current;
    const el = textInput.current;
    const plain = !e.altKey && !e.ctrlKey && !e.metaKey;
    if (e.key === "Escape") onCancel();
    else if (e.key === "Enter" && inRole && !e.shiftKey) el?.focus();
    else if (e.key === "Enter" && e.shiftKey && !inRole && speech && el) onAction(edit, { kind: "split", start: el.selectionStart, end: el.selectionEnd }, target.token);
    else if (e.key === "Enter") done(e.shiftKey || edit.kind === "new" ? "below" : "exit");
    else if ((e.key === "ArrowUp" || e.key === "ArrowDown") && !inRole && plain && !e.shiftKey && el) {
      // Inside wrapped text the arrows move between its lines; from the first / last one they go to the
      // previous / next row, keeping the cursor's column.
      const at = caretLines(el);
      if (e.key === "ArrowUp" ? !at.first : !at.last) return;
      done(e.key === "ArrowUp" ? "prev" : "next", at.column);
    } else if (e.key === "Backspace" && !inRole && plain && speech && el && el.selectionStart === 0 && el.selectionEnd === 0) {
      onAction(edit, { kind: "join" }, target.token);
    } else return;
    e.preventDefault();
    e.stopPropagation();
  };
  // A line holds no line breaks: several pasted lines become several script lines.
  const onPaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const text = e.clipboardData.getData("text/plain");
    if (!/[\r\n]/.test(text)) return;
    e.preventDefault();
    const el = e.currentTarget;
    const pieces = text.split(/\r\n|\r|\n/).map((x) => x.trim()).filter(Boolean);
    if (pieces.length > 1 && speech) return onAction(edit, { kind: "paste", pieces, start: el.selectionStart, end: el.selectionEnd }, target.token);
    el.setRangeText(pieces.join(" "), el.selectionStart, el.selectionEnd, "end");
    setValue(el.value);
  };
  const onBlur = (e: React.FocusEvent) => {
    if (!box.current?.contains(e.relatedTarget as Node | null)) done("blur");
  };
  return (
    <div ref={box} className="vrow line-row editing" style={{ height, transform: `translateY(${top}px)` }} onClick={(e) => e.stopPropagation()} onKeyDown={onKeyDown} onBlur={onBlur}>
      <span className="faint num small">{edit.kind === "new" ? <Plus size={11} /> : edit.line}</span>
      {speech ? (
        <input
          ref={roleInput}
          className="input sm"
          list={ROLE_LIST}
          value={edit.role}
          placeholder={t("role")}
          onFocus={(e) => e.target.select()}
          onChange={(e) => setEdit((x) => (x.kind === "speech" || x.kind === "new" ? { ...x, role: e.target.value } : x))}
        />
      ) : edit.kind === "pause" ? (
        <span className="faint small">⏸ {t("pause")}</span>
      ) : (
        <span className="chip bad">!</span>
      )}
      <textarea
        ref={textInput}
        className="input sm line-input"
        rows={1}
        style={{ gridColumn: "3 / 5" }}
        value={value}
        inputMode={edit.kind === "pause" ? "decimal" : undefined}
        placeholder={edit.kind === "new" ? t("new_line_hint") : edit.kind === "pause" ? t("pause_seconds") : ""}
        onChange={(e) => setValue(e.target.value.replace(/[\r\n]+/g, " "))}
        onPaste={onPaste}
      />
      <span className="row" style={{ gap: 2 }}>
        <button className="btn icon sm" title={`${t("save")} (Enter)`} onClick={() => done("exit")}><Check size={13} /></button>
        <button className="btn ghost icon sm" title={`${t("cancel")} (Esc)`} onClick={onCancel}><X size={13} /></button>
      </span>
    </div>
  );
}

const LineRow = memo(function LineRow({ v, top, insertAfter, cursor, playing, singleOn, dragging, onLocate, onPreview, onRegenerate, onPlayFrom, onDownload, onEdit, onAddAfter, onDelete, onDragStart }: {
  v: View; top: number; insertAfter: number | null; cursor: boolean; playing: boolean; singleOn: boolean; dragging: boolean;
  onDragStart: (v: View, e: React.PointerEvent) => void;
  onLocate: (line: number) => void; onPreview: (v: View) => void; onRegenerate: (v: View) => void; onPlayFrom: (v: View) => void;
  onDownload: (v: View) => void; onEdit: (v: View, field: "role" | "text", caret?: number) => void; onAddAfter: (line: number) => void; onDelete: (v: View) => void;
}) {
  const t = useT();
  const cls = `vrow line-row ${cursor ? "cursor" : ""} ${playing ? "playing" : ""} ${dragging ? "dragging" : ""} state-${v.state}`;
  const onPointerDown = (e: React.PointerEvent) => onDragStart(v, e);
  const num = <span className="faint num small line-num">{v.item.line}</span>;
  const style = { height: ROW, transform: `translateY(${top}px)` };
  const stop = (fn: () => void) => (e: React.MouseEvent) => {
    e.stopPropagation();
    fn();
  };
  // Clicking the text (or role) edits it right away, with the cursor where the text was clicked; clicking
  // elsewhere on the row just selects it.
  const editOn = (field: "role" | "text") => (e: React.MouseEvent) => {
    e.stopPropagation();
    onEdit(v, field, field === "text" && v.item.kind === "speech" ? caretAt(e) : undefined);
  };
  // Add/delete fade in over the status cell on hover and on the selected row, so nothing shifts.
  const tools = (status: React.ReactNode, className = "") => (
    <span className={`small num line-status ${className}`}>
      <span className="line-status-text">{status}</span>
      <span className="line-tools">
        <button className="btn ghost icon sm" title={`${t("add_line_below")} (Shift+Enter)`} onClick={stop(() => onAddAfter(v.item.line))}><Plus size={12} /></button>
        <button className="btn ghost icon sm" title={`${t("delete_line")} (Delete)`} onClick={stop(() => onDelete(v))}><Trash2 size={12} /></button>
      </span>
    </span>
  );
  // The gap above this row (shared with the row before): hovering shows an insertion line, clicking adds a line there.
  const gap = insertAfter !== null && (
    <div className="insert-zone" title={t("insert_line_here")} onClick={stop(() => onAddAfter(insertAfter))}>
      <span className="insert-plus"><Plus size={11} strokeWidth={3} /></span>
    </div>
  );
  if (v.item.kind === "pause") {
    return (
      <div className={cls} style={style} onClick={() => onLocate(v.item.line)} onPointerDown={onPointerDown}>
        {gap}
        {num}
        <span className="faint small line-text" style={{ gridColumn: "2 / 4", justifySelf: "start" }} onClick={editOn("text")}>⏸ {v.item.seconds}s</span>
        {tools(null)}
      </div>
    );
  }
  if (v.item.kind === "invalid") {
    return (
      <div className={cls} style={style} onClick={() => onLocate(v.item.line)} onPointerDown={onPointerDown} title={v.item.message}>
        {gap}
        {num}
        <span className="chip bad">!</span>
        <span className="ellipsis bad-text line-text" onClick={editOn("text")}>{v.item.message}</span>
        {tools(null)}
      </div>
    );
  }
  const item = v.item;
  const busy = v.state === "rendering";
  const blocked = v.state === "error" && !v.key;
  const statusText =
    v.state === "cached" ? secs(v.duration) : v.state === "rendering" ? t("line_rendering") : v.state === "queued" ? t("line_queued") : v.state === "checking" ? "…" : v.state === "missing" ? t("line_missing") : "";
  const title = v.error || [item.text, v.dup ? t("dup_hint") : "", v.gap ? `⏸ ${v.gap}s` : ""].filter(Boolean).join("\n");
  return (
    <div className={cls} style={style} onClick={() => onLocate(item.line)} onPointerDown={onPointerDown} title={title}>
      {gap}
      {num}
      <span className={`chip ${v.state === "error" ? "warn" : "accent"} ellipsis line-role`} style={{ maxWidth: 90 }} onClick={editOn("role")}>{item.role}</span>
      <span className={`ellipsis line-text ${v.state === "error" ? "bad-text" : ""}`} onClick={editOn("text")}>{item.text}</span>
      {tools(<>{busy ? <span className="dot run" /> : null}{statusText}</>, v.state)}
      <span className="row" style={{ gap: 2 }}>
        <button className={`btn icon sm ${singleOn ? "on" : ""}`} disabled={blocked || busy} title={t("preview_line")} onClick={stop(() => onPreview(v))}>
          {singleOn ? <Pause size={13} /> : <Play size={13} />}
        </button>
        <button className="btn ghost icon sm" title={t("regenerate")} disabled={blocked || busy} onClick={stop(() => onRegenerate(v))}>
          <RefreshCw size={12} />
        </button>
        <button className="btn ghost icon sm" title={t("play_from_here")} disabled={blocked} onClick={stop(() => onPlayFrom(v))}>
          <ListMusic size={12} />
        </button>
        <button className="btn ghost icon sm" title={v.state === "cached" ? t("download_line") : t("download_line_render")} disabled={blocked || busy} onClick={stop(() => onDownload(v))}>
          <Download size={12} />
        </button>
      </span>
    </div>
  );
});

const RoleRow = memo(function RoleRow({ name, role, done, total, unbound, unused, expanded, onExpand, onChange, onRemove, onRename, onPreview }: {
  name: string; role: Role; done: number; total: number; unbound: boolean; unused: boolean; expanded: boolean;
  onExpand: (name: string | null) => void; onChange: (name: string, p: Partial<Role>) => void; onRemove: (name: string) => void;
  onRename: (from: string, to: string) => void; onPreview: (name: string) => void;
}) {
  const t = useT();
  const [renaming, setRenaming] = useState(false);
  const committed = useRef(false);
  const startRename = () => {
    committed.current = false;
    setRenaming(true);
  };
  // Enter and blur both commit; the guard keeps the merge dialog (which steals focus) from committing twice.
  const commitRename = (value: string | null) => {
    if (committed.current) return;
    committed.current = true;
    setRenaming(false);
    if (value !== null) onRename(name, value);
  };
  const params = role.params || {};
  const set = (patch: Partial<Role>) => onChange(name, patch);
  const setParam = (k: string, v: number | null) => {
    const next = { ...params };
    if (v === null) delete next[k];
    else next[k] = v;
    set({ params: next });
  };
  return (
    <>
      <tr className={`role-row ${unbound ? "unbound" : ""} ${unused ? "dim" : ""}`}>
        <td style={{ fontWeight: 560, whiteSpace: "nowrap" }}>
          <button className="btn ghost icon sm" onClick={() => onExpand(expanded ? null : name)}>{expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}</button>
          {renaming ? (
            <input
              className="input sm role-name-input"
              defaultValue={name}
              autoFocus
              onFocus={(e) => e.currentTarget.select()}
              onKeyDown={(e) => {
                if (e.key === "Enter") commitRename(e.currentTarget.value);
                else if (e.key === "Escape") commitRename(null);
              }}
              onBlur={(e) => commitRename(e.currentTarget.value)}
            />
          ) : (
            <>
              <span
                className="role-name"
                role="button"
                tabIndex={0}
                title={t("rename_role_hint")}
                onClick={startRename}
                onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), startRename())}
              >
                {name}
              </span>
            </>
          )}
          {total > 0 && <span className="faint small num" style={{ fontWeight: 400, marginLeft: 6 }}>{done}/{t("role_lines", { n: total })}</span>}
        </td>
        <td style={{ minWidth: 180 }}>
          <div className="row" style={{ gap: 4, flexWrap: "nowrap" }}>
            <ModelSelect className="select sm" value={role.model || ""} onChange={(v) => set({ model: v })} allowEmpty />
            <AddModelButton className="btn ghost icon sm" onAdded={(v) => set({ model: v })} />
          </div>
        </td>
        <td style={{ minWidth: 130 }}>{role.model ? <VoiceSelect className="select sm" modelId={role.model} value={role.voice || "0"} onChange={(v) => set({ voice: v })} allowRef={false} /> : <span className="faint">—</span>}</td>
        <td>
          <DeviceSelect className="select sm" value={role.device || ""} onChange={(v) => set({ device: v || undefined })} emptyLabel={t("device_follow")} title={t("role_device_hint")} />
        </td>
        <td><LanguageSelect className="select sm" value={role.language || "chinese"} onChange={(v) => set({ language: v })} /></td>
        <td><NumberInput className="input sm" value={role.pause ?? null} step={0.1} min={0} placeholder="—" onChange={(v) => set({ pause: v })} /></td>
        <td style={{ whiteSpace: "nowrap" }}>
          {total > 0 && role.model && <button className="btn ghost icon sm" title={t("role_preview")} onClick={() => onPreview(name)}><Play size={12} /></button>}
          {unused && <button className="btn ghost icon sm" onClick={() => onRemove(name)}><Trash2 size={12} /></button>}
        </td>
      </tr>
      {expanded && (
        <tr>
          <td colSpan={7} style={{ background: "var(--panel-2)" }}>
            <div className="grid-auto" style={{ gridTemplateColumns: "repeat(5, minmax(0, 1fr))" }}>
              {[
                ["length_scale", t("p_length_scale")], ["noise_scale", "noise_scale"], ["noise_scale_w", "noise_scale_w"], ["sdp_ratio", "sdp_ratio"],
              ].map(([k, label]) => (
                <label key={k} className="field">
                  <span className="label">{label}</span>
                  <NumberInput className="input sm" value={params[k] ?? null} step={0.05} placeholder="default" onChange={(v) => setParam(k, v)} />
                </label>
              ))}
              <label className="field">
                <span className="label">seed</span>
                <NumberInput className="input sm" value={role.seed ?? null} step={1} placeholder="auto" onChange={(v) => set({ seed: v })} />
              </label>
            </div>
          </td>
        </tr>
      )}
    </>
  );
});
