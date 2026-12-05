import { useEffect, useMemo, useReducer, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { Download, Eraser, FileDown, FileUp, Play, Redo2, Undo2 } from "lucide-react";
import { api, post } from "../lib/api";
import { debounce, secs } from "../lib/format";
import { useT } from "../lib/i18n";
import { useConsumeParam } from "../lib/nav";
import { isActive, useLocal, useTask } from "../lib/store";
import { PlayButton, usePlaying } from "../components/audio";
import { DEFAULT_PARAMS, DeviceSelect, ExcludeLanguages, LanguageSelect, ModelSelect, ParamsPanel, TaskProgress, VoiceSelect } from "../components/controls";
import { AddModelButton, RefreshModelsButton } from "../components/AddModel";
import { Field, Seg, useAction } from "../components/ui";
import BatchHelp, { saveBatchText } from "./BatchHelp";

type Row = { id: string; text: string; voice?: string; language?: string; [k: string]: any };
type Format = "lines" | "csv" | "jsonl";

type Snapshot = { text: string; format: Format };
type History = { past: Snapshot[]; future: Snapshot[] };

const HISTORY_LIMIT = 100;
const MERGE_MS = 1200; // keystrokes closer than this form one undo step
const MOD = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘" : "Ctrl";
let memo: History = { past: [], future: [] }; // the input history survives in-app navigation (not a reload)

const DEFAULTS = { model: "", voice: "0", language: "chinese", exclude: [] as string[], params: DEFAULT_PARAMS, template: "{index:04d}_{speaker}.wav", format: "lines" as Format, text: "", device: "" };

/**
 * A table that mounts only the rows in view (plus a margin): a 5,000-line batch would otherwise create ~40k
 * DOM nodes for a box a few hundred pixels tall. Spacer rows keep the scroll height; real heights are measured.
 * Column widths are fixed (`cols`, "" = share the rest) so they do not shift as different rows scroll into view.
 */
function VirtualTable<T>({ items, maxHeight, cols, head, row, rowClass, estimate = 33 }: {
  items: T[]; maxHeight: number; cols: (number | string)[]; head?: ReactNode; estimate?: number;
  row: (item: T, index: number) => ReactNode; rowClass?: (item: T, index: number) => string | undefined;
}) {
  const scroller = useRef<HTMLDivElement>(null);
  const virtual = useVirtualizer({ count: items.length, getScrollElement: () => scroller.current, estimateSize: () => estimate, overscan: 12 });
  const shown = virtual.getVirtualItems();
  const top = shown.length ? shown[0].start : 0;
  const bottom = shown.length ? virtual.getTotalSize() - shown[shown.length - 1].end : 0;
  const spacer = (height: number) => (
    <tr aria-hidden style={{ height }}>
      <td colSpan={cols.length} style={{ padding: 0, border: 0 }} />
    </tr>
  );
  return (
    <div ref={scroller} style={{ maxHeight, overflow: "auto" }}>
      <table className="table virtual">
        <colgroup>
          {cols.map((w, i) => <col key={i} style={w === "" ? undefined : { width: w }} />)}
        </colgroup>
        {head}
        <tbody>
          {top > 0 && spacer(top)}
          {shown.map((v) => (
            <tr key={v.key} data-index={v.index} ref={virtual.measureElement} className={rowClass?.(items[v.index], v.index)}>
              {row(items[v.index], v.index)}
            </tr>
          ))}
          {bottom > 0 && spacer(bottom)}
        </tbody>
      </table>
    </div>
  );
}

export default function Batch() {
  const t = useT();
  const [state, setState] = useLocal("batch", DEFAULTS);
  const [rows, setRows] = useState<Row[]>([]);
  const [parseError, setParseError] = useState<string | null>(null);
  const [names, setNames] = useState<string[]>([]);
  const [taskId, setTaskId] = useLocal<string>("batch-task", "");
  useConsumeParam("task", setTaskId); // opened from the task list
  const task = useTask(taskId);
  const { busy, run } = useAction();
  const set = <K extends keyof typeof DEFAULTS>(k: K, v: (typeof DEFAULTS)[K]) => setState((s) => ({ ...s, [k]: v }));

  // Undo / redo for the input (text + format). Programmatic changes (open file, example, clear) break the
  // textarea's native undo, so the box uses this history for Ctrl+Z too; consecutive keystrokes merge into one step.
  const history = useRef<History>(memo);
  const lastTyped = useRef(0);
  const [, rerender] = useReducer((n: number) => n + 1, 0);
  const input: Snapshot = { text: state.text, format: state.format };
  const edit = (next: Snapshot, typing = false) => {
    if (next.text === input.text && next.format === input.format) return;
    const now = Date.now();
    const merge = typing && now - lastTyped.current < MERGE_MS;
    lastTyped.current = typing ? now : 0;
    const { past } = history.current;
    history.current = memo = { past: merge ? past : [...past.slice(1 - HISTORY_LIMIT), input], future: [] };
    setState((s) => ({ ...s, ...next }));
    rerender();
  };
  const travel = (direction: "undo" | "redo") => {
    const { past, future } = history.current;
    const target = (direction === "undo" ? past : future).at(-1);
    if (!target) return;
    lastTyped.current = 0;
    history.current = memo =
      direction === "undo" ? { past: past.slice(0, -1), future: [...future, input] } : { past: [...past, input], future: future.slice(0, -1) };
    setState((s) => ({ ...s, ...target }));
    rerender();
  };
  const canUndo = history.current.past.length > 0;
  const canRedo = history.current.future.length > 0;
  const onTextKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k !== "z" && k !== "y") return;
    e.preventDefault();
    travel(k === "y" || e.shiftKey ? "redo" : "undo");
  };

  // Every parse (debounced preview or the one done on start) takes a sequence number; only the newest may set rows,
  // so a slow response for older text never overwrites the current one.
  const parseSeq = useRef(0);
  const parseNow = async (text: string, format: Format, seq = ++parseSeq.current): Promise<Row[]> => {
    if (!text.trim()) {
      if (seq === parseSeq.current) {
        setRows([]);
        setParseError(null);
      }
      return [];
    }
    try {
      const r = await post<Row[]>("/api/batch/parse", { text, format });
      if (seq === parseSeq.current) {
        setRows(r);
        setParseError(null);
      }
      return r;
    } catch (e: any) {
      if (seq === parseSeq.current) setParseError(e.message);
      throw e;
    }
  };
  const parseLater = useRef(parseNow);
  parseLater.current = parseNow;
  const parse = useMemo(() => debounce((seq: number, text: string, format: Format) => void parseLater.current(text, format, seq).catch(() => undefined), 300), []);
  useEffect(() => parse(++parseSeq.current, state.text, state.format), [state.text, state.format, parse]);

  const preview = useMemo(
    () =>
      debounce((body: any) => {
        post<string[]>("/api/batch/preview-names", body).then(setNames).catch((e) => setNames([`⚠ ${e.message}`]));
      }, 300),
    [],
  );
  useEffect(() => {
    if (state.model && rows.length) preview({ rows: rows.slice(0, 50), model: state.model, voice: state.voice, template: state.template });
  }, [rows, state.model, state.voice, state.template, preview]);

  // Results of the shown task, fetched incrementally (`?start=`) as rows finish so each can be played and
  // downloaded while the batch is still running. One pull at a time; a trigger during a pull runs another after it.
  const results = useRef<{ id: string; items: any[] }>({ id: "", items: [] });
  const pulling = useRef({ busy: false, again: false });
  const [, showResults] = useReducer((n: number) => n + 1, 0);
  const pull = async () => {
    if (pulling.current.busy) {
      pulling.current.again = true;
      return;
    }
    pulling.current.busy = true;
    try {
      do {
        pulling.current.again = false;
        const { id, items } = results.current;
        if (!id) break;
        const more = await api<any[]>(`/api/batch/${id}/manifest?start=${items.length}`);
        if (more.length && results.current.id === id && results.current.items === items) {
          results.current = { id, items: [...items, ...more] };
          showResults();
        }
      } while (pulling.current.again);
    } catch {
      /* the task's folder may be gone; nothing to list */
    } finally {
      pulling.current.busy = false;
    }
  };
  const resultsFor = task && task.status !== "queued" ? task.id : "";
  if (results.current.id !== resultsFor) results.current = { id: resultsFor, items: [] };
  const manifest = results.current.items;
  useEffect(() => {
    if (resultsFor) void pull();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resultsFor, task?.status, task?.progress?.completed]);
  const playing = usePlaying();
  const fileUrl = (name: string) => `/api/batch/${task?.id}/file/${encodeURIComponent(name)}`;

  const onFile = async (file?: File) => {
    if (!file) return;
    const text = await file.text();
    const format: Format = file.name.endsWith(".jsonl") ? "jsonl" : file.name.endsWith(".csv") || file.name.endsWith(".tsv") ? "csv" : "lines";
    edit({ text, format });
  };

  const start = () =>
    run(async () => {
      // The preview parse is debounced, so `rows` can still belong to older text: parse what is in the box right now.
      const current = await parseNow(state.text, state.format);
      if (!current.length) return;
      const res = await post("/api/batch", {
        rows: current, model: state.model, device: state.device || null, voice: state.voice, language: state.language, exclude_languages: state.language === "auto" ? state.exclude : [],
        template: state.template, ...state.params,
      });
      setTaskId(res.id);
    });

  return (
    <div className="page">
      <div className="split">
        <div className="stack">
          <div className="card stack">
            <div className="row">
              <Seg value={state.format} onChange={(v) => edit({ text: state.text, format: v })} options={[{ value: "lines", label: t("fmt_lines") }, { value: "csv", label: "CSV" }, { value: "jsonl", label: "JSONL" }]} />
              <span className="grow" />
              <button className="btn ghost icon sm" disabled={!canUndo} onClick={() => travel("undo")} title={t("dict_undo", { k: MOD })} aria-label={t("undo")}><Undo2 size={14} /></button>
              <button className="btn ghost icon sm" disabled={!canRedo} onClick={() => travel("redo")} title={t("dict_redo", { k: MOD })} aria-label={t("redo")}><Redo2 size={14} /></button>
              <button className="btn sm" disabled={!state.text} onClick={() => edit({ text: "", format: state.format })} title={t("batch_clear_hint")}><Eraser size={13} /> {t("batch_clear")}</button>
              {state.text.trim() && <button className="btn sm" onClick={() => saveBatchText(state.text, state.format, "batch")}><FileDown size={13} /> {t("batch_download_file")}</button>}
              <label className="btn sm"><FileUp size={13} /> {t("open_file")}<input type="file" accept=".csv,.tsv,.jsonl,.txt" hidden onChange={(e) => onFile(e.target.files?.[0])} /></label>
            </div>
            <textarea
              className="textarea mono"
              rows={10}
              value={state.text}
              placeholder={state.format === "csv" ? "id,text,speaker,language\n001,你好。,0,chinese" : state.format === "jsonl" ? '{"id":"001","text":"你好。","voice":"0","noise_scale":0.5}' : t("batch_lines_placeholder")}
              onChange={(e) => edit({ text: e.target.value, format: state.format }, true)}
              onKeyDown={onTextKey}
            />
            {parseError && <div className="small bad-text">{parseError}</div>}
          </div>

          <BatchHelp format={state.format} modelId={state.model} text={state.text} onUse={(text) => edit({ text, format: state.format })} />

          {rows.length > 0 && (
            <div className="card flush">
              <VirtualTable
                items={rows}
                maxHeight={420}
                cols={[56, 80, "", 90, 90, ""]}
                head={
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>id</th>
                      <th>{t("text")}</th>
                      <th>{t("voice")}</th>
                      <th>{t("language")}</th>
                      <th>{t("file_name")}</th>
                    </tr>
                  </thead>
                }
                row={(r, i) => (
                  <>
                    <td className="faint num">{i}</td>
                    <td className="mono">{r.id}</td>
                    <td title={r.text}>{r.text}</td>
                    <td className="mono small">{r.voice ?? <span className="faint">{state.voice}</span>}</td>
                    <td className="small">{r.language ?? <span className="faint">{state.language}</span>}</td>
                    <td className="mono small muted">{names[i] ?? ""}</td>
                  </>
                )}
              />
            </div>
          )}

          {task && (
            <div className="card stack">
              <div className="row">
                <span className="card-title grow" style={{ margin: 0 }}>{task.title}</span>
                {task.status === "done" && (
                  <a className="btn primary sm" href={`/api/batch/${task.id}/zip`}><Download size={13} /> ZIP</a>
                )}
              </div>
              <TaskProgress task={task} />
              {task.result && <div className="small muted">{t("batch_result", { ok: task.result.files, failed: task.result.failed })}</div>}
              {manifest.length > 0 && (
                <VirtualTable
                  items={manifest}
                  maxHeight={420}
                  cols={[40, "35%", "", 72, 40]}
                  estimate={39}
                  rowClass={(m) => (m.file && playing === fileUrl(m.file) ? "selected" : undefined)}
                  head={
                    <thead>
                      <tr>
                        <th />
                        <th>{t("file_name")}</th>
                        <th>{t("text")}</th>
                        <th>{t("duration")}</th>
                        <th />
                      </tr>
                    </thead>
                  }
                  row={(m) => (
                    <>
                      <td className="cell-btn">{m.file && <PlayButton url={fileUrl(m.file)} />}</td>
                      <td className="mono small" title={m.file || m.error}>{m.file || <span className="bad-text">{m.error}</span>}</td>
                      <td className="small" title={m.text}>{m.text}</td>
                      <td className="small muted num">{m.file ? secs(m.duration) : ""}</td>
                      <td className="cell-btn">
                        {m.file && (
                          <a className="btn ghost icon sm" href={`${fileUrl(m.file)}?download=true`} download={m.file} title={t("download_audio")} aria-label={t("download_audio")}>
                            <Download size={13} />
                          </a>
                        )}
                      </td>
                    </>
                  )}
                />
              )}
            </div>
          )}
        </div>

        <div className="stack sticky">
          <div className="card stack">
            <Field label={t("model")}>
              <div className="row" style={{ gap: 6 }}>
                <ModelSelect value={state.model} onChange={(v) => set("model", v)} />
                <RefreshModelsButton />
                <AddModelButton onAdded={(v) => set("model", v)} />
              </div>
            </Field>
            <Field label={t("device")}><DeviceSelect value={state.device} onChange={(v) => set("device", v)} /></Field>
            <Field label={t("voice")}><VoiceSelect modelId={state.model} value={state.voice} onChange={(v) => set("voice", v)} allowRef={false} /></Field>
            <Field label={t("language")}><LanguageSelect value={state.language} onChange={(v) => set("language", v)} /></Field>
            {state.language === "auto" && <ExcludeLanguages value={state.exclude} onChange={(v) => set("exclude", v)} />}
            <Field label={t("name_template")} title="{index} {id} {speaker} {text_prefix} {language} {model}">
              <input className="input mono" value={state.template} onChange={(e) => set("template", e.target.value)} />
            </Field>
            <div className="row wrap" style={{ gap: 4 }}>
              {["{index:04d}", "{id}", "{speaker}", "{text_prefix}", "{language}", "{model}"].map((f) => (
                <span key={f} className="chip toggle mono" onClick={() => set("template", state.template.replace(/(\.wav)?$/, `_${f}$1`))}>{f}</span>
              ))}
            </div>
          </div>
          <div className="card"><ParamsPanel value={state.params} onChange={(p) => set("params", p)} /></div>
          <button className="btn primary lg" disabled={busy || !rows.length || !state.model || isActive(task)} onClick={start}>
            <Play size={15} /> {t("batch_start", { n: rows.length })}
          </button>
        </div>
      </div>
    </div>
  );
}
