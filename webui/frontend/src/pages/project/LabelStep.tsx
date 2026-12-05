import { useState, type ReactNode } from "react";
import { ArrowRight, AudioLines, CheckCircle2, ChevronRight, Info, Play, TriangleAlert, XCircle } from "lucide-react";
import { hms } from "../../lib/format";
import { useT } from "../../lib/i18n";
import { isActive, useLocal, useStore, type Task } from "../../lib/store";
import { GpuPicker, useEta, useTick } from "../../components/controls";
import { Field, NumberInput, Progress, Switch } from "../../components/ui";
import type { ProjectInfo, Step } from "../Project";
import { Phase, RunLog, RunPercent, RunResult, RunTitle, useStartTask } from "./common";

const DEFAULTS = { devices: [] as number[], batch_size: 8, max_duration: 20, slice_short_audio: true, compile_asr: false, prefetch_workers: 2, asr_model_path: "" };
type Form = typeof DEFAULTS;

export default function LabelStep({ info, reload, next, skip, go }: { info: ProjectInfo; reload: () => void; next: () => void; skip: () => void; go: (s: Step) => void }) {
  const t = useT();
  const { tasks } = useStore();
  const task = tasks.find((x) => x.project === info.name && x.kind === "label");
  const running = isActive(task);
  const labels = info.files["labels.jsonl"] ? info.counts["labels.jsonl"] ?? 0 : null;

  return (
    <div className="split">
      <div className="stack">
        {info.labels_origin === "import" && !running && (
          <div className="card row notice">
            <Info size={16} className="muted" />
            <span className="grow small">{t("label_skipped_notice", { n: info.counts["labels.jsonl"] ?? 0 })}</span>
            <button className="btn primary sm" onClick={skip}>{t("go_preprocess")} <ArrowRight size={13} /></button>
          </div>
        )}
        {task ? <LabelRun key={task.id} task={task} labels={labels} next={next} /> : <Intro />}
        {!task && labels !== null && info.labels_origin !== "import" && (
          <div className="card row">
            <CheckCircle2 size={16} className="ok-text" />
            <span className="grow small">{t("label_existing", { n: labels })}</span>
            <button className="btn primary sm" onClick={next}>{t("label_go_review")} <ArrowRight size={13} /></button>
          </div>
        )}
      </div>
      <Settings info={info} running={running} hasLabels={labels !== null} reload={reload} go={go} />
    </div>
  );
}

/* ---------------- left: what happens / live progress ---------------- */
function Intro() {
  const t = useT();
  return (
    <div className="card stack">
      <div className="card-title" style={{ margin: 0 }}>{t("label_intro_title")}</div>
      <ol className="label-intro">
        <li>{t("label_intro_1")}</li>
        <li>{t("label_intro_2")}</li>
        <li>{t("label_intro_3")}</li>
      </ol>
    </div>
  );
}

function LabelRun({ task, labels, next }: { task: Task; labels: number | null; next: () => void }) {
  const t = useT();
  const active = isActive(task);
  const p = task.progress || {};
  const live = p.stage === "label";
  const elapsed = task.started ? (task.ended || Date.now() / 1000) - task.started : null;
  const total: number | null = live ? p.total ?? null : null;
  const done: number = live ? p.completed ?? 0 : 0;
  useTick(active);
  const eta = useEta(task, total);

  let head: ReactNode;
  if (task.status === "queued") head = <Phase tone="warn" text={t("label_phase_queued")} />;
  else if (task.status === "running" && !live) head = <Phase tone="run" text={t("label_phase_load")} />;
  else if (task.status === "running") head = <RunPercent fraction={total ? Math.min(1, done / total) : null} eta={eta} elapsed={elapsed} />;

  const rows = task.result?.rows ?? labels;
  const clips: number | undefined = live ? p.clips : undefined;
  const dropped = clips !== undefined && typeof rows === "number" ? Math.max(0, clips - rows) : null;

  return (
    <div className="card stack label-run">
      <RunTitle task={task} title={t("label_run_title")} />
      {head}
      {active && !live && <Progress indeterminate tone={task.status === "queued" ? "warn" : ""} />}
      {active && live && (
        <>
          <Progress value={done} total={total} />
          <div className="label-lanes">
            <Lane name={t("label_phase_slice")} value={p.files} total={p.files_total}
              text={<>{t("label_files_progress", { a: p.files ?? 0, b: p.files_total ?? "?" })} · {t("label_clips_found", { n: p.clips ?? 0 })}</>} />
            <Lane name={t("label_phase_asr")} value={done} total={total}
              text={<>{t(p.estimated ? "label_asr_progress_est" : "label_asr_progress", { a: done, b: total ?? "?" })} · {t("label_kept", { n: p.kept ?? 0 })}</>} />
          </div>
        </>
      )}

      {task.status === "done" && (
        <RunResult tone="ok" icon={<CheckCircle2 size={18} />} title={t("label_done_title", { n: rows ?? 0 })}
          action={<button className="btn primary" onClick={next}>{t("label_go_review")} <ArrowRight size={14} /></button>}>
          <span className="small muted">
            {dropped !== null ? t("label_done_body", { clips: clips!, dropped, t: hms(elapsed) }) : t("label_done_body_short", { t: hms(elapsed) })}
          </span>
        </RunResult>
      )}
      {task.status === "failed" && (
        <RunResult tone="bad" icon={<XCircle size={18} />} title={t("label_failed_title")}>
          {task.error && <span className="small mono">{task.error}</span>}
          <span className="small muted">{t("label_failed_hint")}</span>
        </RunResult>
      )}
      {(task.status === "cancelled" || task.status === "interrupted") && (
        <RunResult tone="warn" icon={<TriangleAlert size={18} className="warn-text" />}
          title={t(task.status === "cancelled" ? "label_cancelled_title" : "label_interrupted_title")}>
          <span className="small muted">{t("label_stopped_hint")}</span>
        </RunResult>
      )}

      <RunLog task={task} />
    </div>
  );
}

function Lane({ name, value, total, text }: { name: string; value?: number; total?: number | null; text: ReactNode }) {
  const complete = !!total && (value ?? 0) >= total;
  return (
    <div className="label-lane">
      <span className="muted">{name}</span>
      <Progress value={value} total={total} tone={complete ? "ok" : ""} />
      <span className="mono small">{text}</span>
    </div>
  );
}

/* ---------------- right: settings ---------------- */
function Hint({ children, tone }: { children: ReactNode; tone?: string }) {
  return <span className={`small ${tone ?? "faint"}`}>{children}</span>;
}

function Settings({ info, running, hasLabels, reload, go }: { info: ProjectInfo; running: boolean; hasLabels: boolean; reload: () => void; go: (s: Step) => void }) {
  const t = useT();
  const start = useStartTask();
  const [form, setForm] = useLocal<Form>(`label:${info.name}`, { ...DEFAULTS, ...info.settings.label });
  const [starting, setStarting] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const set = <K extends keyof Form>(k: K, v: Form[K]) => setForm((f) => ({ ...f, [k]: v }));
  const speakers = new Set(info.sources.map((s) => s.speaker_id));
  const gpu = form.devices.length;

  const submit = async () => {
    setStarting(true);
    const body = {
      ...form,
      batch_size: Math.max(1, Math.round(form.batch_size || DEFAULTS.batch_size)),
      prefetch_workers: Math.max(1, Math.round(form.prefetch_workers || DEFAULTS.prefetch_workers)),
      max_duration: form.max_duration > 0 ? form.max_duration : DEFAULTS.max_duration,
      compile_asr: form.compile_asr && gpu > 0,
      asr_model_path: form.asr_model_path.trim(),
    };
    await start(`/api/projects/${encodeURIComponent(info.name)}/label`, body);
    setStarting(false);
    reload();
  };

  return (
    <div className="card stack">
      <div className="card-title" style={{ margin: 0 }}>{t("label_settings")}</div>

      <div className="label-sources">
        <div className="row small">
          <AudioLines size={13} className="muted" />
          <span className="grow">{info.sources.length ? t("label_sources_summary", { n: info.sources.length, s: speakers.size }) : t("no_sources")}</span>
          <button type="button" className="btn ghost sm" onClick={() => go("data")}>{t("label_edit_sources")}</button>
        </div>
        {info.sources.slice(0, 4).map((s) => (
          <div key={s.path + s.speaker_id} className="row small" title={s.path}>
            <span className="mono faint ellipsis-start grow"><bdi>{s.path}</bdi></span>
            <span className="chip sm-chip">{info.speakers[String(s.speaker_id)] || `#${s.speaker_id}`}</span>
          </div>
        ))}
        {info.sources.length > 4 && <span className="small faint">{t("label_sources_more", { n: info.sources.length - 4 })}</span>}
      </div>

      <Field label="GPU">
        <GpuPicker value={form.devices} onChange={(v) => set("devices", v)} />
        {gpu === 0 ? <Hint tone="warn-text">{t("label_gpu_cpu")}</Hint> : gpu > 1 ? <Hint>{t("label_gpu_multi", { n: gpu })}</Hint> : null}
      </Field>
      <Field label={t("label_max_duration")}>
        <NumberInput value={form.max_duration} min={1} step={1} onChange={(v) => set("max_duration", v ?? DEFAULTS.max_duration)} />
        <Hint>{t("label_max_duration_hint")}</Hint>
      </Field>
      <div className="stack" style={{ gap: 4 }}>
        <Switch checked={form.slice_short_audio} onChange={(v) => set("slice_short_audio", v)} label={t("label_slice_short")} />
        <Hint>{t(form.slice_short_audio ? "label_slice_short_on" : "label_slice_short_off", { s: form.max_duration || DEFAULTS.max_duration })}</Hint>
      </div>

      <button type="button" className="btn ghost sm log-toggle" onClick={() => setAdvanced((v) => !v)}>
        <ChevronRight size={13} className={advanced ? "rot90" : ""} /> {t("label_advanced")}
      </button>
      {advanced && (
        <div className="stack label-advanced">
          <div className="grid-2">
            <Field label={t("label_batch_size")} title={t("label_batch_size_hint")}>
              <NumberInput value={form.batch_size} min={1} step={1} onChange={(v) => set("batch_size", v ?? DEFAULTS.batch_size)} />
            </Field>
            <Field label={t("label_prefetch")} title={t("label_prefetch_hint")}>
              <NumberInput value={form.prefetch_workers} min={1} step={1} onChange={(v) => set("prefetch_workers", v ?? DEFAULTS.prefetch_workers)} />
            </Field>
          </div>
          <Hint>{t("label_batch_size_hint")}</Hint>
          <div className="stack" style={{ gap: 4 }}>
            <Switch checked={form.compile_asr && gpu > 0} disabled={!gpu} onChange={(v) => set("compile_asr", v)} label={t("label_compile")} />
            <Hint>{t("label_compile_hint")}</Hint>
          </div>
          <Field label={t("label_asr_model")}>
            <input className="input mono" placeholder="pretrained/Qwen3-ASR-0.6B-hf" value={form.asr_model_path} onChange={(e) => set("asr_model_path", e.target.value)} />
            <Hint>{t("label_asr_model_hint")}</Hint>
          </Field>
        </div>
      )}

      <button className="btn primary lg" disabled={running || starting || !info.sources.length} onClick={submit}>
        <Play size={15} /> {running ? t("label_running_btn") : hasLabels ? t("relabel") : t("start_label")}
      </button>
      {hasLabels && !running && <Hint>{t("label_relabel_hint")}</Hint>}
    </div>
  );
}
