import { useEffect, useState, type ReactNode } from "react";
import { ArrowRight, AudioLines, BookA, CheckCircle2, Cpu, Play, SlidersHorizontal, TriangleAlert, XCircle } from "lucide-react";
import { api } from "../../lib/api";
import { bytes, hms } from "../../lib/format";
import { useT } from "../../lib/i18n";
import { isActive, useLocal, useStore, type Task } from "../../lib/store";
import { GpuPicker, useEta, useTick } from "../../components/controls";
import { Field, NumberInput, Progress, Seg } from "../../components/ui";
import type { ProjectInfo, Step } from "../Project";
import { blocked, Checklist, Phase, RunLog, RunPercent, RunResult, RunTitle, StepGuide, useBestGpu, useStartTask, type Check } from "./common";
import ImportPanel from "./ImportPanel";
import FilelistHelp from "./FilelistHelp";

type Source = "auto" | "reviewed" | "labels";
const DEFAULTS = { devices: [] as number[], batch_size: 32, min_duration: 0.5, max_duration: 20, prefetch_workers: 2, source: "auto" as Source };

export default function PreprocessStep({ info, reload, next, go }: { info: ProjectInfo; reload: () => void; next: () => void; go: (s: Step) => void }) {
  const t = useT();
  const { tasks, system } = useStore();
  const start = useStartTask();
  const [form, setForm] = useLocal<typeof DEFAULTS>(`preprocess:${info.name}`, { ...DEFAULTS, ...info.settings.preprocess });
  const [dictionary, setDictionary] = useState<number | null>(null);
  const [starting, setStarting] = useState(false);
  const task = tasks.find((x) => x.project === info.name && x.kind === "preprocess");
  const active = isActive(task);
  const set = <K extends keyof typeof DEFAULTS>(k: K, v: (typeof DEFAULTS)[K]) => setForm((f) => ({ ...f, [k]: v }));
  useEffect(() => void api<any[]>("/api/dictionary").then((d) => setDictionary(d.length)).catch(() => undefined), []);
  const hasReviewed = !!info.files["reviewed.jsonl"];
  const hasLabels = !!info.files["labels.jsonl"];
  const choice: Exclude<Source, "auto"> | null =
    form.source === "labels" && hasLabels ? "labels" : form.source === "reviewed" && hasReviewed ? "reviewed" : hasReviewed ? "reviewed" : hasLabels ? "labels" : null;
  const source = choice ? `${choice}.jsonl` : null;
  const sourceName = choice === "reviewed" ? t("source_reviewed") : choice === "labels" ? t(info.labels_origin === "import" ? "source_imported" : "source_labels") : "";
  const trainRows = info.files["train.jsonl"] ? info.counts["train.jsonl"] ?? 0 : null;
  const training = tasks.some((x) => x.project === info.name && x.kind === "train" && isActive(x));
  const bestGpu = useBestGpu();
  const hasGpus = !!system?.gpus.length;

  const checks: Check[] = [
    source
      ? { key: "source", level: "ok", text: t("pp_check_source", { name: sourceName, n: info.counts[source] ?? 0 }) }
      : { key: "source", level: "block", text: t("pp_check_no_source"),
          action: <button className="btn sm" onClick={() => go("data")}><AudioLines size={12} /> {t("start_from_audio")}</button> },
    !hasGpus
      ? { key: "gpu", level: "warn", text: t("check_no_gpu_found") }
      : form.devices.length
        ? { key: "gpu", level: "ok", text: t("check_gpu_ok", { gpus: form.devices.join(", ") }) }
        : { key: "gpu", level: "warn", text: t("check_cpu_warn"),
            action: bestGpu !== null && <button className="btn sm" onClick={() => set("devices", [bestGpu])}>{t("check_use_gpu", { i: bestGpu })}</button> },
  ];
  if (active) checks.push({ key: "running", level: "block", text: t("pp_check_running") });
  if (training) checks.push({ key: "training", level: "warn", text: t("pp_check_train_running") });
  if (system?.disk.warn) checks.push({ key: "disk", level: "warn", text: t("check_low_disk", { free: bytes(system.disk.free) }) });

  return (
    <div className="split">
      <div className="stack">
        {!source && (
          <div className="card stack">
            <div className="card-title" style={{ margin: 0 }}>{t("no_labels_title")}</div>
            <div className="small muted">{t("no_labels_body")}</div>
            <ImportPanel info={info} reload={reload} />
            <div className="row small">
              <span className="faint">{t("or")}</span>
              <button className="btn ghost sm" onClick={() => go("data")}><AudioLines size={13} /> {t("start_from_audio")}</button>
            </div>
          </div>
        )}
        {!source && <FilelistHelp />}
        {trainRows !== null && !active && task?.status !== "done" && (
          <div className="card row">
            <CheckCircle2 size={16} className="ok-text" />
            <span className="grow small">{t("pp_existing", { n: trainRows })}</span>
            <button className="btn primary sm" onClick={next}>{t("pp_go_train")} <ArrowRight size={13} /></button>
          </div>
        )}
        {task && <PreprocessRun task={task} trainRows={trainRows} next={next} />}
        {!task && source && <Guide />}
      </div>
      <div className="card stack">
        <Field label={t("preprocess_source")}>
          {hasReviewed && hasLabels ? (
            <Seg<Exclude<Source, "auto">> value={choice!} onChange={(v) => set("source", v)} options={[
              { value: "reviewed", label: <>{t("source_reviewed")} · {info.counts["reviewed.jsonl"]}</> },
              { value: "labels", label: <>{t(info.labels_origin === "import" ? "source_imported" : "source_labels")} · {info.counts["labels.jsonl"]}</> },
            ]} />
          ) : (
            <span className={`chip ${source ? "ok" : "bad"}`}>
              {choice === "reviewed" ? t("source_reviewed") : choice === "labels" ? t(info.labels_origin === "import" ? "source_imported" : "source_labels") : t("no_labels_short")}
              {choice ? ` · ${info.counts[source!] ?? ""}` : ""}
            </span>
          )}
        </Field>
        {choice === "reviewed" && info.review_stale && <div className="small warn-text"><TriangleAlert size={12} /> {t("review_stale_warning")}</div>}
        <div className="row small">
          <span className="chip" title="workspace/dictionary.jsonl"><BookA size={12} /> {t("dictionary_entries", { n: dictionary ?? "…" })}</span>
        </div>
        <Field label="GPU"><GpuPicker value={form.devices} onChange={(v) => set("devices", v)} /></Field>
        <div className="grid-2">
          <Field label="min_duration (s)"><NumberInput value={form.min_duration} min={0} step={0.1} onChange={(v) => set("min_duration", v ?? 0.5)} /></Field>
          <Field label="max_duration (s)"><NumberInput value={form.max_duration} min={1} step={1} onChange={(v) => set("max_duration", v ?? 20)} /></Field>
          <Field label="batch_size"><NumberInput value={form.batch_size} min={1} step={1} onChange={(v) => set("batch_size", v ?? 32)} /></Field>
          <Field label="prefetch_workers"><NumberInput value={form.prefetch_workers} min={1} step={1} onChange={(v) => set("prefetch_workers", v ?? 2)} /></Field>
        </div>
        <button
          className="btn primary lg"
          disabled={starting || blocked(checks)}
          onClick={async () => {
            setStarting(true);
            await start(`/api/projects/${encodeURIComponent(info.name)}/preprocess`, { ...form, source: choice });
            setStarting(false);
          }}
        >
          <Play size={15} /> {t("start_preprocess")}
        </button>
        <Checklist checks={checks} />
      </div>
    </div>
  );
}

/** Left column before the first run: three actions to get going. */
function Guide() {
  const t = useT();
  return (
    <StepGuide tip={t("pp_guide_tip")} steps={[
      { icon: <Cpu size={16} />, title: t("pp_step_gpu"), body: t("pp_step_gpu_body") },
      { icon: <SlidersHorizontal size={16} />, title: t("pp_step_params"), body: t("pp_step_params_body") },
      { icon: <Play size={16} />, title: t("pp_step_start"), body: t("pp_step_start_body") },
    ]} />
  );
}

/** Drop reasons counted by the preprocessor, in display order. */
const REASONS = ["duration", "audio", "text", "language", "speaker_id", "alignment"] as const;

function PreprocessRun({ task, trainRows, next }: { task: Task; trainRows: number | null; next: () => void }) {
  const t = useT();
  const active = isActive(task);
  useTick(active);
  const p = task.progress || {};
  const live = p.stage === "preprocess" && typeof p.total === "number";
  const total: number | null = live ? p.total ?? null : null;
  const done: number = live ? p.completed ?? 0 : 0;
  const eta = useEta(task, total);
  const elapsed = task.started ? (task.ended || Date.now() / 1000) - task.started : null;

  let head: ReactNode;
  if (task.status === "queued") head = <Phase tone="warn" text={t("label_phase_queued")} />;
  else if (task.status === "running" && !live) head = <Phase tone="run" text={t("pp_phase_load")} />;
  else if (task.status === "running") head = <RunPercent fraction={total ? Math.min(1, done / total) : null} eta={eta} elapsed={elapsed} />;

  // Result of a finished run: {total, success, <reason>: count, ...}
  const r = task.result as Record<string, number> | null | undefined;
  const kept = r?.success ?? trainRows ?? 0;
  const seen = r?.total;
  const reasons = r ? REASONS.filter((k) => (r[k] ?? 0) > 0).map((k) => [k, r[k]] as const) : [];

  return (
    <div className="card stack label-run">
      <RunTitle task={task} title={t("pp_run_title")} />
      {head}
      {active && !live && <Progress indeterminate tone={task.status === "queued" ? "warn" : ""} />}
      {active && live && (
        <>
          <Progress value={done} total={total} />
          <span className="small mono muted">{t("pp_rows_progress", { a: done, b: total ?? "?" })}</span>
        </>
      )}

      {task.status === "done" && (
        <RunResult
          tone={kept > 0 ? "ok" : "bad"}
          icon={kept > 0 ? <CheckCircle2 size={18} /> : <XCircle size={18} />}
          title={kept > 0 ? t("pp_done_title", { n: kept }) : t("pp_done_empty_title")}
          action={kept > 0 && <button className="btn primary" onClick={next}>{t("pp_go_train")} <ArrowRight size={14} /></button>}
        >
          <span className="small muted">
            {typeof seen === "number"
              ? t("pp_done_body", { total: seen, dropped: Math.max(0, seen - kept), t: hms(elapsed) })
              : t("label_done_body_short", { t: hms(elapsed) })}
          </span>
          {reasons.length > 0 && (
            <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 4 }}>
              {reasons.map(([k, n]) => (
                <span key={k} className="chip sm-chip">{t(`pp_reason_${k}`)} · {n}</span>
              ))}
            </div>
          )}
          {kept === 0 && <span className="small muted">{t("pp_done_empty_hint")}</span>}
        </RunResult>
      )}
      {task.status === "failed" && (
        <RunResult tone="bad" icon={<XCircle size={18} />} title={t("pp_failed_title")}>
          {task.error && <span className="small mono">{task.error}</span>}
          <span className="small muted">{t("label_failed_hint")}</span>
        </RunResult>
      )}
      {(task.status === "cancelled" || task.status === "interrupted") && (
        <RunResult tone="warn" icon={<TriangleAlert size={18} className="warn-text" />}
          title={t(task.status === "cancelled" ? "pp_cancelled_title" : "pp_interrupted_title")}>
          <span className="small muted">{t("pp_stopped_hint")}</span>
        </RunResult>
      )}

      <RunLog task={task} height={420} />
    </div>
  );
}
