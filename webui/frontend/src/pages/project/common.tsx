import { useCallback, useEffect, useState, type ReactNode } from "react";
import { CheckCircle2, ChevronRight, Lightbulb, Square, TriangleAlert, XCircle } from "lucide-react";
import { ApiError, post } from "../../lib/api";
import { bytes, hms } from "../../lib/format";
import { useT } from "../../lib/i18n";
import { isActive, useStore, type Task } from "../../lib/store";
import { TaskCard, TaskLog } from "../../components/controls";
import { errorText, useAction, useDialog, useToast } from "../../components/ui";

/** POST a task request, resolving 409 preconditions (GPU conflicts, overwrites, disk) through confirm dialogs. */
export function useStartTask() {
  const t = useT();
  const dialog = useDialog();
  const toast = useToast();
  return useCallback(
    async (url: string, body: Record<string, unknown>): Promise<Task | null> => {
      let payload = { ...body };
      for (let attempt = 0; attempt < 5; attempt++) {
        try {
          return await post<Task>(url, payload);
        } catch (e) {
          if (!(e instanceof ApiError) || e.status !== 409 || !e.code) {
            toast(errorText(e), "error");
            return null;
          }
          const d = e.detail;
          let ok = false;
          if (d.code === "gpu_conflict") {
            ok = await dialog.confirm({ title: t("gpu_conflict_title"), body: t("gpu_conflict_body", { gpus: d.devices.join(", "), models: d.models.join(", ") }), ok: t("unload_and_start") });
            payload = { ...payload, unload: true };
          } else if (d.code === "labels_exist") {
            ok = await dialog.confirm({ title: t("labels_exist_title"), body: t("labels_exist_body"), ok: t("overwrite"), danger: true });
            payload = { ...payload, force: true };
          } else if (d.code === "checkpoints_exist") {
            ok = await dialog.confirm({ title: t("checkpoints_exist_title"), body: t("checkpoints_exist_body"), ok: t("continue") });
            payload = { ...payload, force: true };
          } else if (d.code === "low_disk") {
            ok = await dialog.confirm({ title: t("low_disk_title"), body: t("low_disk_body", { free: bytes(d.free), need: bytes(d.estimate) }), ok: t("start_anyway"), danger: true });
            payload = { ...payload, force: true };
          } else {
            toast(errorText(e), "error");
            return null;
          }
          if (!ok) return null;
        }
      }
      return null;
    },
    [dialog, t, toast],
  );
}

export function LatestTask({ project, kind, height, log = true }: { project: string; kind: string; height?: number; log?: boolean }) {
  const { tasks } = useStore();
  const task = tasks.find((x) => x.project === project && x.kind === kind);
  return task ? <TaskCard key={task.id} task={task} height={height} log={log || task.status === "failed"} /> : null;
}

/* ---------------- shared pieces of the step "run" cards (labeling, preprocessing) ---------------- */
export function Phase({ tone, text }: { tone: string; text: string }) {
  return (
    <div className="row small">
      <span className={`dot ${tone}`} />
      <span>{text}</span>
    </div>
  );
}

/** Card title row with a stop button while the task is active. */
export function RunTitle({ task, title }: { task: Task; title: string }) {
  const t = useT();
  const { run } = useAction();
  return (
    <div className="row">
      <span className="card-title" style={{ margin: 0 }}>{title}</span>
      <span className="grow" />
      {isActive(task) && (
        <button className="btn sm danger" onClick={() => run(() => post(`/api/tasks/${task.id}/cancel`))}>
          <Square size={12} /> {task.meta?.cancelling ? t("stopping") : t("stop")}
        </button>
      )}
    </div>
  );
}

/** Big percentage with time left / elapsed beside it. */
export function RunPercent({ fraction, eta, elapsed }: { fraction: number | null; eta: number | null; elapsed: number | null }) {
  const t = useT();
  return (
    <div className="row label-pct">
      <span className="pct">{fraction !== null ? `${Math.floor(fraction * 100)}%` : "—"}</span>
      <span className="stack" style={{ gap: 2 }}>
        <span className="small muted">{eta !== null ? t("label_eta", { t: hms(eta) }) : t("label_eta_pending")}</span>
        <span className="small faint">{t("label_elapsed", { t: hms(elapsed) })}</span>
      </span>
    </div>
  );
}

/** Outcome banner: ok / bad / warn. */
export function RunResult({ tone, icon, title, children, action }: { tone: "ok" | "bad" | "warn"; icon: ReactNode; title: ReactNode; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className={`label-result ${tone === "warn" ? "" : tone}`}>
      {icon}
      <div className="grow stack" style={{ gap: 2 }}>
        <strong>{title}</strong>
        {children}
      </div>
      {action}
    </div>
  );
}

/** Collapsible task log, forced open when the task fails. */
export function RunLog({ task, height = 320 }: { task: Task; height?: number }) {
  const t = useT();
  const failed = task.status === "failed";
  const [show, setShow] = useState(true);
  useEffect(() => {
    if (failed) setShow(true);
  }, [failed]);
  return (
    <>
      <button type="button" className="btn ghost sm log-toggle" onClick={() => setShow((v) => !v)}>
        <ChevronRight size={13} className={show ? "rot90" : ""} /> {t("show_log")}
      </button>
      {show && <TaskLog taskId={task.id} height={height} />}
    </>
  );
}

/* ---------------- pre-start checklist (why a start button is disabled, and how to fix it) ---------------- */
export type Check = { key: string; level: "ok" | "warn" | "block"; text: ReactNode; action?: ReactNode };

/** True when any check blocks starting. */
export const blocked = (checks: Check[]) => checks.some((c) => c.level === "block");

/** Readiness list shown under a start button: green = ready, amber = will start but worth a look, red = must fix first. */
export function Checklist({ checks }: { checks: Check[] }) {
  const t = useT();
  if (!checks.length) return null;
  const n = checks.filter((c) => c.level === "block").length;
  return (
    <div className="checklist">
      <div className={`small ${n ? "bad-text" : "muted"}`} style={{ fontWeight: 600 }}>{n ? t("check_blocked", { n }) : t("check_title")}</div>
      {checks.map((c) => (
        <div key={c.key} className={`check-item ${c.level}`}>
          {c.level === "ok" ? <CheckCircle2 size={14} /> : c.level === "warn" ? <TriangleAlert size={14} /> : <XCircle size={14} />}
          <span className="grow">{c.text}</span>
          {c.action}
        </div>
      ))}
    </div>
  );
}

/** Pick the GPU with the most free memory that no running task uses. */
export function useBestGpu(): number | null {
  const { system, tasks } = useStore();
  const busy = new Set(tasks.filter((x) => x.status === "running").flatMap((x) => x.devices));
  const gpus = (system?.gpus || []).filter((g) => !busy.has(g.index));
  const pick = [...(gpus.length ? gpus : system?.gpus || [])].sort((a, b) => (b.total - b.used) - (a.total - a.used))[0];
  return pick ? pick.index : null;
}

/* ---------------- step guide shown before the first run (preprocess, train) ---------------- */
export type GuideStep = { icon: ReactNode; title: ReactNode; body: ReactNode };

/** Lightbulb headline plus numbered action cards. */
export function StepGuide({ tip, steps, children }: { tip: ReactNode; steps: GuideStep[]; children?: ReactNode }) {
  return (
    <div className="card stack">
      <div className="guide-tip"><Lightbulb size={14} /><span>{tip}</span></div>
      <div className="guide-flow">
        {steps.map((x, i) => (
          <div key={i} className="guide-step">
            <div className="row" style={{ gap: 8 }}>
              <span className="guide-num">{i + 1}</span>
              {x.icon}
              <b>{x.title}</b>
            </div>
            <span>{x.body}</span>
          </div>
        ))}
      </div>
      {children}
    </div>
  );
}
