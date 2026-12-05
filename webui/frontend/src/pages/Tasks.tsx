import { useNavigate, useParams } from "react-router-dom";
import { ArrowUpRight, Square, Trash2 } from "lucide-react";
import { del, post } from "../lib/api";
import { ago, elapsed } from "../lib/format";
import { useI18n } from "../lib/i18n";
import { useJump } from "../lib/nav";
import { isActive, useStore, useTaskLookup, type Task } from "../lib/store";
import { TaskLog, TaskProgress, TaskStatus } from "../components/controls";
import { Empty, useAction } from "../components/ui";

const PROJECT_STEP: Record<string, string> = { label: "label", preprocess: "preprocess", train: "train", export: "train" };

/** The page a task belongs to (where it was started and its results live), if any. */
function taskTarget(task: Task, t: (k: string, v?: Record<string, string | number>) => string): { to: string; label: string } | null {
  const step = PROJECT_STEP[task.kind];
  if (step && task.project) return { to: `/train/${encodeURIComponent(task.project)}/${step}`, label: `${task.project} · ${t(`step_${step}`)}` };
  if (task.kind === "batch") return { to: `/batch?task=${encodeURIComponent(task.id)}`, label: t("nav_batch") };
  if (task.kind === "dialogue" && task.meta?.dialogue) return { to: `/dialogue?book=${encodeURIComponent(task.meta.dialogue)}`, label: `${t("nav_dialogue")} · ${task.meta.dialogue}` };
  return null;
}

export default function Tasks() {
  const { t, lang } = useI18n();
  const nav = useNavigate();
  const { id } = useParams();
  const { tasks } = useStore();
  const { run } = useAction();
  const jump = useJump();
  const open = (task: Task) => {
    const target = taskTarget(task, t);
    if (target) jump(target.to, t("nav_tasks"), `/tasks/${task.id}`);
  };
  // With an id in the URL show exactly that task (fetched if it is older than the pushed list); never fall back to
  // another one, or its stop / delete buttons would act on the wrong task.
  const lookup = useTaskLookup(id);
  const selected = id ? lookup.task : tasks[0];
  const selectedTarget = selected ? taskTarget(selected, t) : null;
  return (
    <div className="page" style={{ maxWidth: 1600 }}>
      <div className="split-wide" style={{ gridTemplateColumns: "minmax(0, 0.9fr) minmax(0, 1.1fr)" }}>
        <div className="card flush" style={{ maxHeight: "calc(100vh - 90px)", overflow: "auto" }}>
          {tasks.length === 0 && <Empty>—</Empty>}
          <table className="table">
            <tbody>
              {tasks.map((task) => (
                <tr key={task.id} className={`clickable ${selected?.id === task.id ? "selected" : ""}`} onClick={() => nav(`/tasks/${task.id}`)}>
                  <td style={{ width: 96 }}><TaskStatus task={task} /></td>
                  <td>
                    <div className="ellipsis" style={{ maxWidth: 320 }}>{task.title}</div>
                    <div className="small faint">{t(`kind_${task.kind}`)}{task.devices.length ? ` · GPU ${task.devices.join(",")}` : ""}</div>
                  </td>
                  <td className="small muted" style={{ whiteSpace: "nowrap" }}>{ago(task.created, lang)}</td>
                  <td className="small muted num" style={{ whiteSpace: "nowrap" }}>{task.started ? elapsed(task.started, task.ended) : ""}</td>
                  <td style={{ width: 36, paddingLeft: 0 }}>
                    {(() => {
                      const target = taskTarget(task, t);
                      return target ? (
                        <button className="btn ghost sm icon" title={t("go_to_page", { page: target.label })} aria-label={t("go_to_page", { page: target.label })} onClick={(e) => { e.stopPropagation(); open(task); }}>
                          <ArrowUpRight size={14} />
                        </button>
                      ) : null;
                    })()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {id && !selected && (
          <div className="card">
            <Empty>
              {lookup.missing ? (
                <>
                  <div>{t("task_not_found", { id })}</div>
                  <button className="btn sm" onClick={() => nav("/tasks", { replace: true })}>{t("task_back_to_list")}</button>
                </>
              ) : (
                <div className="faint">{t("loading")}…</div>
              )}
            </Empty>
          </div>
        )}
        {selected && (
          <div className="stack">
            <div className="card stack">
              <div className="row">
                <span className="card-title grow" style={{ margin: 0 }}>{selected.title}</span>
                {selectedTarget && (
                  <button className="btn sm" title={selectedTarget.to} onClick={() => open(selected)}><ArrowUpRight size={13} /> {t("go_to_page", { page: selectedTarget.label })}</button>
                )}
                {isActive(selected) ? (
                  <button className="btn sm danger" onClick={() => run(() => post(`/api/tasks/${selected.id}/cancel`))}><Square size={12} /> {selected.meta?.cancelling ? t("stopping") : t("stop")}</button>
                ) : (
                  <button className="btn sm ghost danger" onClick={() => run(() => del(`/api/tasks/${selected.id}`).then(() => nav("/tasks")))}><Trash2 size={13} /></button>
                )}
              </div>
              <TaskProgress task={selected} />
              {selected.cmd && <div className="mono small faint" style={{ wordBreak: "break-all" }}>{selected.cmd.join(" ")}</div>}
              {selected.result && <pre className="mono small muted" style={{ margin: 0, whiteSpace: "pre-wrap" }}>{JSON.stringify(selected.result, null, 1)}</pre>}
            </div>
            <TaskLog key={selected.id} taskId={selected.id} height={window.innerHeight - 330} />
          </div>
        )}
      </div>
    </div>
  );
}
