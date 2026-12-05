import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { AlertTriangle, ChevronLeft, Pencil, RotateCcw, Trash2 } from "lucide-react";
import { ApiError, api } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { Empty, errorText } from "../components/ui";
import { ProjectEditor, useDeleteProjects } from "./project/ProjectEditor";
import DataStep from "./project/DataStep";
import LabelStep from "./project/LabelStep";
import ReviewStep from "./project/ReviewStep";
import StatsStep from "./project/StatsStep";
import PreprocessStep from "./project/PreprocessStep";
import TrainStep from "./project/TrainStep";

export type ImportedFile = { path: string; rows: number; audio_root?: string | null; speaker_id?: number | null; speaker_name?: string | null; exclude_speaker_ids?: number[] };
export type ProjectInfo = {
  name: string; title: string; note: string; pinned: boolean; created?: number; path: string; sources: { path: string; speaker_id: number }[]; speakers: Record<string, string>;
  files: Record<string, boolean>; counts: Record<string, number>; settings: Record<string, any>; tasks: any[];
  labels_origin: "import" | "label" | null; imports: ImportedFile[]; import_keep_missing: boolean; label_speakers: number[]; label_speaker_counts: Record<string, number>; review_stale: boolean;
  checkpoints: number; checkpoint_bytes: number;
};

const STEPS = ["data", "label", "review", "stats", "preprocess", "train"] as const;
export type Step = (typeof STEPS)[number];

export default function Project() {
  const t = useT();
  const nav = useNavigate();
  const deleteProjects = useDeleteProjects();
  const [editing, setEditing] = useState(false);
  const params = useParams();
  const name = params.name!;
  const step = (STEPS.includes(params.step as Step) ? params.step : "data") as Step;
  // Keyed by project name, so switching projects never shows the previous one's data under the new name.
  const [loaded, setLoaded] = useState<{ name: string; info: ProjectInfo } | null>(null);
  const [failure, setFailure] = useState<{ name: string; notFound: boolean; text: string } | null>(null);
  const info = loaded?.name === name ? loaded.info : null;
  const error = failure?.name === name ? failure : null;
  const { tasks } = useStore();
  const projectTasks = tasks.filter((x) => x.project === name);
  const finished = projectTasks.filter((x) => x.status === "done").map((x) => x.id).join(",");

  const reload = useCallback(
    () =>
      api<ProjectInfo>(`/api/projects/${encodeURIComponent(name)}`)
        .then((data) => {
          setLoaded({ name, info: data });
          setFailure(null);
        })
        .catch((e) => setFailure({ name, notFound: e instanceof ApiError && e.status === 404, text: errorText(e) })),
    [name],
  );
  useEffect(() => void reload(), [reload, finished]);
  // A review save reports the new reviewed.jsonl row count: apply it here instead of refetching the project
  // (which recounts every jsonl file) after each autosave.
  const reviewSaved = useCallback(
    (kept: number) =>
      setLoaded((l) =>
        l && l.name === name
          ? { name, info: { ...l.info, files: { ...l.info.files, "review.jsonl": true, "reviewed.jsonl": true }, counts: { ...l.info.counts, "reviewed.jsonl": kept }, review_stale: false } }
          : l,
      ),
    [name],
  );

  if (!info) {
    return (
      <div className="page">
        <div className="page-head">
          <Link to="/train" className="btn ghost icon"><ChevronLeft size={16} /></Link>
          <h1>{name}</h1>
        </div>
        <div className="card">
          {error ? (
            <Empty icon={<AlertTriangle size={20} />}>
              <div>{error.notFound ? t("project_not_found", { name }) : t("project_load_failed")}</div>
              {!error.notFound && <div className="small bad-text">{error.text}</div>}
              <div className="row" style={{ gap: 6, justifyContent: "center" }}>
                {!error.notFound && <button className="btn sm" onClick={() => void reload()}><RotateCcw size={13} /> {t("review_retry")}</button>}
                <Link to="/train" className="btn sm primary">{t("back_to_projects")}</Link>
              </div>
            </Empty>
          ) : (
            <Empty><span className="faint">{t("loading")}…</span></Empty>
          )}
        </div>
      </div>
    );
  }
  const done: Record<Step, boolean> = {
    data: info.sources.length > 0 || info.files["labels.jsonl"],
    label: info.files["labels.jsonl"],
    review: info.files["reviewed.jsonl"],
    stats: info.files["reviewed.jsonl"],
    preprocess: info.files["train.jsonl"],
    train: projectTasks.some((x) => x.kind === "train" && x.status === "done"),
  };
  const go = (s: Step) => nav(`/train/${encodeURIComponent(name)}/${s}`);
  // With an imported filelist, auto labeling is skipped and review/statistics are optional.
  const imported = info.labels_origin === "import";
  const hint: Partial<Record<Step, string>> = imported
    ? { label: t("step_skipped"), ...(info.files["reviewed.jsonl"] ? {} : { review: t("step_optional"), stats: t("step_optional") }) }
    : {};
  const running = projectTasks.filter((x) => x.status === "running" || x.status === "queued");
  const remove = async () => {
    const summary = { name, title: info.title, checkpoints: info.checkpoints, checkpoint_bytes: info.checkpoint_bytes, active: running.map((x) => x.kind) };
    if ((await deleteProjects([summary])).length) nav("/train");
  };

  return (
    <div className="page">
      <div className="page-head">
        <Link to="/train" className="btn ghost icon"><ChevronLeft size={16} /></Link>
        <h1 className="ellipsis" style={{ flexShrink: 0, maxWidth: "45%" }} title={info.title}>{info.title}</h1>
        <span className="mono faint small ellipsis" title={info.path}>{info.title !== name ? `${name} · ` : ""}{info.path}</span>
        <span className="grow" />
        <button className="btn ghost sm" title={t("rename_edit")} onClick={() => setEditing(true)}><Pencil size={14} /> {t("edit")}</button>
        <button className="btn ghost icon sm danger" title={running.length ? t("project_busy") : t("delete")} aria-label={t("delete")} disabled={running.length > 0} onClick={remove}><Trash2 size={14} /></button>
      </div>
      {info.note && <div className="small muted project-head-note">{info.note}</div>}
      {editing && (
        <ProjectEditor
          project={{ name, title: info.title, note: info.note }}
          onClose={() => setEditing(false)}
          onDone={() => {
            setEditing(false);
            void reload();
          }}
        />
      )}
      {error && (
        <div className="small bad-text row" style={{ gap: 6, marginBottom: 8 }}>
          <AlertTriangle size={13} /> {t("project_refresh_failed", { error: error.text })}
          <button className="btn ghost sm" onClick={() => void reload()}><RotateCcw size={12} /> {t("review_retry")}</button>
        </div>
      )}
      <div className="tabs">
        {STEPS.map((s, i) => (
          <button key={s} className={`${s === step ? "active" : ""} ${done[s] && !(imported && s === "label") ? "done" : ""} ${hint[s] ? "optional" : ""}`} onClick={() => go(s)}>
            <span className="step">{i + 1}</span>
            {t(`step_${s}`)}
            {s === "label" && info.counts["labels.jsonl"] !== undefined && <span className="faint small num">{info.counts["labels.jsonl"]}</span>}
            {s === "review" && info.counts["reviewed.jsonl"] !== undefined && <span className="faint small num">{info.counts["reviewed.jsonl"]}</span>}
            {s === "preprocess" && info.counts["train.jsonl"] !== undefined && <span className="faint small num">{info.counts["train.jsonl"]}</span>}
            {hint[s] && <span className="tab-hint">{hint[s]}</span>}
          </button>
        ))}
      </div>
      {step === "data" && <DataStep info={info} reload={reload} go={go} />}
      {step === "label" && <LabelStep info={info} reload={reload} next={() => go("review")} skip={() => go("preprocess")} go={go} />}
      {step === "review" && <ReviewStep info={info} next={() => go("stats")} onSaved={reviewSaved} />}
      {step === "stats" && <StatsStep info={info} next={() => go("preprocess")} />}
      {step === "preprocess" && <PreprocessStep info={info} reload={reload} next={() => go("train")} go={go} />}
      {step === "train" && <TrainStep info={info} go={go} />}
    </div>
  );
}
