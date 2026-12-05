import { useEffect, useState } from "react";
import { ArrowRight, AudioLines, FileText, FolderOpen, FolderUp, Plus, Trash2, Upload } from "lucide-react";
import { api, post, put } from "../../lib/api";
import { useT } from "../../lib/i18n";
import { PathPicker } from "../../components/controls";
import { Switch, useAction, useDialog, useToast } from "../../components/ui";
import { useLocal } from "../../lib/store";
import { uniqueName } from "../../lib/format";
import type { ProjectInfo, Step } from "../Project";
import ImportPanel from "./ImportPanel";
import FilelistHelp from "./FilelistHelp";

type Source = { path: string; speaker_id: number };

type DataMode = "audio" | "filelist";

export default function DataStep({ info, reload, go }: { info: ProjectInfo; reload: () => void; go: (s: Step) => void }) {
  const t = useT();
  const toast = useToast();
  const dialog = useDialog();
  const { run, busy } = useAction();
  const [sources, setSources] = useState<Source[]>(info.sources);
  const [speakers, setSpeakers] = useState<Record<string, string>>(info.speakers);
  const [split, setSplit] = useState(true);
  const [picker, setPicker] = useState(false);
  const initialMode: DataMode | "" = info.labels_origin === "import" ? "filelist" : info.sources.length || info.labels_origin === "label" ? "audio" : "";
  const [mode, setMode] = useLocal<DataMode | "">(`data-mode:${info.name}`, initialMode);
  const [uploadName, setUploadName] = useState("");
  const [progress, setProgress] = useState<string | null>(null);
  const [dirty, setDirty] = useState(false);
  const base = `/api/projects/${encodeURIComponent(info.name)}`;

  useEffect(() => {
    // Don't clobber a field the user is still typing in when another save reloads the project.
    if (dirty) return;
    setSources(info.sources);
    setSpeakers(info.speakers);
  }, [info]); // eslint-disable-line react-hooks/exhaustive-deps

  const nextId = () => Math.max(-1, ...sources.map((s) => s.speaker_id), ...Object.keys(speakers).map(Number)) + 1;

  const addPath = (path: string) =>
    run(async () => {
      const proposals = await post<{ path: string; speaker_id: number; speaker: string }[]>(`${base}/sources/scan`, { path, split });
      let id = nextId();
      const names = { ...speakers };
      const added = proposals.filter((p) => !sources.some((s) => s.path === p.path)).map((p) => {
        const sid = id++;
        if (!names[String(sid)] && p.speaker && !/^\d+$/.test(p.speaker)) names[String(sid)] = uniqueName(p.speaker, Object.values(names));
        return { path: p.path, speaker_id: sid };
      });
      if (!added.length) return;
      await persist([...sources, ...added], names);
    }, t("saved"));

  /** Every edit is saved as soon as it is made (text fields on blur): there is no save button. */
  const persist = async (nextSources: Source[], nextSpeakers: Record<string, string>) => {
    setSources(nextSources);
    setSpeakers(nextSpeakers);
    await put(`${base}/sources`, { sources: nextSources, speakers: nextSpeakers });
    setDirty(false);
    reload();
  };
  const commit = (nextSources = sources, nextSpeakers = speakers) => run(() => persist(nextSources, nextSpeakers));
  /** Text fields: edit locally while typing, save when the field loses focus. */
  const commitIfDirty = () => { if (dirty) void commit(); };

  /** Browser upload: with a folder + split, each first-level subfolder becomes one speaker. */
  const upload = async (files: FileList | null, folder: boolean) => {
    if (!files?.length) return;
    const groups = new Map<string, File[]>();
    for (const file of Array.from(files)) {
      const rel = (file as any).webkitRelativePath || file.name;
      const parts = rel.split("/");
      const key = folder && split && parts.length > 2 ? parts[1] : uploadName.trim() || (folder ? parts[0] : "speaker");
      groups.set(key, [...(groups.get(key) || []), file]);
    }
    let id = nextId();
    const names = { ...speakers };
    const added: Source[] = [];
    for (const [speaker, list] of groups) {
      for (let i = 0; i < list.length; i += 50) {
        setProgress(`${speaker} ${Math.min(i + 50, list.length)}/${list.length}`);
        const form = new FormData();
        form.append("speaker", speaker);
        list.slice(i, i + 50).forEach((f) => form.append("files", f, (f as any).webkitRelativePath || f.name));
        const res = await run(() => api(`${base}/upload`, { form }));
        if (!res) {
          setProgress(null);
          return;
        }
        if (i === 0 && !sources.some((s) => s.path === res.path) && !added.some((s) => s.path === res.path)) {
          const sid = id++;
          added.push({ path: res.path, speaker_id: sid });
          if (!/^\d+$/.test(speaker)) names[String(sid)] = uniqueName(speaker, Object.values(names));
        }
      }
    }
    setProgress(null);
    const merged = [...sources, ...added];
    setSources(merged);
    setSpeakers(names);
    await run(() => put(`${base}/sources`, { sources: merged, speakers: names }));
    reload();
    toast(t("uploaded"), "ok");
  };

  /** Delete a speaker with its name, audio sources and (after confirming) its label and review rows. */
  const removeSpeaker = async (id: number) => {
    const key = String(id);
    const labelRows = info.label_speaker_counts[key] ?? 0;
    const sourceCount = sources.filter((s) => s.speaker_id === id).length;
    const nextSources = sources.filter((s) => s.speaker_id !== id);
    const nextSpeakers = Object.fromEntries(Object.entries(speakers).filter(([k]) => k !== key));
    const who = speakers[key]?.trim() || `#${id}`;
    if (labelRows || sourceCount) {
      const body = [
        labelRows ? t("speaker_delete_labels", { n: labelRows }) : "",
        sourceCount ? t("speaker_delete_sources", { n: sourceCount }) : "",
      ].filter(Boolean).join(" ");
      if (!(await dialog.confirm({ title: t("speaker_delete_q", { name: who }), body, ok: t("delete"), danger: true }))) return;
    }
    if (!labelRows) {
      // No label rows to delete on the server: just save the edited sources and names.
      await commit(nextSources, nextSpeakers);
      return;
    }
    await run(async () => {
      // Keep edits still being typed: save them (without this speaker) before the server deletes its rows.
      if (dirty) await put(`${base}/sources`, { sources: nextSources, speakers: nextSpeakers });
      await post(`${base}/speakers/${id}/delete`, {});
      setDirty(false);
      reload();
    }, t("speaker_deleted", { name: who }));
  };

  const ids = Array.from(new Set([...sources.map((s) => s.speaker_id), ...Object.keys(speakers).map(Number), ...info.label_speakers])).sort((a, b) => a - b);
  const hasLabels = !!info.files["labels.jsonl"];

  const choice = (m: DataMode, icon: React.ReactNode, title: string, desc: string) => (
    <button type="button" className={`choice ${mode === m ? "active" : ""}`} onClick={() => setMode(m)}>
      <span className="choice-icon">{icon}</span>
      <span className="stack" style={{ gap: 2 }}>
        <b>{title}</b>
        <span className="small muted">{desc}</span>
      </span>
    </button>
  );

  return (
    <div className="split">
      <div className="stack">
        <div className="choices">
          {choice("audio", <AudioLines size={18} />, t("mode_audio"), t("mode_audio_desc"))}
          {choice("filelist", <FileText size={18} />, t("mode_filelist"), t("mode_filelist_desc"))}
        </div>
        {mode === "" && <div className="empty" style={{ padding: 24 }}>{t("pick_data_mode")}</div>}

        {mode === "filelist" && (
          <>
            <div className="card stack">
              <div className="card-title" style={{ margin: 0 }}>{t("mode_filelist")}</div>
              <ImportPanel info={info} reload={reload} />
            </div>
            {hasLabels && (
              <div className="row wrap">
                {info.labels_origin !== "import" && <span className="chip ok">labels.jsonl · {info.counts["labels.jsonl"]}</span>}
                <span className="grow" />
                <button className="btn" onClick={() => go("review")}>{t("review_optional")}</button>
                <button className="btn primary" onClick={() => go("preprocess")}>{t("go_preprocess")} <ArrowRight size={14} /></button>
              </div>
            )}
            <FilelistHelp />
          </>
        )}

        {mode === "audio" && (
        <>
        <div className="card flush">
          <table className="table">
            <thead>
              <tr>
                <th>{t("source_path")}</th>
                <th style={{ width: 110 }}>{t("speaker_id")}</th>
                <th style={{ width: 40 }} />
              </tr>
            </thead>
            <tbody>
              {sources.map((s, i) => (
                <tr key={s.path}>
                  <td className="mono small ellipsis" style={{ maxWidth: 520 }} title={s.path}>{s.path}</td>
                  <td>
                    <input className="input sm num" type="number" min={0} value={s.speaker_id} onChange={(e) => { setSources((xs) => xs.map((x, j) => (j === i ? { ...x, speaker_id: Math.max(0, parseInt(e.target.value || "0", 10)) } : x))); setDirty(true); }} onBlur={commitIfDirty} />
                  </td>
                  <td><button className="btn ghost icon sm" disabled={busy} onClick={() => void commit(sources.filter((_, j) => j !== i))}><Trash2 size={13} /></button></td>
                </tr>
              ))}
              {sources.length === 0 && <tr><td colSpan={3} className="faint" style={{ padding: 24, textAlign: "center" }}>—</td></tr>}
            </tbody>
          </table>
        </div>
        <div className="row wrap">
          <button className="btn" onClick={() => setPicker(true)}><FolderOpen size={14} /> {t("add_server_path")}</button>
          <Switch checked={split} onChange={setSplit} label={<span className="small">{t("split_by_subdir")}</span>} />
        </div>
        <div className="card stack">
          <div className="row wrap">
            <input className="input" style={{ width: 200 }} placeholder={t("speaker_name_for_upload")} value={uploadName} onChange={(e) => setUploadName(e.target.value)} />
            <label className="btn"><Upload size={14} /> {t("upload_files")}<input type="file" accept="audio/*" multiple hidden onChange={(e) => upload(e.target.files, false)} /></label>
            <label className="btn"><FolderUp size={14} /> {t("upload_folder")}<input type="file" multiple hidden {...({ webkitdirectory: "", directory: "" } as any)} onChange={(e) => upload(e.target.files, true)} /></label>
            {progress && <span className="small muted"><span className="dot run" /> {progress}</span>}
          </div>
        </div>
        <div className="row">
          <span className="grow" />
          <button className="btn" onClick={() => go("label")}>{t("next")} <ArrowRight size={14} /></button>
        </div>
        </>
        )}
      </div>
      <div className="card">
        <div className="card-title">
          <span className="grow">{t("speaker_names")}</span>
          <button className="btn ghost icon sm" disabled={busy} onClick={() => void commit(sources, { ...speakers, [String(nextId())]: "" })}><Plus size={13} /></button>
        </div>
        <table className="table">
          <tbody>
            {ids.map((id) => (
              <tr key={id}>
                <td className="mono num" style={{ width: 40 }}>{id}</td>
                <td><input className="input sm" value={speakers[String(id)] || ""} placeholder="—" onChange={(e) => { setSpeakers((s) => ({ ...s, [String(id)]: e.target.value })); setDirty(true); }} onBlur={commitIfDirty} /></td>
                <td style={{ width: 34 }}>
                  <button className="btn ghost icon sm" title={t("speaker_delete")} disabled={busy} onClick={() => void removeSpeaker(id)}><Trash2 size={13} /></button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {picker && <PathPicker title={t("add_server_path")} onClose={() => setPicker(false)} onPick={addPath} />}
    </div>
  );
}
