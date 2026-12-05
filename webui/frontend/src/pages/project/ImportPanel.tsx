import { useEffect, useMemo, useState } from "react";
import { FileInput, FolderOpen, Loader2, Trash2, TriangleAlert, Upload } from "lucide-react";
import { api, post } from "../../lib/api";
import { useT } from "../../lib/i18n";
import { PathPicker } from "../../components/controls";
import { uniqueName } from "../../lib/format";
import { Seg, Switch, errorText, useAction, useDialog } from "../../components/ui";
import type { ImportedFile, ProjectInfo } from "../Project";

type Report = {
  path: string; name: string; stem: string; rows: number; valid: number; invalid: Record<string, number>;
  missing: number; missing_examples: string[]; languages: Record<string, number>; speaker_ids: number[];
};
type Entry = {
  path: string; name: string; audio_root: string; speaker_id: string; speaker_name: string;
  auto: boolean; report?: Report; error?: string; checking?: boolean;
  /** Speakers deleted in the speaker panel: their rows are skipped when this file is (re)imported. */
  exclude: number[];
};
type Mode = "replace" | "append";

const LANG_SHORT: Record<string, string> = { chinese: "zh", english: "en", japanese: "ja", korean: "ko" };
const isNumeric = (s: string) => /^\d+$/.test(s);
const baseName = (p: string) => p.split("/").pop() || p;
/** What an import is built from: compared against the saved list to tell whether there are unapplied edits. */
const signature = (list: Entry[], keepMissing: boolean) =>
  JSON.stringify([keepMissing, list.map((e) => [e.path, e.audio_root.trim(), e.speaker_id, e.speaker_name.trim(), e.exclude])]);
/** Imported filelists as editable rows; the speaker name follows later renames in the speaker panel. */
const fromSaved = (saved: ImportedFile[], speakers: Record<string, string>): Entry[] =>
  saved.map((x) => {
    const id = x.speaker_id ?? null;
    return {
      path: x.path, name: baseName(x.path), audio_root: x.audio_root || "", speaker_id: id === null ? "" : String(id),
      speaker_name: (id !== null && speakers[String(id)]) || x.speaker_name || "", auto: false, exclude: x.exclude_speaker_ids || [],
    };
  });

/**
 * Import one or more existing filelists as labels.jsonl, with a dry-run report per file before committing.
 * Once imported, the list stays editable (like audio sources): add, remove or retune files, then re-apply.
 */
export default function ImportPanel({ info, reload, onImported }: { info: ProjectInfo; reload: () => void; onImported?: () => void }) {
  const t = useT();
  const { run, busy } = useAction();
  const base = `/api/projects/${encodeURIComponent(info.name)}`;
  const dialog = useDialog();
  const hasLabels = !!info.files["labels.jsonl"];
  // The current labels came from these filelists: the list below is the whole import, so applying always rebuilds it.
  const imported = info.labels_origin === "import" && hasLabels;
  const savedKey = imported ? JSON.stringify([info.imports, info.import_keep_missing]) : "";
  const baseline = useMemo(() => (imported ? fromSaved(info.imports, info.speakers) : []), [savedKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const savedKeep = imported && info.import_keep_missing;
  const [entries, setEntries] = useState<Entry[]>(baseline);
  const [mode, setModeState] = useState<Mode>("replace");
  const [keepMissing, setKeepMissing] = useState(savedKeep);
  const [picker, setPicker] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [result, setResult] = useState<{ rows: number; skipped: Record<string, number> } | null>(null);

  /** Default speaker IDs: a lone file keeps its own IDs; several single-speaker files get one new ID each. */
  const assign = (list: Entry[], m: Mode): Entry[] => {
    const many = list.length > 1 || (m === "append" && hasLabels);
    // New IDs start after those already taken by files the user configured (e.g. earlier imports).
    const taken = list.filter((e) => !e.auto).flatMap((e) => (e.speaker_id !== "" ? [parseInt(e.speaker_id, 10)] : e.report?.speaker_ids || []));
    let next = Math.max(-1, ...taken, ...(m === "append" ? info.label_speakers : [])) + 1;
    // Names already used by configured files: a new file named like one of them gets "_1", "_2", ….
    const names = list.filter((e) => !e.auto).map((e) => e.speaker_name);
    return list.map((e) => {
      if (!e.auto || !e.report) return e;
      const single = e.report.speaker_ids.length === 1;
      const id = many && single ? next++ : null;
      const effective = id ?? (single ? e.report.speaker_ids[0] : null);
      const existing = effective === null ? "" : info.speakers[String(effective)] || "";
      const others = Object.entries(info.speakers).filter(([k]) => k !== String(effective)).map(([, v]) => v);
      const name = existing || (effective === null || isNumeric(e.report.stem) ? "" : uniqueName(e.report.stem, [...names, ...others]));
      names.push(name);
      return { ...e, speaker_id: id === null ? "" : String(id), speaker_name: name };
    });
  };
  const setMode = (m: Mode) => {
    setModeState(m);
    setEntries((list) => assign(list, m));
  };

  const inspect = async (paths: { path: string; audio_root: string; exclude: number[] }[]) => {
    if (!paths.length) return;
    setEntries((list) => list.map((e) => (paths.some((p) => p.path === e.path) ? { ...e, checking: true, error: undefined } : e)));
    const reports = await Promise.all(
      paths.map((p) =>
        post<Report[]>(`${base}/import-labels/inspect`, { files: [{ path: p.path, audio_root: p.audio_root, exclude_speaker_ids: p.exclude }] })
          .then((r) => ({ path: p.path, report: r[0], error: undefined as string | undefined }))
          .catch((e) => ({ path: p.path, report: undefined, error: errorText(e) })),
      ),
    );
    setEntries((list) =>
      assign(
        list.map((e) => {
          const r = reports.find((x) => x.path === e.path);
          return r ? { ...e, checking: false, report: r.report, error: r.error } : e;
        }),
        mode,
      ),
    );
  };

  // After applying (or on first load) show the saved list and re-check each file.
  useEffect(() => {
    setEntries(baseline);
    setKeepMissing(savedKeep);
    setModeState("replace");
    void inspect(baseline);
  }, [baseline]); // eslint-disable-line react-hooks/exhaustive-deps

  const add = (files: { path: string; name: string }[]) => {
    const fresh = files.filter((f) => !entries.some((e) => e.path === f.path));
    if (!fresh.length) return;
    setResult(null);
    setEntries((list) => [...list, ...fresh.map((f) => ({ ...f, audio_root: "", speaker_id: "", speaker_name: "", auto: true, exclude: [] }))]);
    void inspect(fresh.map((f) => ({ path: f.path, audio_root: "", exclude: [] })));
  };


  const upload = async (files: FileList | null) => {
    if (!files?.length) return;
    const form = new FormData();
    Array.from(files).forEach((f) => form.append("files", f, f.name));
    setUploading(true);
    const res = await run(() => api<{ path: string; name: string }[]>(`${base}/import-labels/upload`, { form }));
    setUploading(false);
    if (res) add(res);
  };

  const update = (path: string, patch: Partial<Entry>) => setEntries((list) => list.map((e) => (e.path === path ? { ...e, ...patch, auto: false } : e)));
  const remove = (path: string) => setEntries((list) => assign(list.filter((e) => e.path !== path), mode));

  // Speaker IDs used by more than one file get merged into one speaker: point that out.
  const owners = new Map<number, string[]>();
  for (const e of entries) {
    const ids = e.speaker_id !== "" ? [parseInt(e.speaker_id, 10)] : e.report?.speaker_ids || [];
    ids.forEach((id) => owners.set(id, [...(owners.get(id) || []), e.name]));
  }
  const shared = [...owners].filter(([, names]) => names.length > 1);
  const ready = entries.length > 0 && entries.every((e) => e.report && !e.checking);
  const dirty = signature(entries, keepMissing) !== signature(baseline, savedKeep);
  const isSaved = (path: string) => baseline.some((b) => b.path === path);
  const total = entries.reduce((a, e) => a + (e.report ? e.report.valid + (keepMissing ? e.report.missing : 0) : 0), 0);

  const submit = () =>
    run(async () => {
      const files = entries.map((e) => ({
        path: e.path, audio_root: e.audio_root || null, speaker_name: e.speaker_name.trim() || null,
        speaker_id: e.speaker_id === "" ? null : parseInt(e.speaker_id, 10), exclude_speaker_ids: e.exclude,
      }));
      const res = await post<{ rows: number; skipped: Record<string, number> }>(`${base}/import-labels`, { files, mode: imported ? "replace" : mode, keep_missing: keepMissing });
      setResult(res);
      reload();
      onImported?.();
    });

  // Every imported filelist was removed: applying means dropping the imported labels.
  const clear = async () => {
    const ok = await dialog.confirm({ title: t("import_clear_q"), body: t("import_clear_body", { n: info.counts["labels.jsonl"] ?? 0 }), ok: t("import_clear_ok"), danger: true });
    if (!ok) return;
    await run(async () => {
      await post(`${base}/import-labels/clear`, {});
      setResult(null);
      reload();
    }, t("import_cleared"));
  };

  const reasons = (r: Record<string, number>) =>
    Object.entries(r).filter(([, n]) => n > 0).map(([k, n]) => `${t(`skip_${k}`)} ${n}`).join(" · ");

  return (
    <div className="stack">
      <div className="row wrap">
        <button className="btn" onClick={() => setPicker(true)}><FolderOpen size={14} /> {t("pick_filelist")}</button>
        <label className="btn">
          {uploading ? <Loader2 size={14} className="spin" /> : <Upload size={14} />} {t("upload_filelist")}
          <input type="file" accept=".jsonl,.json,.txt" multiple hidden onChange={(e) => { void upload(e.target.files); e.target.value = ""; }} />
        </label>
        <span className="small faint">{t("filelist_format_hint")}</span>
      </div>

      {imported && (
        <div className="row small muted" style={{ gap: 6 }}>
          <b style={{ color: "var(--text)" }}>{t("imported_filelists")}</b>
          <span className="chip sm-chip">labels.jsonl · {info.counts["labels.jsonl"] ?? 0}</span>
          {dirty && <span className="chip sm-chip warn">{t("unapplied_changes")}</span>}
        </div>
      )}
      {entries.length > 0 && (
        <div className="card flush">
          <table className="table">
            <thead>
              <tr>
                <th>{t("file")}</th>
                <th style={{ width: 110 }}>{t("valid_rows")}</th>
                <th style={{ width: 120 }}>{t("language")}</th>
                <th style={{ width: 110 }} title={t("speaker_id_keep_hint")}>{t("speaker_id")}</th>
                <th style={{ width: 150 }}>{t("speaker")}</th>
                <th style={{ width: 40 }} />
              </tr>
            </thead>
            <tbody>
              {entries.map((e) => {
                const r = e.report;
                const problems = r ? reasons({ ...r.invalid, missing_audio: r.missing }) : "";
                return (
                  <tr key={e.path} style={{ verticalAlign: "top" }}>
                    <td style={{ maxWidth: 360 }}>
                      <div className="row" style={{ gap: 6 }}>
                        <span className="ellipsis" title={e.path}>{e.name}</span>
                        {imported && !isSaved(e.path) && <span className="chip sm-chip accent" style={{ flex: "none" }}>{t("import_new")}</span>}
                      </div>
                      {e.checking && <div className="small muted"><Loader2 size={11} className="spin" /> {t("checking")}</div>}
                      {e.error && <div className="small bad-text">{e.error}</div>}
                      {problems && <div className="small warn-text"><TriangleAlert size={11} /> {problems}</div>}
                      {r && r.missing > 0 && (
                        <>
                          <div className="small faint mono ellipsis" title={r.missing_examples.join("\n")}>{r.missing_examples[0]}</div>
                          <input
                            className="input sm mono" style={{ marginTop: 4 }} placeholder={t("audio_root_hint")} value={e.audio_root}
                            onChange={(ev) => update(e.path, { audio_root: ev.target.value })}
                            onBlur={() => void inspect([e])}
                          />
                        </>
                      )}
                    </td>
                    <td className="num">{r ? <><b className={r.valid ? "" : "bad-text"}>{r.valid}</b><span className="faint"> / {r.rows}</span></> : "…"}</td>
                    <td className="small muted">{r ? Object.entries(r.languages).map(([k, n]) => `${LANG_SHORT[k] || k} ${n}`).join(" · ") : ""}</td>
                    <td>
                      <input
                        className="input sm num" type="number" min={0} value={e.speaker_id}
                        placeholder={r ? r.speaker_ids.slice(0, 3).join(",") + (r.speaker_ids.length > 3 ? "…" : "") : ""}
                        onChange={(ev) => update(e.path, { speaker_id: ev.target.value.replace(/\D/g, "") })}
                      />
                    </td>
                    <td>
                      <input
                        className="input sm" value={e.speaker_name} placeholder="—"
                        disabled={e.speaker_id === "" && (r?.speaker_ids.length ?? 0) !== 1}
                        onChange={(ev) => update(e.path, { speaker_name: ev.target.value })}
                      />
                    </td>
                    <td><button className="btn ghost icon sm" title={t("import_remove")} onClick={() => remove(e.path)}><Trash2 size={13} /></button></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {imported && entries.length === 0 && (
        <div className="row wrap">
          <span className="small muted grow">{t("import_all_removed")}</span>
          <button className="btn danger" disabled={busy} onClick={clear}><Trash2 size={14} /> {t("import_clear_ok")}</button>
        </div>
      )}

      {entries.length > 0 && (
        <>
          {shared.length > 0 && (
            <div className="small warn-text"><TriangleAlert size={12} /> {t("shared_speaker_warning", { ids: shared.map(([id]) => id).join(", ") })}</div>
          )}
          <div className="row wrap">
            {hasLabels && !imported && (
              <Seg<Mode> value={mode} onChange={setMode} options={[
                { value: "replace", label: t("import_replace") },
                { value: "append", label: t("import_append") },
              ]} />
            )}
            <Switch checked={keepMissing} onChange={setKeepMissing} label={<span className="small">{t("keep_missing_audio")}</span>} />
            <span className="grow" />
            <span className="small muted">{t("rows_to_import", { n: total })}</span>
            <button className="btn primary" disabled={!ready || busy || total === 0 || (imported && !dirty)} onClick={submit}>
              <FileInput size={14} /> {imported ? t("import_apply") : t("import")}
            </button>
          </div>
          {hasLabels && <div className="small faint">{imported ? t("import_apply_hint") : mode === "replace" ? t("import_replace_hint") : t("import_append_hint")}</div>}
        </>
      )}

      {result && (
        <div className="small ok-text">
          {t("imported_rows", { n: result.rows })}
          {reasons(result.skipped) && <span className="muted"> · {t("skipped")}: {reasons(result.skipped)}</span>}
        </div>
      )}

      {picker && (
        <PathPicker
          title={t("pick_filelist")} files dirs={false} accept={(n) => n.toLowerCase().endsWith(".jsonl")}
          start={info.imports[0]?.path.replace(/\/[^/]*$/, "")} onClose={() => setPicker(false)}
          onPickMany={(paths) => add(paths.map((p) => ({ path: p, name: baseName(p) })))}
        />
      )}
    </div>
  );
}
