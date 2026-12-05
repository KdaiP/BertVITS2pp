import { useCallback, useEffect, useRef, useState, type DragEvent, type ReactNode } from "react";
import { CheckCircle2, FolderOpen, FolderPlus, HardDrive, Loader2, RefreshCw, Trash2, Upload, X, XCircle } from "lucide-react";
import { ApiError, api, post, q, uploadRaw } from "../lib/api";
import { bytes } from "../lib/format";
import { useI18n } from "../lib/i18n";
import { useLocal, useStore } from "../lib/store";
import { PathPicker } from "./controls";
import { Modal, Progress, Seg, Switch, errorText, useAction, useDialog, useToast } from "./ui";

type Builtin = { key: string; path: string; enabled: boolean; locked: boolean; count: number };
type Dirs = { dirs: string[]; counts: Record<string, number>; builtin: Builtin[] };
const pickDirs = (r: Dirs): Dirs => ({ dirs: r.dirs, counts: r.counts, builtin: r.builtin });
type AddResult = Dirs & { added: boolean; path: string; kind: "file" | "dir"; models: string[]; newest: string | null };
type UploadDir = { upload_dir: string; upload_dir_custom: boolean };
type Status = { kind: "busy"; path: string } | { kind: "error"; text: string } | { kind: "ok"; text: string } | null;
type Upload = {
  key: string; file: File; status: "queued" | "uploading" | "checking" | "done" | "error" | "cancelled";
  loaded: number; speed: number; error?: string; id?: string; abort?: AbortController;
};
type Tab = "path" | "upload";

const ACCEPT = [".pt", ".pth", ".ckpt"];
const isCheckpoint = (name: string) => ACCEPT.some((s) => name.toLowerCase().endsWith(s));

/** Button beside a model dropdown: rescans model folders, e.g. after copying checkpoints onto the server by hand. */
export function RefreshModelsButton({ className = "btn icon" }: { className?: string }) {
  const { t } = useI18n();
  const { refreshModels } = useStore();
  const { busy, run } = useAction();
  return (
    <button type="button" className={className} title={t("models_refresh")} onClick={() => run(() => refreshModels({ force: true }))} disabled={busy}>
      <RefreshCw size={14} className={busy ? "spin" : ""} />
    </button>
  );
}

/** Button beside a model dropdown: opens the add-model dialog (server path or browser upload). */
export function AddModelButton({ onAdded, className = "btn icon", label }: { onAdded?: (id: string) => void; className?: string; label?: boolean }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className={className} title={t("add_model_hint")} onClick={() => setOpen(true)}>
        <FolderPlus size={14} />
        {label && ` ${t("add_model")}`}
      </button>
      {open && <AddModelDialog onAdded={onAdded} onClose={() => setOpen(false)} />}
    </>
  );
}

export function AddModelDialog({ onAdded, onClose }: { onAdded?: (id: string) => void; onClose: () => void }) {
  const { t } = useI18n();
  const dialog = useDialog();
  const [tab, setTab] = useLocal<Tab>("add-model-tab", "path");
  const [dirs, setDirs] = useState<Dirs>({ dirs: [], counts: {}, builtin: [] });
  const [uploadDir, setUploadDir] = useState<UploadDir | null>(null);
  const [uploads, setUploads] = useState<Upload[]>([]);
  // Reloaded on every tab switch so per-path counts include models uploaded meanwhile.
  useEffect(() => {
    api<Dirs & UploadDir>("/api/models/dirs")
      .then((r) => (setDirs(pickDirs(r)), setUploadDir({ upload_dir: r.upload_dir, upload_dir_custom: r.upload_dir_custom })))
      .catch(() => undefined);
  }, [tab]);
  const uploading = uploads.some((u) => u.status === "queued" || u.status === "uploading" || u.status === "checking");
  const close = useCallback(async () => {
    if (uploading && !(await dialog.confirm({ title: t("upload_cancel_q"), body: t("upload_cancel_body"), ok: t("upload_cancel_ok"), danger: true }))) return;
    uploads.forEach((u) => u.abort?.abort());
    onClose();
  }, [uploading, uploads, dialog, onClose, t]);
  // Dragging a file anywhere over the dialog switches to the upload tab.
  const onDragEnter = (e: DragEvent) => e.dataTransfer.types.includes("Files") && setTab("upload");

  return (
    <Modal
      title={t("add_model")}
      onClose={close}
      wide
      footer={<button className="btn" onClick={close}>{uploading ? t("cancel") : t("close")}</button>}
    >
      <div className="stack" style={{ gap: 14 }} onDragEnter={onDragEnter} onDragOver={(e) => e.preventDefault()} onDrop={(e) => e.preventDefault()}>
        {/* wrapper keeps the tab bar at its natural width instead of being stretched by the column flex */}
        <div>
          <Seg<Tab>
            value={tab}
            onChange={setTab}
            options={[
              { value: "path", label: <span className="row" style={{ gap: 6 }}><HardDrive size={13} /> {t("add_from_server")}</span> },
              { value: "upload", label: <span className="row" style={{ gap: 6 }}><Upload size={13} /> {t("add_from_upload")}{uploading ? " ·" : ""}</span> },
            ]}
          />
        </div>
        {tab === "path" ? (
          <PathTab dirs={dirs} setDirs={setDirs} onAdded={onAdded} />
        ) : (
          <UploadTab
            uploads={uploads}
            setUploads={setUploads}
            onAdded={onAdded}
            target={<UploadDirSetting value={uploadDir} locked={uploading} onSaved={(r) => (setUploadDir(r), setDirs(pickDirs(r)))} />}
          />
        )}
      </div>
    </Modal>
  );
}

/* ---------------- server path ---------------- */
/** One step: Enter / 添加 / picking in the browser registers the path right away; the dialog stays open for more. */
function PathTab({ dirs, setDirs, onAdded }: { dirs: Dirs; setDirs: (d: Dirs) => void; onAdded?: (id: string) => void }) {
  const { t } = useI18n();
  const toast = useToast();
  const { refreshModels } = useStore();
  const [last, setLast] = useLocal("add-model-last-path", "");
  const [path, setPath] = useState("");
  const [status, setStatus] = useState<Status>(null);
  const [fresh, setFresh] = useState<string | null>(null);
  const [picking, setPicking] = useState(false);
  const [removing, setRemoving] = useState<string | null>(null);
  const [toggling, setToggling] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const busy = status?.kind === "busy";

  useEffect(() => {
    if (!fresh) return;
    const timer = setTimeout(() => setFresh(null), 2500);
    return () => clearTimeout(timer);
  }, [fresh]);

  const problem = (e: unknown) => {
    if (!(e instanceof ApiError) || !e.code) return errorText(e);
    const key = `add_err_${e.code}`;
    const text = t(key, { path: e.detail?.path || "" });
    return text === key ? errorText(e) : text;
  };

  const add = async (raw: string) => {
    const value = raw.trim();
    if (busy || !value) return;
    setStatus({ kind: "busy", path: value });
    try {
      const r = await post<AddResult>("/api/models/dirs", { path: value });
      setDirs(pickDirs(r));
      setLast(r.path);
      setPath("");
      if (r.added) setFresh(r.path);
      await refreshModels();
      if (r.models[0]) onAdded?.(r.models[0]);
      const vars = { n: r.models.length, name: r.newest || "" };
      const text = r.added ? t(r.kind === "file" ? "model_file_added" : "model_dir_added", vars) : t("model_dir_known", vars);
      setStatus({ kind: "ok", text: onAdded && r.models[0] ? `${text} ${t("model_selected")}` : text });
    } catch (e) {
      setPath(value);
      setStatus({ kind: "error", text: problem(e) });
    }
    setTimeout(() => input.current?.focus());
  };
  const remove = async (d: string) => {
    setRemoving(d);
    try {
      setDirs(pickDirs(await post<Dirs>("/api/models/dirs/remove", { path: d })));
      await refreshModels();
    } catch (e) {
      toast(errorText(e), "error");
    } finally {
      setRemoving(null);
    }
  };

  const toggle = async (key: string, enabled: boolean) => {
    setToggling(key);
    try {
      setDirs(pickDirs(await post<Dirs>("/api/models/roots", { key, enabled })));
      await refreshModels();
    } catch (e) {
      toast(errorText(e), "error");
    } finally {
      setToggling(null);
    }
  };

  return (
    <>
      <div className="stack" style={{ gap: 6 }}>
        <span className="label">{t("model_path_label")}</span>
        <div className="row" style={{ gap: 6 }}>
          <input
            ref={input}
            className={`input mono ${status?.kind === "error" ? "invalid" : ""}`}
            autoFocus
            spellCheck={false}
            value={busy ? status.path : path}
            disabled={busy}
            placeholder={t("model_path_placeholder")}
            onChange={(e) => {
              setPath(e.target.value);
              if (status?.kind === "error") setStatus(null);
            }}
            onKeyDown={(e) => e.key === "Enter" && add(path)}
          />
          <button className="btn" style={{ flex: "none" }} disabled={busy} onClick={() => setPicking(true)}><FolderOpen size={14} /> {t("browse")}</button>
          <button className="btn primary" style={{ flex: "none" }} disabled={busy || !path.trim()} onClick={() => add(path)}>
            {busy ? <Loader2 size={14} className="spin" /> : <FolderPlus size={14} />} {busy ? t("adding") : t("add")}
          </button>
        </div>
        {status && status.kind !== "busy" && (
          <div className={`row small ${status.kind === "error" ? "bad-text" : "ok-text"}`} style={{ alignItems: "flex-start" }}>
            {status.kind === "error" ? <XCircle size={14} style={{ flex: "none", marginTop: 2 }} /> : <CheckCircle2 size={14} style={{ flex: "none", marginTop: 2 }} />}
            <span>{status.text}</span>
          </div>
        )}
      </div>

      <div className="stack" style={{ gap: 4, borderTop: "1px solid var(--line)", paddingTop: 12 }}>
        <span className="label small muted">{t("model_dirs_added")}</span>
        {dirs.builtin.map((r) => (
          <div key={r.key} className={`dir-row row ${r.enabled ? "" : "off"}`} style={{ gap: 8 }}>
            <span className="mono small ellipsis-start grow" title={r.path}><bdi>{r.path}</bdi></span>
            <span className="chip sm-chip" style={{ flex: "none" }}>{t("default")}</span>
            <span className="small faint" style={{ flex: "none", minWidth: 56, textAlign: "right" }}>{r.enabled ? t("models_n", { n: r.count }) : t("root_disabled")}</span>
            <span style={{ flex: "none", width: 34, display: "flex", justifyContent: "center" }} title={r.locked && r.enabled ? t("root_locked") : r.enabled ? t("root_disable") : t("root_enable")}>
              {toggling === r.key ? (
                <Loader2 size={13} className="spin" />
              ) : (
                <Switch checked={r.enabled} disabled={!!toggling || (r.locked && r.enabled)} onChange={(v) => toggle(r.key, v)} />
              )}
            </span>
          </div>
        ))}
        {dirs.dirs.length ? (
          dirs.dirs.map((d) => (
            <div key={d} className={`dir-row row ${fresh === d ? "fresh" : ""}`} style={{ gap: 8 }}>
              <span className="mono small ellipsis-start grow" title={d}><bdi>{d}</bdi></span>
              <span className="small faint" style={{ flex: "none", minWidth: 56, textAlign: "right" }}>{t("models_n", { n: dirs.counts[d] ?? 0 })}</span>
              <span style={{ flex: "none", width: 34, display: "flex", justifyContent: "center" }}>
                <button className="btn ghost icon sm" title={t("model_dir_remove")} disabled={removing === d} onClick={() => remove(d)}>
                  {removing === d ? <Loader2 size={13} className="spin" /> : <Trash2 size={13} />}
                </button>
              </span>
            </div>
          ))
        ) : null}
      </div>

      {picking && (
        <PathPicker
          title={t("pick_model_path")}
          start={path.trim() || last || undefined}
          files
          audioOnly={false}
          accept={isCheckpoint}
          onPick={(p) => add(p)}
          onClose={() => setPicking(false)}
        />
      )}
    </>
  );
}

/* ---------------- browser upload ---------------- */
function UploadTab({ uploads, setUploads, onAdded, target }: {
  uploads: Upload[]; setUploads: (fn: (u: Upload[]) => Upload[]) => void; onAdded?: (id: string) => void; target: ReactNode;
}) {
  const { t } = useI18n();
  const toast = useToast();
  const dialog = useDialog();
  const { refreshModels } = useStore();
  const [over, setOver] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const running = useRef(false);
  const queue = useRef<Upload[]>([]);
  const patch = (key: string, p: Partial<Upload>) => setUploads((xs) => xs.map((u) => (u.key === key ? { ...u, ...p } : u)));

  const pump = async () => {
    if (running.current) return;
    running.current = true;
    let lastId: string | undefined;
    while (queue.current.length) {
      const item = queue.current.shift()!;
      if (item.abort?.signal.aborted) continue;
      const abort = new AbortController();
      patch(item.key, { status: "uploading", abort });
      try {
        const check = await post<{ name: string; exists: boolean; free: number }>("/api/models/upload/check", { name: item.file.name });
        if (check.free < item.file.size) throw new Error(t("upload_no_space", { free: bytes(check.free) }));
        let overwrite = false;
        if (check.exists) {
          overwrite = await dialog.confirm({ title: t("upload_exists_q", { name: check.name }), body: t("upload_exists_body"), ok: t("overwrite"), danger: true });
          if (!overwrite) {
            patch(item.key, { status: "cancelled", abort: undefined });
            continue;
          }
        }
        const started = performance.now();
        const r = await uploadRaw<{ id: string; num_speakers: number }>(
          `/api/models/upload?${q({ name: item.file.name, overwrite })}`,
          item.file,
          (loaded, total) => {
            const secs = (performance.now() - started) / 1000;
            patch(item.key, { loaded, speed: secs > 0.3 ? loaded / secs : 0, status: loaded >= total ? "checking" : "uploading" });
          },
          abort.signal,
        );
        patch(item.key, { status: "done", loaded: item.file.size, id: r.id, abort: undefined });
        lastId = r.id;
      } catch (e) {
        const cancelled = e instanceof DOMException && e.name === "AbortError";
        patch(item.key, { status: cancelled ? "cancelled" : "error", error: cancelled ? undefined : errorText(e), abort: undefined });
      }
    }
    running.current = false;
    if (lastId) {
      await refreshModels();
      onAdded?.(lastId);
      toast(t("upload_model_done"), "ok");
    }
  };

  const addFiles = (files: FileList | File[] | null) => {
    const list = Array.from(files || []);
    const bad = list.filter((f) => !isCheckpoint(f.name));
    if (bad.length) toast(t("upload_wrong_type", { names: bad.map((f) => f.name).join(", ") }), "error");
    const items: Upload[] = list.filter((f) => isCheckpoint(f.name)).map((file) => ({
      key: `${file.name}:${file.size}:${Math.random()}`, file, status: "queued", loaded: 0, speed: 0, abort: new AbortController(),
    }));
    if (!items.length) return;
    setUploads((xs) => [...xs.filter((u) => u.status !== "cancelled"), ...items]);
    queue.current.push(...items);
    pump();
  };
  const cancel = (u: Upload) => {
    u.abort?.abort();
    queue.current = queue.current.filter((x) => x.key !== u.key);
    if (u.status === "queued") patch(u.key, { status: "cancelled", abort: undefined });
  };
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    addFiles(e.dataTransfer.files);
  };

  return (
    <>
      <div
        className={`dropzone ${over ? "over" : ""}`}
        role="button"
        tabIndex={0}
        onClick={() => picker.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && picker.current?.click()}
        onDragOver={(e) => (e.preventDefault(), setOver(true))}
        onDragLeave={() => setOver(false)}
        onDrop={drop}
      >
        <Upload size={24} />
        <b>{t("upload_drop")}</b>
        <span className="small muted">{t("upload_drop_hint")}</span>
        <input ref={picker} type="file" multiple accept={ACCEPT.join(",")} hidden onChange={(e) => (addFiles(e.target.files), (e.target.value = ""))} />
      </div>
      {target}
      {uploads.length > 0 && (
        <div className="stack" style={{ gap: 10 }}>
          {uploads.map((u) => (
            <UploadRow key={u.key} u={u} onCancel={() => cancel(u)} onDismiss={() => setUploads((xs) => xs.filter((x) => x.key !== u.key))} />
          ))}
        </div>
      )}
    </>
  );
}

/** "Uploaded weights are saved to <folder>", editable in place (typed or browsed; a missing folder is created). */
function UploadDirSetting({ value, locked, onSaved }: { value: UploadDir | null; locked: boolean; onSaved: (r: UploadDir & Dirs) => void }) {
  const { t } = useI18n();
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [picking, setPicking] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const current = value?.upload_dir || "";

  const save = async (raw: string) => {
    if (saving) return;
    setSaving(true);
    setError(null);
    try {
      onSaved(await api<UploadDir & Dirs>("/api/models/upload/dir", { method: "PUT", body: { path: raw.trim() } }));
      setEditing(false);
    } catch (e) {
      const key = e instanceof ApiError && e.code ? `add_err_${e.code}` : "";
      const msg = key ? t(key, { path: (e as ApiError).detail?.path || "" }) : "";
      setError(msg && msg !== key ? msg : errorText(e));
      setTimeout(() => input.current?.focus());
    } finally {
      setSaving(false);
    }
  };
  const edit = () => {
    setText(current);
    setError(null);
    setEditing(true);
  };

  return (
    <div className="stack" style={{ gap: 6 }}>
      <span className="label">{t("upload_target")}</span>
      {editing ? (
        <div className="row" style={{ gap: 6 }}>
          <input
            ref={input}
            className={`input mono ${error ? "invalid" : ""}`}
            autoFocus
            spellCheck={false}
            value={text}
            disabled={saving}
            placeholder={t("upload_dir_placeholder")}
            onChange={(e) => (setText(e.target.value), setError(null))}
            onKeyDown={(e) => {
              if (e.key === "Enter" && text.trim()) save(text);
              if (e.key === "Escape") (e.stopPropagation(), setEditing(false));
            }}
          />
          <button className="btn" style={{ flex: "none" }} disabled={saving} onClick={() => setPicking(true)}><FolderOpen size={14} /> {t("browse")}</button>
          <button className="btn primary" style={{ flex: "none" }} disabled={saving || !text.trim() || text.trim() === current} onClick={() => save(text)}>
            {saving && <Loader2 size={14} className="spin" />} {t("save")}
          </button>
          <button className="btn" style={{ flex: "none" }} disabled={saving} onClick={() => setEditing(false)}>{t("cancel")}</button>
        </div>
      ) : (
        <div className="row" style={{ gap: 8 }}>
          <span className="mono small ellipsis-start grow" title={current}><bdi>{current}</bdi></span>
          {value && !value.upload_dir_custom && <span className="chip sm-chip" style={{ flex: "none" }}>{t("default")}</span>}
          <button className="btn sm" style={{ flex: "none" }} disabled={!value || locked} title={locked ? t("upload_dir_locked") : undefined} onClick={edit}>
            <FolderOpen size={13} /> {t("change")}
          </button>
          {value?.upload_dir_custom && (
            <button className="btn ghost sm" style={{ flex: "none" }} disabled={locked || saving} onClick={() => save("")}>{t("restore_default")}</button>
          )}
        </div>
      )}
      {error && (
        <div className="row small bad-text" style={{ alignItems: "flex-start" }}>
          <XCircle size={14} style={{ flex: "none", marginTop: 2 }} /> <span>{error}</span>
        </div>
      )}
      {picking && (
        <PathPicker
          title={t("pick_upload_dir")}
          start={text.trim() || current || undefined}
          audioOnly={false}
          accept={() => false}
          onPick={(p) => (setText(p), save(p))}
          onClose={() => setPicking(false)}
        />
      )}
    </div>
  );
}

function UploadRow({ u, onCancel, onDismiss }: { u: Upload; onCancel: () => void; onDismiss: () => void }) {
  const { t } = useI18n();
  const active = u.status === "queued" || u.status === "uploading" || u.status === "checking";
  const remaining = u.speed > 0 ? (u.file.size - u.loaded) / u.speed : null;
  return (
    <div className="upload-row">
      <div className="row small" style={{ gap: 8 }}>
        {u.status === "done" ? <CheckCircle2 size={14} className="ok-text" /> : u.status === "error" ? <XCircle size={14} className="bad-text" /> : active ? <Loader2 size={14} className={u.status === "queued" ? "faint" : "spin"} /> : <X size={14} className="faint" />}
        <span className="ellipsis grow mono" title={u.file.name}>{u.file.name}</span>
        <span className="faint num" style={{ flex: "none" }}>
          {u.status === "uploading"
            ? `${bytes(u.loaded)} / ${bytes(u.file.size)}${u.speed ? ` · ${bytes(u.speed)}/s` : ""}${remaining !== null && remaining > 1 ? ` · ${t("upload_eta", { s: Math.ceil(remaining) })}` : ""}`
            : u.status === "checking" ? t("upload_checking")
            : u.status === "queued" ? t("upload_queued")
            : u.status === "done" ? t("upload_done_row")
            : u.status === "cancelled" ? t("upload_cancelled")
            : bytes(u.file.size)}
        </span>
        {active ? (
          <button className="btn ghost icon sm" title={t("cancel")} onClick={onCancel}><X size={13} /></button>
        ) : (
          <button className="btn ghost icon sm" title={t("dismiss")} onClick={onDismiss}><X size={13} /></button>
        )}
      </div>
      {(u.status === "uploading" || u.status === "checking") && (
        <Progress value={u.loaded} total={u.file.size} indeterminate={u.status === "checking"} />
      )}
      {u.error && <div className="small bad-text">{u.error}</div>}
    </div>
  );
}
