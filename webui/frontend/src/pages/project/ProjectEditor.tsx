import { useCallback, useState } from "react";
import { del, patch, post } from "../../lib/api";
import { bytes } from "../../lib/format";
import { useT } from "../../lib/i18n";
import { Modal, errorText, useDialog, useToast } from "../../components/ui";

/** Fields of a project that can be edited after creation. The folder name (`name`) is the id and never changes. */
export type ProjectEdit = { name: string; title: string; note: string; pinned?: boolean };
/** What a delete confirmation needs to tell the user how much is lost. */
export type ProjectSummary = { name: string; title: string; checkpoints: number; checkpoint_bytes: number; active: string[] };

const NAME = /^[^\\/:*?"<>|\x00-\x1f]{1,64}$/;

/** Create a project (folder name + note) or edit one (display name + note). Resolves via `onDone` with the saved name. */
export function ProjectEditor({ project, onClose, onDone }: { project?: ProjectEdit | null; onClose: () => void; onDone: (name: string) => void }) {
  const t = useT();
  const toast = useToast();
  const creating = !project;
  const [title, setTitle] = useState(project?.title ?? "");
  const [note, setNote] = useState(project?.note ?? "");
  const [busy, setBusy] = useState(false);
  const trimmed = title.trim();
  const invalid = creating ? !NAME.test(trimmed) || trimmed.startsWith(".") : trimmed.length > 64;
  const unchanged = !creating && trimmed === project!.title && note.trim() === project!.note;
  const save = async () => {
    if (invalid || busy) return;
    if (unchanged) return onClose();
    setBusy(true);
    try {
      if (creating) await post("/api/projects", { name: trimmed, note });
      else await patch(`/api/projects/${encodeURIComponent(project!.name)}`, { title: trimmed, note });
      if (!creating) toast(t("saved"), "ok");
      onDone(creating ? trimmed : project!.name);
    } catch (e) {
      toast(errorText(e), "error");
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal
      title={creating ? t("new_project") : t("edit_project")}
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose}>{t("cancel")}</button>
          <button className="btn primary" disabled={(creating && !trimmed) || invalid || busy} onClick={save}>{creating ? t("create") : t("save")}</button>
        </>
      }
    >
      <div className="stack" style={{ gap: 12 }}>
        <label className="field">
          <span className="label">{creating ? t("project_name") : t("project_title")}</span>
          <input
            className={`input ${trimmed && invalid ? "invalid" : ""}`}
            autoFocus
            value={title}
            maxLength={64}
            placeholder={creating ? undefined : project!.name}
            onChange={(e) => setTitle(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !e.nativeEvent.isComposing && save()}
          />
          {creating && trimmed && invalid && <span className="small bad-text">{t("project_name_invalid")}</span>}
          {!creating && <span className="small faint">{t("project_folder", { name: project!.name })}</span>}
        </label>
        <label className="field">
          <span className="label">{creating ? t("project_note_optional") : t("project_note")}</span>
          <textarea className="textarea" rows={4} maxLength={2000} value={note} placeholder={creating ? undefined : t("project_note_ph")} onChange={(e) => setNote(e.target.value)} />
        </label>
      </div>
    </Modal>
  );
}

/** Confirm and delete one or more projects. Resolves to the names that were actually deleted. */
export function useDeleteProjects() {
  const t = useT();
  const dialog = useDialog();
  const toast = useToast();
  return useCallback(
    async (items: ProjectSummary[]): Promise<string[]> => {
      const busy = items.filter((p) => p.active.length);
      const targets = items.filter((p) => !p.active.length);
      if (!targets.length) {
        toast(t("project_busy"), "error");
        return [];
      }
      const ckpt = targets.reduce((a, p) => a + p.checkpoints, 0);
      const size = targets.reduce((a, p) => a + p.checkpoint_bytes, 0);
      const single = targets.length === 1;
      const ok = await dialog.confirm({
        title: single ? t("delete_project_q", { name: targets[0].title }) : t("delete_projects_q", { n: targets.length }),
        danger: true,
        ok: t("delete"),
        body: (
          <div className="stack" style={{ gap: 8 }}>
            {!single && <div className="project-delete-list">{targets.map((p) => <div key={p.name} className="ellipsis">{p.title}</div>)}</div>}
            <div>{ckpt ? t("delete_project_ckpt", { n: ckpt, size: bytes(size) }) : t("delete_project_body")}</div>
            {busy.length > 0 && <div className="small warn-text">{t("delete_projects_skipped", { names: busy.map((p) => p.title).join("、") })}</div>}
          </div>
        ),
      });
      if (!ok) return [];
      const done: string[] = [];
      for (const p of targets) {
        try {
          await del(`/api/projects/${encodeURIComponent(p.name)}`);
          done.push(p.name);
        } catch (e) {
          toast(`${p.title}: ${errorText(e)}`, "error");
        }
      }
      if (done.length) toast(single ? t("project_deleted", { name: targets[0].title }) : t("projects_deleted", { n: done.length }), "ok");
      return done;
    },
    [t, dialog, toast],
  );
}
