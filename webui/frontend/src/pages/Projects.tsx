import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Link, useNavigate } from "react-router-dom";
import { AlertTriangle, Check, Copy, FolderOpen, FolderPlus, LayoutGrid, List, MoreHorizontal, Pencil, Pin, PinOff, RefreshCw, RotateCcw, Search, Trash2, X } from "lucide-react";
import { api, copyText, patch } from "../lib/api";
import { ago, bytes } from "../lib/format";
import { useI18n } from "../lib/i18n";
import { isActive, useLocal, useStore, type Task } from "../lib/store";
import { Empty, Progress, Seg, errorText, useAction, useToast } from "../components/ui";
import { ProjectEditor, useDeleteProjects, type ProjectEdit } from "./project/ProjectEditor";

type Item = {
  name: string; title: string; note: string; path: string; pinned: boolean; created?: number; updated?: number;
  speakers: number; sources: number; labels_origin: "import" | "label" | null;
  labels: number | null; reviewed: number | null; train: number | null;
  checkpoints: number; latest_step: number | null; checkpoint_bytes: number; active: string[];
};
type Filter = "all" | "active" | "trained" | "untrained";
type Sort = "updated" | "created" | "name" | "checkpoints";
type View = "grid" | "list";

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

/** The step a project continues from: the first unfinished one (opening a project should land where the work is). */
function resumeStep(p: Item): string {
  if (p.checkpoints > 0 || p.train !== null) return "train";
  if (p.labels === null) return p.sources ? "label" : "data";
  if (p.labels_origin === "import" || p.reviewed !== null) return "preprocess";
  return "review";
}

export default function Projects() {
  const { t, lang } = useI18n();
  const nav = useNavigate();
  const toast = useToast();
  const { run } = useAction();
  const deleteProjects = useDeleteProjects();
  const { tasks } = useStore();
  const [items, setItems] = useState<Item[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useLocal<Filter>("projects-filter", "all");
  const [sort, setSort] = useLocal<Sort>("projects-sort", "updated");
  const [view, setView] = useLocal<View>("projects-view", "grid");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [editing, setEditing] = useState<ProjectEdit | "new" | null>(null);
  const search = useRef<HTMLInputElement>(null);

  // A failed request is shown as an error, never as "no projects yet".
  const load = useCallback(() => {
    setLoading(true);
    return api<Item[]>("/api/projects")
      .then((data) => {
        setItems(data);
        setError(null);
        // drop selections of projects that are gone
        setSelected((s) => new Set([...s].filter((n) => data.some((p) => p.name === n))));
      })
      .catch((e) => setError(errorText(e)))
      .finally(() => setLoading(false));
  }, []);
  // Live task state comes from the store; the list is refetched when a project task ends (new labels, checkpoints…).
  const live = useMemo(() => {
    const map = new Map<string, Task[]>();
    for (const x of tasks) if (x.project && isActive(x)) map.set(x.project, [...(map.get(x.project) || []), x]);
    return map;
  }, [tasks]);
  const ended = tasks.filter((x) => x.project && !isActive(x)).map((x) => x.id).join(",");
  useEffect(() => void load(), [load, ended]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (e.key === "/" && !/^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) && !el.isContentEditable) {
        e.preventDefault();
        search.current?.focus();
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  const activeOf = (p: Item) => live.get(p.name) || [];
  const needle = query.trim().toLowerCase();
  const shown = useMemo(() => {
    if (!items) return [];
    const match = (p: Item) => !needle || [p.title, p.name, p.note].some((s) => s.toLowerCase().includes(needle));
    const keep = (p: Item) =>
      filter === "all" ? true : filter === "active" ? (live.get(p.name)?.length ?? 0) > 0 : filter === "trained" ? p.checkpoints > 0 : p.checkpoints === 0;
    const order = (a: Item, b: Item) =>
      sort === "name" ? collator.compare(a.title, b.title)
        : sort === "created" ? (b.created || 0) - (a.created || 0)
          : sort === "checkpoints" ? b.checkpoints - a.checkpoints || (b.latest_step || 0) - (a.latest_step || 0)
            : (b.updated || 0) - (a.updated || 0);
    return items.filter((p) => match(p) && keep(p)).sort((a, b) => Number(b.pinned) - Number(a.pinned) || order(a, b));
  }, [items, needle, filter, sort, live]);

  const open = (p: Item) => nav(`/train/${encodeURIComponent(p.name)}/${resumeStep(p)}`);
  const update = (next: Item) => setItems((xs) => xs?.map((p) => (p.name === next.name ? next : p)) ?? xs);
  const togglePin = (p: Item) =>
    run(async () => update(await patch<Item>(`/api/projects/${encodeURIComponent(p.name)}`, { pinned: !p.pinned })), p.pinned ? t("unpinned") : t("pinned"));
  const copyPath = async (p: Item) => {
    await copyText(p.path);
    toast(t("path_copied"), "ok");
  };
  const remove = async (list: Item[]) => {
    const done = await deleteProjects(list.map((p) => ({ ...p, active: activeOf(p).map((x) => x.kind) })));
    if (!done.length) return;
    setItems((xs) => xs?.filter((p) => !done.includes(p.name)) ?? xs);
    setSelected((s) => new Set([...s].filter((n) => !done.includes(n))));
  };
  const toggle = (name: string) =>
    setSelected((s) => {
      const n = new Set(s);
      if (n.has(name)) n.delete(name);
      else n.add(name);
      return n;
    });
  const allShown = shown.length > 0 && shown.every((p) => selected.has(p.name));
  const selectAll = () => setSelected(allShown ? new Set() : new Set(shown.map((p) => p.name)));
  const picked = (items || []).filter((p) => selected.has(p.name));

  const menu = (p: Item) => [
    { icon: <FolderOpen size={13} />, label: t("open"), onClick: () => open(p) },
    { icon: <Pencil size={13} />, label: t("rename_edit"), onClick: () => setEditing(p) },
    { icon: p.pinned ? <PinOff size={13} /> : <Pin size={13} />, label: p.pinned ? t("unpin") : t("pin"), onClick: () => togglePin(p) },
    { icon: <Copy size={13} />, label: t("copy_path"), onClick: () => copyPath(p) },
    { icon: <Trash2 size={13} />, label: t("delete"), onClick: () => remove([p]), danger: true, disabled: activeOf(p).length > 0, title: activeOf(p).length ? t("project_busy") : undefined },
  ];
  const counts = {
    all: items?.length ?? 0,
    active: items?.filter((p) => live.get(p.name)?.length).length ?? 0,
    trained: items?.filter((p) => p.checkpoints > 0).length ?? 0,
    untrained: items?.filter((p) => p.checkpoints === 0).length ?? 0,
  };

  return (
    <div className="page">
      <div className="page-head">
        <h1>{t("nav_train")}</h1>
        {!!items?.length && <span className="chip">{t("projects_count", { n: items.length })}</span>}
        <span className="grow" />
        <button className="btn primary" onClick={() => setEditing("new")}><FolderPlus size={15} /> {t("new_project")}</button>
      </div>

      {!!items?.length && (
        <div className="project-toolbar">
          <div className="search-box">
            <Search size={13} />
            <input ref={search} className="input sm" placeholder={t("projects_search")} value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.key === "Escape" && setQuery("")} />
          </div>
          <Seg<Filter>
            value={filter}
            onChange={setFilter}
            options={(["all", "active", "trained", "untrained"] as const).map((f) => ({
              value: f,
              label: <>{t(`projects_filter_${f}`)} <span className="faint num">{counts[f]}</span></>,
            }))}
          />
          <span className="grow" />
          <select className="select sm" style={{ width: "auto" }} value={sort} onChange={(e) => setSort(e.target.value as Sort)} aria-label={t("sort_by")}>
            {(["updated", "created", "name", "checkpoints"] as const).map((s) => <option key={s} value={s}>{t(`projects_sort_${s}`)}</option>)}
          </select>
          <Seg<View>
            value={view}
            onChange={(v) => {
              setView(v);
              setSelected(new Set());
            }}
            options={[
              { value: "grid", label: <LayoutGrid size={13} aria-label={t("view_grid")} /> },
              { value: "list", label: <List size={13} aria-label={t("view_list")} /> },
            ]}
          />
          <button className="btn sm icon" title={t("refresh")} aria-label={t("refresh")} onClick={() => void load()} disabled={loading}>
            <RefreshCw size={13} className={loading ? "spin" : ""} />
          </button>
        </div>
      )}

      {error && (
        <div className="card" style={{ marginBottom: 12 }}>
          <Empty icon={<AlertTriangle size={20} />}>
            <div>{t("projects_load_failed")}</div>
            <div className="small bad-text">{error}</div>
            <button className="btn sm" onClick={() => void load()}><RotateCcw size={13} /> {t("review_retry")}</button>
          </Empty>
        </div>
      )}
      {!error && !items && <div className="card"><Empty><span className="faint">{t("loading")}…</span></Empty></div>}
      {!error && items && items.length === 0 && (
        <div className="card">
          <Empty icon={<FolderPlus size={22} />}>
            <div className="muted">{t("projects_empty")}</div>
            <button className="btn primary" onClick={() => setEditing("new")}><FolderPlus size={15} /> {t("new_project")}</button>
          </Empty>
        </div>
      )}
      {items && items.length > 0 && shown.length === 0 && (
        <div className="card">
          <Empty icon={<Search size={20} />}>
            <div>{t("projects_no_match")}</div>
            <button className="btn sm" onClick={() => { setQuery(""); setFilter("all"); }}>{t("review_clear_filters")}</button>
          </Empty>
        </div>
      )}

      {view === "grid" && shown.length > 0 && (
        <div className="project-grid">
          {shown.map((p) => (
            <div key={p.name} className={`card project-card ${activeOf(p).length ? "running" : ""}`} onClick={() => open(p)}>
              <div className="row" style={{ gap: 6, minWidth: 0 }}>
                {p.pinned && <Pin size={13} className="pin-mark" style={{ flex: "none" }} />}
                <Link to={`/train/${encodeURIComponent(p.name)}/${resumeStep(p)}`} className="project-title ellipsis" title={p.title} onClick={(e) => e.stopPropagation()}>{p.title}</Link>
                {p.title !== p.name && <span className="mono faint small ellipsis" style={{ flex: "0 1 auto" }} title={p.path}>{p.name}</span>}
                <span className="grow" />
                <RowMenu items={menu(p)} />
              </div>
              {p.note ? <div className="project-note small muted" title={p.note}>{p.note}</div> : null}
              <Steps p={p} t={t} />
              {activeOf(p).map((x) => <LiveTask key={x.id} task={x} t={t} />)}
              <div className="project-meta small faint">
                <span>{t("speakers_n", { n: p.speakers })}</span>
                {p.checkpoints > 0 && <span>{t("checkpoints_n", { n: p.checkpoints })}</span>}
                {p.checkpoint_bytes > 0 && <span>{bytes(p.checkpoint_bytes)}</span>}
                <span className="grow" />
                <span title={p.created ? t("created_at", { t: ago(p.created, lang) }) : undefined}>{ago(p.updated, lang)}</span>
              </div>
            </div>
          ))}
        </div>
      )}

      {view === "list" && shown.length > 0 && (
        <div className="card flush">
          {selected.size > 0 && (
            <div className="bulk-bar">
              <span>{t("selected_n", { n: selected.size })}</span>
              <button className="btn sm danger" onClick={() => remove(picked)}><Trash2 size={13} /> {t("delete")}</button>
              <span className="grow" />
              <button className="btn ghost sm" onClick={() => setSelected(new Set())}><X size={13} /> {t("clear_selection")}</button>
            </div>
          )}
          <div style={{ overflowX: "auto" }}>
            <table className="table project-table">
              <thead>
                <tr>
                  <th style={{ width: 34 }}><input type="checkbox" checked={allShown} onChange={selectAll} aria-label={t("select_all")} /></th>
                  <th>{t("col_project")}</th>
                  <th>{t("col_progress")}</th>
                  <th className="num" style={{ width: 70 }}>{t("speakers")}</th>
                  <th className="num" style={{ width: 90 }}>{t("col_samples")}</th>
                  <th className="num" style={{ width: 120 }}>Checkpoint</th>
                  <th className="num" style={{ width: 90 }}>{t("col_size")}</th>
                  <th style={{ width: 110 }}>{t("col_updated")}</th>
                  <th style={{ width: 70 }} />
                </tr>
              </thead>
              <tbody>
                {shown.map((p) => {
                  const running = activeOf(p);
                  return (
                    <tr key={p.name} className={`clickable ${selected.has(p.name) ? "selected" : ""}`} onClick={() => open(p)}>
                      <td onClick={(e) => e.stopPropagation()}>
                        <input type="checkbox" checked={selected.has(p.name)} onChange={() => toggle(p.name)} aria-label={p.title} />
                      </td>
                      <td style={{ maxWidth: 340 }}>
                        <div className="row" style={{ gap: 6, minWidth: 0 }}>
                          {p.pinned && <Pin size={12} className="pin-mark" style={{ flex: "none" }} />}
                          <b className="ellipsis" title={p.title}>{p.title}</b>
                          {p.title !== p.name && <span className="mono faint small ellipsis">{p.name}</span>}
                        </div>
                        {p.note && <div className="small faint ellipsis" title={p.note}>{p.note}</div>}
                      </td>
                      <td>{running.length ? <LiveTask task={running[0]} t={t} compact /> : <Steps p={p} t={t} compact />}</td>
                      <td className="num">{p.speakers}</td>
                      <td className="num" title={[p.labels !== null && `${t("p_labels")} ${p.labels}`, p.reviewed !== null && `${t("p_reviewed")} ${p.reviewed}`, p.train !== null && `${t("p_features")} ${p.train}`].filter(Boolean).join("\n")}>
                        {p.train ?? p.reviewed ?? p.labels ?? "—"}
                      </td>
                      <td className="num">{p.checkpoints ? <>{p.checkpoints} <span className="faint small">· {p.latest_step}</span></> : "—"}</td>
                      <td className="num small muted">{p.checkpoint_bytes ? bytes(p.checkpoint_bytes) : "—"}</td>
                      <td className="small muted">{ago(p.updated, lang)}</td>
                      <td className="actions" onClick={(e) => e.stopPropagation()}>
                        <button className="btn ghost icon sm" title={t("rename_edit")} aria-label={t("rename_edit")} onClick={() => setEditing(p)}><Pencil size={13} /></button>
                        <RowMenu items={menu(p)} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {editing && (
        <ProjectEditor
          project={editing === "new" ? null : editing}
          onClose={() => setEditing(null)}
          onDone={(name) => {
            const created = editing === "new";
            setEditing(null);
            if (created) nav(`/train/${encodeURIComponent(name)}`);
            else void load();
          }}
        />
      )}
    </div>
  );
}

type T = (key: string, vars?: Record<string, string | number>) => string;

/** Pipeline chips: which stages have output, with their row counts. */
function Steps({ p, t, compact }: { p: Item; t: T; compact?: boolean }) {
  const steps: [string, boolean, string | number | null][] = [
    [t("p_labels"), p.labels !== null, p.labels],
    [t("p_reviewed"), p.reviewed !== null, p.labels_origin === "import" && p.reviewed === null ? null : p.reviewed],
    [t("p_features"), p.train !== null, p.train],
    [t("p_trained"), p.checkpoints > 0, p.latest_step !== null ? t("p_step", { n: p.latest_step }) : null],
  ];
  return (
    <div className={`project-steps ${compact ? "compact" : ""}`}>
      {steps.map(([label, done, n]) => (
        <span key={label} className={`chip sm-chip ${done ? "ok" : ""}`}>
          {done && <Check size={11} />} {label}
          {!compact && done && n !== null && <span className="num" style={{ opacity: 0.75 }}>{n}</span>}
        </span>
      ))}
    </div>
  );
}

function LiveTask({ task, t, compact }: { task: Task; t: T; compact?: boolean }) {
  const p = task.progress || {};
  const total = p.total ?? (task.kind === "train" ? task.meta?.max_steps : null);
  return (
    <div className="project-live" style={compact ? { minWidth: 160 } : undefined}>
      <div className="row small" style={{ gap: 6 }}>
        <span className={`dot ${task.status === "queued" ? "warn" : "run"}`} />
        <span>{t(`kind_${task.kind}`)}</span>
        <span className="faint">{task.status === "queued" ? t("status_queued") : p.stage ? t(`stage_${p.stage}`) : ""}</span>
        <span className="grow" />
        {p.completed !== undefined && <span className="mono faint">{p.completed}{total ? ` / ${total}` : ""}</span>}
      </div>
      <Progress value={p.completed} total={total} indeterminate={task.status === "queued"} tone={task.status === "queued" ? "warn" : ""} />
    </div>
  );
}

type MenuItem = { icon: React.ReactNode; label: string; onClick: () => void; danger?: boolean; disabled?: boolean; title?: string };

/** "⋯" button with a small action menu (outside click, Esc, scroll or resize closes it). */
function RowMenu({ items }: { items: MenuItem[] }) {
  const btn = useRef<HTMLButtonElement>(null);
  const [pos, setPos] = useState<{ top: number; right: number } | null>(null);
  useEffect(() => {
    if (!pos) return;
    const close = () => setPos(null);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("pointerdown", close);
    window.addEventListener("resize", close);
    window.addEventListener("scroll", close, true);
    window.addEventListener("keydown", esc);
    return () => {
      window.removeEventListener("pointerdown", close);
      window.removeEventListener("resize", close);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("keydown", esc);
    };
  }, [pos]);
  const toggle = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (pos || !btn.current) return setPos(null);
    const r = btn.current.getBoundingClientRect();
    // open upwards when there is no room below
    const top = r.bottom + 4 + 190 > window.innerHeight ? Math.max(8, r.top - 4 - 190) : r.bottom + 4;
    setPos({ top, right: Math.max(8, window.innerWidth - r.right) });
  };
  return (
    <>
      <button ref={btn} className={`btn ghost icon sm ${pos ? "on" : ""}`} aria-haspopup="menu" aria-expanded={!!pos} onPointerDown={(e) => e.stopPropagation()} onClick={toggle}>
        <MoreHorizontal size={15} />
      </button>
      {pos &&
        createPortal(
          <div className="menu" role="menu" style={{ ...pos, minWidth: 160 }} onPointerDown={(e) => e.stopPropagation()} onClick={(e) => e.stopPropagation()}>
            {items.map((it) => (
              <button
                key={it.label} role="menuitem" className={`menu-item row ${it.danger ? "danger" : ""}`} style={{ gap: 8 }} disabled={it.disabled} title={it.title}
                onClick={() => {
                  setPos(null);
                  it.onClick();
                }}
              >
                {it.icon} {it.label}
              </button>
            ))}
          </div>,
          document.body,
        )}
    </>
  );
}
