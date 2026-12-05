import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { useVirtualizer } from "@tanstack/react-virtual";
import { ArrowDown, ArrowUp, Boxes, ChevronDown, ChevronRight, Cpu, Loader2, Mic, Pencil, Power, RefreshCw, RotateCcw, Search, Settings2 } from "lucide-react";
import { post, put } from "../lib/api";
import { ago, bytes } from "../lib/format";
import { useI18n } from "../lib/i18n";
import { useJump } from "../lib/nav";
import { useLocal, useStore, type LoadedModel, type ModelInfo, type ModelMeta, type Pool } from "../lib/store";
import { Empty, Modal, Progress, useAction, useDialog, useToast } from "../components/ui";
import { useDeviceOptions, type DeviceOption } from "../components/controls";
import { AddModelButton } from "../components/AddModel";

const COLLAPSE_OVER = 3;

/** Readable name for a checkpoint folder: "workspace/projects/foo/checkpoints" → "foo". */
function groupTitle(group: string) {
  const parts = group.split(/[\\/]/).filter((p) => p && p !== ".");
  let i = parts.length - 1;
  if (i > 0 && parts[i] === "checkpoints") i--;
  return parts[i] || group;
}

export default function Models() {
  const { t, lang } = useI18n();
  const jump = useJump();
  const dialog = useDialog();
  const toast = useToast();
  const { models, pool, refreshModels, setPool } = useStore();
  const { run } = useAction();
  const [query, setQuery] = useState("");
  const [open, setOpen] = useLocal<string[]>("models-open", []);
  const [editing, setEditing] = useState<ModelInfo | null>(null);
  const [busy, setBusy] = useState<Set<string>>(new Set());
  const [unloading, setUnloading] = useState<Set<string>>(new Set());
  const [unloadingAll, setUnloadingAll] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  const devices = useDeviceOptions();
  const loaded = useMemo(() => new Map(pool?.models.map((m) => [m.id, m])), [pool]);
  const loadingIds = useMemo(() => new Set(pool?.loading || []), [pool]);
  const nameOf = (id: string) => models.find((m) => m.id === id)?.name || loaded.get(id)?.name || id;

  const needle = query.trim().toLowerCase();
  const groups = useMemo(() => {
    const map = new Map<string, ModelInfo[]>();
    for (const m of models) map.set(m.group, [...(map.get(m.group) || []), m]);
    return [...map.entries()].map(([group, items]) => ({
      group,
      items,
      matches: needle ? items.filter((m) => m.name.toLowerCase().includes(needle) || m.id.toLowerCase().includes(needle)) : items,
      meta: items.find((m) => m.meta?.ok)?.meta || null,
    }));
  }, [models, needle]);
  const visibleGroups = groups.filter((g) => g.matches.length);

  const act = async (id: string, fn: () => Promise<unknown>, ok?: string) => {
    setBusy((s) => new Set(s).add(id));
    await run(fn, ok);
    setBusy((s) => {
      const n = new Set(s);
      n.delete(id);
      return n;
    });
  };
  // "" lets the server pick (the GPU with the most free memory); the toast reports where it actually landed.
  const load = (m: ModelInfo, device = "") =>
    act(m.id, async () => {
      const r = await post<LoadedModel>("/api/models/load", { id: m.id, device });
      toast(t("model_loaded_on", { name: m.name, device: r.device }), "ok");
    });
  const isUnloading = (id: string) => unloadingAll || unloading.has(id);
  // Unloading can wait for a synthesis in progress; apply the returned pool so the row disappears as soon as it is done.
  const unload = async (id: string) => {
    if (isUnloading(id)) return;
    const name = nameOf(id);
    setUnloading((s) => new Set(s).add(id));
    await run(async () => setPool(await post<Pool>("/api/models/unload", { id })), t("model_unloaded", { name }));
    setUnloading((s) => {
      const n = new Set(s);
      n.delete(id);
      return n;
    });
  };
  const move = (id: string, device: string) => act(id, () => post("/api/models/move", { id, device }), t("model_moved", { device }));
  const trySynth = (id: string) => jump(`/synth?model=${encodeURIComponent(id)}`, t("nav_models"));
  const unloadAll = async () => {
    const n = pool?.models.length || 0;
    if (unloadingAll || !(await dialog.confirm({ title: t("unload_all_q", { n }), body: t("unload_all_body"), ok: t("unload_all"), danger: true }))) return;
    setUnloadingAll(true);
    await run(async () => setPool(await post<Pool>("/api/models/unload", {})));
    setUnloadingAll(false);
  };
  const refresh = async () => {
    setRefreshing(true);
    await run(() => refreshModels({ force: true }));
    setRefreshing(false);
  };
  const toggle = (group: string) => setOpen((o) => (o.includes(group) ? o.filter((g) => g !== group) : [...o, group]));
  const setLimit = (key: "max_models" | "vram_limit_gb", v: number) => run(() => put("/api/models/pool", { [key]: v }));

  const gpuBytes =
    (pool?.models || []).filter((m) => m.device !== "cpu").reduce((a, m) => a + m.bytes, 0) +
    Object.entries(pool?.frontends || {}).filter(([d]) => d !== "cpu").reduce((a, [, b]) => a + b, 0);
  const loadedCount = pool?.models.length ?? 0;
  const maxModels = pool?.limits.max_models ?? 0;
  const vramLimit = (pool?.limits.vram_limit_gb ?? 0) * 2 ** 30;

  return (
    <div className="page">
      <div className="page-head">
        <h1>{t("nav_models")}</h1>
      </div>

      {/* resident pool: what is in GPU memory right now, and the auto-unload rules */}
      <section className="card flush" style={{ marginBottom: 16 }}>
        <div className="section-head">
          <h2>{t("pool_title")}</h2>
          <Meter label={t("loaded_models")} value={String(loadedCount)} limit={maxModels > 0 ? String(maxModels) : t("unlimited")} ratio={maxModels > 0 ? loadedCount / maxModels : null} />
          <Meter label={t("pool_vram")} value={bytes(gpuBytes)} limit={vramLimit > 0 ? bytes(vramLimit) : t("unlimited")} ratio={vramLimit > 0 ? gpuBytes / vramLimit : null} />
          <span className="grow" />
          {/* auto-unload limits: always visible, labelled inputs */}
          <div className="pool-limits" title={`${t("max_models_hint")}\n${t("unlimited_hint")}`}>
            <span className="pool-limits-k"><Settings2 size={13} /> {t("auto_unload_limits")}</span>
            <label className="pool-limit">
              <span>{t("limit_models")}</span>
              <LimitInput label={t("max_models")} value={maxModels} step={1} onCommit={(v) => setLimit("max_models", Math.round(v))} />
            </label>
            <label className="pool-limit">
              <span>{t("limit_vram")}</span>
              <LimitInput label={t("vram_limit_gb")} value={pool?.limits.vram_limit_gb ?? 0} step={1} onCommit={(v) => setLimit("vram_limit_gb", v)} />
              <span className="faint">GB</span>
            </label>
          </div>
          <button className="btn sm danger" disabled={!loadedCount || unloadingAll} onClick={unloadAll}>
            {unloadingAll ? <Loader2 size={13} className="spin" /> : <Power size={13} />} {unloadingAll ? t("unloading") : t("unload_all")}
          </button>
        </div>
        {!loadedCount ? (
          <div className="pool-empty">
            <Cpu size={16} />
            <span>{t("pool_empty")}</span>
          </div>
        ) : (
          <table className="table pool-table">
            <thead>
              <tr>
                <th>{t("model")}</th>
                <th style={{ width: 190 }}>{t("device")}</th>
                <th style={{ width: 80 }}>{t("speakers")}</th>
                <th style={{ width: 90 }}>{t("memory")}</th>
                <th style={{ width: 110 }}>{t("last_used")}</th>
                <th style={{ width: 200 }} />
              </tr>
            </thead>
            <tbody>
              {pool!.models.map((m) => (
                <tr key={m.id}>
                  <td>
                    <div className="row" style={{ gap: 6, minWidth: 0 }}>
                      <span className={`dot ${isUnloading(m.id) ? "warn" : "ok"}`} />
                      <b className="ellipsis" title={m.id}>{m.name}</b>
                    </div>
                  </td>
                  <td>
                    <select className="select sm" title={t("move_device")} value={m.device} disabled={busy.has(m.id) || isUnloading(m.id)} onChange={(e) => move(m.id, e.target.value)}>
                      {devices.map((d) => <option key={d.value} value={d.value}>{d.label}</option>)}
                      {!devices.some((d) => d.value === m.device) && <option value={m.device}>{m.device}</option>}
                    </select>
                  </td>
                  <td className="num">{m.num_speakers}</td>
                  <td className="num">{bytes(m.bytes)}</td>
                  <td className="small muted">{ago(m.last_used, lang)}</td>
                  <td className="actions">
                    <button className="btn ghost sm" title={t("try_in_synth")} disabled={isUnloading(m.id)} onClick={() => trySynth(m.id)}><Mic size={13} /> {t("try")}</button>
                    <UnloadButton unloading={isUnloading(m.id)} disabled={busy.has(m.id)} onClick={() => unload(m.id)} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      {/* every checkpoint found on disk, grouped by folder */}
      <section className="card flush">
        <div className="section-head">
          <h2>{t("library_title")}</h2>
          {!!models.length && <span className="chip">{t("models_count", { n: models.length })}</span>}
          <span className="grow" />
          <div className="search-box">
            <Search size={13} />
            <input className="input sm" placeholder={t("models_search")} value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.key === "Escape" && setQuery("")} />
          </div>
          <button className="btn sm" title={t("models_refresh")} onClick={refresh} disabled={refreshing}>
            <RefreshCw size={13} className={refreshing ? "spin" : ""} /> {t("rescan")}
          </button>
          <AddModelButton className="btn sm soft" label />
        </div>
        {!models.length ? (
          <Empty icon={<Boxes size={28} />}>
            <div>{t("no_models")}</div>
            <div className="small">{t("no_models_hint")}</div>
            <AddModelButton className="btn primary" label />
          </Empty>
        ) : !visibleGroups.length ? (
          <Empty icon={<Search size={24} />}>{t("no_match")}</Empty>
        ) : (
          <table className="table models-table">
            <thead>
              <tr>
                <th>{t("model")}</th>
                <th style={{ width: 80 }}>{t("speakers")}</th>
                <th style={{ width: 90 }}>{t("size")}</th>
                <th style={{ width: 110 }}>{t("modified")}</th>
                <th style={{ width: 200 }} />
              </tr>
            </thead>
            <tbody>
              {visibleGroups.map(({ group, items, matches, meta }) => {
                const collapsible = !needle && items.length > COLLAPSE_OVER;
                const expanded = !collapsible || open.includes(group);
                // A collapsed group still shows its newest checkpoint plus anything loaded or loading.
                const shown = expanded ? matches : matches.filter((m, i) => i === 0 || loaded.has(m.id) || loadingIds.has(m.id) || busy.has(m.id));
                const loadedHere = items.filter((m) => loaded.has(m.id)).length;
                const title = groupTitle(group);
                return [
                  <tr key={group} className={`group-row ${collapsible ? "clickable" : ""}`} onClick={collapsible ? () => toggle(group) : undefined}>
                    <td colSpan={5}>
                      <span className="row small" style={{ gap: 8, minWidth: 0 }}>
                        {collapsible ? (expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />) : <span style={{ width: 14, flex: "none" }} />}
                        <b className="group-title" title={group}>{title}</b>
                        <span className="faint">
                          {t("checkpoints_n", { n: needle ? `${matches.length} / ${items.length}` : items.length })}
                          {meta?.num_speakers !== undefined && ` · ${t("speakers_n", { n: meta.num_speakers })}`}
                        </span>
                        {loadedHere > 0 && <span className="chip ok sm-chip">{t("loaded_n", { n: loadedHere })}</span>}
                        <span className="grow" />
                        {collapsible && expanded && <span className="faint">{t("collapse")}</span>}
                      </span>
                    </td>
                  </tr>,
                  ...shown.map((m) => (
                    <ModelRow
                      key={m.id}
                      m={m}
                      latest={items.length > 1 && m === items[0] && m.step !== null}
                      loadedOn={loaded.get(m.id)?.device}
                      loading={loadingIds.has(m.id)}
                      busy={busy.has(m.id)}
                      unloading={isUnloading(m.id)}
                      devices={devices}
                      onLoad={(device) => load(m, device)}
                      onUnload={() => unload(m.id)}
                      onEdit={() => setEditing(m)}
                      onTry={() => trySynth(m.id)}
                      lang={lang}
                    />
                  )),
                ];
              })}
            </tbody>
          </table>
        )}
      </section>
      {editing && <SpeakerEditor model={editing} onClose={() => setEditing(null)} onSaved={() => refreshModels()} />}
    </div>
  );
}

/** "used / limit" with a bar when a limit is set. */
/** "label  value / limit" with a usage bar. The bar row is always reserved so meters line up. */
function Meter({ label, value, limit, ratio }: { label: ReactNode; value: string; limit: string; ratio: number | null }) {
  return (
    <div className="meter">
      <span className="meter-k">{label}</span>
      <span className="meter-v num">
        <b>{value}</b>
        <span className="faint"> / {limit}</span>
      </span>
      {ratio !== null ? <Progress value={Math.min(ratio, 1)} total={1} tone={ratio >= 1 ? "warn" : ""} /> : <span className="meter-bar-slot" />}
    </div>
  );
}

function UnloadButton({ unloading, disabled, onClick }: { unloading: boolean; disabled: boolean; onClick: () => void }) {
  const { t } = useI18n();
  return (
    <button className="btn ghost sm danger" style={{ minWidth: 97 }} disabled={disabled || unloading} onClick={onClick}>
      {unloading ? <><Loader2 size={13} className="spin" /> {t("unloading")}</> : <><Power size={13} /> {t("unload")}</>}
    </button>
  );
}

/** "Load" goes to the GPU with the most free memory; the caret opens a menu to pick a device explicitly. */
function LoadButton({ devices, working, disabled, onLoad }: { devices: DeviceOption[]; working: boolean; disabled: boolean; onLoad: (device?: string) => void }) {
  const { t } = useI18n();
  const caret = useRef<HTMLButtonElement>(null);
  const [menu, setMenu] = useState<CSSProperties | null>(null);
  useEffect(() => {
    if (!menu) return;
    const close = () => setMenu(null);
    const esc = (e: globalThis.KeyboardEvent) => e.key === "Escape" && close();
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
  }, [menu]);
  const openMenu = () => {
    if (menu || !caret.current) return setMenu(null);
    const r = caret.current.getBoundingClientRect();
    const fitsBelow = window.innerHeight - r.bottom > 48 + devices.length * 30;
    setMenu({ right: window.innerWidth - r.right, ...(fitsBelow ? { top: r.bottom + 4 } : { bottom: window.innerHeight - r.top + 4 }) });
  };
  if (working) {
    return (
      <button className="btn sm" style={{ minWidth: 98 }} disabled>
        <Loader2 size={13} className="spin" /> {t("loading")}
      </button>
    );
  }
  return (
    <span className="split-btn">
      <button className="btn sm load-btn" disabled={disabled} title={t("load_auto_hint")} onClick={() => onLoad()}>{t("load")}</button>
      <button ref={caret} className="btn sm caret" disabled={disabled} title={t("load_choose_device")} aria-haspopup="menu" aria-expanded={!!menu} onPointerDown={(e) => e.stopPropagation()} onClick={openMenu}>
        <ChevronDown size={13} />
      </button>
      {menu &&
        createPortal(
          <div className="menu" role="menu" style={menu} onPointerDown={(e) => e.stopPropagation()}>
            <div className="menu-label">{t("load_to")}</div>
            {devices.map((d) => (
              <button key={d.value} role="menuitem" className="menu-item" onClick={() => (setMenu(null), onLoad(d.value))}>
                {d.label}
              </button>
            ))}
          </div>,
          document.body,
        )}
    </span>
  );
}

/** Number input that only applies its value on blur / Enter, so typing "16" never briefly applies "1". 0 shows as ∞. */
function LimitInput({ value, step, label, onCommit }: { value: number; step: number; label: string; onCommit: (v: number) => void }) {
  const { t } = useI18n();
  const show = (v: number) => (v > 0 ? String(v) : "");
  const [text, setText] = useState(show(value));
  useEffect(() => setText(show(value)), [value]);
  const commit = () => {
    const v = text.trim() === "" ? 0 : Number(text);
    if (!isFinite(v) || v < 0) return setText(show(value));
    if (v !== value) onCommit(v);
  };
  const key = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") e.currentTarget.blur();
    if (e.key === "Escape") {
      setText(show(value));
      setTimeout(() => (e.target as HTMLInputElement).blur());
    }
  };
  return <input className="input sm limit-input num" type="number" min={0} step={step} value={text} placeholder={t("unlimited")} aria-label={label} onChange={(e) => setText(e.target.value)} onBlur={commit} onKeyDown={key} />;
}

function ModelRow({ m, latest, loadedOn, loading, busy, unloading, devices, onLoad, onUnload, onEdit, onTry, lang }: {
  m: ModelInfo; latest: boolean; loadedOn?: string; loading: boolean; busy: boolean; unloading: boolean; devices: DeviceOption[];
  onLoad: (device?: string) => void; onUnload: () => void; onEdit: () => void; onTry: () => void; lang: string;
}) {
  const { t } = useI18n();
  const meta = m.meta;
  const invalid = meta?.ok === false;
  const unread = meta?.num_speakers === undefined;
  return (
    <tr className={invalid ? "dim" : loadedOn ? "loaded-row" : ""}>
      <td>
        <div className="row" style={{ gap: 6, paddingLeft: 22, minWidth: 0 }}>
          {loadedOn && <span className={`dot ${unloading ? "warn" : "ok"}`} title={t("loaded_on", { device: loadedOn })} />}
          <b className="ellipsis" title={m.path}>{m.name}</b>
          {latest && <span className="chip accent sm-chip">{t("latest")}</span>}
          {meta?.inference_only && <span className="chip sm-chip" title={t("exported_hint")}>{t("exported")}</span>}
          {invalid && <span className="chip bad sm-chip" title={meta?.error}>{t("invalid_model")}</span>}
        </div>
      </td>
      <td>
        <button className="btn ghost sm spk-edit" disabled={invalid} title={unread ? `${t("edit_speakers")}\n${t("meta_unread")}` : t("edit_speakers")} onClick={onEdit}>
          <span className={`num ${unread ? "faint" : ""}`}>{meta?.num_speakers ?? "—"}</span>
          <Pencil size={11} className="spk-edit-icon" />
        </button>
      </td>
      <td className="num small">{bytes(m.size)}</td>
      <td className="small muted">{ago(m.mtime, lang)}</td>
      <td className="actions">
        <button className="btn ghost sm" title={loadedOn ? t("try_in_synth") : t("try_autoload_hint")} disabled={invalid || unloading} onClick={onTry}>
          <Mic size={13} /> {t("try")}
        </button>
        {loadedOn ? (
          <UnloadButton unloading={unloading} disabled={busy} onClick={onUnload} />
        ) : (
          <LoadButton devices={devices} working={busy || loading} disabled={invalid} onLoad={onLoad} />
        )}
      </td>
    </tr>
  );
}

const SPK_ROW = 36;

function SpeakerEditor({ model, onClose, onSaved }: { model: ModelInfo; onClose: () => void; onSaved: () => void }) {
  const { t } = useI18n();
  const dialog = useDialog();
  const { run, busy } = useAction();
  const [meta, setMeta] = useState<ModelMeta | null>(model.meta?.ok ? model.meta : null);
  const [order, setOrder] = useState<number[]>([]);
  const [names, setNames] = useState<Record<string, string>>({});
  const [initial, setInitial] = useState<Record<string, string>>({});
  const [filter, setFilter] = useState("");
  const scroller = useRef<HTMLDivElement>(null);
  const confirming = useRef(false);

  useEffect(() => {
    run(async () => {
      const m: ModelMeta = model.meta?.ok ? model.meta : await post("/api/models/meta", { id: model.id });
      setMeta(m);
      setOrder(Array.from({ length: m.num_speakers || 0 }, (_, i) => i));
      setNames({ ...(m.speakers || {}) });
      setInitial({ ...(m.speakers || {}) });
    });
  }, [model, run]);

  const reorderable = !!meta?.inference_only;
  const reordered = order.some((id, pos) => id !== pos);
  const clean = (r: Record<string, string>) => Object.fromEntries(Object.entries(r).filter(([, v]) => v.trim()).map(([k, v]) => [k, v.trim()]));
  const dirty = reordered || JSON.stringify(clean(names)) !== JSON.stringify(clean(initial));
  const named = Object.values(names).filter((v) => v.trim()).length;

  const move = (pos: number, delta: number) =>
    setOrder((o) => {
      const j = pos + delta;
      if (j < 0 || j >= o.length) return o;
      const n = [...o];
      [n[pos], n[j]] = [n[j], n[pos]];
      return n;
    });
  const close = useCallback(async () => {
    if (confirming.current) return;
    if (dirty) {
      confirming.current = true;
      const ok = await dialog.confirm({ title: t("discard_changes_q"), ok: t("discard"), danger: true });
      confirming.current = false;
      if (!ok) return;
    }
    onClose();
  }, [dirty, dialog, onClose, t]);
  const save = () =>
    run(async () => {
      // names are keyed by original ID; after reordering, new ID = position of old ID
      const remapped: Record<string, string> = {};
      order.forEach((oldId, newId) => names[String(oldId)]?.trim() && (remapped[String(newId)] = names[String(oldId)].trim()));
      await put("/api/models/speakers", { id: model.id, speakers: remapped, order: reorderable && reordered ? order : null });
      onSaved();
      onClose();
    }, t("saved"));

  const q = filter.trim().toLowerCase();
  const rows = useMemo(
    () => order.map((oldId, pos) => ({ oldId, pos })).filter(({ oldId, pos }) => !q || String(oldId) === q || String(pos) === q || (names[String(oldId)] || "").toLowerCase().includes(q)),
    [order, names, q],
  );
  const virtual = useVirtualizer({ count: rows.length, getScrollElement: () => scroller.current, estimateSize: () => SPK_ROW, overscan: 10 });

  return (
    <Modal
      title={<>{t("edit_speakers")} · {model.name}</>}
      onClose={close}
      footer={
        <>
          <span className="small faint grow">{meta?.ok ? t("speakers_save_hint") : ""}</span>
          <button className="btn" onClick={close}>{t("cancel")}</button>
          <button className="btn primary" disabled={busy || !meta?.ok || !dirty} title={dirty ? undefined : t("no_changes")} onClick={save}>{t("save")}</button>
        </>
      }
    >
      {!meta ? (
        <div className="row muted" style={{ padding: "28px 0", justifyContent: "center" }}><Loader2 size={15} className="spin" /> {t("reading_meta")}</div>
      ) : meta.ok === false ? (
        <div className="bad-text" style={{ padding: "16px 0" }}>{meta.error}</div>
      ) : (
        <>
          <div className="row" style={{ marginBottom: 8 }}>
            <span className="small muted">{t("speakers_named", { n: order.length, k: named })}</span>
            <span className="grow" />
            {reorderable && reordered && (
              <button className="btn ghost sm" onClick={() => setOrder((o) => [...o].sort((a, b) => a - b))}><RotateCcw size={12} /> {t("reset_order")}</button>
            )}
          </div>
          {!reorderable && <div className="small faint" style={{ marginBottom: 8 }}>{t("reorder_export_only")}</div>}
          {order.length > 10 && (
            <div className="search-box" style={{ marginBottom: 8 }}>
              <Search size={13} />
              <input className="input sm" autoFocus placeholder={t("speaker_search")} value={filter} onChange={(e) => setFilter(e.target.value)} />
            </div>
          )}
          <div ref={scroller} className="spk-list" style={{ height: Math.min(420, Math.max(rows.length, 1) * SPK_ROW + 2) }}>
            <div style={{ height: virtual.getTotalSize(), position: "relative" }}>
              {virtual.getVirtualItems().map((v) => {
                const { oldId, pos } = rows[v.index];
                return (
                  <div key={oldId} className={`spk-row ${reorderable ? "reorder" : ""}`} style={{ transform: `translateY(${v.start}px)`, height: SPK_ROW }}>
                    <span className="mono num">
                      {pos}
                      {reorderable && pos !== oldId && <span className="faint"> ←{oldId}</span>}
                    </span>
                    <input className="input sm" value={names[String(oldId)] || ""} placeholder="—" onChange={(e) => setNames((n) => ({ ...n, [String(oldId)]: e.target.value }))} />
                    {reorderable && (
                      <span className="row" style={{ gap: 2 }}>
                        <button className="btn ghost icon sm" title={t("move_up")} disabled={pos === 0} onClick={() => move(pos, -1)}><ArrowUp size={12} /></button>
                        <button className="btn ghost icon sm" title={t("move_down")} disabled={pos === order.length - 1} onClick={() => move(pos, 1)}><ArrowDown size={12} /></button>
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
    </Modal>
  );
}
