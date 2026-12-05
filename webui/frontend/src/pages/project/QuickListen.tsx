import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, Dices, ExternalLink, Headphones, Lock, Play, Trash2 } from "lucide-react";
import { post } from "../../lib/api";
import { useI18n } from "../../lib/i18n";
import { useJump } from "../../lib/nav";
import { useLocal, useStore } from "../../lib/store";
import { audio, PlayButton } from "../../components/audio";
import { DEFAULT_PARAMS, DeviceSelect, LanguageSelect, VoiceSelect } from "../../components/controls";
import { Field, Switch, useAction, useCopyPathMenu } from "../../components/ui";

export type ListenCkpt = { name: string; path: string; step?: number; model_id: string; exported?: boolean };
type Take = { id: string; url: string; ckpt: string; path: string; label: string; text: string; seed: number; duration: number };

const MAX_TAKES = 12;
const newSeed = () => Math.floor(Math.random() * 2 ** 31);
const ckptLabel = (c: ListenCkpt) => (c.step !== undefined && c.step !== null ? `step ${c.step}` : c.name) + (c.exported ? " · export" : "");

/**
 * Synthesize one sentence with a checkpoint of this project, and step through checkpoints to compare them.
 * The seed is fixed by default so takes from different steps differ only by the weights.
 */
export default function QuickListen({ project, checkpoints, exports }: { project: string; checkpoints: ListenCkpt[]; exports: ListenCkpt[] }) {
  const { t, lang } = useI18n();
  const { pool } = useStore();
  const jump = useJump();
  const { run, busy } = useAction();
  const [open, setOpen] = useLocal("train-listen-open", true);
  const [state, setState] = useLocal(`train-listen:${project}`, {
    ckpt: "", // "" follows the newest checkpoint as training saves more
    text: t("ql_default_text"),
    voice: "0",
    language: lang === "zh" ? "chinese" : "english",
    device: "",
    seed: newSeed(),
    seedLocked: true,
    unloadPrev: true,
  });
  const set = <K extends keyof typeof state>(k: K, v: (typeof state)[K]) => setState((s) => ({ ...s, [k]: v }));
  const [takes, setTakes] = useState<Take[]>([]);
  const pathMenu = useCopyPathMenu();
  const ours = useRef(new Set<string>()); // models this card loaded into the pool (safe to unload again)

  // newest first; exports after training checkpoints
  const all = useMemo(
    () => [
      ...[...checkpoints].sort((a, b) => (b.step ?? -1) - (a.step ?? -1)),
      ...[...exports].map((c) => ({ ...c, exported: true })).sort((a, b) => (b.step ?? -1) - (a.step ?? -1)),
    ],
    [checkpoints, exports],
  );
  const latest = all.find((c) => !c.exported) ?? all[0];
  const current = (state.ckpt && all.find((c) => c.name === state.ckpt)) || latest;
  const index = current ? all.indexOf(current) : -1;
  // A pinned checkpoint that was deleted falls back to following the latest.
  useEffect(() => {
    if (state.ckpt && all.length && !all.some((c) => c.name === state.ckpt)) set("ckpt", "");
  }, [all, state.ckpt]); // eslint-disable-line react-hooks/exhaustive-deps

  const loading = !!current && !!pool?.loading.includes(current.model_id);
  const listening = useRef(false); // Ctrl+Enter can fire again before `busy` re-renders
  const listen = (target = current) => {
    if (busy || listening.current || !target || !state.text.trim()) return;
    listening.current = true;
    return run(async () => {
      const before = new Set(pool?.models.map((m) => m.id) || []);
      const entry = await post("/api/synth", {
        model: target.model_id, text: state.text, voice: state.voice, language: state.language, device: state.device || null,
        ...DEFAULT_PARAMS, seed: state.seedLocked ? state.seed : null, save: false,
      });
      const take: Take = { id: entry.id, url: `/api/history/${entry.id}/audio`, ckpt: target.name, path: target.path, label: ckptLabel(target), text: state.text, seed: entry.seed, duration: entry.duration };
      setTakes((list) => [take, ...list].slice(0, MAX_TAKES));
      audio.play(take.url);
      if (!before.has(entry.model)) ours.current.add(entry.model);
      if (state.unloadPrev) {
        for (const id of [...ours.current]) {
          if (id === entry.model) continue;
          ours.current.delete(id);
          post("/api/models/unload", { id }).catch(() => undefined);
        }
      }
    }).finally(() => {
      listening.current = false;
    });
  };

  const step = (delta: number) => {
    const next = all[index + delta];
    if (next) set("ckpt", next === latest && index + delta === 0 ? "" : next.name);
  };

  if (!current) return null; // shown once training has saved a checkpoint
  return (
    <div className="card stack" style={{ gap: 10 }}>
      <div className="row" style={{ cursor: "pointer" }} onClick={() => setOpen(!open)}>
        <Headphones size={15} />
        <span className="card-title grow" style={{ margin: 0 }}>{t("ql_title")}</span>
        <ChevronDown size={15} style={{ transform: open ? "none" : "rotate(-90deg)", transition: "transform 0.12s" }} />
      </div>
      {open && (
        <>
          <Field label="checkpoint">
            <div className="row" style={{ gap: 4 }}>
              <button className="btn icon sm" title={t("ql_older")} disabled={index >= all.length - 1} onClick={() => step(1)}><ChevronLeft size={14} /></button>
              <select className="select sm grow" value={state.ckpt} title={current.path} onChange={(e) => set("ckpt", e.target.value)} onContextMenu={(e) => pathMenu.onContextMenu(e, current.path)}>
                <option value="">{t("ql_latest", { name: latest ? ckptLabel(latest) : "—" })}</option>
                <optgroup label="checkpoints">
                  {all.filter((c) => !c.exported).map((c) => <option key={c.name} value={c.name}>{ckptLabel(c)}</option>)}
                </optgroup>
                {exports.length > 0 && (
                  <optgroup label="exports">
                    {all.filter((c) => c.exported).map((c) => <option key={c.name} value={c.name}>{ckptLabel(c)}</option>)}
                  </optgroup>
                )}
              </select>
              <button className="btn icon sm" title={t("ql_newer")} disabled={index <= 0} onClick={() => step(-1)}><ChevronRight size={14} /></button>
            </div>
          </Field>
          <textarea
            className="textarea"
            rows={3}
            value={state.text}
            placeholder={t("ql_placeholder")}
            onChange={(e) => set("text", e.target.value)}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                listen();
              }
            }}
          />
          <div className="grid-2">
            <Field label={t("speaker")}><VoiceSelect modelId={current.model_id} value={state.voice} onChange={(v) => set("voice", v)} allowRef={false} className="select sm" /></Field>
            <Field label={t("language")}><LanguageSelect value={state.language} onChange={(v) => set("language", v)} className="select sm" /></Field>
          </div>
          <div className="grid-2">
            <Field label={t("device")}><DeviceSelect value={state.device} onChange={(v) => set("device", v)} className="select sm" /></Field>
            <Field label={t("seed")}>
              <div className="row" style={{ gap: 4 }}>
                <button className={`btn icon sm ${state.seedLocked ? "on" : ""}`} title={state.seedLocked ? t("ql_seed_locked") : t("seed_mode_random")} onClick={() => set("seedLocked", !state.seedLocked)}><Lock size={12} /></button>
                <span className="mono small grow ellipsis">{state.seedLocked ? state.seed : t("seed_mode_random")}</span>
                <button className="btn icon sm" title={t("seed_reroll")} disabled={!state.seedLocked} onClick={() => set("seed", newSeed())}><Dices size={13} /></button>
              </div>
            </Field>
          </div>
          <Switch checked={state.unloadPrev} onChange={(v) => set("unloadPrev", v)} label={<span className="small" title={t("ql_unload_prev_hint")}>{t("ql_unload_prev")}</span>} />
          <div className="row" style={{ gap: 6 }}>
            <button className="btn primary grow" disabled={busy || !state.text.trim()} onClick={() => listen()} title="Ctrl+Enter">
              <Play size={14} /> {busy ? (loading ? t("loading_model") : t("synthesizing")) : t("ql_listen", { name: ckptLabel(current) })}
            </button>
            <button className="btn icon" title={t("try_in_synth")} onClick={() => jump(`/synth?model=${encodeURIComponent(current.model_id)}`, `${t("nav_train")} · ${project}`)}><ExternalLink size={14} /></button>
          </div>
          {takes.length > 0 && (
            <div className="stack" style={{ gap: 4 }}>
              <div className="row small muted">
                <span className="grow">{t("ql_takes")}</span>
                <button className="btn ghost icon sm" title={t("clear")} onClick={() => setTakes([])}><Trash2 size={12} /></button>
              </div>
              {takes.map((x) => (
                <div key={x.id} className={`row ql-take ${x.ckpt === current.name ? "current" : ""}`} title={`${x.text}\nseed ${x.seed}`}>
                  <PlayButton url={x.url} />
                  <span className="chip" style={{ flexShrink: 0 }} onContextMenu={(e) => pathMenu.onContextMenu(e, x.path)}>{x.label}</span>
                  <span className="small muted ellipsis grow">{x.text}</span>
                  <span className="small faint num">{x.duration.toFixed(1)}s</span>
                </div>
              ))}
            </div>
          )}
        </>
      )}
      {pathMenu.menu}
    </div>
  );
}
