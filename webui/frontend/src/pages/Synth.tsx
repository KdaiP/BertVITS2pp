import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { ChevronDown, ChevronUp, Dices, Eraser, FolderOpen, RotateCcw, Save, Undo2, Upload, X, Zap } from "lucide-react";
import { api, audioUrl, post } from "../lib/api";
import { useI18n } from "../lib/i18n";
import { useConsumeParam } from "../lib/nav";
import { useLocal, useStore } from "../lib/store";
import { audio, PlayButton, Waveform, type WaveHandle } from "../components/audio";
import { DEFAULT_PARAMS, DeviceSelect, ExcludeLanguages, LanguageSelect, ModelSelect, ParamsPanel, PathPicker, VoiceSelect } from "../components/controls";
import { AddModelButton, RefreshModelsButton } from "../components/AddModel";
import { Field, Seg, Switch, errorText, useAction, useDialog, useToast } from "../components/ui";
import { HistoryPanel, ResultCard, useSynthHistory, type HistoryEntry } from "./SynthHistory";

export type RefClip = { source: string; name: string; weight: number; start: number | null; end: number | null };
type G2PSegment = { language: string; text: string; norm_text: string; phones: string[]; pinyin: string[] | null };

const DEFAULTS = { model: "", voice: "0", language: "chinese", exclude: [] as string[], params: DEFAULT_PARAMS, seed: 0, seedLocked: false, text: "", g2pLive: true, device: "", autoplay: true };

export default function Synth() {
  const { t } = useI18n();
  const toast = useToast();
  const { pool, refreshVoices, models } = useStore();
  const [state, setState] = useLocal("synth", DEFAULTS);
  const [refs, setRefs] = useLocal<RefClip[]>("synth-refs", []);
  const history = useSynthHistory();
  const current = history.entries.find((e) => e.id === history.selectedId) ?? null;
  const card = useRef<WaveHandle | null>(null);
  const [autoplayId, setAutoplayId] = useState<string | null>(null); // only the entry just generated autoplays
  const [pendingText, setPendingText] = useState<string | null>(null);
  useEffect(() => {
    if (history.selectedId !== autoplayId) setAutoplayId(null);
  }, [history.selectedId]); // eslint-disable-line react-hooks/exhaustive-deps
  const [g2p, setG2p] = useState<G2PSegment[] | null>(null);
  const [g2pError, setG2pError] = useState<string | null>(null);
  const g2pSeq = useRef(0);
  const [picker, setPicker] = useState(false);
  const [cleared, setCleared] = useState<string | null>(null); // text removed by "clear", restorable until the user types again
  const editor = useRef<HTMLTextAreaElement>(null);
  const synth = useAction();
  const { run } = useAction();
  const dialog = useDialog();
  const set = <K extends keyof typeof DEFAULTS>(k: K, v: (typeof DEFAULTS)[K]) => setState((s) => ({ ...s, [k]: v }));
  // A speaker id belongs to the previous model; presets and reference audio carry over.
  const pickModel = (v: string) => setState((s) => ({ ...s, model: v, voice: s.voice.startsWith("voice:") || s.voice === "ref" ? s.voice : "0" }));

  useConsumeParam("model", (m) => setState((s) => ({ ...s, model: m, voice: "0" })));
  useEffect(() => {
    if (!state.model && models.length) {
      const first = pool?.models[0]?.id || models.find((m) => m.meta?.ok)?.id;
      if (first) set("model", first);
    }
  }, [models, pool]); // eslint-disable-line react-hooks/exhaustive-deps

  const loaded = pool?.models.find((m) => m.id === state.model);
  const loading = pool?.loading.includes(state.model);
  const usingRefs = state.voice === "ref";

  // The button and Ctrl+Enter share this check; the ref also stops a second press before `busy` re-renders.
  const generating = useRef(false);
  const canGenerate = !synth.busy && !!state.model && !!state.text.trim() && !(usingRefs && !refs.some((r) => r.weight > 0));
  const generate = () => {
    if (!canGenerate || generating.current) return;
    generating.current = true;
    return synth.run(async () => {
      const seed = state.seedLocked ? state.seed : null;
      setPendingText(state.text);
      try {
        const entry = await post<HistoryEntry>("/api/synth", {
          model: state.model, device: state.device || null, text: state.text, voice: state.voice, language: state.language,
          exclude_languages: state.language === "auto" ? state.exclude : [], ...state.params, seed,
          refs: usingRefs ? refs.map(({ source, weight, start, end }) => ({ source, weight, start, end })) : null,
        });
        setAutoplayId(state.autoplay ? entry.id : null);
        history.add(entry);
        setState((s) => ({ ...s, seed: entry.seed }));
      } finally {
        setPendingText(null);
      }
    }).finally(() => {
      generating.current = false;
    });
  };

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        generate();
        return;
      }
      // Space plays/pauses wherever focus is, except while typing or with a dialog open.
      if (e.key !== " " || e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target) || document.querySelector(".modal-back")) return;
      e.preventDefault(); // no page scroll
      if (e.repeat) return;
      // a focused button / checkbox would also "click" on Space release; drop focus so only playback toggles
      if (e.target instanceof HTMLElement && e.target !== document.body) e.target.blur();
      if (audio.current) audio.stop(); // a row preview is playing: stop it
      else card.current?.toggle(); // otherwise the selected result, resuming where it paused
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  const fetchG2p = () =>
    post<{ segments: G2PSegment[] }>("/api/g2p", { text: state.text, language: state.language, exclude_languages: state.language === "auto" ? state.exclude : [] });

  // Live G2P: debounce edits, drop out-of-order responses, show errors inline instead of toasting on every keystroke.
  const excludeKey = state.language === "auto" ? state.exclude.join(",") : "";
  useEffect(() => {
    if (!state.g2pLive) return;
    const seq = ++g2pSeq.current;
    if (!state.text.trim()) {
      setG2p(null);
      setG2pError(null);
      return;
    }
    const timer = window.setTimeout(() => {
      fetchG2p()
        .then((data) => {
          if (seq !== g2pSeq.current) return;
          setG2p(data.segments);
          setG2pError(null);
        })
        .catch((e) => seq === g2pSeq.current && setG2pError(errorText(e)));
    }, 350);
    return () => window.clearTimeout(timer);
  }, [state.g2pLive, state.text, state.language, excludeKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const setLive = (on: boolean) => {
    set("g2pLive", on);
    if (!on) {
      g2pSeq.current++;
      setG2p(null);
      setG2pError(null);
    }
  };

  const refill = (e: HistoryEntry, lockSeed = false) => {
    setState((s) => ({ ...s, model: e.model, text: e.text, voice: e.voice, language: e.language, exclude: e.exclude_languages || [], params: { ...DEFAULT_PARAMS, ...e.params }, seed: e.seed, seedLocked: lockSeed || s.seedLocked }));
    if (e.refs?.length) setRefs(e.refs.map((r) => ({ ...r, name: r.name || r.source.split(/[:/]/).pop() || r.source })));
    toast(lockSeed ? t("seed_locked_to", { seed: e.seed }) : t("params_restored"));
  };
  const fillText = (e: HistoryEntry) => {
    set("text", e.text);
    setCleared(null);
    editor.current?.focus();
    toast(t("text_filled"));
  };

  const clearText = () => {
    setCleared(state.text);
    set("text", "");
    editor.current?.focus();
  };
  const restoreText = () => {
    if (cleared !== null) set("text", cleared);
    setCleared(null);
    editor.current?.focus();
  };
  const keepSeed = (seed: number) => {
    setState((s) => ({ ...s, seed, seedLocked: true }));
    toast(t("seed_locked_to", { seed }));
  };

  const upload = async (files: FileList | null) => {
    if (!files) return;
    for (const file of Array.from(files)) {
      const form = new FormData();
      form.append("file", file);
      const res = await run(() => api<{ source: string; name: string }>("/api/uploads", { form }));
      if (res) setRefs((r) => [...r, { source: res.source, name: file.name, weight: 1, start: null, end: null }]);
    }
  };

  const savePreset = async () => {
    const name = await dialog.prompt({ title: t("save_as_preset"), placeholder: t("preset_name") });
    if (!name) return;
    const res = await run(() => post("/api/voices", { name, refs: refs.map(({ source, weight, start, end }) => ({ source, weight, start, end })) }), t("saved"));
    if (res) {
      await refreshVoices();
      set("voice", `voice:${name}`);
    }
  };

  return (
    <div className="page">
      <div className="split">
        <div className="stack">
          <div className="card stack" style={{ gap: 10 }}>
            <textarea
              ref={editor}
              className="textarea text-editor"
              placeholder={t("synth_placeholder")}
              value={state.text}
              onChange={(e) => {
                set("text", e.target.value);
                setCleared(null);
              }}
            />
            <div className="row">
              <button className={`btn sm ${state.g2pLive ? "on" : ""}`} aria-pressed={state.g2pLive} onClick={() => setLive(!state.g2pLive)} title={t("g2p_live_hint")}>
                <Zap size={13} /> {t("g2p_live")}
              </button>
              <span className="faint small num">{t("n_chars", { n: state.text.length })}</span>
              {state.text ? (
                <button className="btn ghost sm" onClick={clearText} title={t("clear_text_hint")}><Eraser size={13} /> {t("clear_text")}</button>
              ) : cleared ? (
                <button className="btn ghost sm" onClick={restoreText}><Undo2 size={13} /> {t("restore_text")}</button>
              ) : null}
              <span className="grow" />
              <button className="btn primary lg" onClick={generate} disabled={!canGenerate} title="Ctrl+Enter">
                {synth.busy ? (loading || !loaded ? t("loading_model") : t("synthesizing")) : t("synthesize")}
              </button>
            </div>
            {g2pError && <div className="small bad-text">{g2pError}</div>}
            {g2p && !g2pError && <G2PView segments={g2p} />}
          </div>

          {usingRefs && (
            <div className="card">
              <div className="card-title">
                <span className="grow">{t("reference_audio")}</span>
                <label className="btn sm"><Upload size={13} /> {t("upload")}<input type="file" accept="audio/*" multiple hidden onChange={(e) => upload(e.target.files)} /></label>
                <button className="btn sm" onClick={() => setPicker(true)}><FolderOpen size={13} /> {t("server_path")}</button>
                <button className="btn sm" disabled={!refs.length} onClick={savePreset}><Save size={13} /> {t("save_as_preset")}</button>
              </div>
              {refs.length === 0 && <div className="empty" style={{ padding: 24 }}>{t("no_reference")}</div>}
              {refs.map((r, i) => (
                <RefRow key={r.source + i} clip={r} total={refs.reduce((a, b) => a + b.weight, 0)} onChange={(c) => setRefs((xs) => xs.map((x, j) => (j === i ? c : x)))} onRemove={() => setRefs((xs) => xs.filter((_, j) => j !== i))} />
              ))}
            </div>
          )}

          {current && (
            <ResultCard
              entry={current}
              handle={card}
              autoplay={autoplayId === current.id}
              seedKept={state.seedLocked && state.seed === current.seed}
              onRefill={refill}
              onUseText={fillText}
              onKeepSeed={keepSeed}
              history={history}
            />
          )}

          <HistoryPanel
            history={history}
            pendingText={synth.busy ? pendingText : null}
            onRefill={refill}
          />
        </div>

        <div className="stack sticky">
          <div className="card stack">
            <Field label={t("model")} value={loading ? t("loading") : undefined}>
              <div className="row" style={{ gap: 6 }}>
                <ModelSelect value={state.model} onChange={pickModel} />
                <RefreshModelsButton />
                <AddModelButton onAdded={pickModel} />
              </div>
            </Field>
            <Field label={t("device")} value={loaded ? t("loaded_on", { device: loaded.device }) : undefined}>
              <DeviceSelect value={state.device} onChange={(v) => set("device", v)} />
            </Field>
            <Field label={t("voice")}>
              <VoiceSelect modelId={state.model} value={state.voice} onChange={(v) => set("voice", v)} />
            </Field>
            <Field label={t("language")}>
              <LanguageSelect value={state.language} onChange={(v) => set("language", v)} />
            </Field>
            {state.language === "auto" && <ExcludeLanguages value={state.exclude} onChange={(v) => set("exclude", v)} />}
            <hr className="sep" />
            <Switch checked={state.autoplay} onChange={(v) => set("autoplay", v)} label={<span className="small">{t("autoplay")}</span>} />
          </div>
          <div className="card">
            <div className="card-title">
              <span className="grow">{t("parameters")}</span>
              <button className="btn ghost sm" onClick={() => set("params", DEFAULT_PARAMS)}><RotateCcw size={12} /></button>
            </div>
            <ParamsPanel value={state.params} onChange={(p) => set("params", p)} />
            <hr className="sep" />
            <SeedControl seed={state.seed} locked={state.seedLocked} onSeed={(v) => set("seed", v)} onLock={(v) => set("seedLocked", v)} />
          </div>
        </div>
      </div>
      {picker && (
        <PathPicker
          title={t("server_path")}
          files
          dirs={false}
          onClose={() => setPicker(false)}
          onPick={(path) => setRefs((r) => [...r, { source: `path:${path}`, name: path.split("/").pop() || path, weight: 1, start: null, end: null }])}
        />
      )}
    </div>
  );
}

const TEXT_INPUTS = new Set(["text", "search", "number", "email", "password", "url", "tel", ""]);
function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true;
  return target instanceof HTMLInputElement && TEXT_INPUTS.has(target.type);
}

function SeedControl({ seed, locked, onSeed, onLock }: { seed: number; locked: boolean; onSeed: (v: number) => void; onLock: (v: boolean) => void }) {
  const { t } = useI18n();
  return (
    <div className="field">
      <div className="row">
        <span className="label grow" style={{ fontSize: 12, color: "var(--muted)" }}>{t("seed")}</span>
        <Seg
          value={locked ? "fixed" : "random"}
          onChange={(v) => onLock(v === "fixed")}
          options={[{ value: "random", label: t("seed_mode_random") }, { value: "fixed", label: t("seed_mode_fixed") }]}
        />
      </div>
      {locked && (
        <div className="row" style={{ gap: 4 }}>
          <input className="input sm mono" inputMode="numeric" aria-label={t("seed")} value={seed} onChange={(e) => onSeed(parseInt(e.target.value.replace(/\D/g, "") || "0", 10))} />
          <button className="btn icon sm" title={t("seed_reroll")} aria-label={t("seed_reroll")} onClick={() => onSeed(Math.floor(Math.random() * 2 ** 31))}><Dices size={13} /></button>
        </div>
      )}
    </div>
  );
}

export function RefRow({ clip, total, onChange, onRemove }: { clip: RefClip; total: number; onChange: (c: RefClip) => void; onRemove: () => void }) {
  const share = total > 0 ? Math.round((clip.weight / total) * 100) : 0;
  return (
    <div className="ref-clip">
      <PlayButton url={audioUrl(clip.source)} />
      <div style={{ minWidth: 0 }}>
        <div className="row small" style={{ marginBottom: 4 }}>
          <span className="ellipsis grow">{clip.name}</span>
          {(clip.start !== null || clip.end !== null) && (
            <span className="mono faint">{(clip.start ?? 0).toFixed(2)}–{clip.end?.toFixed(2) ?? "end"}s</span>
          )}
        </div>
        <Waveform url={audioUrl(clip.source)} height={44} region={clip} onRegion={(r) => onChange({ ...clip, ...r })} />
      </div>
      <div className="field">
        <span className="label">
          <span className="mono">{clip.weight.toFixed(2)}</span>
          <span className="value" style={{ color: clip.weight === 0 ? "var(--faint)" : undefined }}>{share}%</span>
        </span>
        <input type="range" min={0} max={2} step={0.05} value={clip.weight} onChange={(e) => onChange({ ...clip, weight: parseFloat(e.target.value) })} />
      </div>
      <button className="btn ghost icon sm" onClick={onRemove}><X size={14} /></button>
    </div>
  );
}

const G2P_MAX_HEIGHT = 168; // px; long previews scroll inside this box instead of pushing the page down

/** Phoneme preview. Long results are capped to a scrollable box; the expand choice is remembered. */
function G2PView({ segments }: { segments: G2PSegment[] }) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useLocal("synth-g2p-expanded", false);
  const box = useRef<HTMLDivElement>(null);
  const [long, setLong] = useState(false);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => setLong(el.scrollHeight > G2P_MAX_HEIGHT + 2);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el.firstElementChild ?? el);
    return () => observer.disconnect();
  }, [segments]);
  const folded = long && !expanded;
  const phoneCount = segments.reduce((n, s) => n + (s.pinyin || s.phones).length, 0);
  return (
    <div className="g2p-wrap">
      <div ref={box} className={`g2p-box ${folded ? "folded" : ""}`} style={{ ["--g2p-max" as string]: `${G2P_MAX_HEIGHT}px` }}>
        <div className="g2p">
          {segments.map((s, i) => (
            <div key={i} className="g2p-seg">
              <div>
                <span className={`lang ${s.language}`}>{s.language}</span>
                {s.norm_text}
              </div>
              <div className="ph">{(s.pinyin || s.phones).join(" ")}</div>
            </div>
          ))}
        </div>
      </div>
      <div className="g2p-foot">
        <span className="faint small num">{t("g2p_summary", { s: segments.length, p: phoneCount })}</span>
        {long && (
          <button className="btn ghost sm result-toggle" onClick={() => setExpanded(!expanded)}>
            {expanded ? <><ChevronUp size={13} /> {t("collapse")}</> : <><ChevronDown size={13} /> {t("g2p_expand")}</>}
          </button>
        )}
      </div>
    </div>
  );
}
