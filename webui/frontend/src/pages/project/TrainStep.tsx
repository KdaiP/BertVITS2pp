import { memo, useCallback, useEffect, useMemo, useState } from "react";
import { ArrowRight, Cpu, Download, HardDrive, Lock, Mic, PackageOpen, Play, Power, SlidersHorizontal, Trash2, TriangleAlert } from "lucide-react";
import { api, del, post } from "../../lib/api";
import { ago, bytes } from "../../lib/format";
import { useI18n, useT } from "../../lib/i18n";
import { useJump } from "../../lib/nav";
import { isActive, useLocal, useStore } from "../../lib/store";
import { GpuPicker } from "../../components/controls";
import { TrainMetrics } from "../../components/metrics";
import { Field, HelpButton, NumberInput, Switch, useAction, useDialog } from "../../components/ui";
import type { ProjectInfo, Step } from "../Project";
import { blocked, Checklist, LatestTask, StepGuide, useBestGpu, useStartTask, type Check } from "./common";
import QuickListen from "./QuickListen";

type SchemaField = { name: string; type: "int" | "float" | "str" | "bool"; optional: boolean; default: any; managed: boolean; locked_on_resume: boolean };
type TrainInfo = {
  config: Record<string, any>; state: { mode: "resume" | "finetune" | "scratch"; step?: number; locked: Record<string, any>; world_size?: number | null };
  checkpoints: Ckpt[]; devices?: number[] | null; keep_last: number; dataset: boolean;
};
type Ckpt = { name: string; path: string; step?: number; size: number; mtime: number; model_id: string };

export default function TrainStep({ info, go }: { info: ProjectInfo; go: (s: Step) => void }) {
  const { t, lang } = useI18n();
  const jump = useJump();
  const trySynth = (c: Ckpt) => jump(`/synth?model=${encodeURIComponent(c.model_id)}`, `${t("nav_train")} · ${info.name}`);
  const dialog = useDialog();
  const { run } = useAction();
  const start = useStartTask();
  const { tasks, pool, system } = useStore();
  const [schema, setSchema] = useState<SchemaField[]>([]);
  const [data, setData] = useState<TrainInfo | null>(null);
  const [config, setConfig] = useState<Record<string, any>>({});
  const [devices, setDevices] = useLocal<number[]>(`train-gpus:${info.name}`, []);
  const [keep, setKeep] = useState(0);
  const [lists, setLists] = useState<{ checkpoints: Ckpt[]; exports: Ckpt[] }>({ checkpoints: [], exports: [] });
  const [log, setLog] = useLocal("train-log", false);
  const base = `/api/projects/${encodeURIComponent(info.name)}`;
  const latest = tasks.find((x) => x.project === info.name && x.kind === "train");
  const active = isActive(latest) ? latest : undefined;
  const step: number | undefined = active?.progress?.completed;
  const exporting = tasks.filter((x) => x.project === info.name && x.kind === "export" && isActive(x));
  const preprocessing = tasks.some((x) => x.project === info.name && x.kind === "preprocess" && isActive(x));
  const bestGpu = useBestGpu();

  const load = useCallback(async () => {
    const [s, d] = await Promise.all([api<SchemaField[]>("/api/train/schema"), api<TrainInfo>(`${base}/train`)]);
    setSchema(s);
    setData(d);
    setConfig(d.config);
    setKeep(d.keep_last || 0);
    if (d.devices && d.devices.length) setDevices(d.devices);
  }, [base, setDevices]);
  const loadLists = useCallback(() => api(`${base}/checkpoints`).then(setLists).catch(() => undefined), [base]);

  useEffect(() => void run(load), [load, run, active?.status]);
  // A new checkpoint can only appear when the step crosses a save interval (or the run / an export ends).
  const saveEvery = Number(config.save_interval) || 0;
  const saveTick = step !== undefined && saveEvery > 0 ? Math.floor(step / saveEvery) : -1;
  useEffect(() => void loadLists(), [loadLists, active?.id, saveTick, exporting.length]);
  const ckptSteps = lists.checkpoints.map((c) => c.step).filter((x) => x !== undefined).join(",");
  const setField = useCallback((name: string, value: any) => setConfig((c) => ({ ...c, [name]: value })), []);

  const resume = data?.state.mode === "resume";
  const conflict = useMemo(() => (pool?.models || []).filter((m) => devices.some((d) => m.device === `cuda:${d}`)), [pool, devices]);

  const launch = async () => {
    const cfg = resume ? { ...config, ...data!.state.locked } : config;
    const task = await start(`${base}/train`, { config: cfg, devices, keep_last: keep });
    if (task) setLog(true);
  };

  const exportCkpt = (c: Ckpt) => run(() => post(`${base}/export`, { checkpoint: c.name }), t("export_started"));
  const removeCkpt = async (c: Ckpt) => {
    if (await dialog.confirm({ title: t("delete_q", { name: c.name }), danger: true, ok: t("delete") })) await run(() => del(`${base}/checkpoints/${encodeURIComponent(c.name)}`).then(loadLists));
  };

  if (!data) return null;
  const trainRows = info.files["train.jsonl"] ? info.counts["train.jsonl"] ?? 0 : null;
  const lockedGpus = resume ? data.state.world_size || 1 : null;
  const startLabel = t(`start_${data.state.mode}`);
  const checks: Check[] = [];
  if (trainRows === null) {
    checks.push({ key: "data", level: "block", text: t("tr_check_no_dataset"),
      action: <button className="btn sm" onClick={() => go("preprocess")}>{t("tr_go_preprocess")} <ArrowRight size={12} /></button> });
  } else if (trainRows === 0) {
    checks.push({ key: "data", level: "block", text: t("tr_check_empty_dataset"),
      action: <button className="btn sm" onClick={() => go("preprocess")}>{t("tr_go_preprocess")} <ArrowRight size={12} /></button> });
  } else {
    checks.push({ key: "data", level: "ok", text: t("tr_check_dataset", { n: trainRows }) });
  }
  if (preprocessing) checks.push({ key: "pp", level: "block", text: t("tr_check_pp_running") });
  if (data.state.mode === "resume") checks.push({ key: "mode", level: "ok", text: t("tr_check_resume", { step: data.state.step ?? 0 }) });
  else if (data.state.mode === "finetune") checks.push({ key: "mode", level: "ok", text: t("tr_check_pretrained") });
  else checks.push({ key: "mode", level: "warn", text: <>{t("tr_check_no_pretrained", { path: "" })}<span className="mono" style={{ wordBreak: "break-all" }}>{config.pretrained_model_path || "pretrained/BertVITS2pp/checkpoint.pt"}</span></> });
  if (!system?.gpus.length) checks.push({ key: "gpu", level: "warn", text: t("check_no_gpu_found") });
  else if (!devices.length) checks.push({ key: "gpu", level: "warn", text: t("check_cpu_warn"),
    action: bestGpu !== null && !(lockedGpus && lockedGpus > 1) && <button className="btn sm" onClick={() => setDevices([bestGpu])}>{t("check_use_gpu", { i: bestGpu })}</button> });
  else checks.push({ key: "gpu", level: "ok", text: t("check_gpu_ok", { gpus: devices.join(", ") }) });
  if (lockedGpus && Math.max(1, devices.length) !== lockedGpus) checks.push({ key: "gpus", level: "block", text: t("tr_check_resume_gpus", { n: lockedGpus, m: devices.length }) });
  if (resume && Number(config.max_steps) <= (data.state.step ?? 0)) checks.push({ key: "steps", level: "block", text: t("tr_check_max_steps", { step: data.state.step ?? 0 }) });
  if (system?.disk.warn) checks.push({ key: "disk", level: "warn", text: t("check_low_disk", { free: bytes(system.disk.free) }) });
  const fresh = !latest && !lists.checkpoints.length && !lists.exports.length;

  const modeTone = data.state.mode === "resume" ? "warn" : data.state.mode === "finetune" ? "accent" : "";
  return (
    <div className="stack">
      <div className="split">
        <div className="stack">
          <div className="card row wrap">
            <span className={`chip ${modeTone}`} style={{ fontWeight: 600 }}>{t(`mode_${data.state.mode}`)}{resume ? ` · step ${data.state.step}` : ""}</span>
            {trainRows === null && <span className="chip bad">{t("no_dataset")}</span>}
            <span className="grow" />
            {system && <span className={`chip ${system.disk.warn ? "bad" : ""}`}><HardDrive size={12} /> {bytes(system.disk.free)}</span>}
            <button className={`btn sm ${log ? "on" : ""}`} onClick={() => setLog(!log)}>{t("log")}</button>
          </div>
          {fresh && <TrainGuide button={startLabel} scratch={data.state.mode === "scratch"} />}
          <LatestTask project={info.name} kind="train" height={240} log={log} />
          <TrainMetrics base={base} project={info.name} run={latest?.id} live={!!active} step={step} checkpoints={ckptSteps} />
          {!fresh && <div className="card flush">
            <table className="table">
              <thead><tr><th>checkpoint</th><th>{t("size")}</th><th>{t("modified")}</th><th /></tr></thead>
              <tbody>
                {[...lists.checkpoints].reverse().map((c) => (
                  <tr key={c.name}>
                    <td className="mono">{c.name}</td>
                    <td className="small num">{bytes(c.size)}</td>
                    <td className="small muted">{ago(c.mtime, lang)}</td>
                    <td className="actions">
                      <button className="btn ghost sm" title={t("try_in_synth")} onClick={() => trySynth(c)}><Mic size={13} /></button>
                      <button className="btn ghost sm" title={t("export")} onClick={() => exportCkpt(c)}><PackageOpen size={13} /></button>
                      <button className="btn ghost sm danger" onClick={() => removeCkpt(c)}><Trash2 size={13} /></button>
                    </td>
                  </tr>
                ))}
                {lists.exports.map((c) => (
                  <tr key={c.name}>
                    <td className="mono"><span className="chip ok" style={{ marginRight: 6 }}>export</span>{c.name}</td>
                    <td className="small num">{bytes(c.size)}</td>
                    <td className="small muted">{ago(c.mtime, lang)}</td>
                    <td className="actions">
                      <button className="btn ghost sm" title={t("try_in_synth")} onClick={() => trySynth(c)}><Mic size={13} /></button>
                      <a className="btn ghost sm" href={`${base}/exports/${encodeURIComponent(c.name)}`}><Download size={13} /></a>
                      <button className="btn ghost sm danger" onClick={() => removeCkpt(c)}><Trash2 size={13} /></button>
                    </td>
                  </tr>
                ))}
                {!lists.checkpoints.length && !lists.exports.length && <tr><td colSpan={4} className="faint" style={{ textAlign: "center", padding: 20 }}>—</td></tr>}
              </tbody>
            </table>
          </div>}
        </div>

        <div className="stack sticky train-side">
          <div className="card stack">
            <Field label="GPU"><GpuPicker value={devices} onChange={setDevices} lockedCount={resume ? data.state.world_size || 1 : null} /></Field>
            {conflict.length > 0 && (
              <div className="row small warn-text">
                <TriangleAlert size={13} /> <span className="grow">{t("pool_on_gpus", { models: conflict.map((m) => m.name).join(", ") })}</span>
                <button className="btn sm" onClick={() => run(() => post("/api/models/unload", { devices }))}><Power size={12} /> {t("unload")}</button>
              </div>
            )}
            <Field label={t("keep_last_n")}><NumberInput value={keep} min={0} step={1} placeholder="∞" onChange={(v) => setKeep(v ?? 0)} /></Field>
            {active ? (
              <button className="btn danger lg" onClick={() => run(() => post(`/api/tasks/${active.id}/cancel`))}>{active.meta?.cancelling ? t("stopping") : t("stop_training")}</button>
            ) : (
              <button className="btn primary lg" disabled={blocked(checks)} onClick={launch}><Play size={15} /> {startLabel}</button>
            )}
            {!active && <Checklist checks={checks} />}
          </div>
          {lists.checkpoints.length + lists.exports.length > 0 && <QuickListen project={info.name} checkpoints={lists.checkpoints} exports={lists.exports} />}
          <KeyParams schema={schema} config={config} locked={resume ? data.state.locked : null} disabled={!!active} onChange={setField} />
          <ConfigForm schema={schema} config={config} locked={resume ? data.state.locked : null} disabled={!!active} onChange={setField} />
        </div>
      </div>
    </div>
  );
}

/** Left column before anything was trained: three actions to a first model. */
function TrainGuide({ button, scratch }: { button: string; scratch: boolean }) {
  const t = useT();
  return (
    <StepGuide tip={t("tr_guide_tip", { button })} steps={[
      { icon: <Cpu size={16} />, title: t("pp_step_gpu"), body: t("pp_step_gpu_body") },
      { icon: <SlidersHorizontal size={16} />, title: t("pp_step_params"), body: t("pp_step_params_body") },
      { icon: <Play size={16} />, title: button, body: t("tr_step_start_body", { button }) },
    ]}>
      {scratch && <div className="guide-tip warn"><TriangleAlert size={14} /><span>{t("tr_guide_scratch")}</span></div>}
    </StepGuide>
  );
}

const KEY_PARAMS = ["max_steps", "batch_size", "save_interval"];

/** The three settings that matter most, pulled out of the full config form, with help. */
const KeyParams = memo(function KeyParams({ schema, config, locked, disabled, onChange }: {
  schema: SchemaField[]; config: Record<string, any>; locked: Record<string, any> | null; disabled: boolean; onChange: (name: string, value: any) => void;
}) {
  const t = useT();
  const fields = KEY_PARAMS.map((name) => schema.find((f) => f.name === name)).filter((f): f is SchemaField => !!f);
  if (!fields.length) return null;
  const value = (name: string) => (locked && locked[name] !== undefined && fields.find((f) => f.name === name)?.locked_on_resume ? locked[name] : config[name]);
  return (
    <div className="card stack" style={{ gap: 10 }}>
      <div className="card-title" style={{ margin: 0 }}>
        <span className="grow">{t("kp_title")}</span>
        <HelpButton title={t("kp_title")}>
          <ul>
            {KEY_PARAMS.map((name) => <li key={name} style={{ marginBottom: 4 }}><b>{t(`kp_${name}`)}</b> <span className="mono faint">{name}</span><br />{t(`kp_help_${name}`)}</li>)}
          </ul>
        </HelpButton>
      </div>
      {fields.map((f) => {
        const isLocked = !!locked && f.locked_on_resume;
        return (
          <Field key={f.name} label={<>{isLocked && <Lock size={11} />}{t(`kp_${f.name}`)} <span className="mono faint">{f.name}</span></>}>
            <NumberInput className="input sm" disabled={isLocked || disabled} value={value(f.name)} min={1} step={1} placeholder={String(f.default)} onChange={(v) => onChange(f.name, v)} />
          </Field>
        );
      })}
    </div>
  );
});

/** Memoized so the store's task pushes and the charts never re-render the ~25 inputs (and typing never touches the charts). */
const ConfigForm = memo(function ConfigForm({ schema, config, locked, disabled, onChange }: {
  schema: SchemaField[]; config: Record<string, any>; locked: Record<string, any> | null; disabled: boolean; onChange: (name: string, value: any) => void;
}) {
  return (
    <div className="card">
      <div className="stack" style={{ gap: 9 }}>
        {schema.filter((f) => f.name !== "device" && !KEY_PARAMS.includes(f.name)).map((f) => {
          const isLocked = !!locked && f.locked_on_resume;
          const value = isLocked && locked![f.name] !== undefined ? locked![f.name] : config[f.name];
          const off = isLocked || disabled;
          return (
            <Field key={f.name} label={<>{isLocked && <Lock size={11} />}{f.name}</>}>
              {f.type === "bool" ? (
                <Switch checked={!!value} disabled={off} onChange={(v) => onChange(f.name, v)} />
              ) : f.type === "str" ? (
                <input className={`input sm ${f.managed || f.name.endsWith("_path") || f.name.endsWith("_dir") ? "mono" : ""}`} disabled={off} value={value ?? ""} placeholder={f.optional ? "None" : ""} onChange={(e) => onChange(f.name, e.target.value || (f.optional ? null : ""))} />
              ) : (
                <NumberInput className="input sm" disabled={off} value={value} step={f.type === "int" ? 1 : undefined} placeholder={f.optional ? "None" : String(f.default)} onChange={(v) => onChange(f.name, v)} />
              )}
            </Field>
          );
        })}
      </div>
    </div>
  );
});
