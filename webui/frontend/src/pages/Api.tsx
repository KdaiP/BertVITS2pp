import { useEffect, useState } from "react";
import { Copy, Eye, KeyRound, Loader2, ShieldAlert } from "lucide-react";
import { api, copyText, put } from "../lib/api";
import { useT } from "../lib/i18n";
import { useLocal, useStore } from "../lib/store";
import { ExcludeLanguages, LanguageSelect, ModelSelect, VoiceSelect } from "../components/controls";
import { AddModelButton, RefreshModelsButton } from "../components/AddModel";
import { Field, Switch, useAction, useToast } from "../components/ui";

const DEFAULT_SAMPLE = "你好，世界。";

type Config = { enabled: boolean; default_model: string; default_voice: string; language: string; exclude_languages: string[]; api_key_set: boolean; api_key_hint: string; public: boolean; api_key?: string };

export default function ApiPage() {
  const t = useT();
  const toast = useToast();
  const { models } = useStore();
  const { run } = useAction();
  const [cfg, setCfg] = useState<Config | null>(null);
  const [keyDraft, setKeyDraft] = useState("");
  const [revealed, setRevealed] = useState<string | null>(null);
  const [toggling, setToggling] = useState<boolean | null>(null); // target value while the request is in flight
  const [sample, setSample] = useLocal("api-sample", DEFAULT_SAMPLE);
  useEffect(() => void api<Config>("/api/openai").then(setCfg).catch(() => undefined), []);
  if (!cfg) return null;

  const save = (patch: Record<string, unknown>) =>
    run(async () => {
      const next = await put<Config>("/api/openai", patch);
      setCfg(next);
      if (next.api_key) setRevealed(next.api_key);
    });

  const toggle = async (v: boolean) => {
    setToggling(v);
    const next = await run(() => put<Config>("/api/openai", { enabled: v }));
    if (next) setCfg(next);
    setToggling(null);
  };

  const base = `${window.location.origin}/v1`;
  const keyText = revealed || (cfg.api_key_set ? "<YOUR_API_KEY>" : "local");
  const model = models.find((m) => m.id === cfg.default_model || m.name === cfg.default_model);
  const modelName = model?.name || "tts-1";
  const voice = cfg.default_voice || "alloy";
  const copy = (text: string) => copyText(text).then(() => toast(t("copied"), "ok"));
  const needsKey = cfg.public && !cfg.api_key_set;
  const text = sample.trim() ? sample : DEFAULT_SAMPLE;
  const input = JSON.stringify(text); // a JSON string is also a valid Python string literal
  const curlBody = JSON.stringify({ model: modelName, voice, input: text, response_format: "wav" }).replaceAll("'", "'\\''");

  const cards = [
    { title: "Base URL", body: base },
    { title: "SillyTavern", body: `TTS Provider: OpenAI Compatible\nProvider Endpoint: ${base}/audio/speech\nAPI Key: ${keyText}\nModel: ${modelName}\nAvailable Voices: ${voice}` },
    { title: "Open WebUI", body: `Admin → Settings → Audio\nText-to-Speech Engine: OpenAI\nAPI Base URL: ${base}\nAPI Key: ${keyText}\nTTS Model: ${modelName}\nTTS Voice: ${voice}` },
    {
      title: "Python (openai)",
      body: `from pathlib import Path\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="${base}", api_key="${keyText}")\nspeech = client.audio.speech.create(\n    model="${modelName}",\n    voice="${voice}",\n    input=${input},\n    response_format="wav",\n)\nPath("speech.wav").write_bytes(speech.content)`,
    },
    { title: "curl", body: `curl ${base}/audio/speech \\\n  -H "Authorization: Bearer ${keyText}" \\\n  -H "Content-Type: application/json" \\\n  -d '${curlBody}' \\\n  -o speech.wav` },
  ];

  return (
    <div className="page">
      <div className="split">
        <div className="stack">
          <div className="card row">
            <Switch checked={toggling ?? cfg.enabled} disabled={toggling !== null || (needsKey && !cfg.enabled)} onChange={toggle} label={<b>/v1</b>} />
            {toggling !== null ? (
              <span className="chip accent"><Loader2 size={12} className="spin" /> {toggling ? t("enabling") : t("disabling")}</span>
            ) : (
              <span className={`chip ${cfg.enabled ? "ok" : ""}`}>{cfg.enabled ? t("enabled") : t("disabled")}</span>
            )}
            <span className="mono muted ellipsis grow">{base}</span>
            {needsKey && <span className="chip bad"><ShieldAlert size={12} /> {t("api_key_required_public")}</span>}
          </div>
          <div className="stack">
            {cards.map((c) => (
              <div key={c.title} className="card copy-card stack" style={{ gap: 8 }}>
                <div className="row">
                  <span className="card-title grow" style={{ margin: 0 }}>{c.title}</span>
                  <button className="btn sm ghost" onClick={() => copy(c.body)}><Copy size={13} /></button>
                </div>
                <pre>{c.body}</pre>
              </div>
            ))}
          </div>
        </div>
        <div className="stack sticky">
          <div className="card stack">
            <Field label={t("default_model")}>
              <div className="row" style={{ gap: 6 }}>
                {/* older configs stored the model name; the server accepts either, the picker wants the id */}
                <ModelSelect value={model?.id ?? cfg.default_model} onChange={(id) => save({ default_model: id })} emptyLabel={t("last_loaded_model")} />
                <RefreshModelsButton />
                <AddModelButton onAdded={(id) => save({ default_model: id })} />
              </div>
            </Field>
            <Field label={`${t("default_voice")} (alloy)`}>
              {model ? <VoiceSelect modelId={model.id} value={cfg.default_voice} onChange={(v) => save({ default_voice: v })} allowRef={false} /> : <input className="input" value={cfg.default_voice} onChange={(e) => setCfg({ ...cfg, default_voice: e.target.value })} onBlur={() => save({ default_voice: cfg.default_voice })} />}
            </Field>
            <Field label={t("language")}><LanguageSelect value={cfg.language} onChange={(v) => save({ language: v })} /></Field>
            {cfg.language === "auto" && <ExcludeLanguages value={cfg.exclude_languages} onChange={(v) => save({ exclude_languages: v })} />}
          </div>
          <div className="card stack">
            <Field label={t("sample_text")}>
              <textarea className="textarea" rows={3} placeholder={DEFAULT_SAMPLE} value={sample} onChange={(e) => setSample(e.target.value)} />
            </Field>
          </div>
          <div className="card stack">
            <div className="card-title"><KeyRound size={14} /> API Key</div>
            <div className="row">
              <span className="mono grow ellipsis">{revealed || (cfg.api_key_set ? cfg.api_key_hint : "—")}</span>
              {cfg.api_key_set && !revealed && <button className="btn ghost icon sm" onClick={() => run(async () => setRevealed((await api("/api/openai/key")).api_key))}><Eye size={13} /></button>}
              {revealed && <button className="btn ghost icon sm" onClick={() => copy(revealed)}><Copy size={13} /></button>}
            </div>
            <div className="row">
              <input className="input mono" placeholder="sk-…" value={keyDraft} onChange={(e) => setKeyDraft(e.target.value)} />
              <button className="btn" disabled={!keyDraft} onClick={() => save({ api_key: keyDraft }).then(() => { setRevealed(keyDraft); setKeyDraft(""); })}>{t("set")}</button>
            </div>
            <div className="row">
              <button className="btn sm" onClick={() => save({ generate_key: true })}>{t("generate")}</button>
              {cfg.api_key_set && <button className="btn sm danger" disabled={cfg.public && cfg.enabled} onClick={() => save({ api_key: "" }).then(() => setRevealed(null))}>{t("clear")}</button>}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
