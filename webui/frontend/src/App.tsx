import { lazy, Suspense, useEffect, useState } from "react";
import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { AudioLines, BookOpen, Boxes, Cpu, FileAudio, GraduationCap, HardDrive, Languages, ListChecks, Mic, Monitor, Moon, Sun, SunMoon, Plug, SpellCheck2, TriangleAlert } from "lucide-react";
import { api, post } from "./lib/api";
import { bytes } from "./lib/format";
import { useI18n, type Lang } from "./lib/i18n";
import { BackBar } from "./lib/nav";
import { StoreProvider, useStore } from "./lib/store";
import { useTheme, type ThemeMode } from "./lib/theme";
import { DialogProvider, ToastProvider, errorText } from "./components/ui";

const Synth = lazy(() => import("./pages/Synth"));
const Batch = lazy(() => import("./pages/Batch"));
const Dialogue = lazy(() => import("./pages/Dialogue"));
const ApiPage = lazy(() => import("./pages/Api"));
const Models = lazy(() => import("./pages/Models"));
const Projects = lazy(() => import("./pages/Projects"));
const Project = lazy(() => import("./pages/Project"));
const Dictionary = lazy(() => import("./pages/Dictionary"));
const Tasks = lazy(() => import("./pages/Tasks"));

export default function App() {
  const [session, setSession] = useState<{ authorized: boolean; auth_required: boolean } | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const check = () =>
    api("/api/session")
      .then(setSession)
      .catch((e) => setFailed(errorText(e)));
  useEffect(() => {
    const url = new URL(window.location.href);
    const token = url.searchParams.get("token");
    const start = token
      ? post("/api/login", { token }).finally(() => {
          url.searchParams.delete("token");
          window.history.replaceState(null, "", url.toString());
        })
      : Promise.resolve();
    start.catch(() => undefined).finally(check);
    const onUnauthorized = () => setSession((s) => (s ? { ...s, authorized: false } : s));
    window.addEventListener("bv2-unauthorized", onUnauthorized);
    return () => window.removeEventListener("bv2-unauthorized", onUnauthorized);
  }, []);
  if (failed) return <div className="login"><div className="card bad-text">{failed}</div></div>;
  if (!session) return null;
  if (!session.authorized) return <Login onDone={check} />;
  return (
    <ToastProvider>
      <DialogProvider>
        <StoreProvider>
          <Shell />
        </StoreProvider>
      </DialogProvider>
    </ToastProvider>
  );
}

function Login({ onDone }: { onDone: () => void }) {
  const { t } = useI18n();
  const [token, setToken] = useState("");
  const [error, setError] = useState(false);
  const submit = () =>
    post("/api/login", { token })
      .then(onDone)
      .catch(() => setError(true));
  return (
    <div className="login">
      <div className="card">
        <div className="brand" style={{ padding: 0 }}>
          <span className="brand-mark"><AudioLines size={14} /></span> BertVITS2pp Studio
        </div>
        <input className={`input ${error ? "invalid" : ""}`} type="password" autoFocus placeholder={t("access_token")} value={token} onChange={(e) => setToken(e.target.value)} onKeyDown={(e) => e.key === "Enter" && submit()} />
        <button className="btn primary" onClick={submit} disabled={!token}>{t("sign_in")}</button>
      </div>
    </div>
  );
}

// Each language is labelled in its own script so a reader who cannot read the current UI language can still find theirs.
const LANGS: [Lang, string][] = [["zh", "中文"], ["en", "English"]];
const THEMES: [ThemeMode, React.ReactNode][] = [["system", <Monitor size={14} />], ["light", <Sun size={14} />], ["dark", <Moon size={14} />]];

function Shell() {
  const { t, lang, setLang } = useI18n();
  const { mode, setMode } = useTheme();
  const { tasks } = useStore();
  const running = tasks.filter((x) => x.status === "running" || x.status === "queued").length;
  const link = (to: string, icon: React.ReactNode, label: string, badge?: number) => (
    <NavLink to={to} className={({ isActive }) => (isActive ? "active" : "")}>
      {icon}
      <span className="grow">{label}</span>
      {badge ? <span className="chip accent" style={{ height: 18, padding: "0 6px" }}>{badge}</span> : null}
    </NavLink>
  );
  return (
    <div className="app">
      <nav className="nav">
        <div className="brand">
          <span className="brand-mark"><AudioLines size={14} /></span>
          BertVITS2pp
        </div>
        {link("/synth", <Mic size={16} />, t("nav_synth"))}
        {link("/batch", <FileAudio size={16} />, t("nav_batch"))}
        {link("/dialogue", <BookOpen size={16} />, t("nav_dialogue"))}
        {link("/api", <Plug size={16} />, t("nav_api"))}
        <div className="nav-group">{t("nav_group_manage")}</div>
        {link("/models", <Boxes size={16} />, t("nav_models"))}
        {link("/train", <GraduationCap size={16} />, t("nav_train"))}
        {link("/dictionary", <SpellCheck2 size={16} />, t("nav_dictionary"))}
        {link("/tasks", <ListChecks size={16} />, t("nav_tasks"), running)}
        <div className="spacer" />
        <div className="pref" role="group" aria-label="Language / 语言" title="Language / 语言">
          <Languages size={15} />
          <div className="seg">
            {LANGS.map(([code, name]) => (
              <button key={code} lang={code} className={lang === code ? "active" : ""} aria-pressed={lang === code} onClick={() => setLang(code)}>
                {name}
              </button>
            ))}
          </div>
        </div>
        <div className="pref" role="group" aria-label={t("theme")} title={t("theme")}>
          <SunMoon size={15} />
          <div className="seg">
            {THEMES.map(([m, icon]) => (
              <button key={m} className={mode === m ? "active" : ""} aria-pressed={mode === m} aria-label={t(`theme_${m}`)} title={t(`theme_${m}`)} onClick={() => setMode(m)}>
                {icon}
              </button>
            ))}
          </div>
        </div>
      </nav>
      <main className="main">
        <BackBar />
        <Suspense fallback={null}>
          <Routes>
            <Route path="/" element={<Navigate to="/synth" replace />} />
            <Route path="/synth" element={<Synth />} />
            <Route path="/batch" element={<Batch />} />
            <Route path="/dialogue" element={<Dialogue />} />
            <Route path="/api" element={<ApiPage />} />
            <Route path="/models" element={<Models />} />
            <Route path="/train" element={<Projects />} />
            <Route path="/train/:name" element={<Project />} />
            <Route path="/train/:name/:step" element={<Project />} />
            <Route path="/dictionary" element={<Dictionary />} />
            <Route path="/tasks" element={<Tasks />} />
            <Route path="/tasks/:id" element={<Tasks />} />
            <Route path="*" element={<Navigate to="/synth" replace />} />
          </Routes>
        </Suspense>
      </main>
      <StatusBar />
    </div>
  );
}

function StatusBar() {
  const { t } = useI18n();
  const { system, connected } = useStore();
  if (!system) return <footer className="statusbar"><span className="dot" /> {t("connecting")}</footer>;
  const { disk, env, gpus } = system;
  return (
    <footer className="statusbar">
      <span className="item" title={connected ? "" : t("disconnected")}><span className={`dot ${connected ? "ok" : "bad"}`} /></span>
      {gpus.map((g) => {
        const ratio = g.used / g.total;
        return (
          <span key={g.index} className="gpu" title={`${g.name}\n${bytes(g.used)} / ${bytes(g.total)}${g.util !== null ? ` · ${g.util}%` : ""}`}>
            <Cpu size={12} /> {g.index}
            <span className={`bar ${ratio > 0.85 ? "bad" : ratio > 0.6 ? "warn" : ""}`}><i style={{ width: `${ratio * 100}%` }} /></span>
          </span>
        );
      })}
      <span className="grow" />
      <span className={`item ${disk.warn ? "alert" : ""}`} title={disk.path}>
        {disk.warn ? <TriangleAlert size={13} /> : <HardDrive size={13} />} {bytes(disk.free)} {t("free")}
      </span>
      <span className="item" title={env.ffmpeg.error || ""}>
        <span className={`dot ${env.ffmpeg.ok ? "ok" : "bad"}`} /> FFmpeg {env.ffmpeg.version || "—"}
      </span>
      <span className="item" title={env.cuda.error || `torch ${env.cuda.torch}`}>
        <span className={`dot ${env.cuda.ok ? "ok" : "bad"}`} /> CUDA {env.cuda.version || "—"}
      </span>
    </footer>
  );
}
