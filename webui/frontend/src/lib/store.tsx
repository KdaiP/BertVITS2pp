import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, ApiError } from "./api";

export type Task = {
  id: string; kind: string; title: string; project?: string | null; status: string; devices: number[];
  created: number; started?: number | null; ended?: number | null; error?: string | null; result?: any;
  progress: { stage?: string; completed?: number; total?: number | null; [k: string]: any }; meta: Record<string, any>;
  cmd?: string[] | null; returncode?: number | null;
};
export type LoadedModel = { id: string; name: string; device: string; bytes: number; last_used: number; num_speakers: number; speakers: Record<string, string> };
export type Pool = { models: LoadedModel[]; limits: { max_models: number; vram_limit_gb: number }; frontends: Record<string, number>; loading: string[] };
export type Gpu = { index: number; name: string; used: number; total: number; util: number | null };
export type System = {
  gpus: Gpu[]; disk: { path: string; free: number; total: number; warn: boolean; threshold: number };
  env: { ffmpeg: { ok: boolean; version: string | null; error: string | null }; cuda: { ok: boolean; version: string | null; torch: string; error: string | null } };
  pool: Pool; public: boolean; auth: boolean;
};
export type ModelMeta = { ok?: boolean; error?: string; num_speakers?: number; speakers?: Record<string, string>; inference_only?: boolean; step?: number | null; world_size?: number | null; train_config?: Record<string, any> };
export type ModelInfo = { id: string; name: string; path: string; size: number; mtime: number; step: number | null; group: string; meta: ModelMeta | null };
export type VoicePreset = { name: string; clips: { file: string; weight: number; origin?: string }[]; note?: string; created?: number };

type Store = {
  tasks: Task[]; pool: Pool | null; system: System | null; models: ModelInfo[]; voices: VoicePreset[];
  /** Fetch the model list. `force` rescans the server folders (the refresh button); otherwise the server's cached
   * listing is used and nothing is transferred when it has not changed. */
  refreshModels: (opts?: { force?: boolean }) => Promise<void>; refreshVoices: () => Promise<void>; connected: boolean;
  /** Apply a pool summary returned by an API call without waiting for the next push. */
  setPool: (pool: Pool) => void;
};

const StoreCtx = createContext<Store>(null as unknown as Store);

export function StoreProvider({ children }: { children: ReactNode }) {
  const [tasks, setTasks] = useState<Task[]>([]);
  const [pool, setPool] = useState<Pool | null>(null);
  const [system, setSystem] = useState<System | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [voices, setVoices] = useState<VoicePreset[]>([]);
  const [connected, setConnected] = useState(false);
  // Revision of the model list held here (-1: none yet) and the newest one the server announced.
  const modelRev = useRef(-1);
  const announced = useRef(-1);
  const fetching = useRef<Promise<void> | null>(null);
  const lastFetch = useRef(0);
  const pending = useRef(0);

  const fetchModels = useCallback(async (force = false) => {
    const since = force || modelRev.current < 0 ? "" : `&since=${modelRev.current}`;
    const data = await api<{ revision: number; unchanged?: boolean; models?: ModelInfo[]; pool: Pool }>(
      `/api/models?refresh=${force ? 1 : 0}${since}`,
    );
    if (!data.unchanged && data.models) setModels(data.models);
    modelRev.current = data.revision;
    setPool(data.pool);
  }, []);
  const refreshModels = useCallback(
    async (opts?: { force?: boolean }) => {
      while (fetching.current) await fetching.current.catch(() => undefined);
      const run = fetchModels(!!opts?.force);
      fetching.current = run;
      lastFetch.current = Date.now();
      try {
        await run;
      } finally {
        if (fetching.current === run) fetching.current = null;
      }
    },
    [fetchModels],
  );
  // Server pushes: fetch when the announced revision is newer than ours, at most once every 2 s (a burst of
  // metadata reads after startup bumps the revision many times).
  const syncModels = useCallback(() => {
    if (announced.current <= modelRev.current || pending.current) return;
    const wait = Math.max(0, lastFetch.current + 2000 - Date.now());
    pending.current = window.setTimeout(async () => {
      try {
        await refreshModels();
      } catch {
        /* next announcement retries */
      } finally {
        pending.current = 0;
      }
      if (announced.current > modelRev.current) syncModels();
    }, wait);
  }, [refreshModels]);
  const refreshVoices = useCallback(async () => setVoices(await api<VoicePreset[]>("/api/voices")), []);

  useEffect(() => {
    refreshModels().catch(() => undefined);
    refreshVoices().catch(() => undefined);
    let source: EventSource | null = null;
    let retry: ReturnType<typeof setTimeout>;
    const connect = () => {
      source = new EventSource("/api/events");
      source.onopen = () => setConnected(true);
      source.onerror = () => {
        setConnected(false);
        // The server may be restarting, which resets its revision counter: the next fetch takes the full list.
        modelRev.current = -1;
        source?.close();
        retry = setTimeout(connect, 3000);
      };
      source.addEventListener("tasks", (e) => setTasks(JSON.parse((e as MessageEvent).data)));
      source.addEventListener("models", (e) => {
        announced.current = JSON.parse((e as MessageEvent).data).revision;
        syncModels();
      });
      source.addEventListener("pool", (e) => setPool(JSON.parse((e as MessageEvent).data)));
      source.addEventListener("system", (e) => setSystem(JSON.parse((e as MessageEvent).data)));
    };
    connect();
    return () => {
      clearTimeout(retry);
      clearTimeout(pending.current);
      pending.current = 0;
      source?.close();
    };
  }, [refreshModels, refreshVoices, syncModels]);

  const value = useMemo(
    () => ({ tasks, pool, system, models, voices, refreshModels, refreshVoices, connected, setPool }),
    [tasks, pool, system, models, voices, refreshModels, refreshVoices, connected],
  );
  return <StoreCtx.Provider value={value}>{children}</StoreCtx.Provider>;
}

export const useStore = () => useContext(StoreCtx);

/**
 * Look a task up by id. The pushed list only holds the newest 100 tasks, so an older one is fetched from the
 * server (and polled while it runs). `missing` is true once the server confirms the id does not exist.
 */
export function useTaskLookup(id?: string | null): { task: Task | undefined; missing: boolean } {
  const { tasks } = useStore();
  const listed = id ? tasks.find((t) => t.id === id) : undefined;
  const [fetched, setFetched] = useState<{ id: string; task: Task | null } | null>(null);
  const known = fetched && fetched.id === id ? fetched : null;
  const fetchedActive = isActive(known?.task ?? undefined);
  useEffect(() => {
    if (!id || listed) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = () =>
      api<Task>(`/api/tasks/${encodeURIComponent(id)}?tail=0`)
        .then((task) => {
          if (!alive) return;
          setFetched({ id, task });
          if (isActive(task)) timer = setTimeout(load, 2000);
        })
        .catch((e) => {
          if (!alive) return;
          if (e instanceof ApiError && e.status === 404) setFetched({ id, task: null });
          else timer = setTimeout(load, 3000); // network hiccup: try again
        });
    load();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [id, !!listed, fetchedActive]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!id) return { task: undefined, missing: false };
  if (listed) return { task: listed, missing: false };
  return { task: known?.task ?? undefined, missing: known?.task === null };
}

export function useTask(id?: string | null): Task | undefined {
  return useTaskLookup(id).task;
}

export const isActive = (t?: Task) => !!t && (t.status === "queued" || t.status === "running");

/** Persist small per-viewer UI state (selected model, params) in localStorage. */
export function useLocal<T>(key: string, initial: T): [T, (v: T | ((p: T) => T)) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = localStorage.getItem("bv2:" + key);
      if (!raw) return initial;
      const saved = JSON.parse(raw);
      const isRecord = typeof initial === "object" && initial !== null && !Array.isArray(initial);
      return isRecord ? { ...initial, ...saved } : saved;
    } catch {
      return initial;
    }
  });
  const set = useCallback(
    (v: T | ((p: T) => T)) =>
      setValue((prev) => {
        const next = typeof v === "function" ? (v as (p: T) => T)(prev) : v;
        try {
          localStorage.setItem("bv2:" + key, JSON.stringify(next));
        } catch {
          /* ignore */
        }
        return next;
      }),
    [key],
  );
  return [value, set];
}
