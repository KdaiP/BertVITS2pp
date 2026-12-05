import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin, { type Region } from "wavesurfer.js/dist/plugins/regions.js";
import { createPortal } from "react-dom";
import { Download, Pause, Play } from "lucide-react";
import { useI18n } from "../lib/i18n";
import { useTheme } from "../lib/theme";

/* One shared <audio> element so starting a clip stops the previous one. */
const player = new Audio();
let current: string | null = null;
const listeners = new Set<() => void>();
const emit = () => listeners.forEach((l) => l());
player.addEventListener("ended", () => {
  current = null;
  emit();
});
player.addEventListener("pause", emit);
player.addEventListener("play", emit);

export const audio = {
  play(url: string) {
    stopWaveforms();
    if (current === url && !player.paused) {
      player.pause();
      current = null;
    } else {
      current = url;
      player.src = url;
      player.currentTime = 0;
      void player.play().catch(() => undefined);
    }
    emit();
  },
  stop() {
    player.pause();
    current = null;
    emit();
  },
  get current() {
    return !player.paused ? current : null;
  },
  /** Resolves when the clip finishes (or is replaced). */
  playUntilEnd(url: string): Promise<void> {
    return new Promise((resolve) => {
      audio.play(url);
      const done = () => {
        player.removeEventListener("ended", done);
        player.removeEventListener("pause", done);
        resolve();
      };
      player.addEventListener("ended", done);
      player.addEventListener("pause", done);
    });
  },
};

/** Listen to play/pause/end of the shared player (e.g. to pause another player when a clip starts). */
export function subscribeAudio(cb: () => void): () => void {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function usePlaying(): string | null {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => audio.current,
  );
}

export function PlayButton({ url, size = "sm" }: { url: string; size?: "sm" | "md" }) {
  const playing = usePlaying() === url;
  return (
    <button
      className={`btn icon ${size === "sm" ? "sm" : ""} ${playing ? "on" : ""}`}
      onClick={(e) => {
        e.stopPropagation();
        audio.play(url);
      }}
      aria-label="play"
    >
      {playing ? <Pause size={14} /> : <Play size={14} />}
    </button>
  );
}

/* ---------------- wavesurfer ---------------- */
const surfers = new Set<WaveSurfer>();
function stopWaveforms(except?: WaveSurfer) {
  surfers.forEach((ws) => ws !== except && ws.isPlaying() && ws.pause());
}

function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export type WaveHandle = { toggle: () => void; play: () => void; pause: () => void; playing: boolean };

export function Waveform({
  url, height = 56, region, onRegion, onReady, handle, compact, onFinish, onPlayState,
}: {
  url: string; height?: number; region?: { start: number | null; end: number | null } | null;
  onRegion?: (r: { start: number | null; end: number | null }) => void; onReady?: (duration: number) => void;
  handle?: React.MutableRefObject<WaveHandle | null>; compact?: boolean; onFinish?: () => void;
  onPlayState?: (playing: boolean) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const ws = useRef<WaveSurfer | null>(null);
  const regions = useRef<RegionsPlugin | null>(null);
  const [time, setTime] = useState({ cur: 0, dur: 0, playing: false });
  const { resolved: theme } = useTheme();
  const cb = useRef({ onRegion, onReady, onFinish, onPlayState });
  cb.current = { onRegion, onReady, onFinish, onPlayState };

  useEffect(() => {
    if (!box.current) return;
    const plugin = onRegion ? RegionsPlugin.create() : null;
    const instance = WaveSurfer.create({
      container: box.current, height, url, waveColor: cssVar("--wave"), progressColor: cssVar("--wave-progress"),
      cursorColor: cssVar("--accent"), cursorWidth: 1, barWidth: 2, barGap: 1, barRadius: 2, normalize: true,
      dragToSeek: true, plugins: plugin ? [plugin] : [],
    });
    ws.current = instance;
    regions.current = plugin;
    surfers.add(instance);
    instance.on("ready", (duration) => {
      setTime((t) => ({ ...t, dur: duration }));
      cb.current.onReady?.(duration);
      if (plugin) {
        plugin.enableDragSelection({ color: "rgba(91, 91, 214, 0.18)" });
        if (region && (region.start !== null || region.end !== null)) {
          plugin.addRegion({ start: region.start ?? 0, end: region.end ?? duration, color: "rgba(91, 91, 214, 0.18)" });
        }
      }
    });
    instance.on("timeupdate", (cur) => setTime((t) => ({ ...t, cur })));
    instance.on("play", () => {
      setTime((t) => ({ ...t, playing: true }));
      cb.current.onPlayState?.(true);
    });
    instance.on("pause", () => {
      setTime((t) => ({ ...t, playing: false }));
      cb.current.onPlayState?.(false);
    });
    instance.on("finish", () => cb.current.onFinish?.());
    if (plugin) {
      const update = (r: Region) => {
        plugin.getRegions().forEach((other) => other.id !== r.id && other.remove());
        cb.current.onRegion?.({ start: +r.start.toFixed(3), end: +r.end.toFixed(3) });
      };
      plugin.on("region-created", update);
      plugin.on("region-updated", update);
      plugin.on("region-clicked", (r, e) => {
        e.stopPropagation();
        r.play();
      });
    }
    return () => {
      surfers.delete(instance);
      instance.destroy();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url, height]);

  useEffect(() => {
    ws.current?.setOptions({ waveColor: cssVar("--wave"), progressColor: cssVar("--wave-progress"), cursorColor: cssVar("--accent") });
  }, [theme]);

  useEffect(() => {
    if (!handle) return;
    handle.current = {
      toggle: () => {
        audio.stop();
        stopWaveforms(ws.current!);
        void ws.current?.playPause();
      },
      play: () => {
        audio.stop();
        stopWaveforms(ws.current!);
        void ws.current?.play();
      },
      pause: () => ws.current?.pause(),
      playing: time.playing,
    };
  });

  const clear = () => {
    regions.current?.clearRegions();
    cb.current.onRegion?.({ start: null, end: null });
  };

  return (
    <div className="waveform" onDoubleClick={onRegion ? clear : undefined} style={{ minHeight: height }}>
      {!compact && <span className="wf-time">{time.cur.toFixed(1)} / {time.dur.toFixed(1)}s</span>}
      <div
        ref={box}
        onClick={(e) => {
          if (compact) {
            e.stopPropagation();
          }
        }}
      />
    </div>
  );
}

export function WavePlayer({
  url, height = 40, handle: outer, autoplay, downloadUrl,
}: {
  url: string; height?: number; handle?: React.MutableRefObject<WaveHandle | null>; autoplay?: boolean;
  /** When set, right-clicking the waveform offers to download the audio from this URL. */
  downloadUrl?: string;
}) {
  const own = useRef<WaveHandle | null>(null);
  const handle = outer ?? own;
  const [playing, setPlaying] = useState(false);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const auto = useRef(autoplay);
  auto.current = autoplay;
  return (
    <div
      className="row"
      style={{ gap: 10 }}
      onContextMenu={
        downloadUrl
          ? (e) => {
              e.preventDefault();
              setMenu({ x: e.clientX, y: e.clientY });
            }
          : undefined
      }
    >
      <button className={`btn icon ${playing ? "on" : ""}`} onClick={() => handle.current?.toggle()} aria-label="play">
        {playing ? <Pause size={15} /> : <Play size={15} />}
      </button>
      <div className="grow" style={{ minWidth: 0 }}>
        <Waveform url={url} height={height} handle={handle} onPlayState={setPlaying} onReady={() => auto.current && handle.current?.play()} />
      </div>
      {menu && downloadUrl && <DownloadMenu at={menu} url={downloadUrl} onClose={() => setMenu(null)} />}
    </div>
  );
}

function DownloadMenu({ at, url, onClose }: { at: { x: number; y: number }; url: string; onClose: () => void }) {
  const { t } = useI18n();
  const box = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: at.x, top: at.y });
  useLayoutEffect(() => {
    // keep the menu on screen near the right/bottom edges
    const r = box.current?.getBoundingClientRect();
    if (!r) return;
    setPos({ left: Math.max(4, Math.min(at.x, window.innerWidth - r.width - 4)), top: Math.max(4, Math.min(at.y, window.innerHeight - r.height - 4)) });
  }, [at]);
  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("pointerdown", onClose);
    window.addEventListener("resize", onClose);
    window.addEventListener("scroll", onClose, true);
    window.addEventListener("blur", onClose);
    window.addEventListener("keydown", esc);
    return () => {
      window.removeEventListener("pointerdown", onClose);
      window.removeEventListener("resize", onClose);
      window.removeEventListener("scroll", onClose, true);
      window.removeEventListener("blur", onClose);
      window.removeEventListener("keydown", esc);
    };
  }, [onClose]);
  return createPortal(
    <div ref={box} className="menu" role="menu" style={{ ...pos, minWidth: 140 }} onPointerDown={(e) => e.stopPropagation()} onContextMenu={(e) => e.preventDefault()}>
      <a role="menuitem" className="menu-item row" style={{ gap: 6 }} href={url} download onClick={onClose}>
        <Download size={13} /> {t("download_audio")}
      </a>
    </div>,
    document.body,
  );
}
