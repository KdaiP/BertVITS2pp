/* Continuous playback of rendered script lines with the same pauses as the exported audio.
 * Upcoming clips are prefetched into blob URLs so there is no network gap between lines, and the clip list can
 * change while playing (edits, newly rendered lines): playback continues from the current line's position. */
import { useSyncExternalStore } from "react";
import { audio, subscribeAudio } from "../components/audio";

export type Clip = { id: string; line: number; url: string; duration: number; gap: number };
export type PlayState = { active: boolean; playing: boolean; id: string | null; line: number | null };
export type PlayTime = { elapsed: number; total: number };

const PREFETCH = 4;

class Playlist {
  private el = new Audio();
  private clips: Clip[] = [];
  private offsets: number[] = [];
  private pos = -1;
  // Clip whose audio is in `el`. Until the clip at `pos` is loaded, `el.currentTime` still belongs to the
  // previous clip, so the position comes from `startAt` instead; otherwise the bar jumps ahead and back.
  private loaded: string | null = null;
  private startAt = 0;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private gapStart = 0; // performance.now() when the current gap started, 0 when not in a gap
  private token = 0;
  private blobs = new Map<string, Promise<string | null>>();
  private listeners = new Set<() => void>();
  private timeListeners = new Set<() => void>();
  state: PlayState = { active: false, playing: false, id: null, line: null };
  time: PlayTime = { elapsed: 0, total: 0 };

  constructor() {
    this.el.preload = "auto";
    this.el.addEventListener("ended", () => this.afterClip());
    this.el.addEventListener("timeupdate", () => this.tick());
    this.el.addEventListener("error", () => this.state.playing && this.afterClip(true));
    subscribeAudio(() => {
      if (audio.current && this.state.playing) this.pause(); // a single-line preview started elsewhere
    });
  }

  subscribe = (cb: () => void) => {
    this.listeners.add(cb);
    return () => void this.listeners.delete(cb);
  };
  subscribeTime = (cb: () => void) => {
    this.timeListeners.add(cb);
    return () => void this.timeListeners.delete(cb);
  };

  private set(patch: Partial<PlayState>) {
    const clip = this.clips[this.pos];
    this.state = { ...this.state, id: clip?.id ?? null, line: clip?.line ?? null, ...patch };
    this.listeners.forEach((l) => l());
    this.tick();
  }

  private tick() {
    const clip = this.clips[this.pos];
    let elapsed = 0;
    if (clip) {
      elapsed = this.offsets[this.pos];
      const inClip = this.loaded === clip.id ? this.el.currentTime || 0 : this.startAt;
      elapsed += this.gapStart ? clip.duration + Math.min(clip.gap, (performance.now() - this.gapStart) / 1000) : Math.min(inClip, clip.duration);
    }
    const total = this.clips.length ? this.offsets[this.clips.length - 1] + this.clips[this.clips.length - 1].duration : 0;
    if (elapsed !== this.time.elapsed || total !== this.time.total) {
      this.time = { elapsed, total };
      this.timeListeners.forEach((l) => l());
    }
  }

  /** Replace the list of playable clips, keeping the current line when it is still there. */
  setClips(clips: Clip[]) {
    const currentId = this.clips[this.pos]?.id;
    const currentLine = this.clips[this.pos]?.line ?? 0;
    this.clips = clips;
    let acc = 0;
    this.offsets = clips.map((c) => {
      const start = acc;
      acc += c.duration + c.gap;
      return start;
    });
    if (this.pos >= 0) {
      let next = clips.findIndex((c) => c.id === currentId);
      if (next < 0) next = clips.findIndex((c) => c.line >= currentLine);
      if (next < 0) this.stop();
      else this.pos = next;
    }
    this.evict();
    if (this.state.active) this.set({});
    else this.tick();
  }

  private blob(url: string): Promise<string | null> {
    let p = this.blobs.get(url);
    if (!p) {
      p = fetch(url, { credentials: "same-origin" })
        .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))))
        .then((b) => URL.createObjectURL(b))
        .catch(() => {
          this.blobs.delete(url);
          return null;
        });
      this.blobs.set(url, p);
    }
    return p;
  }

  /** Keep blobs only around the playback position, so a long book does not pile up in memory. */
  private evict() {
    const keep = new Set(this.clips.slice(Math.max(0, this.pos - 1), Math.max(0, this.pos) + PREFETCH + 1).map((c) => c.url));
    for (const [url, blob] of this.blobs) {
      if (!keep.has(url)) {
        this.blobs.delete(url);
        void blob.then((b) => b && URL.revokeObjectURL(b));
      }
    }
  }

  private prefetch(from: number) {
    for (let i = from; i < Math.min(this.clips.length, from + PREFETCH); i++) void this.blob(this.clips[i].url);
  }

  private dropSource() {
    this.el.removeAttribute("src");
    this.loaded = null;
    this.startAt = 0;
  }

  private clearGap() {
    clearTimeout(this.timer);
    this.timer = undefined;
    this.gapStart = 0;
  }

  private async start(index: number, offset = 0) {
    const clip = this.clips[index];
    if (!clip) return this.stop();
    const token = ++this.token;
    this.clearGap();
    this.el.pause(); // a jump while playing must not keep the old line audible until the new one loads
    this.pos = index;
    this.loaded = null;
    this.startAt = Math.max(0, Math.min(offset, clip.duration));
    this.set({ active: true, playing: true });
    this.evict();
    this.prefetch(index);
    const src = await this.blob(clip.url);
    if (token !== this.token) return;
    if (!src) return this.afterClip(true);
    this.el.src = src;
    this.el.currentTime = Math.max(0, Math.min(offset, clip.duration - 0.05));
    this.loaded = clip.id;
    try {
      await this.el.play();
    } catch {
      if (token === this.token) this.set({ playing: false });
    }
    this.prefetch(index + 1);
  }

  private afterClip(skipGap = false) {
    const clip = this.clips[this.pos];
    if (!clip || !this.state.playing) return;
    const token = this.token;
    const go = () => {
      if (token !== this.token) return;
      this.gapStart = 0;
      if (this.pos + 1 < this.clips.length) void this.start(this.pos + 1);
      else this.stop();
    };
    if (skipGap || clip.gap <= 0 || this.pos + 1 >= this.clips.length) return go();
    this.gapStart = performance.now();
    this.timer = setTimeout(go, clip.gap * 1000);
    const step = () => {
      if (this.gapStart && token === this.token) {
        this.tick();
        setTimeout(step, 200);
      }
    };
    step();
  }

  playFrom(id: string | null, offset = 0) {
    audio.stop();
    const index = id ? this.clips.findIndex((c) => c.id === id) : 0;
    void this.start(index < 0 ? 0 : index, offset);
  }

  /** First playable clip at or after `line`. */
  playFromLine(line: number) {
    const index = this.clips.findIndex((c) => c.line >= line);
    if (index >= 0) this.playFrom(this.clips[index].id);
  }

  pause() {
    if (!this.state.playing) return;
    this.token++;
    if (this.gapStart) {
      // Paused during a pause line: resume with the next clip.
      this.clearGap();
      if (this.pos + 1 < this.clips.length) this.pos += 1;
      this.dropSource();
    }
    this.el.pause();
    this.set({ playing: false });
  }

  resume() {
    if (!this.state.active) return this.playFrom(null);
    audio.stop();
    const clip = this.clips[this.pos];
    if (!clip) return this.stop();
    if (this.el.src && this.el.currentTime > 0 && this.el.currentTime < clip.duration) {
      this.token++;
      this.set({ playing: true });
      void this.el.play().catch(() => this.set({ playing: false }));
    } else void this.start(this.pos);
  }

  toggle() {
    if (this.state.playing) this.pause();
    else this.resume();
  }

  stop() {
    this.token++;
    this.clearGap();
    this.el.pause();
    this.dropSource();
    this.pos = -1;
    this.set({ active: false, playing: false });
  }

  step(delta: number) {
    if (!this.clips.length) return;
    const base = this.pos < 0 ? (delta > 0 ? -1 : 1) : this.pos;
    const index = Math.min(this.clips.length - 1, Math.max(0, base + delta));
    if (this.state.playing || !this.state.active) void this.start(index);
    else {
      this.token++;
      this.clearGap();
      this.dropSource();
      this.pos = index;
      this.set({});
    }
  }

  seek(seconds: number) {
    if (!this.clips.length) return;
    let index = this.offsets.findIndex((start, i) => seconds < start + this.clips[i].duration + this.clips[i].gap);
    if (index < 0) index = this.clips.length - 1;
    audio.stop();
    void this.start(index, Math.max(0, seconds - this.offsets[index]));
  }
}

export const playlist = new Playlist();

export const usePlayState = () => useSyncExternalStore(playlist.subscribe, () => playlist.state);
export const usePlayTime = () => useSyncExternalStore(playlist.subscribeTime, () => playlist.time);
