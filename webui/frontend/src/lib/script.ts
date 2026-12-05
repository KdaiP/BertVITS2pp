/* Audiobook script parser — a line-for-line mirror of `parse_script` in webui/dialogue.py.
 * Parsing in the browser gives instant highlighting, lint and line list; the server stays authoritative for
 * cache keys and rendering. Keep both in sync. */

export type SpeechItem = { kind: "speech"; line: number; role: string; text: string; params: Record<string, number | string> };
export type PauseItem = { kind: "pause"; line: number; seconds: number };
export type Item = SpeechItem | PauseItem;
/** `message` is the server's English text; `code`/`vars` drive the localized message. */
export type ScriptError = { line: number; code: string; vars?: Record<string, string>; message: string };
export type Parsed = { items: Item[]; errors: ScriptError[]; roles: string[]; global_pause: number | null };

const LANG: Record<string, string> = {
  zh: "chinese", cn: "chinese", chinese: "chinese", 中文: "chinese", en: "english", english: "english", 英文: "english",
  ja: "japanese", jp: "japanese", japanese: "japanese", 日文: "japanese", ko: "korean", kr: "korean", korean: "korean",
  韩文: "korean", auto: "auto",
};
const ALIASES: Record<string, string> = {
  noise: "noise_scale", noise_scale: "noise_scale", noise_w: "noise_scale_w", noisew: "noise_scale_w", noise_scale_w: "noise_scale_w",
  sdp: "sdp_ratio", sdp_ratio: "sdp_ratio", length: "length_scale", length_scale: "length_scale",
};
const TRANSLATE: Record<string, string> = { "【": "[", "】": "]", "［": "[", "］": "]", "　": " ", "＝": "=", "＠": "@", "＃": "#" };
const LINE = /^\[\s*([^\]]*?)\s*\]\s*([\s\S]*)$/;
const NUMBER = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const INTEGER = /^[+-]?\d+$/;
const PAUSE_WORDS = new Set(["pause", "停顿"]);

class ParseError extends Error {
  constructor(public code: string, message: string, public vars?: Record<string, string>) {
    super(message);
  }
}

const repr = (s: string) => `'${s}'`;
function num(value: string, what: string): number {
  if (!NUMBER.test(value)) throw new ParseError("invalid_number", `invalid ${what} ${repr(value)}`, { value });
  return Number(value);
}
function seconds(value: string): number {
  const n = num(value.replace(/[s秒]+$/, ""), "pause");
  if (!(n >= 0 && n <= 60)) throw new ParseError("pause_range", "pause must be between 0 and 60 seconds");
  return n;
}
function option(key: string, value: string, params: Record<string, number | string>) {
  if (key === "lang" || key === "language") {
    const lang = LANG[value.toLowerCase()];
    if (!lang) throw new ParseError("unknown_language", `unknown language ${repr(value)}`, { value });
    params.language = lang;
  } else if (key === "pause") {
    params.pause = seconds(value);
  } else if (key === "speed") {
    const speed = num(value, "speed");
    if (!(speed >= 0.25 && speed <= 4)) throw new ParseError("speed_range", "speed must be between 0.25 and 4");
    params.length_scale = 1 / speed;
  } else if (key in ALIASES) {
    const name = ALIASES[key];
    const n = num(value, name);
    if (name === "sdp_ratio" && !(n >= 0 && n <= 1)) throw new ParseError("sdp_range", "sdp_ratio must be between 0 and 1");
    if (name === "length_scale" && !(n > 0 && n <= 10)) throw new ParseError("length_range", "length_scale must be between 0 and 10");
    if ((name === "noise_scale" || name === "noise_scale_w") && !(n >= 0 && n <= 10))
      throw new ParseError("noise_range", `${name} must be between 0 and 10`, { name });
    params[name] = n;
  } else if (key === "seed") {
    if (!INTEGER.test(value)) throw new ParseError("invalid_seed", `invalid seed ${repr(value)}`, { value });
    params.seed = parseInt(value, 10);
  } else {
    throw new ParseError("unknown_option", `unknown option ${repr(key)}`, { key });
  }
}

export function parseScript(script: string): Parsed {
  const items: Item[] = [];
  const errors: ScriptError[] = [];
  const roles: string[] = [];
  let global_pause: number | null = null;
  const fail = (line: number, e: unknown) => {
    if (e instanceof ParseError) errors.push({ line, code: e.code, vars: e.vars, message: e.message });
    else throw e;
  };
  const lines = script.split(/\r\n|\r|\n/);
  for (let i = 0; i < lines.length; i++) {
    const number = i + 1;
    const original = lines[i].trim();
    const line = original.replace(/[【】［］　＝＠＃]/g, (c) => TRANSLATE[c]);
    if (!line || line.startsWith("#") || line.startsWith("//")) continue;
    if (line.startsWith("@")) {
      const body = line.slice(1).split("#", 1)[0].trim().split(/\s+/).filter(Boolean);
      if (body.length === 2 && PAUSE_WORDS.has(body[0].toLowerCase())) {
        try {
          global_pause = seconds(body[1]);
        } catch (e) {
          fail(number, e);
        }
        continue;
      }
      errors.push({ line: number, code: "unknown_directive", message: "unknown directive" });
      continue;
    }
    const match = LINE.exec(line);
    if (!match) {
      errors.push({ line: number, code: "expected_role", message: "expected [role] text" });
      continue;
    }
    const head = match[1];
    const text = original.slice(match[0].length - match[2].length);
    const tokens = head.split(/\s+/).filter(Boolean);
    if (!tokens.length) {
      errors.push({ line: number, code: "missing_role", message: "missing role" });
      continue;
    }
    if (PAUSE_WORDS.has(tokens[0].toLowerCase()) && !text) {
      try {
        if (tokens.length !== 2) throw new ParseError("expected_pause", "expected [pause seconds]");
        items.push({ kind: "pause", line: number, seconds: seconds(tokens[1]) });
      } catch (e) {
        fail(number, e);
      }
      continue;
    }
    const roleParts: string[] = [];
    const params: Record<string, number | string> = {};
    let bad: ParseError | null = null;
    for (const token of tokens) {
      if (token.includes("=")) {
        const at = token.indexOf("=");
        try {
          option(token.slice(0, at).toLowerCase(), token.slice(at + 1), params);
        } catch (e) {
          if (!(e instanceof ParseError)) throw e;
          bad = e;
        }
      } else if (Object.keys(params).length) {
        bad = new ParseError("options_order", "options must follow the role name");
      } else {
        roleParts.push(token);
      }
    }
    if (bad) {
      fail(number, bad);
      continue;
    }
    const role = roleParts.join(" ");
    if (!role) {
      errors.push({ line: number, code: "missing_role", message: "missing role" });
      continue;
    }
    if (!text.trim()) {
      errors.push({ line: number, code: "empty_text", message: "empty line text" });
      continue;
    }
    if (!roles.includes(role)) roles.push(role);
    items.push({ kind: "speech", line: number, role, text: text.trim(), params });
  }
  return { items, errors, roles, global_pause };
}

export const DEFAULT_PAUSE = 0.4;

/** Silence before the first line and after each speech item (by item index) — mirrors `_gaps` on the server. */
export function computeGaps(parsed: Parsed, rolePause: (role: string) => number | null | undefined): { lead: number; gaps: Map<number, number> } {
  const { items } = parsed;
  const globalPause = parsed.global_pause ?? DEFAULT_PAUSE;
  const speech = items.flatMap((it, i) => (it.kind === "speech" ? [i] : []));
  let lead = 0;
  if (speech.length) for (const it of items.slice(0, speech[0])) if (it.kind === "pause") lead += it.seconds;
  const gaps = new Map<number, number>();
  speech.forEach((position, n) => {
    const item = items[position] as SpeechItem;
    const following = n + 1 < speech.length ? speech[n + 1] : items.length;
    let explicit = 0;
    let any = false;
    for (let i = position + 1; i < following; i++) {
      const it = items[i];
      if (it.kind === "pause") {
        explicit += it.seconds;
        any = true;
      }
    }
    let gap: number;
    if (any) gap = explicit;
    else if (n + 1 === speech.length) gap = 0;
    else if ("pause" in item.params) gap = Number(item.params.pause);
    else {
      const r = rolePause(item.role);
      gap = r !== null && r !== undefined ? Number(r) : globalPause;
    }
    gaps.set(position, gap);
  });
  return { lead, gaps };
}

function stable(value: Record<string, unknown>): string {
  return JSON.stringify(Object.keys(value).sort().map((k) => [k, value[k]]));
}

/** Identity of each speech item: role + text + options + occurrence (the n-th identical line), like the server's
 * take_key. Used to match server status entries to lines while the script is being edited. */
export function identities(items: { kind: string; role?: string; text?: string; params?: Record<string, unknown> }[]): (string | null)[] {
  const seen = new Map<string, number>();
  return items.map((it) => {
    if (it.kind !== "speech") return null;
    const base = `${it.role}\u0001${it.text}\u0001${stable(it.params || {})}`;
    const n = seen.get(base) || 0;
    seen.set(base, n + 1);
    return `${base}\u0001${n}`;
  });
}

/** Split a `[role options] text` line into its parts (fullwidth brackets accepted); null when it is not one. */
export function splitLine(raw: string): { role: string; options: string[]; text: string } | null {
  const original = raw.trim();
  const match = LINE.exec(original.replace(/[【】［］　＝＠＃]/g, (c) => TRANSLATE[c]));
  if (!match) return null;
  const tokens = match[1].split(/\s+/).filter(Boolean);
  return {
    role: tokens.filter((t) => !t.includes("=")).join(" "),
    options: tokens.filter((t) => t.includes("=")),
    text: original.slice(match[0].length - match[2].length).trim(),
  };
}

/** The line with its role swapped from `from` to `to`, or null when it is not a valid speech line of `from`.
 * Decides the role exactly as parseScript does, and keeps the line's brackets, options, spacing and text. */
export function renameRoleInLine(raw: string, from: string, to: string): string | null {
  const original = raw.trim();
  const line = original.replace(/[【】［］　＝＠＃]/g, (c) => TRANSLATE[c]);
  if (!line || line.startsWith("#") || line.startsWith("//") || line.startsWith("@")) return null;
  const match = LINE.exec(line);
  if (!match || !match[2].trim()) return null;
  const tokens = match[1].split(/\s+/).filter(Boolean);
  if (!tokens.length) return null;
  const roleCount = tokens.findIndex((t) => t.includes("="));
  const roleTokens = roleCount < 0 ? tokens : tokens.slice(0, roleCount);
  if (roleTokens.join(" ") !== from || tokens.slice(roleTokens.length).some((t) => !t.includes("="))) return null;
  // The fullwidth translation is one character for one, so indices into `line` hold for `original` too.
  const close = line.indexOf("]");
  const options = original.slice(1, close).split(/\s+/).filter(Boolean).slice(roleTokens.length);
  const lead = raw.slice(0, raw.indexOf(original));
  const trail = raw.slice(raw.indexOf(original) + original.length);
  return `${lead}${original[0]}${[cleanRole(to), ...options].join(" ")}${original.slice(close)}${trail}`;
}

/** Role names cannot hold brackets or `=`; text stays on one line. */
export const cleanRole = (role: string) => role.replace(/[[\]【】［］=＝]/g, " ").replace(/\s+/g, " ").trim();
export const cleanText = (text: string) => text.replace(/[\r\n]+/g, " ").trim();

export function formatLine(role: string, options: string[], text: string): string {
  return `[${[cleanRole(role), ...options].join(" ")}] ${cleanText(text)}`;
}
