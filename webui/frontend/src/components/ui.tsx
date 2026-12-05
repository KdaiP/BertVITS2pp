import { Children, createContext, isValidElement, useCallback, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { CircleHelp, Copy, X } from "lucide-react";
import { useT } from "../lib/i18n";
import { ApiError, copyText } from "../lib/api";

/* ---------------- toasts ---------------- */
type Toast = { id: number; text: string; kind: "info" | "error" | "ok" };
const ToastCtx = createContext<(text: string, kind?: Toast["kind"]) => void>(() => undefined);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([]);
  const push = useCallback((text: string, kind: Toast["kind"] = "info") => {
    const id = Date.now() + Math.random();
    setItems((xs) => [...xs.slice(-4), { id, text, kind }]);
    setTimeout(() => setItems((xs) => xs.filter((x) => x.id !== id)), kind === "error" ? 7000 : 3500);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="toasts">
        {items.map((x) => (
          <div key={x.id} className={`toast ${x.kind}`}>{x.text}</div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}
export const useToast = () => useContext(ToastCtx);

/** Wrap an async action: shows errors as toasts and tracks a busy flag. */
export function useAction() {
  const toast = useToast();
  const [busy, setBusy] = useState(false);
  const run = useCallback(
    async <T,>(fn: () => Promise<T>, okText?: string): Promise<T | undefined> => {
      setBusy(true);
      try {
        const result = await fn();
        if (okText) toast(okText, "ok");
        return result;
      } catch (e) {
        if (!(e instanceof DOMException && e.name === "AbortError")) toast(errorText(e), "error");
        return undefined;
      } finally {
        setBusy(false);
      }
    },
    [toast],
  );
  return { busy, run };
}

export function errorText(e: unknown): string {
  if (e instanceof ApiError) return e.message;
  if (e instanceof Error) return e.message;
  return String(e);
}

/* ---------------- modal + confirm ---------------- */
/** Open modals, innermost last: Escape only closes the topmost one (e.g. a picker opened from a dialog). */
const modalStack: object[] = [];

export function Modal({ title, children, footer, onClose, wide }: { title: ReactNode; children: ReactNode; footer?: ReactNode; onClose: () => void; wide?: boolean }) {
  const [self] = useState(() => ({}));
  useEffect(() => {
    modalStack.push(self);
    return () => {
      modalStack.splice(modalStack.indexOf(self), 1);
    };
  }, [self]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === "Escape" && modalStack[modalStack.length - 1] === self && onClose();
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onClose, self]);
  // Portaled to <body>: a modal opened from inside a <label> (e.g. a Field) would otherwise be a DOM descendant of it,
  // and the browser forwards clicks on plain elements inside a label to the label's control (opening a <select>).
  return createPortal(
    <div className="modal-back" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={`modal ${wide ? "wide" : ""}`} role="dialog">
        <div className="modal-head">
          <span className="grow">{title}</span>
          <button className="btn ghost icon sm" onClick={onClose} aria-label="close"><X size={15} /></button>
        </div>
        <div className="modal-body">{children}</div>
        {footer && <div className="modal-foot">{footer}</div>}
      </div>
    </div>,
    document.body,
  );
}

type ConfirmOpts = { title: string; body?: ReactNode; ok?: string; danger?: boolean };
type PromptOpts = { title: string; value?: string; placeholder?: string; ok?: string };
type DialogApi = { confirm: (o: ConfirmOpts) => Promise<boolean>; prompt: (o: PromptOpts) => Promise<string | null> };
const DialogCtx = createContext<DialogApi>(null as unknown as DialogApi);

export function DialogProvider({ children }: { children: ReactNode }) {
  const t = useT();
  const [state, setState] = useState<null | { kind: "confirm" | "prompt"; opts: any; resolve: (v: any) => void }>(null);
  const [text, setText] = useState("");
  const confirm = useCallback((opts: ConfirmOpts) => new Promise<boolean>((resolve) => setState({ kind: "confirm", opts, resolve })), []);
  const prompt = useCallback(
    (opts: PromptOpts) =>
      new Promise<string | null>((resolve) => {
        setText(opts.value || "");
        setState({ kind: "prompt", opts, resolve });
      }),
    [],
  );
  const close = (value: any) => {
    state?.resolve(value);
    setState(null);
  };
  return (
    <DialogCtx.Provider value={{ confirm, prompt }}>
      {children}
      {state && (
        <Modal
          title={state.opts.title}
          onClose={() => close(state.kind === "confirm" ? false : null)}
          footer={
            <>
              <button className="btn" onClick={() => close(state.kind === "confirm" ? false : null)}>{t("cancel")}</button>
              <button
                className={`btn ${state.opts.danger ? "danger solid" : "primary"}`}
                autoFocus={state.kind === "confirm"}
                disabled={state.kind === "prompt" && !text.trim()}
                onClick={() => close(state.kind === "confirm" ? true : text.trim())}
              >
                {state.opts.ok || t("ok")}
              </button>
            </>
          }
        >
          {state.kind === "confirm" ? (
            <div className="muted" style={{ paddingBottom: 6 }}>{state.opts.body}</div>
          ) : (
            <input
              className="input"
              autoFocus
              value={text}
              placeholder={state.opts.placeholder}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && text.trim() && close(text.trim())}
            />
          )}
        </Modal>
      )}
    </DialogCtx.Provider>
  );
}
export const useDialog = () => useContext(DialogCtx);

/* ---------------- form controls ---------------- */
/** Elements a <label> may safely wrap: clicking the label text focuses them. */
const LABEL_TARGETS = new Set<unknown>(["input", "select", "textarea"]);

export function Field({ label, value, children, title }: { label: ReactNode; value?: ReactNode; children: ReactNode; title?: string }) {
  // A <label> forwards clicks and :hover to its first control. Around a group of buttons (GPU picker, Seg, button
  // rows) that means hovering any of them highlights the first and clicking the gaps toggles it, so only a single
  // text/number input gets a real <label>.
  const first = Children.toArray(children).find(isValidElement);
  const Tag = first && (LABEL_TARGETS.has(first.type) || first.type === NumberInput) ? "label" : "div";
  return (
    <Tag className="field" title={title}>
      <span className="label">
        {label}
        {value !== undefined && <span className="value">{value}</span>}
      </span>
      {children}
    </Tag>
  );
}

export function Slider({ label, value, min, max, step, onChange, digits = 2, title }: { label: ReactNode; value: number; min: number; max: number; step: number; onChange: (v: number) => void; digits?: number; title?: string }) {
  return (
    <Field label={label} value={value.toFixed(digits)} title={title}>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(parseFloat(e.target.value))} onDoubleClick={() => undefined} />
    </Field>
  );
}

export function Switch({ checked, onChange, label, disabled }: { checked: boolean; onChange: (v: boolean) => void; label?: ReactNode; disabled?: boolean }) {
  return (
    <label className="check" style={{ opacity: disabled ? 0.5 : 1 }}>
      <span className="switch">
        <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
        <span />
      </span>
      {label}
    </label>
  );
}

export function Seg<T extends string>({ value, options, onChange }: { value: T; options: { value: T; label: ReactNode }[]; onChange: (v: T) => void }) {
  return (
    <div className="seg">
      {options.map((o) => (
        <button key={o.value} type="button" className={o.value === value ? "active" : ""} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

export function NumberInput({ value, onChange, step, min, max, placeholder, className = "input", disabled, autoWidth }: { value: number | null | undefined; onChange: (v: number | null) => void; step?: number; min?: number; max?: number; placeholder?: string; className?: string; disabled?: boolean; autoWidth?: boolean }) {
  const show = (v: number | null | undefined) => (v === null || v === undefined ? "" : String(v));
  const [text, setText] = useState(show(value));
  const last = useRef(value);
  const box = useRef<HTMLInputElement>(null);
  useEffect(() => {
    // While the field is focused the typed text wins: a parent that maps an empty field to a default
    // (`v ?? 8`) would otherwise refill it the moment it is cleared. Resynced on blur.
    if (value !== last.current && document.activeElement !== box.current) {
      last.current = value;
      setText(show(value));
    }
  }, [value]);
  return (
    <input
      ref={box}
      className={className}
      type="number"
      value={text}
      step={step ?? "any"}
      min={min}
      max={max}
      placeholder={placeholder}
      disabled={disabled}
      style={autoWidth ? { width: `calc(${Math.max(text.length, 1) + 0.5}ch + 14px)` } : undefined}
      onChange={(e) => {
        setText(e.target.value);
        const v = e.target.value === "" ? null : Number(e.target.value);
        if (v === null || isFinite(v)) {
          last.current = v;
          onChange(v);
        }
      }}
      onBlur={() => {
        if (value !== last.current || text !== show(value)) {
          last.current = value;
          setText(show(value));
        }
      }}
    />
  );
}

export function Progress({ value, total, tone, indeterminate }: { value?: number; total?: number | null; tone?: string; indeterminate?: boolean }) {
  const width = total ? Math.min(100, ((value || 0) / total) * 100) : 0;
  return (
    <div className={`bar ${tone || ""} ${indeterminate || !total ? "indeterminate" : ""}`}>
      <i style={{ width: `${width}%` }} />
    </div>
  );
}

/** A "?" button that opens a small help popover (click to toggle; outside click, Esc, scroll or resize closes it). */
export function HelpButton({ title, children }: { title?: string; children: ReactNode }) {
  const btn = useRef<HTMLButtonElement>(null);
  const [pos, setPos] = useState<{ top: number; right: number } | null>(null);
  useEffect(() => {
    if (!pos) return;
    const close = () => setPos(null);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && close();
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
  }, [pos]);
  const toggle = () => {
    if (pos || !btn.current) return setPos(null);
    const r = btn.current.getBoundingClientRect();
    setPos({ top: r.bottom + 6, right: Math.max(8, window.innerWidth - r.right) });
  };
  return (
    <>
      <button
        ref={btn} className={`btn ghost icon sm ${pos ? "on" : ""}`} title={title} aria-label={title} aria-expanded={!!pos}
        onPointerDown={(e) => e.stopPropagation()} onClick={toggle}
      >
        <CircleHelp size={14} />
      </button>
      {pos &&
        createPortal(
          <div className="menu help-pop small" role="dialog" aria-label={title} style={pos} onPointerDown={(e) => e.stopPropagation()}>
            {children}
          </div>,
          document.body,
        )}
    </>
  );
}

export function Empty({ icon, children }: { icon?: ReactNode; children?: ReactNode }) {
  return (
    <div className="empty">
      {icon}
      {children}
    </div>
  );
}

/* ---------------- right-click: copy a model's path ---------------- */
/**
 * Right-click menu offering "copy model path". `onContextMenu(e, path)` opens it (a falsy path keeps the
 * browser's own menu); render `menu` anywhere in the component.
 */
export function useCopyPathMenu() {
  const [at, setAt] = useState<{ x: number; y: number; path: string } | null>(null);
  const onContextMenu = useCallback((e: React.MouseEvent, path: string | null | undefined) => {
    if (!path) return;
    e.preventDefault();
    e.stopPropagation();
    setAt({ x: e.clientX, y: e.clientY, path });
  }, []);
  const close = useCallback(() => setAt(null), []);
  const menu = at ? <CopyPathMenu at={at} onClose={close} /> : null;
  return { onContextMenu, menu };
}

function CopyPathMenu({ at, onClose }: { at: { x: number; y: number; path: string }; onClose: () => void }) {
  const t = useT();
  const toast = useToast();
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
  const copy = async () => {
    onClose();
    await copyText(at.path);
    toast(t("path_copied"), "ok");
  };
  return createPortal(
    <div
      ref={box}
      className="menu"
      role="menu"
      style={{ ...pos, minWidth: 140 }}
      onPointerDown={(e) => e.stopPropagation()}
      onMouseDown={(e) => e.preventDefault() /* keep focus (e.g. an open model list) where it was */}
      onContextMenu={(e) => e.preventDefault()}
    >
      <button role="menuitem" className="menu-item row" style={{ gap: 6 }} onClick={copy}>
        <Copy size={13} /> {t("copy_model_path")}
      </button>
    </div>,
    document.body,
  );
}
