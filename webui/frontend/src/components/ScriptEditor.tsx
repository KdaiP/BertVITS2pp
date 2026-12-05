import { useEffect, useImperativeHandle, useRef, type Ref } from "react";
import { EditorState, Prec, StateEffect, StateField, type Extension } from "@codemirror/state";
import { Decoration, EditorView, keymap, lineNumbers, highlightActiveLine, highlightActiveLineGutter, drawSelection, placeholder as cmPlaceholder, type DecorationSet } from "@codemirror/view";
import { defaultKeymap, history, historyKeymap, isolateHistory, redo, undo } from "@codemirror/commands";
import { HighlightStyle, StreamLanguage, syntaxHighlighting } from "@codemirror/language";
import { forceLinting, linter, lintGutter, type Diagnostic } from "@codemirror/lint";
import { tags } from "@lezer/highlight";
import { parseScript, type ScriptError } from "../lib/script";

type State = { head: boolean; pause: boolean; directive: boolean; roleDone: boolean };

/* Highlighting for `[role k=v] text`, `[pause 1.5]`, `@pause 0.4`, and `#` comments (incl. fullwidth brackets). */
const scriptLanguage = StreamLanguage.define<State>({
  startState: () => ({ head: false, pause: false, directive: false, roleDone: false }),
  token(stream, state) {
    if (stream.sol()) {
      Object.assign(state, { head: false, pause: false, directive: false, roleDone: false });
      if (stream.match(/^\s*(#|\/\/).*/)) return "comment";
      if (stream.match(/^\s*[@＠]\S+/)) {
        state.directive = true;
        return "keyword";
      }
      if (stream.match(/^\s*[[【［]\s*(pause|停顿)(?=[\s\]】］])/i)) {
        state.head = state.pause = true;
        return "atom";
      }
      if (stream.match(/^\s*[[【［]/)) {
        state.head = true;
        return "bracket";
      }
    }
    if (state.directive) {
      if (stream.match(/^\s*#.*/)) return "comment";
      if (stream.match(/^\s*[\d.]+s?/)) return "number";
      stream.next();
      return null;
    }
    if (state.head) {
      if (stream.match(/^[\]】］]/)) {
        state.head = false;
        return state.pause ? "atom" : "bracket";
      }
      if (stream.eatSpace()) return null;
      if (stream.match(/^[^\s=＝\]】］]+[=＝][^\s\]】］]*/)) return "propertyName";
      if (state.pause && stream.match(/^[^\s\]】］]+/)) return "number";
      if (stream.match(/^[^\s\]】］]+/)) return "variableName";
      stream.next();
      return null;
    }
    stream.skipToEnd();
    return "content";
  },
  tokenTable: { content: tags.content },
});

const highlight = HighlightStyle.define([
  { tag: tags.comment, color: "var(--faint)", fontStyle: "italic" },
  { tag: tags.keyword, color: "#b44fc0", fontWeight: "600" },
  { tag: tags.atom, color: "#c27c0e", fontWeight: "600" },
  { tag: tags.number, color: "#c27c0e" },
  { tag: tags.bracket, color: "var(--faint)" },
  { tag: tags.variableName, color: "var(--accent)", fontWeight: "600" },
  { tag: tags.propertyName, color: "#1d9a87" },
]);

/* Line highlight for the clip that is currently playing. */
const setPlaying = StateEffect.define<number | null>();
const playingLine = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  update(deco, tr) {
    deco = deco.map(tr.changes);
    for (const e of tr.effects) {
      if (!e.is(setPlaying)) continue;
      if (e.value === null || e.value < 1 || e.value > tr.state.doc.lines) deco = Decoration.none;
      else deco = Decoration.set([Decoration.line({ class: "cm-playing-line" }).range(tr.state.doc.line(e.value).from)]);
    }
    return deco;
  },
  provide: (f) => EditorView.decorations.from(f),
});

/** Line edits from outside the editor (the line list) go through CodeMirror, so they share its undo history.
 * `expected` guards against the line having changed since the caller read it; edits then return false. */
export type LineOp = { line: number; expected: string; lines: string[] };
export type EditorHandle = {
  goto: (line: number, focus?: boolean) => void;
  lineText: (line: number) => string | null;
  replaceLine: (line: number, expected: string, text: string) => boolean;
  /** Insert a line after `line` (0 = at the top) and put the cursor on it. */
  insertAfter: (line: number, text: string) => boolean;
  deleteLine: (line: number, expected: string) => boolean;
  /** Move `line` so it sits right before line `before` (`lines + 1` = the end), as one undo step.
   * Returns the line's new number, or null when the line changed since it was read. */
  moveLine: (line: number, expected: string, before: number) => number | null;
  /** Swap each listed line (which must still read `expected`) for `lines` (none = delete it), as one undo step.
   * Lines must be distinct; returns false when any of them changed. */
  applyLines: (ops: LineOp[]) => boolean;
  undo: () => void;
  redo: () => void;
};

export function ScriptEditor({ value, onChange, isBound, bindingKey, placeholder, messages, onCursorLine, playing, onRunLine, onPlayFrom, handle }: {
  value: string; onChange: (v: string) => void; isBound: (role: string) => boolean; bindingKey: string; placeholder?: string;
  messages: { unbound: (role: string) => string; error: (e: ScriptError) => string };
  /** Called with the 1-based line of the cursor whenever it moves. */
  onCursorLine?: (line: number) => void;
  /** 1-based line currently playing, highlighted (and scrolled to while the editor is not focused). */
  playing?: number | null;
  /** Mod-Enter: preview the cursor line. Mod-Shift-Enter: play continuously from it. */
  onRunLine?: (line: number) => void; onPlayFrom?: (line: number) => void;
  handle?: Ref<EditorHandle>;
}) {
  const box = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  const latest = useRef({ onChange, isBound, messages, onCursorLine, onRunLine, onPlayFrom });
  latest.current = { onChange, isBound, messages, onCursorLine, onRunLine, onPlayFrom };

  useImperativeHandle(handle, () => ({
    goto(line, focus = true) {
      const v = view.current;
      if (!v) return;
      const target = v.state.doc.line(Math.min(Math.max(1, line), v.state.doc.lines));
      v.dispatch({ selection: { anchor: target.to }, effects: EditorView.scrollIntoView(target.from, { y: "center" }) });
      if (focus) v.focus();
    },
    lineText(line) {
      const v = view.current;
      if (!v || line < 1 || line > v.state.doc.lines) return null;
      return v.state.doc.line(line).text;
    },
    replaceLine(line, expected, text) {
      const v = view.current;
      if (!v || line < 1 || line > v.state.doc.lines) return false;
      const target = v.state.doc.line(line);
      if (target.text !== expected) return false;
      v.dispatch({ changes: { from: target.from, to: target.to, insert: text }, annotations: isolateHistory.of("full"), userEvent: "input.list" });
      return true;
    },
    insertAfter(line, text) {
      const v = view.current;
      if (!v || line < 0 || line > v.state.doc.lines) return false;
      const doc = v.state.doc;
      // Adding to an empty document fills its only line instead of leaving a blank one behind.
      const empty = line === 0 ? doc.lines === 1 && !doc.line(1).text : false;
      const at = line === 0 ? 0 : doc.line(line).to;
      const insert = line === 0 ? (empty ? text : `${text}\n`) : `\n${text}`;
      const anchor = line === 0 ? text.length : at + insert.length;
      v.dispatch({
        changes: { from: at, insert }, selection: { anchor }, annotations: isolateHistory.of("full"), userEvent: "input.list",
        effects: EditorView.scrollIntoView(anchor, { y: "nearest" }),
      });
      return true;
    },
    deleteLine(line, expected) {
      const v = view.current;
      if (!v || line < 1 || line > v.state.doc.lines) return false;
      const doc = v.state.doc;
      const target = doc.line(line);
      if (target.text !== expected) return false;
      const from = line < doc.lines ? target.from : Math.max(0, target.from - 1);
      const to = line < doc.lines ? doc.line(line + 1).from : target.to;
      v.dispatch({ changes: { from, to }, annotations: isolateHistory.of("full"), userEvent: "delete.list" });
      return true;
    },
    moveLine(line, expected, before) {
      const v = view.current;
      if (!v) return null;
      const doc = v.state.doc;
      if (line < 1 || line > doc.lines || before < 1 || before > doc.lines + 1) return null;
      const src = doc.line(line);
      if (src.text !== expected) return null;
      if (before === line || before === line + 1) return line;
      // Both changes are in the original document's coordinates and never overlap (the no-op cases are above).
      const cut = line < doc.lines ? { from: src.from, to: doc.line(line + 1).from } : { from: src.from - 1, to: src.to };
      const paste = before <= doc.lines ? { from: doc.line(before).from, insert: `${src.text}\n` } : { from: doc.length, insert: `\n${src.text}` };
      const moved = before > line ? before - 1 : before;
      v.dispatch({ changes: [cut, paste], annotations: isolateHistory.of("full"), userEvent: "move.line.list" });
      const at = v.state.doc.line(moved);
      v.dispatch({ selection: { anchor: at.to }, effects: EditorView.scrollIntoView(at.from, { y: "nearest" }) });
      return moved;
    },
    applyLines(ops) {
      const v = view.current;
      if (!v || !ops.length) return false;
      const doc = v.state.doc;
      if (new Set(ops.map((o) => o.line)).size !== ops.length) return false;
      if (ops.some((o) => o.line < 1 || o.line > doc.lines || doc.line(o.line).text !== o.expected)) return false;
      const removed = ops.filter((o) => !o.lines.length).length;
      const changes = ops.map((o) => {
        const l = doc.line(o.line);
        if (o.lines.length) return { from: l.from, to: l.to, insert: o.lines.join("\n") };
        // Deleting every line leaves an empty document.
        if (removed === doc.lines) return { from: l.from, to: l.to };
        return o.line < doc.lines ? { from: l.from, to: doc.line(o.line + 1).from } : { from: l.from - 1, to: l.to };
      });
      v.dispatch({ changes, annotations: isolateHistory.of("full"), userEvent: "input.list" });
      return true;
    },
    undo() {
      if (view.current) undo(view.current);
    },
    redo() {
      if (view.current) redo(view.current);
    },
  }), []);

  useEffect(() => {
    // Local parsing: lint is instant and costs no request per keystroke.
    const lint = linter(
      (v) => {
        const doc = v.state.doc;
        const result = parseScript(doc.toString());
        const out: Diagnostic[] = result.errors.map((e) => {
          const line = doc.line(e.line);
          return { from: line.from, to: Math.max(line.from + 1, line.to), severity: "error", message: latest.current.messages.error(e) };
        });
        for (const item of result.items) {
          if (item.kind !== "speech" || latest.current.isBound(item.role)) continue;
          const line = doc.line(item.line);
          const at = line.text.indexOf(item.role.split(" ")[0]);
          const from = line.from + Math.max(0, at);
          out.push({ from, to: Math.min(line.to, from + item.role.length), severity: "warning", message: latest.current.messages.unbound(item.role) });
        }
        return out;
      },
      { delay: 200 },
    );
    const cursorLine = (s: EditorState) => s.doc.lineAt(s.selection.main.head).number;
    const shortcuts: Extension = Prec.highest(
      keymap.of([
        { key: "Mod-Enter", run: (v) => (latest.current.onRunLine?.(cursorLine(v.state)), true) },
        { key: "Mod-Shift-Enter", run: (v) => (latest.current.onPlayFrom?.(cursorLine(v.state)), true) },
      ]),
    );
    let lastLine = -1;
    const state = EditorState.create({
      doc: value,
      extensions: [
        lineNumbers(), highlightActiveLine(), highlightActiveLineGutter(), drawSelection(), history(), lintGutter(), lint, playingLine,
        shortcuts, keymap.of([...defaultKeymap, ...historyKeymap]), scriptLanguage, syntaxHighlighting(highlight), EditorView.lineWrapping,
        cmPlaceholder(placeholder || ""),
        EditorView.updateListener.of((u) => {
          if (u.docChanged) latest.current.onChange(u.state.doc.toString());
          if (u.docChanged || u.selectionSet) {
            const line = cursorLine(u.state);
            if (line !== lastLine) {
              lastLine = line;
              latest.current.onCursorLine?.(line);
            }
          }
        }),
        EditorView.theme({ "&": { height: "100%" }, ".cm-scroller": { overflow: "auto" } }),
      ],
    });
    view.current = new EditorView({ state, parent: box.current! });
    return () => view.current?.destroy();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Sync external replacements (project switch / import) without clobbering local typing.
  useEffect(() => {
    const v = view.current;
    if (v && v.state.doc.toString() !== value) {
      v.dispatch({ changes: { from: 0, to: v.state.doc.length, insert: value } });
    }
  }, [value]);

  /** Re-lint when role bindings or the UI language change. */
  useEffect(() => {
    if (view.current) forceLinting(view.current);
  }, [bindingKey]);

  useEffect(() => {
    const v = view.current;
    if (!v) return;
    const line = playing ?? null;
    const effects: StateEffect<unknown>[] = [setPlaying.of(line)];
    if (line !== null && !v.hasFocus && line <= v.state.doc.lines) effects.push(EditorView.scrollIntoView(v.state.doc.line(line).from, { y: "nearest" }));
    v.dispatch({ effects });
  }, [playing]);

  return <div ref={box} className="cm-wrap" style={{ height: "100%" }} />;
}
