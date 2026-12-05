import { useState } from "react";
import { Bot, Copy, Download, FileText, TextCursorInput } from "lucide-react";
import { copyText, saveBlob } from "../lib/api";
import { useI18n } from "../lib/i18n";
import { useStore } from "../lib/store";
import { useSpeakers } from "../components/controls";
import { Seg, useDialog, useToast } from "../components/ui";

type Format = "lines" | "csv" | "jsonl";
type Tab = "example" | "prompt";

// Keep in sync with what webui/batch.py parse_rows() accepts (_FIELDS / PARAM_KEYS in webui/synth.py).
export const EXAMPLES: Record<Format, string> = {
  lines: [
    "今天天气真不错，我们出去走走吧。",
    "这件事，我考虑一下再告诉你。",
    "Nice to meet you, I'm Emma.",
  ].join("\n"),
  csv: [
    "id,text,speaker,language,length_scale",
    "001,今天天气真不错，我们出去走走吧。,0,chinese,",
    "002,这件事，我考虑一下再告诉你。,0,chinese,1.0",
    '003,"Nice to meet you, I\'m Emma.",0,english,',
  ].join("\n"),
  jsonl: [
    `{"id": "001", "text": "今天天气真不错，我们出去走走吧。", "voice": "0", "language": "chinese"}`,
    `{"id": "002", "text": "这件事，我考虑一下再告诉你。", "voice": "0", "length_scale": 1.0, "seed": 42}`,
    `{"id": "003", "text": "Nice to meet you, I'm Emma.", "voice": "0", "language": "english", "noise_scale": 0.6}`,
  ].join("\n"),
};

const EXTENSIONS: Record<Format, string> = { lines: "txt", csv: "csv", jsonl: "jsonl" };

/** Save batch input as a file the "open file" button reads back. CSV gets a BOM so Excel shows CJK text correctly. */
export function saveBatchText(text: string, format: Format, stem: string) {
  const body = format === "csv" && !text.startsWith("\ufeff") ? "\ufeff" + text : text;
  const type = format === "csv" ? "text/csv" : format === "jsonl" ? "application/jsonl" : "text/plain";
  saveBlob(new Blob([body.endsWith("\n") ? body : body + "\n"], { type: `${type};charset=utf-8` }), `${stem}.${EXTENSIONS[format]}`);
}

const FORMAT_RULES = {
  zh: {
    lines: `- 输出纯文本：每行一句（一行 = 一个输出音频文件），不要编号、不要引号、不要空行。
- 逐行模式下所有行都使用界面上选择的说话人和语言；如果需要为每行指定不同说话人或语言，请改用 CSV 或 JSONL。`,
    csv: `- 输出 UTF-8 编码的 CSV：第一行是表头，之后每行一句（一行 = 一个输出音频文件）。
- 分隔符用英文逗号；如果 text 中含有英文逗号或双引号，用双引号包住整个字段，内部双引号写成 ""。
- 不需要的可选列可以整列省略；某行不需要时该格留空，即使用界面默认值。`,
    jsonl: `- 输出 UTF-8 编码的 .jsonl：每行一个 JSON 对象（一行 = 一个输出音频文件），不要外层数组、不要注释、不要空行。
- 字符串用双引号；数值字段写成数字而不是字符串（voice 和 id 写成字符串）。
- 不需要的可选字段直接省略，即使用界面默认值。`,
  },
  en: {
    lines: `- Plain text: one utterance per line (one line = one output audio file), no numbering, no quotes, no blank lines.
- Every line uses the speaker and language selected in the UI; use CSV or JSONL if lines need different speakers or languages.`,
    csv: `- UTF-8 CSV: a header row, then one utterance per row (one row = one output audio file).
- Comma-separated; wrap a field in double quotes if it contains a comma or double quote, and escape inner quotes as "".
- Leave out optional columns you don't need; an empty cell means "use the UI default".`,
    jsonl: `- UTF-8 .jsonl: one JSON object per line (one line = one output audio file), no surrounding array, no comments, no blank lines.
- Numeric fields are numbers, not strings (voice and id are strings).
- Omit optional fields you don't need; they fall back to the UI defaults.`,
  },
};

const FIELDS = {
  zh: `## 字段（CSV 列名 / JSON 键名，全小写）
- text（必填）：要合成的文本，保留标点；不要概括、改写或翻译原文。
- id：唯一编号（如 001、002），用于输出文件名；省略时按行号自动编号。
- voice（CSV 中也可以叫 speaker）：说话人编号或名称，或 voice:预设名；省略时用界面上选择的说话人。
- language：chinese / english / japanese / korean / auto（自动识别混合语言）；省略时用界面上选择的语言。
- 可选合成参数（数字）：length_scale 语速（>1 更慢，默认 1.0）、noise_scale 情感起伏（默认 0.6）、noise_scale_w 节奏变化（默认 0.8）、sdp_ratio 0~1（默认 0.5）、sentence_pause 句间停顿秒数（默认 0.2）、clause_pause 逗号停顿秒数（默认 0.1）、seed 随机种子（整数）。`,
  en: `## Fields (CSV column / JSON key, lowercase)
- text (required): the text to speak, with punctuation; do not summarize, rewrite or translate it.
- id: unique id (e.g. 001, 002) used in output file names; defaults to the row number.
- voice (CSV may also call it speaker): speaker id or name, or voice:<preset>; defaults to the speaker selected in the UI.
- language: chinese / english / japanese / korean / auto (detect mixed languages); defaults to the UI language.
- Optional synthesis parameters (numbers): length_scale speed (>1 slower, default 1.0), noise_scale expressiveness (default 0.6), noise_scale_w rhythm variation (default 0.8), sdp_ratio 0–1 (default 0.5), sentence_pause seconds between sentences (default 0.2), clause_pause seconds at commas (default 0.1), seed (integer).`,
};

function speakerList(lang: "zh" | "en", speakers: { count: number; names: Record<string, string> } | null, presets: string[]) {
  const lines: string[] = [];
  if (speakers) {
    const named = Object.entries(speakers.names);
    if (named.length) lines.push(...named.slice(0, 200).map(([id, name]) => `- ${id}: ${name}`));
    else lines.push(lang === "zh" ? `- 说话人编号 0 ~ ${speakers.count - 1}` : `- Speaker ids 0 to ${speakers.count - 1}`);
    if (named.length > 200) lines.push(lang === "zh" ? `- ……共 ${named.length} 个` : `- … ${named.length} in total`);
  }
  lines.push(...presets.slice(0, 50).map((p) => `- voice:${p}`));
  if (!lines.length) return "";
  return (lang === "zh" ? "\n\n## 可用的说话人（voice 只能取以下值）\n" : "\n\n## Available voices (voice must be one of these)\n") + lines.join("\n");
}

function buildPrompt(lang: "zh" | "en", format: Format, voices: string) {
  const name = format === "lines" ? (lang === "zh" ? "逐行文本" : "plain lines") : format.toUpperCase();
  const fields = format === "lines" ? "" : `\n\n${FIELDS[lang]}`;
  const roles = format === "lines" ? "" : voices;
  return lang === "zh"
    ? `请把下面的内容整理成语音批量合成的输入文件，格式为 ${name}，严格遵守以下要求：

## 输出格式
${FORMAT_RULES.zh[format]}
- 按自然的句子或段落拆分，每行不要过长（建议不超过 100 字）；保持原文顺序。
- 只输出文件内容本身，不要任何解释、标题或代码块标记。${fields}${roles}

## 示例
${EXAMPLES[format]}

## 内容
`
    : `Turn the content below into an input file for batch speech synthesis, format: ${name}. Follow these rules exactly:

## Output format
${FORMAT_RULES.en[format]}
- Split at natural sentence or paragraph boundaries and keep each line reasonably short (about 200 characters at most); keep the original order.
- Output only the file content, without explanations, headings or code fences.${fields}${roles}

## Example
${EXAMPLES[format]}

## Content
`;
}

export default function BatchHelp({ format, modelId, text, onUse }: { format: Format; modelId: string; text: string; onUse: (example: string) => void }) {
  const { t, lang } = useI18n();
  const toast = useToast();
  const dialog = useDialog();
  const speakers = useSpeakers(modelId);
  const { voices } = useStore();
  const [tab, setTab] = useState<Tab>("example");
  const language = lang === "zh" ? "zh" : "en";
  const body = tab === "example" ? EXAMPLES[format] : buildPrompt(language, format, speakerList(language, speakers, voices.map((v) => v.name)));
  const use = async () => {
    if (text.trim() && !(await dialog.confirm({ title: t("batch_replace_text_q"), ok: t("batch_use_example") }))) return;
    onUse(EXAMPLES[format]);
  };
  return (
    <div className="card stack copy-card" style={{ gap: 8 }}>
      <div className="row">
        <Seg<Tab> value={tab} onChange={setTab} options={[
          { value: "example", label: <><FileText size={12} /> {t("filelist_example")}</> },
          { value: "prompt", label: <><Bot size={12} /> {t("ai_prompt")}</> },
        ]} />
        <span className="grow" />
        {tab === "example" && <button className="btn sm" onClick={() => saveBatchText(EXAMPLES[format], format, "batch_example")}><Download size={13} /> {t("batch_download_example")}</button>}
        {tab === "example" && <button className="btn sm" onClick={use}><TextCursorInput size={13} /> {t("batch_use_example")}</button>}
        <button className="btn sm" onClick={() => copyText(body).then(() => toast(t(tab === "prompt" ? "prompt_copied" : "copied"), "ok"))}><Copy size={13} /> {t("copy")}</button>
      </div>
      <pre style={{ maxHeight: 320, whiteSpace: tab === "prompt" ? "pre-wrap" : "pre" }}>{body}</pre>
    </div>
  );
}
