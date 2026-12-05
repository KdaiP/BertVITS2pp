import { useState } from "react";
import { Bot, Copy, FileText } from "lucide-react";
import { copyText } from "../../lib/api";
import { useI18n } from "../../lib/i18n";
import { Seg, useToast } from "../../components/ui";

// Keep in sync with what import/preprocess/training accept (webui/projects.py, wrappers/preprocessor.py, wrappers/_internal/data.py).
const EXAMPLE = [
  `{"audio_path": "/data/tts/xiaoming/0001.wav", "text": "今天天气真不错，我们出去走走吧。", "language": "chinese", "speaker_id": 0}`,
  `{"audio_path": "/data/tts/xiaoming/0002.wav", "text": "这件事，我考虑一下再告诉你。", "language": "chinese", "speaker_id": 0}`,
  `{"audio_path": "/data/tts/emma/0001.flac", "text": "Nice to meet you, I'm Emma.", "language": "english", "speaker_id": 1}`,
  `{"audio_path": "clips/sakura_0001.wav", "text": "おはようございます、今日もよろしくね。", "language": "japanese", "speaker_id": 2}`,
  `{"audio_path": "clips/minji_0001.wav", "text": "안녕하세요, 만나서 반갑습니다.", "language": "korean", "speaker_id": 3}`,
].join("\n");

const PROMPT_ZH = `请帮我把语音数据集整理成以下 jsonl 格式的 filelist：

## 输出格式
- 输出一个 UTF-8 编码的 .jsonl 文件：每行一个 JSON 对象，不要外层数组，不要注释，不要空行。
- 每行必须包含且只需要以下 4 个字段：
  - "audio_path"：音频文件路径（字符串）。优先使用绝对路径；如果用相对路径，则相对于 .jsonl 文件所在目录。
  - "text"：该音频的逐字转写文本（字符串），保留标点，必须与音频内容完全一致，不要概括、翻译或润色。
  - "language"：只能是 "chinese"、"english"、"japanese"、"korean" 之一（全小写）。
  - "speaker_id"：说话人编号（整数，不是字符串），从 0 开始连续编号；同一个人在所有行中必须使用同一个 ID。
- 示例：
${EXAMPLE}

## 数据要求
1. 每条音频只包含一个说话人、一种语言。
2. 音频格式可以是 wav / flac / mp3 / ogg / m4a 等常见格式，文件必须真实存在于 audio_path 指向的位置。

## 完成后请汇报
- 输出文件路径、总行数、总时长；
- 每个 speaker_id 对应的说话人名称、条数和时长；
- 各语言的条数；
- 被跳过的文件及原因（找不到音频、无法转写、时长不合适等）。`;

const PROMPT_EN = `Please convert my speech dataset into a filelist in the following JSONL format:

## Output format
- One UTF-8 .jsonl file: one JSON object per line, no surrounding array, no comments, no blank lines.
- Each line has exactly these 4 fields:
  - "audio_path": path to the audio file (string). Prefer absolute paths; relative paths are resolved against the folder of the .jsonl file.
  - "text": verbatim transcript of that clip (string), with punctuation. It must match the audio exactly: do not summarize, translate or polish.
  - "language": one of "chinese", "english", "japanese", "korean" (lowercase).
  - "speaker_id": speaker number (integer, not string), starting at 0 and contiguous; the same person must use the same ID on every line.
- Example:
${EXAMPLE}

## Data requirements
1. Each clip contains one speaker and one language.
2. Common formats are fine (wav / flac / mp3 / ogg / m4a …); every audio_path must point to an existing file.

## When done, report
- Output file path, total lines and total duration;
- For each speaker_id: speaker name, line count and duration;
- Line count per language;
- Skipped files and why (missing audio, untranscribable, bad duration …).`;

type Tab = "example" | "prompt";

export default function FilelistHelp() {
  const { t, lang } = useI18n();
  const toast = useToast();
  const [tab, setTab] = useState<Tab>("example");
  const body = tab === "example" ? EXAMPLE : lang === "zh" ? PROMPT_ZH : PROMPT_EN;
  return (
    <div className="card stack copy-card" style={{ gap: 8 }}>
      <div className="card-title" style={{ margin: 0 }}>{t("filelist_help_title")}</div>
      <div className="row">
        <Seg<Tab> value={tab} onChange={setTab} options={[
          { value: "example", label: <><FileText size={12} /> {t("filelist_example")}</> },
          { value: "prompt", label: <><Bot size={12} /> {t("ai_prompt")}</> },
        ]} />
        <span className="grow" />
        <button className="btn sm" onClick={() => copyText(body).then(() => toast(t("copied"), "ok"))}><Copy size={13} /> {t("copy")}</button>
      </div>
      <pre style={{ maxHeight: 320, whiteSpace: tab === "prompt" ? "pre-wrap" : "pre" }}>{body}</pre>
    </div>
  );
}
