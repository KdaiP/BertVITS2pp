<div align="center">

![BertVITS2pp](assets/banner.jpg)

[English](README.md) | **简体中文**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/KdaiP/BertVITS2pp_pretrained)

</div>

**BertVITS2pp** 是一个支持**中、英、日、韩**四语的非自回归端到端语音合成（TTS）模型，原生支持 **44.1 kHz** 高采样率输出。本项目基于 [VITS](https://github.com/jaywalnut310/vits/tree/main) 声学主干网络改进，吸收了 [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) 的核心设计，并重新训练了统一支持中、日、英三语的 ModernBERT 基座模型，以改善韵律与音质表现。

项目提供**命令行工具（CLI）**、**Python SDK** 与 **WebUI（BertVITS2pp Studio）**，覆盖自动切分标注、特征提取、模型训练/微调与推理全流程，并提供了 AI Native 的接口以便于 Agent 调用；同时内置 **OpenAI 兼容格式的 TTS 服务**，可接入 [SillyTavern](https://github.com/sillytavern/SillyTavern)、[N.E.K.O](https://github.com/Project-N-E-K-O/N.E.K.O)、[EchoBot](https://github.com/KdaiP/EchoBot) 等第三方应用。

---

![语音合成推理界面](assets/inference.jpg)

| 有声书推理 | 音频标注 |
| :---: | :---: |
| ![有声书推理](assets/audiobook.jpg) | ![音频标注](assets/label.jpg) |
| **数据统计** | **模型训练** |
| ![数据统计](assets/train_statistics.jpg) | ![模型训练](assets/train.jpg) |

---

## 与 Bert-VITS2 的主要区别

本项目沿用了 [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) 引入 Bert 语义特征的核心思路与 [VITS2](https://arxiv.org/abs/2307.16430) 的部分改进，并结合主流 Transformer 与声码器等架构的最新进展，对 [VITS](https://github.com/jaywalnut310/vits/tree/main) 进行了全面重构和优化。另外，考虑到 Bert-VITS2 每种语言都要下载不同的 Bert 模型，我们重新训练了一个多语言 [ModernBERT](https://github.com/KdaiP/ModernBERT-CJE) 模型，以将中日英三语 embedding 对齐到同一个空间中，并且以更少的参数，指标超过 [chinese-roberta-wwm-ext](https://huggingface.co/hfl/chinese-roberta-wwm-ext)。

> **注意**：部分原版 Bert-VITS2 功能（如情感迁移、时长判别器）暂不支持。

| 模块 | Bert-VITS2 | BertVITS2pp |
| :--- | :--- | :--- |
| **支持语言** | 中 / 英 / 日 | 中 / 英 / 日 / 韩 |
| **BERT 编码器** | 中、英、日分别使用不同 BERT 模型 | 中、英、日共用同一个 ModernBERT 模型 |
| **注意力与位置编码** | 相对位置编码，Eager Attention | RoPE，SDPA Attention，QK-Norm |
| **Transformer 结构** | Post-LayerNorm，ReLU | Pre-RMSNorm，SiLU |
| **MAS 单调对齐搜索** | 基于 Numba 实现 | 基于 Numba 实现，支持跨样本并行与缓冲区复用加速 |
| **Flow 说话人注入** | 说话人向量在指定层相加 | AdaLN-Zero 每层注入 |
| **时长预测器** | 卷积与 DDSConv | 统一 Transformer |
| **波形生成器** | HiFi-GAN 风格 | DAC 风格 |
| **判别器** | MPD + MSD + WavLM | MPD + MRD（移除 WavLM 感知与对抗损失） |
| **重建损失** | 单尺度 Mel L1 损失 | 7 尺度 Mel L1 损失 |

---

## 1. 环境安装

本项目在 **Python 3.13** + **PyTorch 2.15** 环境下通过测试，其他较新版本通常也可兼容。

1. 安装 Python 依赖：

```bash
pip install -r requirements.txt
```

2. 安装 FFmpeg：由于项目依赖 `torchaudio` 与 `torchcodec`，请确保系统已安装 FFmpeg，具体配置方式请参考 [torchcodec 安装指南](https://github.com/meta-pytorch/torchcodec#installing-torchcodec)。

---

## 2. 下载预训练权重

请下载以下预训练权重并存放至对应目录：

| 模型名称 | 存放路径 | 下载链接 |
| :--- | :--- | :--- |
| **BertVITS2pp** | `pretrained/BertVITS2pp` | [🤗](https://huggingface.co/KdaiP/BertVITS2pp_pretrained) |
| **ModernBERT-CJE-large** | `pretrained/ModernBERT-CJE-large` | [🤗](https://huggingface.co/KdaiP/ModernBERT-CJE-large) |

### 使用 Hugging Face CLI 下载（推荐）

```bash
# 1. 安装或更新 huggingface_hub
pip install -U huggingface_hub

# 2. 下载 BertVITS2pp 预训练权重
hf download KdaiP/BertVITS2pp_pretrained --local-dir pretrained/BertVITS2pp

# 3. 下载 ModernBERT-CJE-large 权重
hf download KdaiP/ModernBERT-CJE-large --local-dir pretrained/ModernBERT-CJE-large
```

---

## 3. 快速使用

本节介绍网页端的启动与命令行的快速推理方法。

我们已在多个开源数据集（如**曼波、永雏塔菲、阿梓、AISHELL-3、LJSpeech、VCTK、HiFi-TTS v1** 等）上微调了模型，可在 [Hugging Face](https://huggingface.co/KdaiP/BertVITS2pp_finetuned)下载。

```bash
# 下载全部微调模型至 outputs 目录
hf download KdaiP/BertVITS2pp_finetuned --local-dir outputs

# 或仅下载单个模型（以曼波为例）
hf download KdaiP/BertVITS2pp_finetuned 曼波.pt --local-dir outputs
```

### 3.1 启动网页端

网页端支持自动切分标注、特征提取、模型训练/微调与推理全流程，并提供标注审阅、有声书推理、批量推理等功能。

将模型放在 `checkpoints/`、`pretrained/` 或 `outputs/` 目录下，网页端会自动识别（也支持在界面中直接上传模型）：

```bash
python -m wrappers webui
```

启动后在浏览器访问 `http://127.0.0.1:7860` 打开网页端（更多用法见第 9 节）。

### 3.2 命令行快速推理

```bash
python -m wrappers infer "你好，世界。" \
  --language chinese \
  --speaker-id 0 \
  --checkpoint-path outputs/曼波.pt \
  --output-path outputs/demo.wav
```

> **提示**：多语混读请将 `--language` 设为 `auto`；更多推理参数（如语种排除、参考音频克隆与音色混合）见第 6 节。

---

## 4. 数据准备与预处理

预处理阶段用于提取训练所需的 ModernBERT 特征，并整理为训练所需的格式。建议单条音频时长控制在 **0.5 秒 ~ 20 秒**之间。

### 4.1 准备标注清单

标注清单使用 JSONL 格式（例如 `filelists/labels.jsonl`），每行包含音频路径、文本、语言标识与说话人 ID：

```json
{"audio_path":"clips/example_1.wav","text":"你好，世界。","language":"chinese","speaker_id":0}
{"audio_path":"clips/example_2.flac","text":"Hello, world.","language":"english","speaker_id":1}
```

- **`language`**：支持 `chinese`、`english`、`japanese`、`korean`。
- **`speaker_id`**：整数编号，从 `0` 开始，建议连续递增。

<details>
<summary><strong>仅有原始音频、没有文本标注？点击展开「自动切分与标注流程」</strong></summary>

如果已有标注文件，可跳过此步骤。我们提供`label` 命令，支持传入单个音频文件或目录，使用语音识别模型进行打标。默认将所有音频归为说话人 `0`：

```bash
# 自动切分并标注多个说话人目录
python -m wrappers label recordings/alice recordings/bob \
  --speaker-id 0 1 \
  --output-audio-dir filelists/clips \
  --output-filelist-path filelists/labels.jsonl
```

<details>
<summary><strong>语音识别模型（Qwen3-ASR）下载说明</strong></summary>

自动标注使用 [Qwen/Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) 语音识别模型，首次使用时会自动下载至 `pretrained/Qwen3-ASR-0.6B-hf`。如网络受限，也可手动下载并放入该目录：

```bash
hf download Qwen/Qwen3-ASR-0.6B-hf --local-dir pretrained/Qwen3-ASR-0.6B-hf
```

</details>

</details>

### 4.2 提取特征与预处理

运行以下命令生成预处理后的训练清单，用`output-bert-dir`指定输出特征目录。

```bash
python -m wrappers preprocess filelists/labels.jsonl \
  --output-bert-dir filelists/bert \
  --output-filelist-path filelists/train.jsonl
```

> **多卡加速**：若有多张 GPU，可添加 `--devices 0 1` 参数启用多卡并行预处理。

---

## 5. 模型训练与微调

### 5.1 编写训练配置

创建配置文件 `filelists/train.json`。未显式声明的参数将自动继承 `TrainConfig`（定义见 `wrappers/trainer.py`）的默认值：

```json
{
  "filelist_path": "filelists/train.jsonl",
  "checkpoint_dir": "checkpoints/my_voice",
  "pretrained_model_path": "pretrained/BertVITS2pp/checkpoint.pt",
  "batch_size": 4,
  "learning_rate": 0.0002,
  "warmup_steps": 100,
  "max_steps": 30000
}
```

- **预训练底模**：我们发布的底模已在约 2,000 小时数据上训练 200 万步。未指定 `pretrained_model_path` 时默认加载 `pretrained/BertVITS2pp/checkpoint.pt` 进行微调；如需从头开始预训练，请显式设置 `"pretrained_model_path": null`。
- **步数建议**：少量数据微调建议设置 `10,000 ~ 30,000` 步；大规模数据（超过 20 小时）或从头预训练建议训练 `500,000` 步以上。

<details>
<summary><strong>可选：配置音色命名映射（speakers.json）</strong></summary>

如需为说话人 ID 绑定易读名称，可在 `train.json` 中增加 `"speaker_map_path": "speakers.json"`。支持仅命名部分 ID（例如双人模型中仅指定说话人 `0` 或 `1`）：

```json
{
  "0": "小林"
}
```

</details>

### 5.2 启动训练

```bash
# 单卡训练
python -m wrappers train --config filelists/train.json

# 单机双卡 DDP 训练
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29500 \
  -m wrappers train --config filelists/train.json

# 启动 TensorBoard 监控训练日志
tensorboard --logdir checkpoints/my_voice
```

### 5.3 导出推理权重

训练完成后，可通过 `export` 命令裁剪掉优化器状态等非推理权重，以显著减小模型体积：

```bash
python -m wrappers export checkpoints/my_voice/checkpoint_10000.pt outputs/my_voice.pt
```

> **注意**：导出后的精简推理权重仅用于合成推理，无法再用于继续训练或微调。

---

## 6. 模型推理

### 6.1 命令行推理

```bash
python -m wrappers infer "你好，世界。" \
  --language chinese \
  --speaker-id 0 \
  --checkpoint-path outputs/my_voice.pt \
  --output-path outputs/demo.wav
```

推理默认按纯中文处理；多语混读场景请显式指定 `--language auto`：

- **排除干扰语种 (`--exclude-languages`)**：在 `auto` 模式下可排除一个或多个干扰语种（支持 `zh`、`en`、`ja`、`ko` 及对应英文全名）。例如添加 `--exclude-languages ja` 可避免“春夏秋冬”等汉字词被误判为日语。
- **语种识别模型 (`lid.176.bin`)**：首次使用 `auto` 模式时，程序会自动下载 `fast-langdetect` 完整权重（125 MiB）至 `tokenizer/gpt_sovits_tokenizer/resources/fast_langdetect/lid.176.bin`。如网络受限，可[手动下载 lid.176.bin](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin) 并放入该目录；若下载失败，将自动降级为内置轻量模型（中文误判为日文的概率会略微上升）。

### 6.2 参考音频音色克隆与混合

通过 `--reference-audio` 指定参考音频即可启用音色复刻功能，同时支持传入多条参考音频进行声线融合：

```bash
# 混合两条参考音频音色（70% Alice + 30% Bob）
python -m wrappers infer "你好，世界。" \
  --reference-audio alice.wav bob.wav \
  --reference-weights 7 3 \
  --output-path outputs/mix.wav
```

---

## 7. OpenAI 兼容 TTS 服务

本项目内置兼容 [OpenAI Speech API](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create) 规范的本地 TTS 服务，便于直接接入各类支持自定义 OpenAI TTS 接口的客户端与应用。

### 7.1 启动服务

```bash
python -m wrappers serve --checkpoint-path outputs/my_voice.pt
```

<details>
<summary><strong>客户端接入配置（SillyTavern / N.E.K.O / EchoBot 等）</strong></summary>

本地服务默认免鉴权（若客户端要求填写 API Key，任填非空字符串如 `local` 即可），提供 `GET /v1/models` 与 `POST /v1/audio/speech` 接口：

| 配置项 | 填写值 / 说明 |
| :--- | :--- |
| **Base URL** | `http://127.0.0.1:8000/v1` |
| **API Key** | `local`（本地免鉴权，非空即可） |
| **Model** | `tts-1`（可通过 `--served-model-name` 自定义） |
| **Voice** | `alloy`（映射启动时 `--speaker` / `--speaker-id` 指定的默认音色，默认为 `0`），也可直接传入权重内的说话人名称（如 `"小林"`）或 ID 字符串（如 `"1"`） |

</details>

<details>
<summary><strong>启动参数与请求规范</strong></summary>

- **常用启动参数**：
  - `--host` / `--port`：指定服务监听地址与端口。
  - `--served-model-name`：设置 `/v1/models` 返回的模型名称。
  - `--speaker` / `--speaker-id`：绑定 `alloy` 对应的默认说话人（默认 `0`）。
  - `--language`：默认自动识别语种；传入如 `--language chinese` 可固定默认语种（单次请求可通过 `extra_body={"language": "english"}` 覆盖）。
  - `--exclude-languages`：设置服务级默认排除语种（如 `--exclude-languages ja ko`）；单次请求可用 `extra_body={"exclude_languages": ["ja"]}` 覆盖，传入空列表 `[]` 可在该次请求中重新启用全部语种。
- **请求体字段规范**：
  - `input`：单次最大支持 **4096** 个字符。
  - `speed`：语速倍率，范围 `0.25` ~ `4.0`，默认 `1.0`。
  - `response_format`：默认 `mp3`，同时支持 `wav`、`flac`、`opus`、`aac` 与 `pcm`（裸 PCM 格式为 **24 kHz 单声道、有符号 16 位小端采样**）。

</details>

### 7.2 OpenAI Python SDK 调用示例

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")

speech = client.audio.speech.create(
    model="tts-1",
    voice="alloy",
    input="你好，世界。",
)
Path("demo.mp3").write_bytes(speech.content)
```

---

## 8. Python SDK 端到端示例

```python
from wrappers import (
    BertVITS2ppLabeler,
    BertVITS2ppPreprocessor,
    BertVITS2ppTrainer,
    BertVITS2ppInference,
    TrainConfig,
)

# 1. 自动标注
BertVITS2ppLabeler().label(
    ["recordings/alice", "recordings/bob"],
    "filelists/clips",
    "filelists/labels.jsonl",
    speaker_id=[0, 1],
)

# 2. 特征提取
stats = BertVITS2ppPreprocessor().preprocess(
    "filelists/labels.jsonl",
    "filelists/bert",
    "filelists/train.jsonl",
)

# 3. 训练与导出
trainer = BertVITS2ppTrainer(TrainConfig(checkpoint_dir="checkpoints/my_voice"))
checkpoint = trainer.train()
weights = trainer.export(checkpoint, "outputs/my_voice.pt")

# 4. 加载权重并推理
tts = BertVITS2ppInference(weights)
audio, sample_rate = tts.synthesize(
    "春夏秋冬，welcome back！",
    speaker_id=0,
    language="auto",
    exclude_languages=["ja"],
)
```

---

## 9. 网页端（BertVITS2pp Studio）

### 9.1 启动 WebUI

```bash
# 本地启动（默认访问地址：http://127.0.0.1:7860）
python -m wrappers webui

# 自定义监听地址、工作目录与访问令牌
python -m wrappers webui --host 0.0.0.0 --port 7860 --workspace /data/studio --token <令牌>
```

### 9.2 前端开发与构建

前端源码位于 `webui/frontend`（React + Vite + TypeScript），构建产物输出至 `webui/dist` 并由 FastAPI 托管：

```bash
cd webui/frontend && npm install && npm run build
# 本地开发调试（自动代理至 7860 端口）：npm run dev
```

---

## 10. 进阶配置与硬件参考

### 10.1 自定义中文发音词典（可选）

若遇到中文多音字或专有名词读音错误，可在**预处理**与**推理**阶段通过 `--dictionary-path pronunciations.jsonl` 传入自定义发音词典进行纠正。

词典需为 UTF-8 编码的 JSONL 文件，每行一条规范化词条，每个汉字对应带数字声调的拼音（轻声用 `5` 表示）：

```json
{"word":"重庆","pinyin":["chong2","qing4"]}
```

### 10.2 显存与 Batch Size 推荐配置

下表为最大音频长度 **20 秒**时，不同单卡显存容量在各阶段的 `batch_size` 推荐值。如出现显存不足（OOM），可适当调小最大音频长度或降低 `batch_size`：

| 单卡显存 | `label` | `preprocess` | `train` |
| :--- | :---: | :---: | :---: |
| **8 GiB** | 32 | 32 | 3 |
| **12 GiB** | 64 | 32 | 6 |
| **16 GiB** | 96 | 32 | 8 |
| **24 GiB** | 144 | 32 | 16 |

---

## 免责声明与防滥用

本项目及其预训练权重仅用于学术研究、技术交流及合法合规的语音合成应用。使用本项目（包括但不限于训练、微调、音色克隆、推理及部署 API 服务）时，您必须严格遵守所在国家或地区的法律法规，并承诺**不得**将本项目用于以下行为：

- **未经授权的声音克隆**：严禁在未获得权利人明确书面授权的情况下，克隆、模仿或冒充他人（包括公众人物及普通个人）的声音，侵犯他人的声音权、肖像权、名誉权等合法权益。
- **欺诈与虚假信息**：严禁用于电信网络诈骗、身份冒充、伪造证据、制造或传播虚假新闻及谣言等违法犯罪活动。
- **违规与有害内容**：严禁用于生成包含暴力、色情、仇恨言论、骚扰、歧视或其他违反公序良俗及法律法规的音频内容。
- **规避标识义务**：在公开发布或传播由本项目生成的音频时，建议并请依法对“AI 合成内容”进行显著标识，避免对公众造成误导。

**责任界定**：本项目开发者及贡献者仅提供开源技术工具，不对任何第三方使用本项目所产生的音频内容、衍生模型或服务承担任何直接或连带的法律责任。因不当使用或滥用本项目所引发的一切法律纠纷、经济损失及后果，均由使用者自行承担。

---

## 参考与致谢

感谢以下优秀开源项目为本工作提供的技术基础与灵感：

- [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2)
- [VITS](https://github.com/jaywalnut310/vits/tree/main)
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS/tree/main)
- [ModernBERT-CJE](https://github.com/KdaiP/ModernBERT-CJE)
- [Descript Audio Codec (DAC)](https://github.com/descriptinc/descript-audio-codec)
- [Stable Audio Tools](https://github.com/Stability-AI/stable-audio-tools)
- [BigVGAN](https://github.com/NVIDIA/BigVGAN)
