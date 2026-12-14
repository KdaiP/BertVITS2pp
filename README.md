<div align="center">

![BertVITS2pp](assets/banner.jpg)

**English** | [简体中文](README.zh-CN.md)

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/KdaiP/BertVITS2pp_pretrained)

</div>

**BertVITS2pp** is a non-autoregressive, end-to-end text-to-speech (TTS) model that synthesizes **Chinese, English, Japanese, and Korean** speech at a native sample rate of **44.1 kHz**. It builds on the acoustic backbone of [VITS](https://github.com/jaywalnut310/vits/tree/main) and incorporates core ideas from [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2). To improve prosody and audio quality, we retrained a single ModernBERT encoder for Chinese, Japanese, and English.

The **command-line interface (CLI)**, **Python SDK**, and **BertVITS2pp Studio** web interface support automatic audio segmentation and labeling, feature extraction, training, fine-tuning, and inference. The project also provides interfaces for AI agents and a built-in **OpenAI-compatible TTS server** that works with clients such as [SillyTavern](https://github.com/sillytavern/SillyTavern), [N.E.K.O](https://github.com/Project-N-E-K-O/N.E.K.O), and [EchoBot](https://github.com/KdaiP/EchoBot).

---

![Speech synthesis interface](assets/inference.jpg)

| Audiobook synthesis | Audio labeling |
| :---: | :---: |
| ![Audiobook synthesis interface](assets/audiobook.jpg) | ![Audio labeling interface](assets/label.jpg) |
| **Dataset statistics** | **Model training** |
| ![Dataset statistics](assets/train_statistics.jpg) | ![Model training interface](assets/train.jpg) |

---

## How BertVITS2pp differs from Bert-VITS2

BertVITS2pp retains the BERT semantic features introduced by [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) and adopts several improvements from [VITS2](https://arxiv.org/abs/2307.16430). We reworked the [VITS](https://github.com/jaywalnut310/vits/tree/main) architecture using advances in Transformers and vocoders. Bert-VITS2 requires a separate BERT download for each language. Our multilingual [ModernBERT](https://github.com/KdaiP/ModernBERT-CJE) maps Chinese, Japanese, and English into a shared embedding space and outperforms [chinese-roberta-wwm-ext](https://huggingface.co/hfl/chinese-roberta-wwm-ext) with fewer parameters.

> Some features of the original Bert-VITS2, including emotion transfer and the duration discriminator, are currently unsupported.

| Component | Bert-VITS2 | BertVITS2pp |
| :--- | :--- | :--- |
| **Languages** | Chinese, English, Japanese | Chinese, English, Japanese, Korean |
| **BERT encoder** | Separate BERT models for Chinese, English, and Japanese | One ModernBERT model shared across all three languages |
| **Attention and positional encoding** | Relative positional encoding, eager attention | RoPE, scaled dot-product attention (SDPA), QK-Norm |
| **Transformer architecture** | Post-LayerNorm, ReLU | Pre-RMSNorm, SiLU |
| **Monotonic alignment search (MAS)** | Numba implementation | Numba with parallel processing across samples and buffer reuse |
| **Speaker conditioning in the flow** | Adds the speaker embedding at selected layers | Applies AdaLN-Zero at every layer |
| **Duration predictor** | Convolutions and DDSConv | Unified Transformer |
| **Waveform generator** | HiFi-GAN style | DAC style |
| **Discriminators** | MPD + MSD + WavLM | MPD + MRD, with the WavLM perceptual and adversarial losses removed |
| **Reconstruction loss** | Single-scale mel L1 loss | Seven-scale mel L1 loss |

---

## 1. Installation

We tested BertVITS2pp with **Python 3.13** and **PyTorch 2.15**. Other recent versions may also work.

1. Install the Python dependencies.

```bash
pip install -r requirements.txt
```

2. Install FFmpeg for `torchaudio` and `torchcodec`. Follow the platform-specific instructions in the [TorchCodec installation guide](https://github.com/meta-pytorch/torchcodec#installing-torchcodec).

---

## 2. Download pretrained weights

Place the pretrained weights in the directories listed below.

| Model | Local directory | Download |
| :--- | :--- | :--- |
| **BertVITS2pp** | `pretrained/BertVITS2pp` | [🤗](https://huggingface.co/KdaiP/BertVITS2pp_pretrained) |
| **ModernBERT-CJE-large** | `pretrained/ModernBERT-CJE-large` | [🤗](https://huggingface.co/KdaiP/ModernBERT-CJE-large) |

### Download with the Hugging Face CLI (recommended)

```bash
# 1. Install or update huggingface_hub
pip install -U huggingface_hub

# 2. Download the pretrained BertVITS2pp weights
hf download KdaiP/BertVITS2pp_pretrained --local-dir pretrained/BertVITS2pp

# 3. Download the ModernBERT-CJE-large weights
hf download KdaiP/ModernBERT-CJE-large --local-dir pretrained/ModernBERT-CJE-large
```

---

## 3. Quick start

You can synthesize speech in BertVITS2pp Studio or from the command line.

We provide models fine-tuned on several open datasets, including **曼波 (Manbo), 永雏塔菲, 阿梓, AISHELL-3, LJSpeech, VCTK, and HiFi-TTS v1**. Download the checkpoints from [Hugging Face](https://huggingface.co/KdaiP/BertVITS2pp_finetuned).

```bash
# Download all fine-tuned models to the outputs directory
hf download KdaiP/BertVITS2pp_finetuned --local-dir outputs

# Or download a single checkpoint (Manbo in this example)
hf download KdaiP/BertVITS2pp_finetuned 曼波.pt --local-dir outputs
```

### 3.1 Launch BertVITS2pp Studio

Studio supports automatic segmentation and labeling, label review, feature extraction, model training and fine-tuning, and speech synthesis. You can also synthesize entire audiobooks or process inputs in batches.

Place your model in `checkpoints/`, `pretrained/`, or `outputs/` for Studio to discover it automatically, or upload it directly in the interface. Start Studio with the following command.

```bash
python -m wrappers webui
```

Open `http://127.0.0.1:7860` in your browser. For more launch options, see [section 9](#9-bertvits2pp-studio).

### 3.2 Synthesize speech from the command line

```bash
python -m wrappers infer "你好，世界。" \
  --language chinese \
  --speaker-id 0 \
  --checkpoint-path outputs/曼波.pt \
  --output-path outputs/demo.wav
```

> For text that mixes languages, use `--language auto`. See [section 6](#6-inference) for language exclusions, voice cloning from reference audio, and voice blending.

---

## 4. Data preparation and preprocessing

Preprocessing extracts ModernBERT features and creates the manifest used for training. Aim for audio clips between **0.5 and 20 seconds** long.

### 4.1 Prepare a label manifest

Use a JSONL file such as `filelists/labels.jsonl`. Each line describes one clip and contains its audio path, transcript, language, and speaker ID.

```json
{"audio_path":"clips/example_1.wav","text":"你好，世界。","language":"chinese","speaker_id":0}
{"audio_path":"clips/example_2.flac","text":"Hello, world.","language":"english","speaker_id":1}
```

- `language` accepts `chinese`, `english`, `japanese`, or `korean`.
- `speaker_id` is an integer starting at `0`. Use consecutive IDs where possible.

<details>
<summary><strong>Starting with raw audio? Automatically segment and label your recordings</strong></summary>

If you already have a label manifest, skip this step. The `label` command accepts audio files or directories, splits recordings into clips, and transcribes them with a speech recognition model. It assigns all clips to speaker `0` by default. To label two speakers separately, pass one ID per directory.

```bash
# Segment and label recordings from two speaker directories
python -m wrappers label recordings/alice recordings/bob \
  --speaker-id 0 1 \
  --output-audio-dir filelists/clips \
  --output-filelist-path filelists/labels.jsonl
```

<details>
<summary><strong>Download the Qwen3-ASR speech recognition model</strong></summary>

On first use, the labeler downloads [Qwen/Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) to `pretrained/Qwen3-ASR-0.6B-hf`. If network access is restricted, you can download it to that directory manually.

```bash
hf download Qwen/Qwen3-ASR-0.6B-hf --local-dir pretrained/Qwen3-ASR-0.6B-hf
```

</details>

</details>

### 4.2 Extract features and build the training manifest

Run the following command to generate the training manifest. Use `--output-bert-dir` to choose where to save the extracted features.

```bash
python -m wrappers preprocess filelists/labels.jsonl \
  --output-bert-dir filelists/bert \
  --output-filelist-path filelists/train.jsonl
```

> To preprocess clips in parallel on multiple GPUs, pass their device IDs, for example `--devices 0 1`.

---

## 5. Training and fine-tuning

### 5.1 Create a training configuration

Create `filelists/train.json`. Omitted settings use the defaults from `TrainConfig` in `wrappers/trainer.py`.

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

- **Pretrained model.** We trained the base model for two million steps on approximately 2,000 hours of audio. By default, fine-tuning starts from `pretrained/BertVITS2pp/checkpoint.pt`. To train from scratch, set `"pretrained_model_path": null` explicitly.
- **Training steps.** For fine-tuning on a small dataset, we recommend 10,000–30,000 steps. For datasets larger than 20 hours or for training from scratch, we recommend at least 500,000 steps.

<details>
<summary><strong>Optional speaker names (speakers.json)</strong></summary>

To assign readable names to speaker IDs, add `"speaker_map_path": "speakers.json"` to `train.json`. A partial mapping is valid. For example, in a two-speaker model you can name just speaker `0` or `1`.

```json
{
  "0": "小林"
}
```

</details>

### 5.2 Start training

```bash
# Train on one GPU
python -m wrappers train --config filelists/train.json

# Train on two GPUs on one machine using DistributedDataParallel (DDP)
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29500 \
  -m wrappers train --config filelists/train.json

# Monitor training logs with TensorBoard
tensorboard --logdir checkpoints/my_voice
```

### 5.3 Export weights for inference

After training, use `export` to remove the optimizer state and other training-only data. This produces a smaller checkpoint for inference.

```bash
python -m wrappers export checkpoints/my_voice/checkpoint_10000.pt outputs/my_voice.pt
```

> Exported weights are for synthesis only. Keep the training checkpoint if you plan to resume training or fine-tuning.

---

## 6. Inference

### 6.1 Command-line inference

```bash
python -m wrappers infer "你好，世界。" \
  --language chinese \
  --speaker-id 0 \
  --checkpoint-path outputs/my_voice.pt \
  --output-path outputs/demo.wav
```

The CLI treats all input as Chinese by default. For mixed-language text, pass `--language auto`.

- **Language exclusions.** In `auto` mode, `--exclude-languages` accepts one or more language codes (`zh`, `en`, `ja`, `ko`) or their full English names. For example, `--exclude-languages ja` prevents the detector from interpreting Chinese text such as “春夏秋冬” as Japanese.
- **Language detection model.** The first time you use `auto` mode, the program downloads the full `fast-langdetect` weights (125 MiB) to `tokenizer/gpt_sovits_tokenizer/resources/fast_langdetect/lid.176.bin`. If network access is restricted, you can download [lid.176.bin](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin) manually and place it in the same directory. If the download fails, the program uses the bundled lightweight model, which is slightly more likely to misidentify Chinese as Japanese.

### 6.2 Clone or blend voices from reference audio

Pass a recording to `--reference-audio` to clone its voice. To blend voices, pass multiple recordings and give their relative weights in the same order.

```bash
# Blend two reference voices (70% Alice, 30% Bob)
python -m wrappers infer "你好，世界。" \
  --reference-audio alice.wav bob.wav \
  --reference-weights 7 3 \
  --output-path outputs/mix.wav
```

---

## 7. OpenAI-compatible TTS server

The built-in local TTS server implements the [OpenAI Speech API](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create). You can use it with clients that accept a custom OpenAI-compatible TTS endpoint.

### 7.1 Start the server

```bash
python -m wrappers serve --checkpoint-path outputs/my_voice.pt
```

<details>
<summary><strong>Configure clients such as SillyTavern, N.E.K.O, and EchoBot</strong></summary>

The server exposes `GET /v1/models` and `POST /v1/audio/speech`. Authentication is disabled by default. If your client requires an API key, enter any nonempty string, such as `local`.

| Setting | Value |
| :--- | :--- |
| **Base URL** | `http://127.0.0.1:8000/v1` |
| **API key** | `local` (any nonempty string works with the default local configuration) |
| **Model** | `tts-1` by default. Set `--served-model-name` to change it. |
| **Voice** | `alloy` uses the speaker selected at startup with `--speaker` or `--speaker-id` (default ID `0`). You can also pass a speaker name stored in the checkpoint, such as `"小林"`, or an ID as a string, such as `"1"`. |

</details>

<details>
<summary><strong>Server options and request fields</strong></summary>

**Common server options**

- `--host` and `--port` set the listening address and port.
- `--served-model-name` sets the model name returned by `/v1/models`.
- `--speaker` or `--speaker-id` selects the speaker used for `alloy` (default ID `0`).
- `--language` defaults to automatic language detection. For example, set `--language chinese` to make Chinese the default, then pass `extra_body={"language": "english"}` in the Python client to override it for one request.
- `--exclude-languages` sets the server-wide language exclusions, for example `--exclude-languages ja ko`. Override them for one request with `extra_body={"exclude_languages": ["ja"]}`, or pass an empty list (`[]`) to enable all languages for that request.

**Request fields**

- `input` accepts up to **4,096 characters** per request.
- `speed` sets the playback speed multiplier from `0.25` to `4.0`. The default is `1.0`.
- `response_format` defaults to `mp3` and also accepts `wav`, `flac`, `opus`, `aac`, and `pcm`. Raw PCM output uses **24 kHz mono, signed 16-bit little-endian samples**.

</details>

### 7.2 Use the OpenAI Python SDK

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

## 8. End-to-end Python SDK example

```python
from wrappers import (
    BertVITS2ppLabeler,
    BertVITS2ppPreprocessor,
    BertVITS2ppTrainer,
    BertVITS2ppInference,
    TrainConfig,
)

# 1. Label recordings automatically
BertVITS2ppLabeler().label(
    ["recordings/alice", "recordings/bob"],
    "filelists/clips",
    "filelists/labels.jsonl",
    speaker_id=[0, 1],
)

# 2. Extract features
stats = BertVITS2ppPreprocessor().preprocess(
    "filelists/labels.jsonl",
    "filelists/bert",
    "filelists/train.jsonl",
)

# 3. Train the model and export the weights
trainer = BertVITS2ppTrainer(TrainConfig(checkpoint_dir="checkpoints/my_voice"))
checkpoint = trainer.train()
weights = trainer.export(checkpoint, "outputs/my_voice.pt")

# 4. Load the weights and synthesize speech
tts = BertVITS2ppInference(weights)
audio, sample_rate = tts.synthesize(
    "春夏秋冬，welcome back！",
    speaker_id=0,
    language="auto",
    exclude_languages=["ja"],
)
```

---

## 9. BertVITS2pp Studio

### 9.1 Launch the web interface

```bash
# Start locally at http://127.0.0.1:7860
python -m wrappers webui

# Set a custom listening address, workspace, and access token
python -m wrappers webui --host 0.0.0.0 --port 7860 --workspace /data/studio --token YOUR_TOKEN
```

### 9.2 Develop and build the frontend

The React, Vite, and TypeScript frontend lives in `webui/frontend`. FastAPI serves the build output from `webui/dist`.

```bash
cd webui/frontend && npm install && npm run build
# For local development, run npm run dev. The dev server proxies requests to port 7860.
```

---

## 10. Advanced configuration and hardware recommendations

### 10.1 Custom Chinese pronunciation dictionary (optional)

To correct the pronunciation of Chinese characters with multiple readings or of proper names, pass `--dictionary-path pronunciations.jsonl` during preprocessing or inference.

Use a UTF-8 JSONL file with one normalized dictionary entry per line. Supply one pinyin syllable per Chinese character, including its numeric tone. Use `5` for the neutral tone.

```json
{"word":"重庆","pinyin":["chong2","qing4"]}
```

### 10.2 Recommended batch sizes by GPU memory

The table gives recommended `batch_size` values for each stage with a maximum clip length of **20 seconds**. If you run out of GPU memory, reduce the maximum clip length or the batch size.

| Memory per GPU | `label` | `preprocess` | `train` |
| :--- | :---: | :---: | :---: |
| **8 GiB** | 32 | 32 | 3 |
| **12 GiB** | 64 | 32 | 6 |
| **16 GiB** | 96 | 32 | 8 |
| **24 GiB** | 144 | 32 | 16 |

---

## Disclaimer and acceptable use

This project and its pretrained weights are intended only for academic research, technical exchange, and lawful speech synthesis applications. When using the project, including for training, fine-tuning, voice cloning, inference, or API deployment, you must comply with the laws and regulations of your country or region and observe the following restrictions.

- **Unauthorized voice cloning.** You must obtain explicit written permission from the rights holder before cloning, imitating, or impersonating anyone’s voice, including the voices of public figures and private individuals. Respect their rights to their voice, likeness, and reputation.
- **Fraud and misinformation.** Using the project for telecommunications or online fraud, impersonation, fabrication of evidence, creation or dissemination of false news or rumors, or other illegal activities is prohibited.
- **Unlawful or harmful content.** Using the project to generate audio containing violence, pornography, hate speech, harassment, discrimination, or other material that violates public order, public morals, or applicable law is prohibited.
- **Disclosure of AI-generated audio.** When publicly releasing or distributing audio generated with this project, we recommend clearly labeling it as AI-generated to avoid misleading listeners. Follow applicable legal requirements for such disclosures.

**Liability.** The developers and contributors provide open-source tools and assume no direct or joint legal liability for audio, derivative models, or services that third parties produce using the project. Users bear sole responsibility for any legal disputes, financial losses, or other consequences arising from misuse or abuse.

---

## References and acknowledgments

We thank the following open-source projects for the technical foundations and ideas that informed this work.

- [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2)
- [VITS](https://github.com/jaywalnut310/vits/tree/main)
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS/tree/main)
- [ModernBERT-CJE](https://github.com/KdaiP/ModernBERT-CJE)
- [Descript Audio Codec (DAC)](https://github.com/descriptinc/descript-audio-codec)
- [Stable Audio Tools](https://github.com/Stability-AI/stable-audio-tools)
- [BigVGAN](https://github.com/NVIDIA/BigVGAN)
