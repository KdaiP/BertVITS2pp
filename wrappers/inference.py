"""Text to mono PCM with a training checkpoint or generator export."""

import math
from pathlib import Path

import torch
import torchaudio
from tqdm import tqdm

from models.model import VITSModel
from models.modules.audio_utils import SpecExtractor
from tokenizer.text_splitter import split_text_segments
from ._internal.checkpoint import load_speakers, prepare_inference_model
from ._internal.config import audio_config_from_dict, model_config_from_dict
from ._internal.io import BASE_CHECKPOINT, device_for, load_audio, resample
from .frontend import TextFrontend


class BertVITS2ppInference:
    def __init__(
        self, checkpoint_path=BASE_CHECKPOINT, *, bert_model_path=None, dictionary_path=None, device="auto",
        frontend=None,
    ):
        self.device = device_for(device)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        self.audio = audio_config_from_dict(state["audio_config"])
        self.spec = SpecExtractor(self.audio)
        config = model_config_from_dict(state["model_config"])
        self.num_speakers = config.speaker_encoder.num_speakers
        self.speakers = load_speakers(self.num_speakers, state.get("speakers", {}))
        self._speaker_ids = {name: int(i) for i, name in self.speakers.items()}
        self.model = VITSModel(config)
        prepare_inference_model(self.model, state["generator"])
        self.model.to(self.device).eval()
        self.frontend = frontend or TextFrontend(bert_model_path, self.device, dictionary_path=dictionary_path)

    def resolve_speaker(self, speaker: int | str) -> int:
        speaker_id = speaker
        if isinstance(speaker, str):
            key = speaker.strip()
            speaker_id = int(key) if key.isdecimal() else self._speaker_ids.get(key)
        if type(speaker_id) is not int or not 0 <= speaker_id < self.num_speakers:
            raise ValueError(f"Unknown speaker {speaker!r}. Use a speaker ID or name from the checkpoint.")
        return speaker_id

    def _reference_embedding(self, source):
        try:
            wave, rate = load_audio(source)
            spec = self.spec(resample(wave, rate, self.audio.sample_rate))
        except RuntimeError as exc:
            raise ValueError("Could not read reference_audio or compute its spectrogram") from exc
        return self.model.speaker_encoder.inference(reference=spec.to(self.device))

    def _speaker_embedding(self, speaker_id, reference_audio, reference_weights):
        if reference_audio is None:
            if reference_weights is not None:
                raise ValueError("reference_weights requires reference_audio")
            ids = torch.tensor([self.resolve_speaker(speaker_id)], device=self.device)
            return self.model.speaker_encoder.inference(speaker_id=ids)

        sources = [reference_audio] if isinstance(reference_audio, (str, Path, bytes)) else list(reference_audio)
        weights = [1.0] * len(sources) if reference_weights is None else list(reference_weights)
        if not sources or len(weights) != len(sources):
            raise ValueError("Expected at least one reference audio clip and one weight per clip")
        total = sum(weights)
        if not math.isfinite(total) or total <= 0 or any(weight < 0 for weight in weights):
            raise ValueError("Reference weights must be nonnegative with a positive, finite sum")
        return sum(
            self._reference_embedding(source) * (weight / total)
            for source, weight in zip(sources, weights)
            if weight > 0
        )

    def serve(
        self, *, host="127.0.0.1", port=8000, served_model_name="tts-1", speaker_id=0,
        language="auto", exclude_languages=(),
    ):
        import uvicorn

        from ._internal.speech_api import create_app

        app = create_app(
            self, served_model_name=served_model_name, speaker_id=speaker_id,
            language=language, exclude_languages=exclude_languages,
        )
        uvicorn.run(app, host=host, port=port)

    @torch.inference_mode()
    def synthesize(
        self,
        text,
        speaker_id=0,
        language="chinese",
        output_path=None,
        *,
        reference_audio=None,
        reference_weights=None,
        exclude_languages=(),
        noise_scale=0.6,
        noise_scale_w=0.8,
        length_scale=1.0,
        sdp_ratio=0.5,
        max_chars=75,
        sentence_pause=0.2,
        clause_pause=0.1,
    ):
        if not text.strip():
            raise ValueError("Expected nonempty text")
        if length_scale <= 0 or min(noise_scale, noise_scale_w) < 0 or not 0 <= sdp_ratio <= 1:
            raise ValueError("Invalid synthesis controls")
        pauses = {"sentence": sentence_pause, "clause": clause_pause}
        for kind, seconds in pauses.items():
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"{kind}_pause must be a finite, nonnegative duration in seconds")
        speaker_embedding = self._speaker_embedding(speaker_id, reference_audio, reference_weights)
        chunks = split_text_segments(text, max_chars=max_chars, language=language)
        rows = self.frontend.encode_batch(
            [chunk.text for chunk in chunks], [language] * len(chunks), exclude_languages=exclude_languages
        )
        waves = []
        for index, row in enumerate(tqdm(rows, desc="Synthesize", disable=len(rows) < 2)):
            phones = torch.tensor(row["phone_ids"], device=self.device)
            bert = row["bert_features"].repeat_interleave(torch.tensor(row["bert_word2ph"]), dim=0)
            wave, *_ = self.model.infer(
                phones[None],
                torch.tensor([phones.numel()], device=self.device),
                bert[None].to(self.device),
                speaker_embedding=speaker_embedding,
                noise_scale=noise_scale,
                length_scale=length_scale,
                noise_scale_w=noise_scale_w,
                sdp_ratio=sdp_ratio,
            )
            waves.append(wave[0].float().cpu())
            if index + 1 < len(rows):
                samples = round(pauses.get(chunks[index].boundary_kind, 0) * self.audio.sample_rate)
                if samples:
                    waves.append(waves[-1].new_zeros((1, samples)))
        waveform = torch.cat(waves, dim=-1)
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            torchaudio.save(str(output_path), waveform, self.audio.sample_rate)
        return waveform, self.audio.sample_rate
