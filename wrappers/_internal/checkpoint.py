"""Checkpoint serialization and generator parameters used only during training."""

import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist

from .io import atomic_path
from .training import rng_state

_TRAINING_MODULES = ("enc_q", "dp.sdp.post_encoder", "dp.sdp.post_pre", "dp.sdp.post_flows")
_TRAINING_PREFIXES = tuple(name + "." for name in _TRAINING_MODULES)


def load_speakers(num_speakers, saved, path=None):
    """Merge an optional ID-to-name JSON file over the checkpoint names."""
    if path is not None:
        overrides = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("Speaker map must be a JSON object mapping IDs to names")
        saved = saved | overrides

    speakers = {}
    used_names = set()
    for speaker_id, name in saved.items():
        index = int(speaker_id)
        if speaker_id != str(index) or not 0 <= index < num_speakers:
            raise ValueError(f"Invalid speaker ID {speaker_id!r}, expected 0 to {num_speakers - 1}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Expected a nonempty name for speaker {speaker_id}")
        name = name.strip()
        if name.isdigit() or name == "alloy":
            raise ValueError(f"Reserved speaker name {name!r} for ID {speaker_id}")
        if name in used_names:
            raise ValueError(f"Duplicate speaker name {name!r}")
        speakers[speaker_id] = name
        used_names.add(name)
    return speakers


def inference_weights(weights):
    return {k: v for k, v in weights.items() if not k.startswith(_TRAINING_PREFIXES)}


def prepare_inference_model(model, weights):
    for path in _TRAINING_MODULES:
        parent, _, name = path.rpartition(".")
        delattr(model.get_submodule(parent), name)
    model.load_state_dict(inference_weights(weights))


def initialize_generator(generator, state):
    weights = state["generator"]
    embedding = weights["speaker_encoder.embedding.weight"]
    speaker_count = generator.config.speaker_encoder.num_speakers
    weights["speaker_encoder.embedding.weight"] = embedding[torch.arange(speaker_count) % len(embedding)]
    if state.get("inference_only"):
        weights = {
            **{k: v for k, v in generator.state_dict().items() if k.startswith(_TRAINING_PREFIXES)},
            **weights,
        }
    generator.load_state_dict(weights)


def save_training(
    path,
    generator,
    discriminator,
    optimizers,
    schedulers,
    cfg,
    audio,
    discriminator_config,
    sampler,
    step,
    device,
    rank,
    world,
    *,
    speakers,
):
    states = [rng_state(device)]
    if world > 1:
        local = states[0]
        states = [None] * world
        dist.all_gather_object(states, local)
    if rank == 0:
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}
        checkpoint = dict(
            generator=generator.state_dict(),
            discriminator=discriminator.state_dict(),
            model_config=asdict(generator.config),
            audio_config=asdict(audio),
            speakers=speakers,
            discriminator_config=discriminator_config,
            optimizers=[o.state_dict() for o in optimizers],
            schedulers=[s.state_dict() for s in schedulers],
            train_config=settings,
            rank_rng=states,
            world_size=world,
            cursor=(sampler.epoch, sampler.offset),
            step=step,
        )
        with atomic_path(path) as tmp:
            torch.save(checkpoint, tmp)
    if world > 1:
        dist.barrier()
