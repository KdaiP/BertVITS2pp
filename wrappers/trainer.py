"""Single-process and torchrun training from a preprocessed JSONL manifest."""

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numba
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models.discriminator import Discriminator
from models.loss import MultiScaleMelSpectrogramLoss
from models.model import VITSModel
from ._internal.checkpoint import inference_weights, initialize_generator, load_speakers, save_training
from ._internal.config import audio_config_from_dict, model_config_from_dict, validate_audio_config
from ._internal.data import BucketSampler, SpeechDataset, collate
from ._internal.io import BASE_CHECKPOINT, atomic_path, device_for, report_progress
from ._internal.training import make_scheduler, restore_rng, train_step


@dataclass
class TrainConfig:
    filelist_path: str = "filelists/train.jsonl"
    checkpoint_dir: str = "checkpoints/run"
    tensorboard_dir: str | None = None
    pretrained_model_path: str | None = BASE_CHECKPOINT
    batch_size: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 10000
    min_lr_ratio: float = 0.01
    max_grad_norm: float = 1000.0
    mel_loss_factor: float = 15.0
    kl_loss_factor: float = 1.0
    duration_loss_factor: float = 1.0
    feature_loss_factor: float = 1.0
    adversarial_loss_factor: float = 1.0
    save_interval: int = 500
    log_interval: int = 10
    num_workers: int = 2
    seed: int = 1234
    device: str = "auto"
    torch_num_threads: int = 4
    numba_num_threads: int = 4
    speaker_map_path: str | None = None

    def __post_init__(self):
        if min(self.max_steps, self.batch_size, self.save_interval, self.log_interval) < 1:
            raise ValueError("max_steps, batch_size and intervals must be positive")
        if self.num_workers < 0 or self.warmup_steps < 0 or self.learning_rate <= 0:
            raise ValueError("Invalid worker count, warmup or learning rate")


def _latest(folder):
    paths = (p for p in folder.glob("checkpoint_*.pt") if p.stem.removeprefix("checkpoint_").isdigit())
    return max(paths, key=lambda p: int(p.stem.removeprefix("checkpoint_")), default=None)


def _log_metrics(metrics, world, writer, bar, step, lr, on_event):
    values = torch.stack(list(metrics.values()))
    if world > 1:
        dist.all_reduce(values)
        values /= world
    if writer is None:
        return
    averages = dict(zip(metrics, values.tolist()))
    for name, value in averages.items():
        writer.add_scalar("train/" + name, value, step)
    writer.add_scalar("train/lr", lr, step)
    bar.set_postfix({name: round(averages[name], 3) for name in ("g_total", "d_total", "mel", "kl")})
    report_progress(on_event, "train", step, bar.total, lr=lr, metrics=averages)


class BertVITS2ppTrainer:
    def __init__(self, config=None):
        self.config = config or TrainConfig()

    @staticmethod
    def export(checkpoint_path, output_path, *, speaker_map_path=None):
        if Path(checkpoint_path).resolve() == Path(output_path).resolve():
            raise ValueError("Choose a separate export path to preserve the training checkpoint")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        num_speakers = model_config_from_dict(state["model_config"]).speaker_encoder.num_speakers
        speakers = load_speakers(num_speakers, state.get("speakers", {}), speaker_map_path)
        with atomic_path(output_path) as target:
            torch.save(
                dict(
                    generator=inference_weights(state["generator"]),
                    inference_only=True,
                    model_config=state["model_config"],
                    audio_config=state["audio_config"],
                    speakers=speakers,
                ),
                target,
            )
        return Path(output_path)

    def train(self, *, on_event=None):
        cfg = self.config
        torch.set_float32_matmul_precision("high")
        torch.set_num_threads(cfg.torch_num_threads)
        numba.set_num_threads(min(cfg.numba_num_threads, numba.config.NUMBA_NUM_THREADS))
        rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
        device = device_for(cfg.device)
        if world > 1 and device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        if device.type == "cuda":
            torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
        if world > 1:
            dist.init_process_group("gloo" if os.name == "nt" or device.type == "cpu" else "nccl")
        try:
            return self._run(rank, world, device, on_event if rank == 0 else None)
        finally:
            if world > 1:
                dist.destroy_process_group()

    def _run(self, rank, world, device, on_event):
        cfg = self.config
        folder = Path(cfg.checkpoint_dir)
        folder.mkdir(parents=True, exist_ok=True)
        resume = _latest(folder)
        source = resume or cfg.pretrained_model_path
        state = torch.load(source, map_location="cpu", weights_only=True, mmap=True) if source else {}
        model = model_config_from_dict(state.get("model_config", {}))
        audio = audio_config_from_dict(state.get("audio_config", {}))
        discriminator_config = state.get("discriminator_config", {})
        validate_audio_config(model, audio)
        dataset = SpeechDataset(cfg.filelist_path, audio, model, show_progress=rank == 0)
        if resume and (
            model.speaker_encoder.num_speakers != dataset.num_speakers or state["world_size"] != world
        ):
            raise ValueError("Resume requires the saved speaker count and world size")
        model.speaker_encoder.num_speakers = dataset.num_speakers
        speakers = load_speakers(
            dataset.num_speakers, state.get("speakers", {}) if resume else {}, cfg.speaker_map_path
        )
        if source and not resume:
            model.aligner.noise_scale_initial = 0.0

        random.seed(cfg.seed + rank)
        torch.manual_seed(cfg.seed + rank)
        generator = VITSModel(model).to(device)
        discriminator = Discriminator(**discriminator_config).to(device)
        if resume:
            generator.load_state_dict(state["generator"])
        elif source:
            initialize_generator(generator, state)
        if "discriminator" in state:
            discriminator.load_state_dict(state["discriminator"])
        optimizers = [
            torch.optim.AdamW(
                net.parameters(), lr=cfg.learning_rate, betas=(0.8, 0.99), weight_decay=cfg.weight_decay
            )
            for net in (generator, discriminator)
        ]
        step = 0
        sampler = BucketSampler(dataset.buckets, cfg.batch_size, rank, world, cfg.seed)
        if resume:
            step = state["step"]
            for optimizer, saved in zip(optimizers, state["optimizers"], strict=True):
                optimizer.load_state_dict(saved)
            restore_rng(state["rank_rng"][rank], device)
            sampler.epoch, sampler.offset = state["cursor"]
            if not 0 <= sampler.offset < len(sampler):
                raise ValueError(
                    "Saved batch position exceeds current dataset. Resume with the original manifest."
                )
            for key in ("batch_size", "seed", "warmup_steps", "min_lr_ratio"):
                if getattr(cfg, key) != state["train_config"][key]:
                    raise ValueError(f"Resume requires the original {key}")
        schedulers = [
            make_scheduler(opt, cfg, state["schedulers"][i] if resume else None)
            for i, opt in enumerate(optimizers)
        ]
        del state
        nets = generator, discriminator
        if world > 1:
            devices = [device.index] if device.type == "cuda" else None
            nets = tuple(DistributedDataParallel(net, device_ids=devices) for net in nets)
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collate,
            num_workers=cfg.num_workers,
            persistent_workers=cfg.num_workers > 0,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(cfg.seed + rank),
        )
        mel = MultiScaleMelSpectrogramLoss().to(device)
        if rank == 0:
            mode = "Resume" if resume else "Fine-tune" if source else "Scratch"
            tqdm.write(f"{mode} · {device} · {world} rank(s) · {len(dataset)} samples · step {step}")
            report_progress(on_event, "train", step, cfg.max_steps, mode=mode)
        writer = (
            SummaryWriter(str(cfg.tensorboard_dir or folder), purge_step=step + 1 if resume else None)
            if rank == 0
            else None
        )
        try:
            with tqdm(total=cfg.max_steps, initial=step, desc="Training", disable=rank != 0) as bar:
                while step < cfg.max_steps:
                    for batch in loader:
                        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                        metrics = train_step(
                            *nets, discriminator, batch, optimizers, mel, cfg, model, audio, global_step=step
                        )
                        for scheduler in schedulers:
                            scheduler.step()
                        step += 1
                        sampler.offset += 1
                        if sampler.offset == len(sampler):
                            sampler.epoch += 1
                            sampler.offset = 0
                        bar.update()
                        if step == 1 or step % cfg.log_interval == 0 or step == cfg.max_steps:
                            _log_metrics(metrics, world, writer, bar, step, schedulers[0].get_last_lr()[0], on_event)
                        if step % cfg.save_interval == 0 or step == cfg.max_steps:
                            checkpoint = folder / f"checkpoint_{step}.pt"
                            save_training(
                                checkpoint,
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
                                speakers=speakers,
                            )
                            if on_event is not None:
                                on_event(dict(event="checkpoint", step=step, path=str(checkpoint)))
                        if step == cfg.max_steps:
                            break
        finally:
            if writer:
                writer.close()
        return folder / f"checkpoint_{step}.pt"
