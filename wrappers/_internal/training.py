"""Adversarial update, LR schedule and per-process random state."""

import math
import random

import torch

from models.loss import discriminator_loss, feature_loss, generator_loss, kl_loss


def slice_audio(audio, starts, segment_frames, hop_length):
    indices = starts[:, None] * hop_length + torch.arange(segment_frames * hop_length, device=audio.device)
    valid = indices < audio.size(-1)
    result = audio.gather(2, indices.clamp_max(audio.size(-1) - 1)[:, None])
    return result.masked_fill(~valid[:, None], 0)


def make_scheduler(optimizer, config, state=None):
    def multiplier(step):
        if step < config.warmup_steps:
            return (step + 1) / config.warmup_steps
        progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps - 1)
        cosine = 0.5 * (1 + math.cos(math.pi * min(max(progress, 0), 1)))
        return config.min_lr_ratio + (1 - config.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    if state is not None:
        scheduler.load_state_dict(state)
        for group, lr in zip(optimizer.param_groups, state["_last_lr"]):
            group["lr"] = lr
    return scheduler


def rng_state(device):
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


MODEL_INPUTS = ("phone", "phone_lengths", "bert", "spec", "spec_lengths", "speaker_id")


def train_step(
    generator,
    discriminator,
    raw_discriminator,
    batch,
    optimizers,
    mel_loss,
    config,
    model_config,
    audio_config,
    *,
    global_step=0,
):
    optimizer_g, optimizer_d = optimizers
    optimizer_g.zero_grad(set_to_none=True)
    output = generator(**{key: batch[key] for key in MODEL_INPUTS}, global_step=global_step)
    generated, duration, _, starts, _, mask, latent = output
    real = slice_audio(batch["audio"], starts, model_config.segment_size, audio_config.hop_length)
    if generated.shape != real.shape:
        raise ValueError(f"Generator/audio segment mismatch: {generated.shape} != {real.shape}")

    optimizer_d.zero_grad(set_to_none=True)
    real_scores, fake_scores, _, _ = discriminator(real, generated.detach())
    loss_d, _, _ = discriminator_loss(real_scores, fake_scores)
    loss_d.backward()
    norm_d = torch.nn.utils.clip_grad_norm_(
        raw_discriminator.parameters(), config.max_grad_norm, error_if_nonfinite=True
    )
    optimizer_d.step()
    optimizer_d.zero_grad(set_to_none=True)

    raw_discriminator.requires_grad_(False)
    try:
        _, fake_scores, real_maps, fake_maps = raw_discriminator(real, generated)
        loss_adv, _ = generator_loss(fake_scores)
        loss_fm = feature_loss(real_maps, fake_maps)
        loss_mel = mel_loss(real, generated)
        _, z_p, m_p, logs_p, _, logs_q = latent
        loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, mask)
        loss_dur = duration.sum()
        loss_g = (
            config.adversarial_loss_factor * loss_adv
            + config.feature_loss_factor * loss_fm
            + config.mel_loss_factor * loss_mel
            + config.kl_loss_factor * loss_kl
            + config.duration_loss_factor * loss_dur
        )
        loss_g.backward()
    finally:
        raw_discriminator.requires_grad_(True)
    norm_g = torch.nn.utils.clip_grad_norm_(
        generator.parameters(), config.max_grad_norm, error_if_nonfinite=True
    )
    optimizer_g.step()
    return {
        key: value.detach()
        for key, value in {
            "g_total": loss_g,
            "d_total": loss_d,
            "mel": loss_mel,
            "kl": loss_kl,
            "duration": loss_dur,
            "feature": loss_fm,
            "adversarial": loss_adv,
            "grad_g": norm_g,
            "grad_d": norm_d,
        }.items()
    }
