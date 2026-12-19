"""FP16-state Euler sampling for the optimized inference model."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from ..conditions import CONDITION_NAMES, Conditions
from ..guidance import CfgGuidance
from ..rf import (
    _INITIAL_T,
    _cuda_graph_evaluator,
    _pack_branches,
    _PackedBranches,
    _tag_coefficients,
    draw_initial_noise,
    scale_speaker_kv,
    temporal_score_rescale,
)
from ..speaker_inversion import SPEAKER_INVERSION_UNCOND_MODES
from .kernels.core import guided_step
from .plan import schedule

if TYPE_CHECKING:
    from .model import OptimizedModel


@torch.inference_mode()
def sample_euler_rf_cfg(
    model: OptimizedModel,
    conditions: Conditions,
    latent_mask: torch.Tensor,
    *,
    guidance: CfgGuidance | None = None,
    cfg_guidance_mode: str = "independent",
    num_steps: int = 40,
    seed: int = 0,
    initial_noise: torch.Tensor | None = None,
    untagged_text: tuple[torch.Tensor, torch.Tensor] | None = None,
    speaker_uncond_mode: str = "mask",
    truncation_factor: float | None = None,
    rescale_k: float | None = None,
    rescale_sigma: float | None = None,
    use_context_kv_cache: bool = True,
    rf_cuda_graph: bool = False,
    speaker_kv_scale: float | None = None,
    speaker_kv_max_layers: int | None = None,
    speaker_kv_min_t: float | None = None,
    t_schedule_mode: str = "linear",
    sway_coeff: float = -1.0,
    step_callback: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Sample with shared timestep modulations and optional persistent velocity graphs."""
    guidance = CfgGuidance() if guidance is None else guidance
    device = model.device
    dtype = model.dtype
    cond = conditions
    batch_size = cond.text.shape[0]

    if initial_noise is None:
        x_t, rng, rng_device = draw_initial_noise(
            seed,
            (batch_size, latent_mask.shape[1], model.cfg.latent_dim),
            device=device,
            dtype=dtype,
        )
    else:
        x_t = initial_noise.to(device=device, dtype=dtype)
    if truncation_factor is not None:
        x_t = x_t * float(truncation_factor)

    for name in ("min_t", "max_t", "min_t_voice", "min_t_style", "min_t_tag"):
        value = getattr(guidance, name)
        if not math.isfinite(float(value)):
            raise ValueError(f"cfg_{name} must be finite, got {value!r}.")
    speaker_uncond_mode = str(speaker_uncond_mode).strip().lower()
    if speaker_uncond_mode not in SPEAKER_INVERSION_UNCOND_MODES:
        raise ValueError(
            f"speaker_uncond_mode must be one of {sorted(SPEAKER_INVERSION_UNCOND_MODES)}, "
            f"got {speaker_uncond_mode!r}"
        )
    if initial_noise is not None and speaker_uncond_mode == "noise":
        raise ValueError(
            "initial_noise cannot be combined with speaker_uncond_mode='noise', "
            "which draws from the per-call RNG."
        )
    cfg_guidance_mode = str(cfg_guidance_mode).strip().lower()
    if cfg_guidance_mode not in {"independent", "alternating"}:
        raise ValueError(
            f"Unsupported cfg_guidance_mode={cfg_guidance_mode!r}. "
            "Expected one of: independent, alternating."
        )
    independent = cfg_guidance_mode == "independent"

    plan = model.inference_plan
    t_schedule = schedule(num_steps, t_schedule_mode, sway_coeff, _INITIAL_T)
    times = t_schedule[:-1]
    mods = plan.modulation(model, times)

    # Guided conditions with their scales, and the branch that drops each of them.
    scales = {
        name: float(getattr(guidance, "scale_" + name))
        for name in CONDITION_NAMES
        if getattr(guidance, "scale_" + name) > 0 and bool(getattr(cond, name + "_mask").any())
    }
    dropped = {name: cond.drop(name) for name in CONDITION_NAMES}
    tag_coefs = _tag_coefficients(guidance, scales.get("text", 0.0), times)
    # A full tag branch needs no row index.
    tag_rows = None
    if untagged_text is not None and any(tag_coefs):
        rows = torch.nonzero(untagged_text[1].any(dim=1), as_tuple=True)[0]
        if rows.numel():
            scales["tag"] = guidance.scale_tag
            plain = replace(cond, text=untagged_text[0], text_mask=untagged_text[1])
            if rows.numel() != batch_size:
                tag_rows = rows
                plain = plain.index(rows)
            dropped["tag"] = plain
    if speaker_uncond_mode == "noise" and cond.speaker_mask.any():
        noise = torch.randn(cond.speaker.shape, device=rng_device, dtype=dtype, generator=rng).to(
            device
        )
        # Replace only valid speaker tokens. Missing references and padding stay masked.
        dropped["speaker"] = replace(
            cond,
            speaker=noise * cond.speaker.std().clamp_min(1e-6),
            speaker_mask=cond.speaker_mask,
        )

    # The tag term is active only where its coefficient is nonzero.
    min_t = {
        "text": float(guidance.min_t),
        "speaker": float(guidance.min_t),
        "voice": float(guidance.min_t_voice),
        "style": float(guidance.min_t_style),
    }
    active_per_step = [
        tuple(
            name
            for name in scales
            if (tag_coefs[i] != 0.0 if name == "tag" else min_t[name] <= t_value <= guidance.max_t)
        )
        for i, t_value in enumerate(times)
    ]
    # Both text differences belong to the same turn in alternating mode.
    alternating_names = [
        name for name in CONDITION_NAMES if name in scales or (name == "text" and "tag" in scales)
    ]

    # Reuse one bundle and KV cache for every step with the same active branches.
    packs: dict[tuple[str, ...], _PackedBranches] = {}
    bundles = {"cond": cond}
    if independent:
        for names in dict.fromkeys(names for names in active_per_step if names):
            packs[names] = _pack_branches(names, cond, dropped, latent_mask, tag_rows, device)
        bundles.update({pack.key: pack.conditions for pack in packs.values()})
    else:
        bundles.update({name: dropped[name] for name in scales})
    use_cache = bool(use_context_kv_cache or speaker_kv_scale is not None)
    if (
        rf_cuda_graph
        and use_cache
        and batch_size == 1
        and speaker_kv_scale is None
        and speaker_uncond_mode == "mask"
        and "tag" not in scales
    ):
        # These CFG branches only change masks. Project the shared states once.
        shared = plan.shared_context(model, cond)
        context_kv = dict.fromkeys(bundles, shared)
    else:
        context_kv = {
            name: model.project_context(bundle) if use_cache else None
            for name, bundle in bundles.items()
        }
    if speaker_kv_scale is not None:
        for kv in context_kv.values():
            scale_speaker_kv(kv, float(speaker_kv_scale), speaker_kv_max_layers)
    speaker_kv_active = speaker_kv_scale is not None

    def evaluate(name, x, tau, mask):
        return plan.velocity(model, x, tau, bundles[name], mask, context_kv[name])

    fuse_step = False
    if rf_cuda_graph:
        if use_cache and speaker_kv_scale is None:
            fuse_step = independent and tag_rows is None and rescale_k is None
            # A fused step consumes the graph's output before the next replay.
            evaluate = plan.graph_evaluator(model, bundles, context_kv, borrow_output=fuse_step)
        else:
            evaluate = _cuda_graph_evaluator(
                evaluate, device, stream=plan.capture_stream, pool=plan.graph_pool
            )

    def independent_velocity(i, active, x_t, tt):
        pack = packs[active]
        mult = len(pack.sizes)
        inputs = x_t.repeat(mult, 1, 1) if pack.rows is None else x_t[pack.rows]
        velocities = evaluate(pack.key, inputs, tt, pack.latent_mask).split(pack.sizes, dim=0)
        v = velocities[0]
        for name, dropped_velocity in zip(active, velocities[1:], strict=True):
            scale = tag_coefs[i] if name == "tag" else scales[name]
            if name == "tag" and tag_rows is not None:
                correction = scale * (velocities[0][tag_rows] - dropped_velocity)
                v = v.index_add(0, tag_rows, correction)
            else:
                v = v + scale * (velocities[0] - dropped_velocity)
        return v

    def alternating_velocity(i, active, x_t, tt):
        full = v = evaluate("cond", x_t, tt, latent_mask)
        # Alternate among the conditions guided at this step, so a condition
        # outside its interval never takes the turn of an active one. The tag
        # term rides on the text turn.
        turns = [
            name
            for name in alternating_names
            if name in active or (name == "text" and "tag" in active)
        ]
        name = turns[i % len(turns)]
        if name in active:
            v = v + scales[name] * (full - evaluate(name, x_t, tt, latent_mask))
        if name == "text" and "tag" in active:
            if tag_rows is None:
                v = v + tag_coefs[i] * (full - evaluate("tag", x_t, tt, latent_mask))
            else:
                plain = evaluate(
                    "tag",
                    x_t[tag_rows],
                    tt,
                    latent_mask[tag_rows],
                )
                v = v.index_add(0, tag_rows, tag_coefs[i] * (full[tag_rows] - plain))
        return v

    for i in range(num_steps):
        if step_callback is not None:
            step_callback(i, num_steps)
        t = t_schedule[i]
        t_next = t_schedule[i + 1]
        tt = mods[i]

        active = active_per_step[i]
        if fuse_step:
            if active:
                pack = packs[active]
                mult = len(pack.sizes)
                inputs = x_t.expand(mult, -1, -1) if batch_size == 1 else x_t.repeat(mult, 1, 1)
                velocities = evaluate(pack.key, inputs, tt, pack.latent_mask)
            else:
                velocities = evaluate("cond", x_t, tt, latent_mask)
            factors = tuple(
                float(tag_coefs[i] if name == "tag" else scales[name]) for name in active
            )
            x_t = guided_step(x_t, velocities, factors, t_next - t)
            continue
        if not active:
            v = evaluate("cond", x_t, tt, latent_mask)
        elif independent:
            v = independent_velocity(i, active, x_t, tt)
        else:
            v = alternating_velocity(i, active, x_t, tt)

        if rescale_k is not None and rescale_sigma is not None:
            v = temporal_score_rescale(
                v_pred=v,
                x_t=x_t,
                t=t,
                rescale_k=float(rescale_k),
                rescale_sigma=float(rescale_sigma),
            )

        if (
            speaker_kv_active
            and speaker_kv_min_t is not None
            and (t_next < speaker_kv_min_t)
            and (t >= speaker_kv_min_t)
        ):
            for kv in context_kv.values():
                scale_speaker_kv(kv, 1.0 / float(speaker_kv_scale), speaker_kv_max_layers)
            speaker_kv_active = False

        x_t = x_t + v * (t_next - t)

    if step_callback is not None:
        step_callback(num_steps, num_steps)
    return x_t
