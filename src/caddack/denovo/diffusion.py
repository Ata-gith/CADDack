"""Training loss and sampler for the pharmacophore denoiser.

Training jumps, sampling walks. Each training step draws one random noise level
and one noise tensor, forms the noised cloud in closed form, and asks the network
to name the noise it just added -- the target is free because it was drawn a line
earlier, and nothing from the forward process is stored. Sampling has no z0 to
jump from, so it steps the chain down from pure noise.

Sampling is the expensive half: one network pass per step per complex, against
one pass per training example. The sampler therefore walks a strided subsequence
of the training schedule (DDIM, eta=0), which is exact for any subsequence and
turns 500 passes into as few as 50.
"""
from __future__ import annotations

import numpy as np

from caddack.denovo.pharmacophore import N_FAMILIES
from caddack.denovo.schedule import (
    POSITION_SCALE,
    TYPE_SCALE,
    Schedule,
    decode,
    encode,
    encode_pocket,
)

#: z0 estimates are clipped to this many standard deviations of the scaled data.
#: Recovering z0 divides by sqrt(alpha_bar), which at the noisiest step is about
#: 1e-4, so any error in the predicted noise is amplified ten-thousandfold: an
#: untrained model produced positions of 28,000 angstroms. Clipping is the usual
#: guard and costs nothing once the model is trained, because a good z0 estimate
#: is already inside the range.
Z0_CLIP = 3.0


def _require_torch():
    try:
        import torch
    except Exception as exc:
        raise ImportError("PyTorch is required for the denoiser.") from exc
    return torch


def noise_batch(z0, schedule: Schedule, rng, torch):
    """Pick a step, jump to it, return (z_t, eps, t) -- the whole forward process."""
    t = int(rng.integers(0, schedule.T))
    eps = torch.randn_like(z0)
    z_t = (float(schedule.sqrt_ab(t)) * z0
           + float(schedule.sqrt_one_minus_ab(t)) * eps)
    return z_t, eps, t


def loss_on(model, pocket_h, pocket_pos, z0, schedule, rng, torch):
    """Mean squared error between the drawn noise and the model's guess."""
    z_t, eps, t = noise_batch(z0, schedule, rng, torch)
    eps_hat = model(z_t, torch.tensor(t), pocket_pos, pocket_h,
                    schedule.sqrt_one_minus_ab(t))
    return ((eps_hat - eps) ** 2).mean()


@np.errstate(all="ignore")
def sample(model, pocket_h, pocket_pos, n_points: int, schedule: Schedule,
           torch, steps: int = 50, generator=None):
    """Denoise a cloud of ``n_points`` from pure noise, conditioned on the pocket.

    Returns (positions, types) in the pocket-centroid frame, in angstroms.
    """
    model.eval()
    ts = np.linspace(schedule.T - 1, 0, steps).round().astype(int)
    z = torch.randn(n_points, 3 + N_FAMILIES, generator=generator)
    with torch.no_grad():
        for i, t in enumerate(ts):
            eps_hat = model(z, torch.tensor(int(t)), pocket_pos, pocket_h,
                            schedule.sqrt_one_minus_ab(t))
            ab = float(schedule.alpha_bar[t])
            z0_hat = ((z - np.sqrt(1.0 - ab) * eps_hat) / np.sqrt(ab)).clamp(
                -Z0_CLIP, Z0_CLIP)
            if i + 1 < len(ts):
                ab_prev = float(schedule.alpha_bar[ts[i + 1]])
                z = (np.sqrt(ab_prev) * z0_hat
                     + np.sqrt(1.0 - ab_prev) * eps_hat)
            else:
                z = z0_hat
    return decode(z.detach().numpy(), N_FAMILIES)


def encode_points(positions, types, torch):
    return torch.tensor(encode(positions, types, N_FAMILIES),
                        dtype=torch.get_default_dtype())


def encode_pocket_pos(positions, torch):
    """Pocket coordinates in the diffusion's scaled frame. Use this, not raw A."""
    return torch.tensor(encode_pocket(positions), dtype=torch.get_default_dtype())


__all__ = ["noise_batch", "loss_on", "sample", "encode_points", "encode_pocket_pos",
           "POSITION_SCALE", "TYPE_SCALE"]
