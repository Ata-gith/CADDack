"""The noise schedule, and the closed form that makes training cheap.

Training never walks the chain. Each noising step is Gaussian and Gaussians
compose, so applying t steps collapses into a single draw:

    z_t = sqrt(abar_t) * z_0 + sqrt(1 - abar_t) * eps,    eps ~ N(0, I)

That epsilon is not the sum of the per-step noises, it is one equivalent draw
with the same marginal. Nothing from the forward process is ever stored: the
target is the epsilon drawn a line earlier, which is why the supervision is free.
Sampling does have to walk the chain, because each step's input is the previous
step's output and there is nothing to jump from.

Pure numpy on purpose -- the schedule is arithmetic, and keeping it out of torch
means it can be checked without the optional dependency.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Per-coordinate standard deviation of real pharmacophore points about the
#: pocket centroid, in angstroms. Positions are divided by this so the data sits
#: near unit variance, which is where the schedule assumes it lives.
POSITION_SCALE = 3.34
#: Categorical channels are scaled down so six type dimensions do not outvote
#: three spatial ones in the epsilon loss. The value follows EDM's choice.
TYPE_SCALE = 0.25


@dataclass(frozen=True)
class Schedule:
    """Precomputed coefficients for a cosine-beta diffusion of ``T`` steps."""

    betas: np.ndarray
    alphas: np.ndarray
    alpha_bar: np.ndarray

    @property
    def T(self) -> int:
        return len(self.betas)

    def sqrt_ab(self, t) -> np.ndarray:
        return np.sqrt(self.alpha_bar[t])

    def sqrt_one_minus_ab(self, t) -> np.ndarray:
        return np.sqrt(1.0 - self.alpha_bar[t])

    def posterior_variance(self, t) -> np.ndarray:
        """Var of q(z_{t-1} | z_t, z_0), the step taken when sampling."""
        prev = np.where(np.asarray(t) > 0, self.alpha_bar[np.maximum(np.asarray(t) - 1, 0)], 1.0)
        return self.betas[t] * (1.0 - prev) / (1.0 - self.alpha_bar[t])


def cosine_schedule(T: int = 500, s: float = 0.008) -> Schedule:
    """Nichol & Dhariwal's cosine schedule.

    A linear beta schedule destroys the signal too early at these step counts:
    by the halfway point there is almost nothing left to denoise, so half the
    network's capacity is spent on steps that carry no information.
    """
    if T < 1:
        raise ValueError("T must be at least 1")
    x = np.arange(T + 1, dtype=np.float64) / T
    f = np.cos((x + s) / (1.0 + s) * np.pi / 2.0) ** 2
    alpha_bar = f / f[0]
    betas = np.clip(1.0 - alpha_bar[1:] / alpha_bar[:-1], 1e-8, 0.999)
    alphas = 1.0 - betas
    return Schedule(betas=betas, alphas=alphas, alpha_bar=np.cumprod(alphas))


def add_noise(z0: np.ndarray, t: int, schedule: Schedule, rng) -> tuple[np.ndarray, np.ndarray]:
    """One closed-form jump to step ``t``. Returns (z_t, eps)."""
    eps = rng.standard_normal(z0.shape)
    return schedule.sqrt_ab(t) * z0 + schedule.sqrt_one_minus_ab(t) * eps, eps


def encode(positions: np.ndarray, types: np.ndarray, n_families: int) -> np.ndarray:
    """Points -> the (n, 3 + n_families) array the diffusion actually runs on."""
    one_hot = np.zeros((len(types), n_families), dtype=np.float64)
    one_hot[np.arange(len(types)), types] = 1.0
    return np.concatenate([positions / POSITION_SCALE, one_hot * TYPE_SCALE], axis=1)


def encode_pocket(positions: np.ndarray) -> np.ndarray:
    """Pocket coordinates into the same scaled frame the points are diffused in.

    The points are divided by POSITION_SCALE so the diffusion sees unit-variance
    data. The pocket must be divided by exactly the same number or the two live
    in different coordinate systems: every point-pocket distance, every radial
    basis function and every cutoff would be computed across a 3.34x mismatch.
    That bug made the conditioning meaningless while training loss still fell.
    """
    return np.asarray(positions, dtype=np.float64) / POSITION_SCALE


def decode(z: np.ndarray, n_families: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`encode`; the type is the argmax of its channels."""
    positions = z[:, :3] * POSITION_SCALE
    types = np.argmax(z[:, 3:3 + n_families], axis=1)
    return positions, types
