"""The denoiser: an E(n)-equivariant graph network over points and pocket atoms.

Messages depend only on squared distances, and coordinates move only along
relative-position vectors, so rotating the pocket rotates the prediction by
exactly the same amount. That is not decoration. PDBbind structures sit in
arbitrary crystal frames, so without equivariance the model would have to learn
each orientation separately from about 2,900 training pockets; with it, one
example teaches every orientation. Translation is already handled upstream --
records are stored in the pocket-centroid frame.

The pocket is encoded once per complex, not once per denoising step. The pocket
does not change as the points are denoised, so recomputing its representation
500 times during sampling would be 500x the work for the same answer.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


from caddack.denovo.schedule import POSITION_SCALE


def _pdist(a, b):
    """Pairwise distances via explicit differences, not ``torch.cdist``.

    cdist's default path expands ||a-b||^2 as ||a||^2 + ||b||^2 - 2a.b through a
    matrix multiply, which is fast and *not* rotation-invariant to better than
    about 1e-7. Combined with a distance cutoff that error flips edges on and
    off, and the measured invariance error of this encoder was 0.16. Explicit
    differences hold to 1e-14.
    """
    return (a[:, None, :] - b[None, :, :]).norm(dim=-1)


def _envelope(d, cutoff):
    """Smooth 1 -> 0 cutoff, instead of a hard mask.

    A binary mask makes the network discontinuous in the coordinates: a pair
    sitting exactly at the cutoff contributes fully or not at all, so an
    arbitrarily small rotation can change the output by a finite amount. The
    cosine envelope removes that, and also stops a message appearing abruptly as
    two atoms drift into range during sampling.
    """
    import math as _math

    inside = d < cutoff
    return (0.5 * (_math.pi * d / cutoff).cos().add(1.0)) * inside


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:
        raise ImportError(
            "PyTorch is required for the pharmacophore denoiser. "
            "Install with `pip install torch`."
        ) from exc
    return torch, nn


def timestep_embedding(t, dim: int):
    """Sinusoidal embedding of the step index, as transformers use for position.

    One network covers all T steps; it is told which noise level it is looking at
    rather than being duplicated per step.
    """
    torch, _ = _require_torch()
    half = dim // 2
    # Follow the caller's dtype rather than forcing float32: the equivariance
    # check runs in float64, where a hardcoded float32 raises on the first matmul.
    dtype = torch.get_default_dtype()
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=dtype) / half)
    args = t.to(dtype)[:, None] * freqs[None]
    out = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return torch.nn.functional.pad(out, (0, dim - out.shape[-1])) if out.shape[-1] < dim else out


class PocketEncoder:
    """Distance-only message passing among pocket atoms, run once per complex."""

    @staticmethod
    def build(n_elements: int = 10, hidden: int = 128, layers: int = 2,
              cutoff: float = 6.0, n_rbf: int = 16):
        torch, nn = _require_torch()

        class _PocketEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                # Cutoffs are quoted in angstroms but applied in the scaled frame
                # the diffusion runs in, so they are converted once, here.
                self.cutoff = cutoff / POSITION_SCALE
                self.register_buffer("centres", torch.linspace(0.0, self.cutoff, n_rbf))
                self.width = (self.cutoff / n_rbf) * 2.0
                self.embed = nn.Embedding(n_elements, hidden)
                self.msg = nn.ModuleList([
                    nn.Sequential(nn.Linear(2 * hidden + n_rbf, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden))
                    for _ in range(layers)])
                self.upd = nn.ModuleList([
                    nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden))
                    for _ in range(layers)])

            def rbf(self, d):
                return torch.exp(-((d[..., None] - self.centres) ** 2) / self.width ** 2)

            def forward(self, pos, elements):
                h = self.embed(elements)
                d = _pdist(pos, pos)
                env = _envelope(d, self.cutoff) * (d > 0)
                rbf = self.rbf(d)
                for msg, upd in zip(self.msg, self.upd):
                    n = pos.shape[0]
                    pair = torch.cat([h[:, None].expand(n, n, -1),
                                      h[None, :].expand(n, n, -1), rbf], dim=-1)
                    m = msg(pair) * env[..., None]
                    h = h + upd(torch.cat([h, m.sum(dim=1)], dim=-1))
                return h

        return _PocketEncoder()


class Denoiser:
    """Predicts the noise added to the points, given the step and the pocket."""

    @staticmethod
    def build(n_families: int = 6, hidden: int = 128, layers: int = 4,
              cutoff: float = 8.0, n_rbf: int = 16, time_dim: int = 64):
        torch, nn = _require_torch()
        in_dim = 3 + n_families

        class _Denoiser(nn.Module):
            def __init__(self):
                super().__init__()
                self.n_families = n_families
                self.cutoff = cutoff / POSITION_SCALE
                self.time_dim = time_dim
                self.register_buffer("centres", torch.linspace(0.0, self.cutoff, n_rbf))
                self.width = (self.cutoff / n_rbf) * 2.0

                self.point_in = nn.Linear(n_families + time_dim, hidden)
                self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim), nn.SiLU(),
                                              nn.Linear(time_dim, time_dim))
                self.msg_pp = nn.ModuleList()
                self.msg_pk = nn.ModuleList()
                self.upd = nn.ModuleList()
                self.coord = nn.ModuleList()
                self.coord_k = nn.ModuleList()
                for _ in range(layers):
                    self.msg_pp.append(nn.Sequential(
                        nn.Linear(2 * hidden + n_rbf, hidden), nn.SiLU(),
                        nn.Linear(hidden, hidden), nn.SiLU()))
                    self.msg_pk.append(nn.Sequential(
                        nn.Linear(2 * hidden + n_rbf, hidden), nn.SiLU(),
                        nn.Linear(hidden, hidden), nn.SiLU()))
                    self.upd.append(nn.Sequential(
                        nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)))
                    # Coordinate weights start at zero so the first forward pass is
                    # the identity on positions: the model begins by predicting no
                    # movement and learns displacement, rather than scrambling the
                    # cloud before it has learned anything.
                    last = nn.Linear(hidden, 1, bias=False)
                    nn.init.zeros_(last.weight)
                    self.coord.append(nn.Sequential(
                        nn.Linear(hidden, hidden), nn.SiLU(), last))
                    # A second coordinate head over point-pocket edges. Without
                    # it the displacement is built only from point-point
                    # relative vectors and is therefore invariant to translating
                    # the points -- while epsilon is not: shifting z_t at fixed
                    # z_0 shifts the true noise. Measured on the point-only
                    # head: shifting the cloud by 5 moved the predicted mean by
                    # 0.018, and fitting a constant epsilon bottomed out at MSE
                    # 0.77 of a unit-variance target. The pocket sits at fixed
                    # known positions in this frame, so point-pocket vectors
                    # carry absolute position while staying rotation-equivariant.
                    last_k = nn.Linear(hidden, 1, bias=False)
                    nn.init.zeros_(last_k.weight)
                    self.coord_k.append(nn.Sequential(
                        nn.Linear(hidden, hidden), nn.SiLU(), last_k))
                self.type_out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                              nn.Linear(hidden, n_families))

            def rbf(self, d):
                return torch.exp(-((d[..., None] - self.centres) ** 2) / self.width ** 2)

            def forward(self, z, t, pocket_pos, pocket_h, sqrt_one_minus_ab=None):
                """z: (n, 3 + n_families) noisy points. Returns eps of the same shape.

                ``sqrt_one_minus_ab`` is sqrt(1 - alpha_bar_t). It is not an
                optimisation: with a unit-variance prior on z0 the best
                no-information estimate of the noise is exactly
                sqrt(1 - alpha_bar_t) * z_t, and that term is handed to the model
                rather than learned. Without it the coordinate head has no
                identity path -- it builds displacements out of relative vectors
                -- and at the noisiest steps it scored MSE 0.094 against 0.0005
                for simply echoing its input, 190x worse than doing nothing.
                Those are the steps where recovering z0 divides by
                sqrt(alpha_bar) ~ 0.03, so the error is amplified thirtyfold and
                the trajectory starts from nonsense. The network now learns only
                the correction to that baseline.
                """
                x = z[:, :3]
                temb = self.time_mlp(timestep_embedding(t.reshape(1), self.time_dim))
                h = self.point_in(torch.cat(
                    [z[:, 3:], temb.expand(z.shape[0], -1)], dim=-1))
                x_eps = torch.zeros_like(x)

                for msg_pp, msg_pk, upd, coord, coord_k in zip(
                        self.msg_pp, self.msg_pk, self.upd, self.coord, self.coord_k):
                    n = x.shape[0]
                    # point <-> point
                    diff = x[:, None, :] - x[None, :, :]
                    d = diff.norm(dim=-1)
                    self_mask = (~torch.eye(n, dtype=torch.bool, device=x.device)).to(d.dtype)
                    pair = torch.cat([h[:, None].expand(n, n, -1),
                                      h[None, :].expand(n, n, -1), self.rbf(d)], dim=-1)
                    m_pp = msg_pp(pair) * self_mask[..., None]

                    # point <- pocket
                    diff_k = x[:, None, :] - pocket_pos[None, :, :]
                    d_k = diff_k.norm(dim=-1)
                    near = _envelope(d_k, self.cutoff)
                    pair_k = torch.cat([
                        h[:, None].expand(n, pocket_pos.shape[0], -1),
                        pocket_h[None, :].expand(n, pocket_pos.shape[0], -1),
                        self.rbf(d_k)], dim=-1)
                    m_pk = msg_pk(pair_k) * near[..., None]

                    h = h + upd(torch.cat([h, m_pp.sum(1), m_pk.sum(1)], dim=-1))
                    # Equivariant coordinate update: motion only along relative
                    # vectors, normalised so a crowded neighbourhood does not
                    # produce a proportionally larger kick.
                    w = coord(m_pp).squeeze(-1) * self_mask
                    x_eps = x_eps + (diff / (d[..., None] + 1.0) * w[..., None]).sum(1)
                    w_k = coord_k(m_pk).squeeze(-1) * near
                    x_eps = x_eps + (diff_k / (d_k[..., None] + 1.0)
                                     * w_k[..., None]).sum(1)

                out = torch.cat([x_eps, self.type_out(h)], dim=-1)
                if sqrt_one_minus_ab is not None:
                    out = out + float(sqrt_one_minus_ab) * z
                return out

        return _Denoiser()
