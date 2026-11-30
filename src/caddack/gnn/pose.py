"""Pose augmentation for the geometry tower.

Every training complex is a crystal structure, so the tower only ever sees
poses that are already correct. Nothing in the objective tells it that
*geometry* is what makes a pose good: it can reach a low training loss by
reading ligand identity off the point cloud, which the descriptor and
fingerprint paths do better anyway. That is tolerable while the model is only
ever asked to score crystal poses, and useless the moment it is asked to score
a generated or docked one — which is exactly what a pocket-to-ligand generator
needs from it.

Two augmentations, both label-preserving in the sense that neither invents a
pK value for a pose that was never measured:

``jitter_positions``
    Small Gaussian noise on every coordinate, label unchanged. Ordinary data
    augmentation: it says the measured affinity is a property of the complex,
    not of the exact crystallographic coordinates, and it stops the tower
    keying on digits of precision that carry no signal.

``displace_ligand``
    A rigid translation and rotation of the ligand inside its pocket, used as
    the negative in a margin loss (see :func:`margin_loss`). This asserts only
    an *ordering* — the crystal pose binds at least as well as a displaced one,
    by some margin — and never a number, which is the strongest claim the data
    actually supports.

Note what stays fixed under ``displace_ligand``: the node features (element,
coordination shell, burial) are not recomputed, so the native and the decoy
differ *only* in coordinates. That makes the contrast a clean test of whether
the model reads geometry at all, rather than a test it could pass by noticing
that some count changed.
"""
from __future__ import annotations


def _require_torch():
    try:
        import torch
    except Exception as exc:  # pragma: no cover - optional dependency path
        raise ImportError("PyTorch is required for pose augmentation.") from exc
    return torch


def jitter_positions(pos, sigma: float, generator=None):
    """Return ``pos`` with isotropic Gaussian noise of width ``sigma`` (Å).

    ``sigma=0`` returns the input unchanged rather than a copy, so this is free
    to call unconditionally in a training loop.
    """
    if sigma <= 0:
        return pos
    torch = _require_torch()
    noise = torch.randn(pos.shape, generator=generator, dtype=pos.dtype,
                        device=pos.device)
    return pos + sigma * noise


def _random_rotations(n: int, max_angle: float, generator, torch, dtype, device):
    """``n`` rotation matrices, each about a uniformly random axis.

    Angles are uniform in ``[0, max_angle]`` radians. Built with Rodrigues'
    formula rather than by composing Euler angles, which would concentrate
    probability near the poles.
    """
    axis = torch.randn((n, 3), generator=generator, dtype=dtype, device=device)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    angle = torch.rand((n, 1), generator=generator, dtype=dtype,
                       device=device) * max_angle
    cos, sin = torch.cos(angle), torch.sin(angle)

    x, y, z = axis[:, 0:1], axis[:, 1:2], axis[:, 2:3]
    zero = torch.zeros_like(x)
    # Skew-symmetric cross-product matrix K for each axis.
    k = torch.cat([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).view(n, 3, 3)
    eye = torch.eye(3, dtype=dtype, device=device).expand(n, 3, 3)
    cos_, sin_ = cos.view(n, 1, 1), sin.view(n, 1, 1)
    return eye + sin_ * k + (1.0 - cos_) * (k @ k)


def displace_ligand(pos, is_ligand, batch, n_graphs: int, shift: float,
                    max_angle: float = 0.5, generator=None):
    """Rigid-body displace each graph's ligand within its pocket.

    The ligand is rotated about its own centroid by up to ``max_angle`` radians
    and translated by exactly ``shift`` Å in a uniformly random direction.
    Pocket atoms are untouched, so the result is a geometrically wrong pose of
    the right ligand in the right site — the kind of pose a docking program
    produces when it gets the answer wrong, and the kind a generator produces
    constantly.

    The translation magnitude is exact rather than sampled so that the margin
    asserted against it means something definite: "worse than the crystal pose
    by at least M, when moved this far".
    """
    torch = _require_torch()
    lig = is_ligand > 0.5
    if not bool(lig.any()):
        return pos

    rot = _random_rotations(n_graphs, max_angle, generator, torch,
                            pos.dtype, pos.device)

    direction = torch.randn((n_graphs, 3), generator=generator, dtype=pos.dtype,
                            device=pos.device)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    translation = shift * direction

    # Per-graph ligand centroid, as a scatter-mean over ligand atoms only.
    lig_f = lig.to(pos.dtype).unsqueeze(-1)
    sums = torch.zeros((n_graphs, 3), dtype=pos.dtype, device=pos.device)
    sums.index_add_(0, batch, pos * lig_f)
    counts = torch.zeros((n_graphs, 1), dtype=pos.dtype, device=pos.device)
    counts.index_add_(0, batch, lig_f)
    centroid = sums / counts.clamp_min(1.0)

    g = batch[lig]
    local = (pos[lig] - centroid[g]).unsqueeze(-1)          # (n_lig, 3, 1)
    moved = (rot[g] @ local).squeeze(-1) + centroid[g] + translation[g]

    out = pos.clone()
    out[lig] = moved
    return out


def margin_loss(mu_native, mu_decoy, margin: float):
    """Hinge requiring the native pose to outscore the decoy by ``margin``.

    Targets are standardised pK, where larger means tighter binding, so the
    native pose's prediction must be the *higher* one. Zero loss once the gap
    is already wide enough, so this stops pushing on complexes the model
    already has the right way round instead of driving them apart forever.
    """
    torch = _require_torch()
    return torch.clamp(margin - (mu_native - mu_decoy), min=0.0).mean()
