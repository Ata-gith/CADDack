"""A physics-informed energy head, after PIGNet (Moon et al., Chem. Sci. 2022).

Why this exists, in the terms this project measured.

The pooled-vector head predicts affinity from a learned summary of the complex.
Nothing in the affinity label says which *geometry* is right, so gradient
descent is free to spend the geometry pathway on encoding ligand and pocket
identity -- and it does. Measured on a trained checkpoint: the network preferred
the crystal pose over a 3 A displaced one on 0.668 of test complexes, while four
untrained twins of the same architecture scored 0.873. Training on crystal poses
made the model *worse* at recognising them, because the architecture starts with
a geometric response and the objective erodes it.

A pooled head can do that. A sum over atom pairs cannot. Here the prediction is

    E_total = (E_vdw + E_hbond + E_hydrophobic + E_metal) / T_entropy

where every component is a sum over cross-interface atom pairs of a *fixed*
functional form whose parameters the network predicts from the two atoms' node
features. Move an atom and the distance moves, so the energy moves: pose
sensitivity is structural, not learned, and cannot be trained away.

It also fixes the extrapolation. The pooled head, pushed by a decoy hinge,
opened gaps of up to 76 pK at 5 A -- unbounded, because nothing constrains a
pooled vector off the training manifold. A Lennard-Jones term decays to zero
with distance and diverges only on clash, so the same experiment cannot produce
a number that is not a binding energy.

What this head never sees is the pooled ligand fingerprint or descriptor
vector: that is the route to the answer which does not pass through a
coordinate, and handing it to the mean reintroduces exactly the failure this
head exists to remove -- measured directly when a 1024-bit fingerprint tower
dropped pose accuracy from ~0.67 to ~0.42.

The precomputed Vina terms are a different case, and measurement overruled the
original design. Excluding them from the mean cost 0.210 in r (0.440 against the
pooled head's 0.650), because the tower ablation had already shown those six
scalars alone carry the head to 0.511 -- so excluding them removed a pathway of
known value rather than a shortcut. Added back as a linear offset they recover
0.151 of that, at 0.591, and the learned pose margin stays physically scaled at
+0.865 pK against the pairwise-only arm's +1.431. The offset is on by default
for that reason; ``use_offset=False`` reproduces the pairwise-only mean, whose
prediction is a pure function of coordinates.

PIGNet's own ablation reports the same trade this project measured for the decoy
hinge: the physics-informed form barely moves CASF-2016 scoring and ranking
power but significantly raises docking and screening power. Expect the honest
outcome here to be "r unchanged, pose discrimination transformed", not a better
regressor.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only; torch stays an optional dependency
    import torch


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # pragma: no cover - optional dependency path
        raise ImportError(
            "PyTorch is required for the physics head. "
            "Install with `pip install torch`."
        ) from exc
    return torch, nn


# van der Waals radii in Angstrom, X-Score parameters, as PIGNet uses. Index is
# the atomic number; anything not listed falls back to _DEFAULT_RADIUS.
_VDW_RADII = {
    6: 1.90, 7: 1.80, 8: 1.70, 16: 2.00, 15: 2.10,
    9: 1.50, 17: 1.80, 35: 2.00, 53: 2.20,
    # Metals, which bind at much shorter range than their size suggests.
    12: 1.20, 20: 1.20, 25: 1.20, 26: 1.20, 27: 1.20, 28: 1.20,
    29: 1.20, 30: 1.20, 34: 1.80,
}
_DEFAULT_RADIUS = 1.80
_MAX_Z = 100

# Polar elements: N, O, F act as hydrogen-bond donors or acceptors. Carbon,
# sulfur and the heavy halogens are the hydrophobic set. Vina gates its terms
# the same way, and gating matters: an unconditional hydrogen-bond term is just
# a second van der Waals term with a different shape.
_POLAR = (7, 8, 9)
_HYDROPHOBIC = (6, 16, 17, 35, 53)
_METALS = (12, 20, 25, 26, 27, 28, 29, 30)

# Vina's piecewise-linear ramps, in Angstrom of *surface* separation
# (d_ij - d'_ij). A hydrogen bond is full strength when the two surfaces
# interpenetrate by 0.7 A and gone once they separate; the hydrophobic term
# holds out to 1.5 A.
_HBOND_RAMP = 0.7
_HYDROPHOBIC_ON = 0.5
_HYDROPHOBIC_OFF = 1.5
_METAL_RAMP = 1.0

# A 12-6 potential at d slightly below d' is astronomically large, which makes
# the gradient useless long before it makes the physics wrong. Cap the ratio so
# a clash is strongly but finitely penalised.
_MAX_RATIO = 1.25
# How far the network may move an effective contact distance, in Angstrom.
# Bounded so a learned correction cannot turn the term into something that is
# no longer a van der Waals interaction.
_MAX_RADIUS_CORRECTION = 0.5
# softplus(x) == 1.0, so a softplus-constrained parameter can start at unity.
_INV_SOFTPLUS_1 = 0.541324854612918


def _inv_softplus(y: float) -> float:
    """x such that softplus(x) == y, for initialising constrained parameters."""
    import math as _m

    return _m.log(_m.expm1(y))


# An energy summed over every cross-interface contact is extensive: a real
# complex has a few hundred of them (median ~520 at a 6 A cutoff on PDBbind
# refined), so a per-pair depth of order 1 gives a total of order 100 while the
# standardised target is of order 1. Starting 500x out of scale is not something
# Adam shrugs off -- the first smoke run opened at loss 319 and still had
# MAE 5.7 pK after three epochs, with the variance head saturated at a constant
# because the only way to explain an error that large is to widen it. So both
# the depths and the energy-to-pK scale start small and grow if the data asks.
_INIT_DEPTH_BIAS = -2.0          # softplus(-2) ~ 0.13 per pair
_INIT_SCALE = 0.01               # x 520 pairs x 0.13 ~ O(1) in standardised pK


class PhysicsEnergyHead:
    """Factory returning a torch.nn.Module when torch is available."""

    @staticmethod
    def build(hidden_channels: int, cutoff: float = 6.0,
              use_offset: bool = False, offset_dim: int = 0):
        torch, nn = _require_torch()

        radii = torch.full((_MAX_Z + 1,), _DEFAULT_RADIUS)
        for z, r in _VDW_RADII.items():
            radii[z] = r
        polar = torch.zeros(_MAX_Z + 1)
        polar[list(_POLAR)] = 1.0
        phobic = torch.zeros(_MAX_Z + 1)
        phobic[list(_HYDROPHOBIC)] = 1.0
        metal = torch.zeros(_MAX_Z + 1)
        metal[list(_METALS)] = 1.0

        def _mlp(out: int):
            return nn.Sequential(
                nn.Linear(2 * hidden_channels, hidden_channels),
                nn.SiLU(),
                nn.Linear(hidden_channels, out),
            )

        class _PhysicsEnergyHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.cutoff = cutoff
                self.register_buffer("radii", radii)
                self.register_buffer("polar", polar)
                self.register_buffer("phobic", phobic)
                self.register_buffer("metal", metal)

                # Per-pair well depths, one per energy component. Softplus keeps
                # them non-negative, so each term can only ever be attractive at
                # its own range -- the sign of the physics is not learnable.
                self.depth = _mlp(4)
                # Start the wells shallow; see _INIT_DEPTH_BIAS.
                nn.init.constant_(self.depth[-1].bias, _INIT_DEPTH_BIAS)
                # Per-pair correction to the sum of van der Waals radii.
                self.radius_corr = _mlp(1)
                # Per-component weights, because the predicted energies are not
                # in pK and the conversion differs per interaction type. Held
                # positive so a term cannot be re-signed: the energies already
                # carry their own sign and the weights only set a magnitude.
                self.component_w = nn.Parameter(torch.full((4,), _INV_SOFTPLUS_1))
                # Entropy divisor: more rotatable bonds cost affinity.
                self.rotor_w = nn.Parameter(torch.tensor(0.05))
                # Energy -> pK conversion, and it is NEGATIVE by construction.
                # A favourable interaction is a negative energy, while a strong
                # binder is a HIGH pK, so the two scales run opposite ways. With
                # a positive scale the head starts with the physics exactly
                # backwards: measured on a smoke run, it preferred the displaced
                # pose at every distance (accuracy 0.04, margin -9.5 pK at 3 A)
                # with a textbook-correct monotone response underneath. Learning
                # the flip is also a bad path, because the only route from +1 to
                # -1 passes through zero, where the energy terms contribute no
                # gradient at all. Softplus keeps it positive and the minus sign
                # is written into forward().
                self.scale = nn.Parameter(torch.tensor(_inv_softplus(_INIT_SCALE)))
                self.bias = nn.Parameter(torch.tensor(0.0))
                self.use_offset = use_offset and offset_dim > 0
                if self.use_offset:
                    self.offset = nn.Linear(offset_dim, 1)

            def kl(self):
                """No variational parameters. A tensor, because callers sum and
                backward through whatever this returns."""
                p = self.component_w
                return torch.zeros((), dtype=p.dtype, device=p.device)

            def pair_energies(self, h, z, pos, is_ligand, batch, n_graphs,
                              edge_index=None):
                """Per-component energy sums, shape (n_graphs, 4).

                Exposed separately from ``forward`` so a caller can attribute a
                prediction to individual contacts, which is the interpretability
                the physics form buys.

                These are ENERGIES: negative is favourable. ``forward`` converts
                them to standardised pK, where positive is favourable, and that
                sign flip lives there and nowhere else.
                """
                lig = is_ligand > 0.5
                if edge_index is None:
                    from caddack.gnn.models import _radius_graph_pure
                    edge_index = _radius_graph_pure(pos, self.cutoff, batch,
                                                    loop=False)
                src, dst = edge_index
                # Oriented ligand -> pocket, so each contact is visited once and
                # the concatenated pair feature is not forced to be symmetric.
                cross = lig[src] & ~lig[dst]
                if not bool(cross.any()):
                    return pos.new_zeros((n_graphs, 4))
                src, dst = src[cross], dst[cross]

                d = (pos[src] - pos[dst]).norm(dim=-1).clamp_min(1e-3)
                zi = z[src].clamp(0, _MAX_Z)
                zj = z[dst].clamp(0, _MAX_Z)

                corr = torch.tanh(self.radius_corr(
                    torch.cat([h[src], h[dst]], dim=-1)).squeeze(-1))
                d_opt = (self.radii[zi] + self.radii[zj]
                         + _MAX_RADIUS_CORRECTION * corr)
                depth = torch.nn.functional.softplus(
                    self.depth(torch.cat([h[src], h[dst]], dim=-1)))

                # van der Waals: 12-6 Lennard-Jones, ratio-capped.
                ratio = (d_opt / d).clamp(max=_MAX_RATIO)
                r6 = ratio ** 6
                e_vdw = depth[:, 0] * (r6 * r6 - 2.0 * r6)

                surf = d - d_opt
                # Hydrogen bond: polar on both sides, full strength when the
                # surfaces interpenetrate by _HBOND_RAMP.
                gate_hb = self.polar[zi] * self.polar[zj]
                f_hb = (-surf / _HBOND_RAMP).clamp(0.0, 1.0)
                e_hb = -depth[:, 1] * gate_hb * f_hb

                # Hydrophobic: carbon or heavy halogen on both sides.
                gate_ph = self.phobic[zi] * self.phobic[zj]
                f_ph = ((_HYDROPHOBIC_OFF - surf)
                        / (_HYDROPHOBIC_OFF - _HYDROPHOBIC_ON)).clamp(0.0, 1.0)
                e_ph = -depth[:, 2] * gate_ph * f_ph

                # Metal-ligand: a metal facing a polar ligand atom, either way round.
                gate_me = (self.metal[zi] * self.polar[zj]
                           + self.polar[zi] * self.metal[zj]).clamp(0.0, 1.0)
                f_me = (-surf / _METAL_RAMP).clamp(0.0, 1.0)
                e_me = -depth[:, 3] * gate_me * f_me

                per_pair = torch.stack([e_vdw, e_hb, e_ph, e_me], dim=-1)
                out = per_pair.new_zeros((n_graphs, 4))
                out.index_add_(0, batch[src], per_pair)
                return out

            def forward(self, h, z, pos, is_ligand, batch, n_graphs,
                        n_rotor=None, offset_feat=None, edge_index=None):
                comp = self.pair_energies(h, z, pos, is_ligand, batch,
                                          n_graphs, edge_index)
                weights = torch.nn.functional.softplus(self.component_w)
                total = (comp * weights).sum(dim=-1, keepdim=True)
                if n_rotor is not None:
                    rot = n_rotor.view(-1, 1).to(total.dtype)
                    total = total / (1.0 + torch.nn.functional.softplus(
                        self.rotor_w) * rot)
                # Minus: a favourable (negative) energy must become a high pK.
                mu = -torch.nn.functional.softplus(self.scale) * total + self.bias
                if self.use_offset:
                    if offset_feat is None:
                        raise ValueError(
                            "built with use_offset=True but no offset_feat given")
                    mu = mu + self.offset(offset_feat)
                return mu.view(-1)
        return _PhysicsEnergyHead()
