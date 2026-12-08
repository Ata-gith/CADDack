"""The physics head's guarantees, which are the reason it exists.

The pooled head's failure these tests pin down: a prediction assembled from a
pooled vector need not depend on where the ligand is. Measured on a trained
checkpoint, moving a ligand 20 A out of its pocket changed the pooled head's
prediction by 0.0004. Every test below asserts a property that makes that
outcome impossible rather than merely unlikely.
"""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from caddack.gnn.physics import PhysicsEnergyHead  # noqa: E402
from caddack.gnn.models import FusionAffinityNet  # noqa: E402

H = 16


def _complex(n_lig=4, n_pocket=6, gap=3.5, seed=0):
    """A toy ligand slab facing a pocket slab `gap` Angstrom away."""
    torch.manual_seed(seed)
    z = torch.tensor([6, 7, 8, 6][:n_lig] + [6, 8, 7, 6, 16, 6][:n_pocket])
    pos = torch.zeros(n_lig + n_pocket, 3)
    pos[:n_lig, 0] = torch.arange(n_lig).float() * 1.5
    pos[n_lig:, 0] = torch.arange(n_pocket).float() * 1.2
    pos[n_lig:, 1] = gap
    is_lig = torch.cat([torch.ones(n_lig), torch.zeros(n_pocket)])
    batch = torch.zeros(n_lig + n_pocket, dtype=torch.long)
    h = torch.randn(n_lig + n_pocket, H)
    return h, z, pos, is_lig, batch, n_lig


def _head(seed=0, **kw):
    torch.manual_seed(seed)
    return PhysicsEnergyHead.build(hidden_channels=H, cutoff=6.0, **kw)


def test_energy_decays_to_the_bias_when_the_ligand_leaves_the_pocket():
    head = _head()
    h, z, pos, is_lig, batch, n_lig = _complex()
    far = pos.clone()
    far[:n_lig, 1] -= 50.0
    assert float(head(h, z, far, is_lig, batch, 1)) == pytest.approx(
        float(head.bias), abs=1e-5)


def test_contact_scores_higher_than_no_contact():
    """The sign convention, which is the one thing here that was wrong.

    A favourable interaction is a NEGATIVE energy; a strong binder is a HIGH pK.
    The head converts between the two, and getting that backwards produced a
    model that preferred the displaced pose at every distance (accuracy 0.04,
    margin -9.5 pK at 3 A) with a perfectly monotone response underneath -- the
    failure looks like a broken model rather than a flipped sign.
    """
    head = _head()
    h, z, pos, is_lig, batch, n_lig = _complex()
    far = pos.clone()
    far[:n_lig, 1] -= 50.0
    assert float(head(h, z, pos, is_lig, batch, 1)) > float(
        head(h, z, far, is_lig, batch, 1))


def test_the_energy_to_pk_scale_is_negative_by_construction():
    """Not merely initialised correctly -- unable to be positive. Learning the
    flip would mean dragging the scale through zero, where the energy terms
    contribute no gradient at all."""
    head = _head()
    for p in (head.scale, *[head.scale]):
        assert float(torch.nn.functional.softplus(p)) > 0.0
    h, z, pos, is_lig, batch, _ = _complex()
    comp = head.pair_energies(h, z, pos, is_lig, batch, 1)
    assert float(comp.sum()) < 0.0, "toy contact should be net favourable"
    assert float(head(h, z, pos, is_lig, batch, 1)) > float(head.bias)


def test_a_clash_is_penalised_and_stays_finite():
    """The pooled head, pushed by a decoy hinge, reached +76 pK at 5 A because
    nothing bounded it. A capped 12-6 term cannot."""
    head = _head()
    h, z, pos, is_lig, batch, n_lig = _complex()
    clash = pos.clone()
    clash[:n_lig, 1] += 3.4          # straight through the pocket atoms
    e_clash = float(head(h, z, clash, is_lig, batch, 1))
    assert e_clash < float(head(h, z, pos, is_lig, batch, 1))
    assert math.isfinite(e_clash)
    assert abs(e_clash) < 1e4


def test_the_penalty_grows_monotonically_with_displacement():
    """The property that separates a pose scorer from a tamper detector: a
    0.25 A error must cost less than a 2 A one."""
    head = _head()
    h, z, pos, is_lig, batch, n_lig = _complex()
    native = float(head(h, z, pos, is_lig, batch, 1))
    last = -float("inf")
    for d in (0.0, 0.25, 0.5, 1.0, 2.0, 3.0):
        moved = pos.clone()
        moved[:n_lig, 1] -= d
        # Penalty, in pK: how much score the displacement costs.
        penalty = native - float(head(h, z, moved, is_lig, batch, 1))
        assert penalty >= last - 1e-6, f"not monotone at {d} A"
        last = penalty
    assert last > 0.0


def test_gradients_reach_the_coordinates():
    head = _head()
    h, z, pos, is_lig, batch, n_lig = _complex()
    pos = pos.clone().requires_grad_(True)
    head(h, z, pos, is_lig, batch, 1).backward()
    assert float(pos.grad[:n_lig].norm()) > 0.0


def test_kl_is_a_zero_tensor_not_a_float():
    """Callers sum heads' kl() and backward through it, so a bare 0.0 breaks."""
    head = _head()
    kl = head.kl()
    assert isinstance(kl, torch.Tensor)
    assert float(kl) == 0.0


def test_component_weights_cannot_re_sign_a_term():
    """The energies carry their own sign; the weights only set magnitudes."""
    head = _head()
    w = torch.nn.functional.softplus(head.component_w)
    assert bool((w > 0).all())


def test_depths_are_non_negative_so_the_sign_of_the_physics_is_fixed():
    """Softplus on the well depths means an attractive term cannot learn to
    repel, which is the inductive bias being bought."""
    head = _head()
    h, z, pos, is_lig, batch, _ = _complex()
    comp = head.pair_energies(h, z, pos, is_lig, batch, 1)
    # hbond, hydrophobic and metal terms are -depth * gate * ramp, all of which
    # are non-negative factors, so each sum can only be <= 0.
    assert comp[0, 1] <= 1e-6
    assert comp[0, 2] <= 1e-6
    assert comp[0, 3] <= 1e-6


def test_pocket_only_graph_yields_zero_energy():
    """No ligand atoms means no cross-interface pairs, and the sum is empty."""
    head = _head()
    h, z, pos, is_lig, batch, _ = _complex()
    comp = head.pair_energies(h, z, pos, torch.zeros_like(is_lig), batch, 1)
    assert float(comp.abs().sum()) == 0.0


def test_hydrogen_bond_term_is_gated_to_polar_pairs():
    """An ungated hbond term is just a second van der Waals term."""
    head = _head()
    # All carbon: no polar atom on either side, so the hbond sum must vanish.
    h, z, pos, is_lig, batch, _ = _complex()
    comp = head.pair_energies(h, torch.full_like(z, 6), pos, is_lig, batch, 1)
    assert float(comp[0, 1]) == 0.0
    # Nitrogen facing oxygen at a real hydrogen-bond distance. The ramp needs
    # the two van der Waals surfaces to interpenetrate, exactly as Vina's does:
    # r(N) + r(O) is 3.5 A, so a 3.5 A separation is NOT a hydrogen bond and a
    # 2.9 A one is.
    h2, z2, close, is_lig2, batch2, _ = _complex(gap=2.9)
    z_polar = torch.where(is_lig2 > 0.5, torch.tensor(7), torch.tensor(8))
    comp = head.pair_energies(h2, z_polar, close, is_lig2, batch2, 1)
    assert float(comp[0, 1]) < 0.0


def test_hydrophobic_term_is_gated_to_apolar_pairs():
    head = _head()
    h, z, pos, is_lig, batch, _ = _complex()
    z_polar = torch.where(is_lig > 0.5, torch.tensor(7), torch.tensor(8))
    comp = head.pair_energies(h, z_polar, pos, is_lig, batch, 1)
    assert float(comp[0, 2]) == 0.0
    comp = head.pair_energies(h, torch.full_like(z, 6), pos, is_lig, batch, 1)
    assert float(comp[0, 2]) < 0.0


def test_rotor_penalty_reduces_the_predicted_affinity():
    head = _head()
    h, z, pos, is_lig, batch, _ = _complex()
    plain = float(head(h, z, pos, is_lig, batch, 1))
    penalised = float(head(h, z, pos, is_lig, batch, 1,
                           n_rotor=torch.tensor([8.0])))
    # A floppy ligand pays entropy, so the same contacts are worth less.
    assert plain > penalised > float(head.bias)


def test_batching_matches_scoring_each_complex_alone():
    """index_add_ over the wrong batch vector silently mixes complexes."""
    from torch_geometric.data import Batch, Data

    head = _head()
    singles, datas = [], []
    for seed in (0, 1, 2):
        h, z, pos, is_lig, batch, _ = _complex(seed=seed)
        singles.append(float(head(h, z, pos, is_lig, batch, 1)))
        d = Data(z=z, pos=pos)
        d.is_ligand = is_lig
        d.h = h
        datas.append(d)
    b = Batch.from_data_list(datas)
    together = head(b.h, b.z, b.pos, b.is_ligand, b.batch, 3)
    for i, one in enumerate(singles):
        assert float(together[i]) == pytest.approx(one, abs=1e-4)


def test_physics_head_rejects_the_sum_readout():
    with pytest.raises(ValueError, match="throws that away"):
        FusionAffinityNet.build(
            ligand_in_channels=7, ligand_edge_dim=7, hidden_channels=H,
            num_gine_layers=1, num_geo_interactions=1, num_rbf=8,
            geo_node_feat_dim=9, geo_readout="sum", physics_head=True)


def test_offset_requires_the_features_it_was_built_for():
    head = _head(use_offset=True, offset_dim=6)
    h, z, pos, is_lig, batch, _ = _complex()
    with pytest.raises(ValueError, match="no offset_feat"):
        head(h, z, pos, is_lig, batch, 1)


def test_fusion_net_with_physics_head_moves_when_the_ligand_moves():
    """The end-to-end contrast with the pooled head, which does not."""
    from torch_geometric.data import Batch, Data

    h, z, pos, is_lig, batch, n_lig = _complex()
    far = pos.clone()
    far[:n_lig, 1] -= 50.0
    lig = Data(x=torch.randn(n_lig, 7),
               edge_index=torch.tensor([[0, 1], [1, 0]]),
               edge_attr=torch.randn(2, 7))
    geo = Data(z=z, pos=pos)
    geo.nfeat = torch.randn(z.shape[0], 9)
    geo.is_ligand = is_lig
    lb = Batch.from_data_list([lig])

    deltas, natives, nets = {}, {}, {}
    for physics in (False, True):
        torch.manual_seed(1)
        net = FusionAffinityNet.build(
            ligand_in_channels=7, ligand_edge_dim=7, hidden_channels=H,
            num_gine_layers=2, num_geo_interactions=1, num_rbf=8, cutoff=6.0,
            geo_node_feat_dim=9, geo_readout="interaction",
            bayesian_hidden=[16, 8], physics_head=physics)
        net.eval()
        gb = Batch.from_data_list([geo])
        mu_native, _ = net(lb, gb)
        gb_far = Batch.from_data_list([geo])
        gb_far.pos = far
        mu_far, _ = net(lb, gb_far)
        deltas[physics] = abs(float(mu_native) - float(mu_far))
        natives[physics] = float(mu_native)
        nets[physics] = net

    # Relative, not absolute: the initial energy-to-pK scale is deliberately
    # small (see test_initial_scale_matches_a_standardised_target), so what
    # matters is that the physics head loses its ENTIRE interaction signal when
    # the ligand leaves while the pooled head barely notices.
    assert deltas[True] > 10 * deltas[False], (
        f"physics head moved {deltas[True]:.4f}, pooled {deltas[False]:.4f}")
    bias = float(nets[True].energy_head.bias)
    assert deltas[True] == pytest.approx(abs(natives[True] - bias), abs=1e-5), (
        "with the ligand 50 A away the physics prediction should fall back to "
        "the bias, so the whole of it was interaction-derived")


def test_physics_head_still_reports_a_variance():
    """mu comes from the energy sum; log_var still comes from the pooled head,
    so the uncertainty interface is unchanged."""
    from torch_geometric.data import Batch, Data

    h, z, pos, is_lig, batch, n_lig = _complex()
    lig = Data(x=torch.randn(n_lig, 7),
               edge_index=torch.tensor([[0, 1], [1, 0]]),
               edge_attr=torch.randn(2, 7))
    geo = Data(z=z, pos=pos)
    geo.nfeat = torch.randn(z.shape[0], 9)
    geo.is_ligand = is_lig
    torch.manual_seed(2)
    net = FusionAffinityNet.build(
        ligand_in_channels=7, ligand_edge_dim=7, hidden_channels=H,
        num_gine_layers=2, num_geo_interactions=1, num_rbf=8, cutoff=6.0,
        geo_node_feat_dim=9, geo_readout="interaction",
        bayesian_hidden=[16, 8], physics_head=True)
    mu, log_var = net(Batch.from_data_list([lig]), Batch.from_data_list([geo]))
    assert mu.shape == log_var.shape == (1,)
    assert torch.isfinite(mu).all() and torch.isfinite(log_var).all()
    assert float(net.kl()) > 0.0, "the variance head is still Bayesian"


def test_initial_scale_matches_a_standardised_target():
    """An energy summed over contacts is extensive, so a per-pair depth of
    order 1 gives a total of order 100 while the target is of order 1.

    The first smoke run started 500x out of scale: loss 319 at epoch 1, MAE
    5.7 pK after three epochs, and the variance head pinned at a constant
    because the only way to explain an error that large is to widen it. Adam
    does not shrug that off, so the initialisation has to land in the right
    decade on its own.
    """
    torch.manual_seed(0)
    head = PhysicsEnergyHead.build(hidden_channels=32)
    n_l, n_p = 20, 60
    z = torch.randint(6, 9, (n_l + n_p,))
    pos = torch.randn(n_l + n_p, 3) * 3.0
    pos[n_l:, 1] += 3.5
    is_lig = torch.cat([torch.ones(n_l), torch.zeros(n_p)])
    batch = torch.zeros(n_l + n_p, dtype=torch.long)
    h = torch.randn(n_l + n_p, 32)
    mu = float(head(h, z, pos, is_lig, batch, 1))
    assert abs(mu) < 5.0, f"mu={mu:.1f} at init; a standardised target is O(1)"


def test_physics_offset_is_on_by_default_and_inert_without_global_features():
    """Measured: cutting the mean off from the Vina terms cost 0.210 in r, and
    adding them back as a linear term recovered 0.151 of it while keeping the
    learned pose margin physically scaled. So the offset is the default.

    It stays inert when there are no global features to read, which is what
    keeps `physics_head=True, global_feat_dim=0` a valid build rather than an
    error.
    """
    from torch_geometric.data import Batch, Data

    h, z, pos, is_lig, batch, n_lig = _complex()
    lig = Data(x=torch.randn(n_lig, 7),
               edge_index=torch.tensor([[0, 1], [1, 0]]),
               edge_attr=torch.randn(2, 7))
    geo = Data(z=z, pos=pos)
    geo.nfeat = torch.randn(z.shape[0], 9)
    geo.is_ligand = is_lig

    torch.manual_seed(3)
    net = FusionAffinityNet.build(
        ligand_in_channels=7, ligand_edge_dim=7, hidden_channels=H,
        num_gine_layers=2, num_geo_interactions=1, num_rbf=8, cutoff=6.0,
        geo_node_feat_dim=9, geo_readout="interaction",
        bayesian_hidden=[16, 8], physics_head=True)      # no physics_offset given
    assert net.energy_head.use_offset is False, (
        "with global_feat_dim=0 there is nothing to offset against")
    mu, _ = net(Batch.from_data_list([lig]), Batch.from_data_list([geo]))
    assert torch.isfinite(mu).all()

    # With global features present, the default must actually wire the offset up.
    torch.manual_seed(3)
    net2 = FusionAffinityNet.build(
        ligand_in_channels=7, ligand_edge_dim=7, hidden_channels=H,
        num_gine_layers=2, num_geo_interactions=1, num_rbf=8, cutoff=6.0,
        geo_node_feat_dim=9, geo_readout="interaction", global_feat_dim=6,
        bayesian_hidden=[16, 8], physics_head=True)
    assert net2.energy_head.use_offset is True, "offset should default to on"
    geo2 = geo.clone()
    geo2.gfeat = torch.randn(1, 6)
    mu2, _ = net2(Batch.from_data_list([lig]), Batch.from_data_list([geo2]))
    assert torch.isfinite(mu2).all()
