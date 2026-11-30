"""Tests for the six changes aimed at the fusion network's accuracy.

Each of richer atom typing, the fingerprint tower, validation-based checkpoint
selection, the deterministic head, pose augmentation and general-set
pretraining is opt-in, so the first thing worth pinning down is that the
defaults did not move -- every trained checkpoint and every published number
depends on that.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("rdkit")

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    """Import a file from scripts/, which is not a package."""
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# Richer atom typing
# --------------------------------------------------------------------------

def test_atom_features_default_width_is_unchanged():
    from caddack.gnn.datasets import ATOM_FEAT_DIM, smiles_to_graph_arrays

    g = smiles_to_graph_arrays("CC(=O)Nc1ccc(O)cc1")
    assert all(len(row) == ATOM_FEAT_DIM for row in g.node_features)


def test_rich_atom_features_have_the_declared_width():
    from caddack.gnn.datasets import ATOM_FEAT_DIM_RICH, smiles_to_graph_arrays

    g = smiles_to_graph_arrays("CC(=O)Nc1ccc(O)cc1", rich=True)
    assert all(len(row) == ATOM_FEAT_DIM_RICH for row in g.node_features)


def test_rich_atom_features_one_hot_the_element():
    """The point of the one-hot: oxygen must not read as "nitrogen plus one"."""
    from caddack.gnn.datasets import smiles_to_graph_arrays

    # Base block is 7 wide, then 10 element slots in _RICH_ELEMENTS order
    # (C N O S F Cl Br I P, other).
    rows = smiles_to_graph_arrays("CO", rich=True).node_features
    carbon, oxygen = rows[0], rows[1]
    assert carbon[7:17] == [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert oxygen[7:17] == [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]


def test_rich_atom_features_flag_donors_and_acceptors():
    from caddack.gnn.datasets import smiles_to_graph_arrays

    # Indices: 7 base + 10 element + 4 hybridization = 21 -> donor, 22 acceptor.
    phenol = smiles_to_graph_arrays("c1ccccc1O", rich=True).node_features
    o = phenol[-1]
    assert o[21] == 1.0 and o[22] == 1.0, "hydroxyl O both donates and accepts"

    ketone = smiles_to_graph_arrays("CC(=O)C", rich=True).node_features
    carbonyl_o = next(r for r in ketone if r[7:17][2] == 1.0)
    assert carbonyl_o[21] == 0.0 and carbonyl_o[22] == 1.0, "C=O accepts only"


def test_rich_atom_features_are_all_finite():
    """RDKit emits NaN for charges that fail to converge; NaN poisons a batch."""
    import numpy as np

    from caddack.gnn.datasets import smiles_to_graph_arrays

    hard = ["[Pt](Cl)(Cl)(N)N", "O=[Se](=O)([O-])[O-]", "c1ccc2c(c1)[nH]c1ccccc12",
            "[Fe+3].[C-]#N", "CC(=O)O[Hg]c1ccccc1"]
    for smi in hard:
        try:
            rows = smiles_to_graph_arrays(smi, rich=True).node_features
        except ValueError:
            continue  # unparseable is fine; NaN is not
        arr = np.asarray(rows, dtype=float)
        assert np.isfinite(arr).all(), f"non-finite feature for {smi}"


def test_rich_atom_features_clip_gasteiger_charge():
    import numpy as np

    from caddack.gnn.datasets import smiles_to_graph_arrays

    rows = np.asarray(
        smiles_to_graph_arrays("[O-]C(=O)c1ccc([N+](=O)[O-])cc1",
                               rich=True).node_features, dtype=float)
    charge = rows[:, 23]
    assert charge.min() >= -1.0 and charge.max() <= 1.0


# --------------------------------------------------------------------------
# Extended geometry node features
# --------------------------------------------------------------------------

def test_extended_neighbor_features_have_the_declared_width():
    from caddack.gnn.geometry import (
        NEIGHBOR_FEAT_DIM,
        NEIGHBOR_FEAT_DIM_EXTENDED,
        neighbor_features,
    )

    pos = [(0, 0, 0), (1.23, 0, 0), (2.5, 0, 0)]
    plain = neighbor_features([8, 6, 7], pos, n_ligand=1)
    wide = neighbor_features([8, 6, 7], pos, n_ligand=1, extended=True)
    assert all(len(r) == NEIGHBOR_FEAT_DIM for r in plain)
    assert all(len(r) == NEIGHBOR_FEAT_DIM_EXTENDED for r in wide)
    # The extended row must be the plain row plus four, not a reshuffle.
    assert wide[0][:NEIGHBOR_FEAT_DIM] == plain[0]


def test_extended_features_separate_carbonyl_from_hydroxyl_oxygen():
    """The distinction the plain features only imply through a bond length."""
    from caddack.gnn.geometry import neighbor_features

    carbonyl = neighbor_features([8, 6], [(0, 0, 0), (1.23, 0, 0)],
                                 n_ligand=2, extended=True)[0]
    hydroxyl = neighbor_features([8, 6], [(0, 0, 0), (1.43, 0, 0)],
                                 n_ligand=2, extended=True)[0]
    assert (carbonyl[9], carbonyl[10]) == (0.0, 1.0)
    assert (hydroxyl[9], hydroxyl[10]) == (1.0, 1.0)


def test_extended_features_treat_a_lone_water_oxygen_as_both():
    from caddack.gnn.geometry import neighbor_features

    water = neighbor_features([8], [(0, 0, 0)], n_ligand=0, extended=True)[0]
    assert (water[9], water[10]) == (1.0, 1.0)


def test_extended_features_count_burial():
    from caddack.gnn.geometry import neighbor_features

    # One atom alone, versus the same atom ringed by neighbours at 4 A.
    lonely = neighbor_features([6], [(0, 0, 0)], n_ligand=1, extended=True)[0]
    crowd_pos = [(0, 0, 0)] + [(4.0 * math.cos(t), 4.0 * math.sin(t), 0.0)
                               for t in [i * math.pi / 4 for i in range(8)]]
    crowded = neighbor_features([6] * 9, crowd_pos, n_ligand=1,
                                extended=True)[0]
    assert lonely[11] == 0.0 and lonely[12] == 0.0
    assert crowded[11] > lonely[11] and crowded[12] > lonely[12]


def test_nitrogen_donor_flag_follows_coordination_number():
    from caddack.gnn.geometry import neighbor_features

    # Two-coordinate N has room for an H; three-coordinate does not.
    two = neighbor_features([7, 6, 6], [(0, 0, 0), (1.4, 0, 0), (-1.4, 0, 0)],
                            n_ligand=3, extended=True)[0]
    three = neighbor_features(
        [7, 6, 6, 6], [(0, 0, 0), (1.4, 0, 0), (-1.4, 0, 0), (0, 1.4, 0)],
        n_ligand=4, extended=True)[0]
    assert two[9] == 1.0
    assert three[9] == 0.0


# --------------------------------------------------------------------------
# Deterministic head
# --------------------------------------------------------------------------

def _tiny_inputs(fp_bits=0, geo_dim=0, gfeat=0, n=6, n_lig=3, rich=False):
    from torch_geometric.data import Batch, Data

    from caddack.gnn.datasets import smiles_to_graph_arrays, to_pyg_data

    def one(nn_, nl):
        d = Data(z=torch.randint(6, 9, (nn_,)), pos=torch.randn(nn_, 3) * 2.0)
        if geo_dim:
            d.nfeat = torch.rand(nn_, geo_dim)
        mask = torch.zeros(nn_)
        mask[:nl] = 1.0
        d.is_ligand = mask
        d.y = torch.tensor([0.5])
        if fp_bits:
            d.fp = torch.randint(0, 2, (1, fp_bits)).float()
        if gfeat:
            d.gfeat = torch.rand(1, gfeat)
        return d

    lig = Batch.from_data_list([
        to_pyg_data(smiles_to_graph_arrays(s, rich=rich), y=1.0)
        for s in ("CCO", "c1ccccc1O")])
    geo = Batch.from_data_list([one(n, n_lig), one(n + 1, n_lig + 1)])
    return lig, geo


def test_deterministic_head_contributes_no_kl():
    from caddack.gnn.models import FusionAffinityNet

    model = FusionAffinityNet.build(
        hidden_channels=16, num_gine_layers=2, num_geo_interactions=1,
        num_rbf=8, geo_readout="sum", deterministic_head=True,
        bayesian_hidden=[8, 4])
    lig, geo = _tiny_inputs()
    mu, log_var = model(lig, geo)
    kl = model.kl()
    assert torch.is_tensor(kl) and float(kl) == 0.0
    # Must still be differentiable: the caller adds it into the loss.
    (mu.sum() + kl).backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in model.parameters())


def test_bayesian_head_does_contribute_kl():
    """Guards the comparison: the control arm must really have a KL term."""
    from caddack.gnn.models import FusionAffinityNet

    model = FusionAffinityNet.build(
        hidden_channels=16, num_gine_layers=2, num_geo_interactions=1,
        num_rbf=8, geo_readout="sum", deterministic_head=False,
        bayesian_hidden=[8, 4])
    assert float(model.kl()) > 0.0


def test_deterministic_head_and_bayesian_towers_are_refused():
    from caddack.gnn.models import FusionAffinityNet

    with pytest.raises(ValueError, match="pick one"):
        FusionAffinityNet.build(deterministic_head=True, bayesian_towers=True,
                                hidden_channels=16, bayesian_hidden=[8, 4])


def test_deterministic_head_still_varies_under_mc_dropout():
    """Dropping the KL must not leave the model with no epistemic estimate."""
    from caddack.gnn.models import FusionAffinityNet

    model = FusionAffinityNet.build(
        hidden_channels=16, num_gine_layers=2, num_geo_interactions=1,
        num_rbf=8, geo_readout="sum", deterministic_head=True,
        bayesian_hidden=[8, 4], dropout=0.5)
    lig, geo = _tiny_inputs()
    _, epi, _ = model.predict_with_uncertainty(lig, geo, n_samples=16,
                                               mc_dropout=True)
    assert float(epi.abs().sum()) > 0.0


# --------------------------------------------------------------------------
# Fingerprint tower
# --------------------------------------------------------------------------

def test_fingerprint_tower_changes_the_prediction():
    from caddack.gnn.models import FusionAffinityNet

    torch.manual_seed(0)
    model = FusionAffinityNet.build(
        hidden_channels=16, num_gine_layers=2, num_geo_interactions=1,
        num_rbf=8, geo_readout="sum", fp_dim=64, fp_hidden=8,
        bayesian_hidden=[8, 4], dropout=0.0, deterministic_head=True)
    lig, geo = _tiny_inputs(fp_bits=64)
    model.eval()
    before = model(lig, geo)[0].detach().clone()
    geo.fp = 1.0 - geo.fp          # flip every bit
    after = model(lig, geo)[0].detach()
    assert not torch.allclose(before, after), "fingerprint is being ignored"


def test_fingerprint_tower_gradients_reach_the_encoder():
    """Seeded deliberately: a 4-unit head can start with every ReLU dead, which
    zeroes gradients everywhere upstream. That is a property of a toy-sized
    test model, not of the wiring, and it makes an unseeded version of this
    test flap."""
    from caddack.gnn.models import FusionAffinityNet

    torch.manual_seed(0)
    model = FusionAffinityNet.build(
        hidden_channels=16, num_gine_layers=2, num_geo_interactions=1,
        num_rbf=8, geo_readout="sum", fp_dim=64, fp_hidden=8,
        bayesian_hidden=[16, 8], deterministic_head=True)
    lig, geo = _tiny_inputs(fp_bits=64)
    model(lig, geo)[0].sum().backward()
    grads = [p.grad for p in model.fp_encoder.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)


def test_fingerprint_tower_names_the_missing_input():
    from caddack.gnn.models import FusionAffinityNet

    model = FusionAffinityNet.build(
        hidden_channels=16, num_gine_layers=2, num_geo_interactions=1,
        num_rbf=8, geo_readout="sum", fp_dim=64, fp_hidden=8,
        bayesian_hidden=[8, 4])
    lig, geo = _tiny_inputs(fp_bits=0)
    with pytest.raises(ValueError, match="no 'fp'"):
        model(lig, geo)


def test_fingerprint_tower_widens_the_head_input():
    """Catches a silently mis-sized head, which would otherwise train happily."""
    from caddack.gnn.models import FusionAffinityNet

    kw = dict(hidden_channels=16, num_gine_layers=2, num_geo_interactions=1,
              num_rbf=8, geo_readout="sum", bayesian_hidden=[8, 4])
    plain = FusionAffinityNet.build(**kw)
    with_fp = FusionAffinityNet.build(fp_dim=64, fp_hidden=8, **kw)
    first = lambda m: next(m.bayes_head.parameters()).shape[-1]  # noqa: E731
    assert first(with_fp) == first(plain) + 8


# --------------------------------------------------------------------------
# Pose augmentation
# --------------------------------------------------------------------------

def test_jitter_is_a_no_op_at_zero_sigma():
    from caddack.gnn.pose import jitter_positions

    pos = torch.randn(5, 3)
    assert jitter_positions(pos, 0.0) is pos


def test_jitter_scales_with_sigma():
    from caddack.gnn.pose import jitter_positions

    torch.manual_seed(0)
    pos = torch.zeros(20000, 3)
    small = jitter_positions(pos, 0.1).std()
    large = jitter_positions(pos, 1.0).std()
    assert 0.08 < float(small) < 0.12
    assert 0.9 < float(large) < 1.1


def test_displace_ligand_moves_only_the_ligand_and_moves_it_rigidly():
    from caddack.gnn.pose import displace_ligand

    torch.manual_seed(0)
    n, n_lig = 10, 4
    pos = torch.randn(n * 2, 3) * 3.0
    batch = torch.cat([torch.zeros(n, dtype=torch.long),
                       torch.ones(n, dtype=torch.long)])
    is_lig = torch.zeros(n * 2)
    is_lig[:n_lig] = 1.0
    is_lig[n:n + n_lig] = 1.0

    moved = displace_ligand(pos, is_lig, batch, 2, shift=3.0, max_angle=0.5)
    lig = is_lig > 0.5
    assert torch.allclose(moved[~lig], pos[~lig]), "pocket atoms moved"
    for g in (0, 1):
        sel = lig & (batch == g)
        d0 = torch.cdist(pos[sel], pos[sel])
        d1 = torch.cdist(moved[sel], moved[sel])
        assert torch.allclose(d0, d1, atol=1e-4), "ligand was distorted"
        shift = (moved[sel].mean(0) - pos[sel].mean(0)).norm()
        assert abs(float(shift) - 3.0) < 1e-3, "centroid shift is not exact"


def test_displace_ligand_handles_a_pocket_only_graph():
    from caddack.gnn.pose import displace_ligand

    pos = torch.randn(5, 3)
    out = displace_ligand(pos, torch.zeros(5), torch.zeros(5, dtype=torch.long),
                          1, shift=3.0)
    assert out is pos


def test_random_rotations_are_proper_rotations():
    from caddack.gnn.pose import _random_rotations

    torch.manual_seed(0)
    rot = _random_rotations(32, 1.0, None, torch, torch.float64, torch.device("cpu"))
    eye = torch.eye(3, dtype=torch.float64).expand(32, 3, 3)
    assert torch.allclose(rot @ rot.transpose(1, 2), eye, atol=1e-10)
    assert torch.allclose(torch.linalg.det(rot),
                          torch.ones(32, dtype=torch.float64), atol=1e-10)


def test_margin_loss_is_zero_once_the_gap_is_wide_enough():
    from caddack.gnn.pose import margin_loss

    native = torch.tensor([2.0, 3.0])
    decoy = torch.tensor([0.0, 1.0])
    assert float(margin_loss(native, decoy, margin=1.0)) == 0.0
    # Wrong way round: the decoy outscores the native, so the loss bites.
    assert float(margin_loss(decoy, native, margin=1.0)) == pytest.approx(3.0)


def test_margin_loss_penalises_the_right_direction():
    """Targets are pK, so larger is tighter: native must be the higher one."""
    from caddack.gnn.pose import margin_loss

    tied = torch.tensor([1.0])
    assert float(margin_loss(tied, tied, margin=1.0)) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# General-set pretraining: leakage filter
# --------------------------------------------------------------------------

class _Ex:
    def __init__(self, pdb_id, smiles, refined=False):
        self.pdb_id = pdb_id
        self.ligand_smiles = smiles
        self.is_refined = refined


def _write_pocket(root: Path, pid: str, residues):
    d = root / "v2015" / pid
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (name, seq) in enumerate(residues):
        # Columns matter: resname at 17:20, resseq at 22:26.
        lines.append(
            f"ATOM  {i + 1:5d}  CA  {name:>3s} A{seq:4d}"
            f"    0.000   0.000   0.000  1.00  0.00           C")
    (d / f"{pid}_pocket.pdb").write_text("\n".join(lines) + "\n")


def test_pretrain_filter_drops_shared_scaffolds_and_proteins(tmp_path):
    mod = _load_script("build_fusion_demo")

    res_a = [("ALA", i) for i in range(1, 21)]
    res_b = [("TRP", i) for i in range(50, 70)]
    _write_pocket(tmp_path, "test1", res_a)
    _write_pocket(tmp_path, "samescaf", res_b)
    _write_pocket(tmp_path, "sameprot", res_a)      # identical residues
    _write_pocket(tmp_path, "clean", res_b)

    test_ex = [_Ex("test1", "c1ccccc1CCN", refined=True)]
    pool = [
        _Ex("samescaf", "c1ccccc1CCNC(=O)C"),   # benzene scaffold, as in test
        _Ex("sameprot", "CC(=O)OC(C)=O"),       # different ligand, same pocket
        _Ex("clean", "CC(=O)OC(C)=O"),
        _Ex("nopocket", "CCCCCCO"),             # no pocket file written
    ]
    kept = mod._filter_pretrain_pool(pool, test_ex, tmp_path, 0.5)
    ids = {e.pdb_id for e in kept}
    assert ids == {"clean"}, ids


def test_pocket_residues_returns_none_for_a_missing_file(tmp_path):
    mod = _load_script("build_fusion_demo")

    assert mod._pocket_residues(tmp_path, "nope") is None


def test_pocket_residues_reads_name_and_number(tmp_path):
    mod = _load_script("build_fusion_demo")

    _write_pocket(tmp_path, "x1", [("HIS", 57), ("ASP", 102)])
    assert mod._pocket_residues(tmp_path, "x1") == {("HIS", "57"), ("ASP", "102")}


# --------------------------------------------------------------------------
# Ensemble aggregation
# --------------------------------------------------------------------------

def _write_run(path: Path, seed, preds, measured, epi=0.1, ale=1.0):
    import json

    path.write_text(json.dumps({
        "config": {"seed": seed},
        "complexes": [
            {"id": f"c{i}", "measured": m, "pred": p, "epi": epi, "ale": ale}
            for i, (p, m) in enumerate(zip(preds, measured))],
    }))


def test_ensemble_refuses_runs_from_different_splits(tmp_path):
    mod = _load_script("ensemble_fusion")

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _write_run(a, 0, [1.0, 2.0], [1.0, 2.0])
    _write_run(b, 1, [1.0, 2.0], [1.0, 2.0])
    with pytest.raises(SystemExit, match="different split seeds"):
        mod.load([a, b])


def test_ensemble_intersects_on_shared_ids(tmp_path):
    mod = _load_script("ensemble_fusion")

    import json
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _write_run(a, 0, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    j = json.loads(a.read_text())
    j["complexes"] = j["complexes"][:2]
    b.write_text(json.dumps(j))
    ids, runs = mod.load([a, b])
    assert ids == ["c0", "c1"]


def test_ensemble_spearman_matches_a_known_ranking():
    mod = _load_script("ensemble_fusion")

    assert mod.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert mod.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    # Ties take average ranks rather than crashing or biasing.
    assert abs(mod.spearman([1, 1, 2, 2], [5, 5, 9, 9]) - 1.0) < 1e-9
