"""The pharmacophore target, and the metric that scores proposals against it."""
from __future__ import annotations

import numpy as np
import pytest


def test_families_are_a_fixed_ordered_vocabulary():
    """The index is a one-hot position in saved models and cached data, so the
    order is part of the file format, not an implementation detail."""
    from caddack.denovo import FAMILIES, N_FAMILIES
    from caddack.denovo.pharmacophore import FAMILY_INDEX

    assert FAMILIES == ("Donor", "Acceptor", "NegIonizable", "PosIonizable",
                        "Aromatic", "Hydrophobe")
    assert N_FAMILIES == len(FAMILIES) == 6
    assert [FAMILY_INDEX[f] for f in FAMILIES] == list(range(N_FAMILIES))


def test_a_molecule_without_coordinates_is_refused():
    """A SMILES has no conformer, so it has no pharmacophore in space. Returning
    empty arrays instead would let it through as a valid training target."""
    pytest.importorskip("rdkit")
    from rdkit import Chem

    from caddack.denovo import from_mol

    assert from_mol(Chem.MolFromSmiles("CCO")) is None
    assert from_mol(None) is None


def test_points_come_back_in_the_molecule_s_own_frame():
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from caddack.denovo import from_mol

    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1O"))
    assert AllChem.EmbedMolecule(mol, randomSeed=0) == 0
    ph = from_mol(mol)
    assert ph is not None and len(ph) > 0
    assert ph.pos.shape == (len(ph), 3)
    assert ph.types.min() >= 0 and ph.types.max() < 6
    conf = mol.GetConformer().GetPositions()
    # Every point should sit within the molecule's own extent, not at the origin.
    assert ph.pos.min() >= conf.min() - 2.0 and ph.pos.max() <= conf.max() + 2.0


def test_scoring_is_exact_when_the_proposal_is_the_answer():
    from caddack.denovo import Pharmacophore, score

    t = Pharmacophore(np.array([[0., 0, 0], [3, 0, 0], [0, 3, 0]]), np.array([0, 1, 0]))
    s = score(t, t)
    assert s["recall"] == s["precision"] == s["f1"] == 1.0
    assert s["chamfer"] == 0.0


def test_right_place_wrong_type_scores_zero():
    """Typing is the point of the output. A donor proposed where an acceptor
    belongs is a wrong answer, even though the geometry is perfect."""
    from caddack.denovo import Pharmacophore, score

    pos = np.array([[0., 0, 0], [3, 0, 0], [0, 3, 0]])
    true = Pharmacophore(pos, np.array([0, 1, 0]))
    swapped = Pharmacophore(pos, np.array([1, 0, 1]))
    s = score(swapped, true)
    assert s["recall"] == 0.0 and s["f1"] == 0.0
    assert s["chamfer"] == 0.0, "chamfer is type-blind and should not notice"


def test_a_dense_grid_of_every_type_cannot_game_the_score():
    """The obvious cheat is to carpet the pocket with points of all six types.
    Recall goes to 1 and must be paid for in precision, or the metric is
    worthless as a target."""
    from caddack.denovo import N_FAMILIES, Pharmacophore, score

    rng = np.random.default_rng(0)
    true = Pharmacophore(rng.uniform(-5, 5, (12, 3)), rng.integers(0, N_FAMILIES, 12))
    g = np.arange(-6, 6.001, 1.5)
    grid = np.array([[x, y, z] for x in g for y in g for z in g])
    carpet = Pharmacophore(np.repeat(grid, N_FAMILIES, axis=0),
                           np.tile(np.arange(N_FAMILIES), len(grid)))
    s = score(carpet, true)
    assert s["recall"] > 0.9, "a 1.5 A grid should cover everything"
    assert s["precision"] < 0.05
    assert s["f1"] < 0.05, f"the carpet scored F1 {s['f1']:.3f}; the metric is gameable"


def test_empty_proposals_do_not_raise():
    from caddack.denovo import Pharmacophore, score

    true = Pharmacophore(np.zeros((2, 3)), np.array([0, 1]))
    empty = Pharmacophore(np.zeros((0, 3)), np.array([], dtype=int))
    s = score(empty, true)
    assert s["recall"] == 0.0
    assert np.isnan(s["precision"]) and np.isnan(s["chamfer"])


def test_aggregate_ignores_the_complexes_that_scored_nan():
    from caddack.denovo import aggregate

    rows = [{"recall": 1.0, "precision": 1.0, "f1": 1.0, "chamfer": 0.0,
             "n_pred": 3, "n_true": 3},
            {"recall": 0.0, "precision": float("nan"), "f1": 0.0,
             "chamfer": float("nan"), "n_pred": 0, "n_true": 2}]
    out = aggregate(rows)
    assert out["precision"] == 1.0 and out["chamfer"] == 0.0
    assert out["recall"] == 0.5 and out["n_complexes"] == 2


def _rotation(torch, seed=0):
    torch.manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_denoiser_is_rotation_equivariant_to_machine_precision():
    """Rotate the pocket and the points, and the predicted displacement must
    rotate with them exactly. PDBbind structures sit in arbitrary crystal
    frames, so without this the model would have to learn every orientation
    separately from 2,959 pockets.

    This caught two real bugs. torch.cdist's default path expands distances
    through a matrix multiply and is only rotation-invariant to about 1e-7; a
    hard distance cutoff then turned that into an O(1) error by flipping edges
    on and off. Measured invariance error was 0.16 before the fix.
    """
    torch = pytest.importorskip("torch")
    torch.set_default_dtype(torch.float64)
    try:
        from caddack.denovo.egnn import Denoiser, PocketEncoder

        torch.manual_seed(0)
        enc = PocketEncoder.build(hidden=32, layers=2)
        den = Denoiser.build(hidden=32, layers=2)
        for m in den.coord:                      # zero-init would make this trivial
            torch.nn.init.normal_(m[-1].weight, std=0.3)
        for m in den.coord_k:
            torch.nn.init.normal_(m[-1].weight, std=0.3)

        pos = torch.randn(40, 3)
        el = torch.randint(0, 10, (40,))
        z = torch.randn(10, 9)
        t = torch.tensor(300)
        q = _rotation(torch, 1)

        out = den(z, t, pos, enc(pos, el))
        zr = z.clone()
        zr[:, :3] = z[:, :3] @ q.T
        out_r = den(zr, t, pos @ q.T, enc(pos @ q.T, el))

        coord_err = (out_r[:, :3] - out[:, :3] @ q.T).abs().max().item()
        type_err = (out_r[:, 3:] - out[:, 3:]).abs().max().item()
        assert coord_err < 1e-10, f"coordinate equivariance error {coord_err:.2e}"
        assert type_err < 1e-10, f"type invariance error {type_err:.2e}"
        # The check must be able to fail, or it proves nothing.
        nudged = (out[:, :3] + 0.1) @ q.T
        assert (out_r[:, :3] - nudged).abs().max().item() > 1e-3
    finally:
        torch.set_default_dtype(torch.float32)


def test_pocket_and_points_share_one_coordinate_scale():
    """Points are divided by POSITION_SCALE for the diffusion. The pocket must be
    divided by the same number, or every point-pocket distance, radial basis and
    cutoff is computed across a 3.34x mismatch -- a bug that left the
    conditioning meaningless while the training loss still fell."""
    from caddack.denovo.schedule import POSITION_SCALE, encode, encode_pocket

    pts = np.array([[3.34, 0.0, 0.0]])
    assert np.allclose(encode(pts, np.array([0]), 6)[:, :3], encode_pocket(pts))
    assert np.allclose(encode_pocket(pts), pts / POSITION_SCALE)


def test_the_sampler_reconstructs_when_handed_the_true_noise():
    """Drive the sampler with a perfect epsilon oracle. If this cannot recover
    z0, the sampler is wrong and no amount of training would fix it."""
    torch = pytest.importorskip("torch")
    from caddack.denovo import N_FAMILIES, Pharmacophore, score
    from caddack.denovo.diffusion import Z0_CLIP, encode_points
    from caddack.denovo.schedule import cosine_schedule, decode

    sch = cosine_schedule(200)
    rng = np.random.default_rng(0)
    truth = Pharmacophore(rng.normal(0, 3.0, (12, 3)), rng.integers(0, N_FAMILIES, 12))
    z0 = encode_points(truth.pos, truth.types, torch)
    torch.manual_seed(0)

    ts = np.linspace(sch.T - 1, 0, 50).round().astype(int)
    z = torch.randn(len(truth), 3 + N_FAMILIES)
    for i, t in enumerate(ts):
        ab = float(sch.alpha_bar[t])
        eps = (z - np.sqrt(ab) * z0) / np.sqrt(1.0 - ab)       # the oracle
        z0h = ((z - np.sqrt(1 - ab) * eps) / np.sqrt(ab)).clamp(-Z0_CLIP, Z0_CLIP)
        if i + 1 < len(ts):
            abp = float(sch.alpha_bar[ts[i + 1]])
            z = np.sqrt(abp) * z0h + np.sqrt(1 - abp) * eps
        else:
            z = z0h
    pos, typ = decode(z.numpy(), N_FAMILIES)
    assert score(Pharmacophore(pos, typ), truth)["f1"] == 1.0


def test_the_model_is_handed_the_no_information_estimate():
    """With a unit-variance prior the best guess knowing nothing about z0 is
    sqrt(1 - alpha_bar) * z_t. Passing it keeps the coordinate head, which has no
    identity path, from having to learn 'echo your input': without it the model
    scored 190x worse than echoing at the noisiest steps, exactly where
    recovering z0 amplifies the error thirtyfold."""
    torch = pytest.importorskip("torch")
    from caddack.denovo.egnn import Denoiser, PocketEncoder

    torch.manual_seed(0)
    enc = PocketEncoder.build(hidden=16, layers=1)
    den = Denoiser.build(hidden=16, layers=1)
    pos = torch.randn(20, 3)
    el = torch.randint(0, 10, (20,))
    ph = enc(pos, el)
    z = torch.randn(6, 9)
    with torch.no_grad():
        base = den(z, torch.tensor(400), pos, ph)
        with_b = den(z, torch.tensor(400), pos, ph, 0.9)
    assert torch.allclose(with_b, base + 0.9 * z, atol=1e-5)
