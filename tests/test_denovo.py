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
