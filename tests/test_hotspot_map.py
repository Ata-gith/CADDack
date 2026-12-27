"""The vectorised probe scorer must agree with caddack.docking.scoring.

scripts/hotspot_map.py scores a probe atom at tens of thousands of grid points
against a whole protein, which is far too slow through vina_terms one call at a
time. The fast path recomputes the same five terms over a KD-tree neighbour
list. It reads the weights, radii and typing from caddack.docking.scoring rather
than restating them, but the summation is its own, so it is only trustworthy if
it reproduces the reference -- which is what this checks.

A silent divergence here would move every hotspot without any symptom, the same
failure mode the Python/JavaScript parity check exists for.
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

rdkit_available = importlib.util.find_spec("rdkit") is not None

from hotspot_map import PROBES, probe_energies  # noqa: E402

from caddack.docking.scoring import vina_terms  # noqa: E402


def _receptor(seed: int, n: int = 60):
    """A scatter of receptor atoms with a mix of elements."""
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-9.0, 9.0, size=(n, 3))
    z = rng.choice([6, 6, 6, 7, 8, 16], size=n).tolist()
    return xyz, z


@pytest.mark.parametrize("symbol", list(PROBES))
def test_matches_vina_terms_point_by_point(symbol):
    z_probe = PROBES[symbol]
    pocket, z_pocket = _receptor(seed=1)
    rng = np.random.default_rng(2)
    grid = rng.uniform(-8.0, 8.0, size=(25, 3))

    fast = probe_energies(grid, pocket, z_pocket, z_probe)

    for i, pt in enumerate(grid):
        ref = vina_terms([z_probe, *z_pocket],
                         [tuple(pt), *(tuple(q) for q in pocket)],
                         n_ligand=1)["vina_inter"]
        assert fast[i] == pytest.approx(ref, abs=1e-9), (
            f"{symbol} probe at grid point {i}: fast {fast[i]} vs reference {ref}")


def test_a_probe_far_from_everything_scores_zero():
    pocket, z_pocket = _receptor(seed=3)
    far = pocket.mean(axis=0) + np.array([500.0, 0.0, 0.0])
    e = probe_energies(np.array([far]), pocket, z_pocket, 6)
    assert e[0] == 0.0


def test_a_clash_is_penalised_and_finite():
    """A probe on top of a receptor atom must score worse than one beside it."""
    pocket, z_pocket = _receptor(seed=4)
    on_top = pocket[0] + 1e-3
    beside = pocket[0] + np.array([4.0, 0.0, 0.0])
    e = probe_energies(np.array([on_top, beside]), pocket, z_pocket, 6)
    assert np.isfinite(e).all()
    assert e[0] > e[1], "an overlapping probe should score worse than a nearby one"


def test_the_three_probe_types_are_not_all_the_same():
    """Carbon scores through hydrophobic, N and O through hbond. If the gating
    were lost every probe would give an identical map and the consensus ranking
    would be meaningless."""
    pocket, z_pocket = _receptor(seed=5)
    rng = np.random.default_rng(6)
    grid = rng.uniform(-8.0, 8.0, size=(40, 3))
    maps = {s: probe_energies(grid, pocket, z_pocket, z) for s, z in PROBES.items()}
    assert not np.allclose(maps["C"], maps["O"])
    assert not np.allclose(maps["C"], maps["N"])
