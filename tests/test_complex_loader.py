"""The complex loader must read the layout this project's own data actually has.

`caddack train-fusion` could not run on the PDBbind copy the rest of the repo is
built on: load_complex_dataset required `<pdb_id>_protein.pdb`, while that tree
ships only `<pdb_id>_pocket.pdb` and `<pdb_id>_ligand.mol2` -- the same two files
build_fusion_demo.py and protein_split.py read. Every row was skipped, and the
only symptom was "Need at least 4 valid complexes to train", which points at the
data volume rather than at the paths.
"""
import importlib.util
import warnings

import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")

import pandas as pd  # noqa: E402

from caddack.gnn.geometry import load_complex_dataset  # noqa: E402

# Parsing a ligand file needs RDKit, so the cases that get as far as one skip
# without it. The two that do not -- a missing ligand, and an empty complex list
# -- still run, which is what keeps the reporting fixes covered either way.
rdkit_available = importlib.util.find_spec("rdkit") is not None
needs_rdkit = pytest.mark.skipif(not rdkit_available, reason="rdkit required")

# A ligand of three atoms and a receptor residue a few angstrom away, so the
# pocket cutoff keeps something.
_LIGAND_MOL2 = """@<TRIPOS>MOLECULE
lig
 3 2 0 0 0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
      1 C1    0.0000   0.0000   0.0000 C.3    1 LIG   0.0000
      2 C2    1.5000   0.0000   0.0000 C.3    1 LIG   0.0000
      3 O1    2.2000   1.2000   0.0000 O.3    1 LIG   0.0000
@<TRIPOS>BOND
     1    1    2 1
     2    2    3 1
"""

_POCKET_PDB = """ATOM      1  N   ALA A   1       0.500   2.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.500   2.500   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.500   2.000   0.500  1.00  0.00           C
ATOM      4  O   ALA A   1       3.000   1.000   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.000   3.500   1.000  1.00  0.00           C
END
"""


def _make_tree(tmp_path, pdb_name: str, lig_name: str):
    d = tmp_path / "1abc"
    d.mkdir()
    (d / pdb_name).write_text(_POCKET_PDB)
    (d / lig_name).write_text(_LIGAND_MOL2)
    csv = tmp_path / "index.csv"
    pd.DataFrame({"pdb_id": ["1abc"], "affinity": [5.0],
                  "smiles": ["CCO"]}).to_csv(csv, index=False)
    return csv


@needs_rdkit
def test_a_pocket_only_tree_loads(tmp_path):
    """The layout that previously yielded zero complexes."""
    csv = _make_tree(tmp_path, "1abc_pocket.pdb", "1abc_ligand.mol2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = load_complex_dataset(csv, tmp_path, cutoff=6.0)
    assert len(out) == 1
    assert out[0].pdb_id == "1abc"
    assert out[0].ligand_smiles == "CCO"


@needs_rdkit
def test_a_full_protein_tree_still_loads(tmp_path):
    """The fallback must not displace the documented primary layout."""
    csv = _make_tree(tmp_path, "1abc_protein.pdb", "1abc_ligand.mol2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = load_complex_dataset(csv, tmp_path, cutoff=6.0)
    assert len(out) == 1


@needs_rdkit
def test_a_mol2_ligand_loads_under_the_sdf_default(tmp_path):
    """ligand_suffix defaults to .sdf; PDBbind ships .mol2."""
    csv = _make_tree(tmp_path, "1abc_pocket.pdb", "1abc_ligand.mol2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = load_complex_dataset(csv, tmp_path, ligand_suffix=".sdf", cutoff=6.0)
    assert len(out) == 1


def test_the_skip_warning_names_what_was_missing(tmp_path):
    """A caller that gets nothing back must be told why, not just how many."""
    d = tmp_path / "1abc"
    d.mkdir()
    (d / "1abc_pocket.pdb").write_text(_POCKET_PDB)     # ligand deliberately absent
    csv = tmp_path / "index.csv"
    pd.DataFrame({"pdb_id": ["1abc"], "affinity": [5.0]}).to_csv(csv, index=False)

    with pytest.warns(UserWarning, match="no ligand file"):
        out = load_complex_dataset(csv, tmp_path, cutoff=6.0)
    assert out == []


def test_too_few_complexes_reports_the_count_and_the_layout():
    """The terminal error should send the reader to the paths."""
    torch = pytest.importorskip("torch")          # noqa: F841
    pytest.importorskip("torch_geometric")
    from caddack.gnn.train import train_fusion_from_complexes

    with pytest.raises(ValueError) as e:
        train_fusion_from_complexes(complexes=[], outdir="unused")
    msg = str(e.value)
    assert "got 0" in msg
    assert "_pocket.pdb" in msg and "_ligand" in msg
