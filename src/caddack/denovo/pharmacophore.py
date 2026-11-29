"""Pharmacophore points: what a ligand offers a pocket, stripped of its chemistry.

A ligand's binding is carried by a handful of interaction points -- somewhere to
donate a hydrogen bond, somewhere to accept one, a greasy patch, a ring. This
module reduces a ligand to those points so a model can be asked the inverse
question: given a pocket, where should the points go?

That is a far smaller target than a molecule. A ligand here has a median of about
ten points against forty heavy atoms, and no bonds or valences to keep legal, so
a model predicting points needs a fraction of the capacity and none of the
validity machinery that generating molecules demands. It is also directly
checkable: the true ligand's points are known for every held-out complex.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The families kept, in a fixed order -- this is the point type's one-hot index.
#: ZnBinder is dropped (rare, and overlaps Acceptor); LumpedHydrophobe is merged
#: into Hydrophobe, since it is the same interaction reported at ring centroids.
FAMILIES = ("Donor", "Acceptor", "NegIonizable", "PosIonizable",
            "Aromatic", "Hydrophobe")
FAMILY_INDEX = {f: i for i, f in enumerate(FAMILIES)}
N_FAMILIES = len(FAMILIES)

_FACTORY = None


def _factory():
    global _FACTORY
    if _FACTORY is None:
        import os

        from rdkit import RDConfig
        from rdkit.Chem import ChemicalFeatures

        _FACTORY = ChemicalFeatures.BuildFeatureFactory(
            os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))
    return _FACTORY


@dataclass(frozen=True)
class Pharmacophore:
    """Typed interaction points in the ligand's own coordinate frame."""

    pos: np.ndarray          # (n, 3) float
    types: np.ndarray        # (n,) int, index into FAMILIES

    def __len__(self) -> int:
        return len(self.types)

    def counts(self) -> np.ndarray:
        return np.bincount(self.types, minlength=N_FAMILIES)


def from_mol(mol) -> Pharmacophore | None:
    """Pharmacophore points from a molecule that already carries a conformer.

    Returns None when the molecule has no conformer or yields no points: both
    are real cases in PDBbind and silently returning empty arrays would let them
    through as valid training targets.
    """
    if mol is None or mol.GetNumConformers() == 0:
        return None
    conf = mol.GetConformer()
    pos, types = [], []
    for feat in _factory().GetFeaturesForMol(mol):
        family = feat.GetFamily()
        if family == "LumpedHydrophobe":
            family = "Hydrophobe"
        idx = FAMILY_INDEX.get(family)
        if idx is None:                      # ZnBinder and anything unlisted
            continue
        p = feat.GetPos(conf.GetId())
        pos.append((p.x, p.y, p.z))
        types.append(idx)
    if not types:
        return None
    return Pharmacophore(np.asarray(pos, dtype=np.float64),
                         np.asarray(types, dtype=np.int64))


def from_ligand_file(path) -> Pharmacophore | None:
    """Points from a PDBbind ligand file, keeping its crystal coordinates."""
    from pathlib import Path

    from rdkit import Chem

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False)
    elif suffix == ".sdf":
        mol = next((m for m in Chem.SDMolSupplier(str(path), removeHs=False)
                    if m is not None), None)
    else:
        mol = Chem.MolFromMolFile(str(path), removeHs=False)
    return from_mol(mol)
