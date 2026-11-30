from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

logger = logging.getLogger(__name__)

ATOM_FEAT_DIM = 7  # len(_atom_features) output
BOND_FEAT_DIM = 7  # len(_bond_features) output

# Elements one-hot encoded by the rich featuriser, in order. Anything else
# lands in a shared "other" slot.
_RICH_ELEMENTS = (6, 7, 8, 16, 9, 17, 35, 53, 15)   # C N O S F Cl Br I P
ATOM_FEAT_DIM_RICH = 25  # len(_atom_features(..., rich=True)) output


@dataclass
class GraphArrays:
    """Framework-agnostic molecular graph representation."""

    node_features: list[list[float]]
    edge_index: list[tuple[int, int]]
    edge_features: list[list[float]]


def _require_rdkit():
    try:
        from rdkit import Chem  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on optional dependency
        raise ImportError(
            "RDKit is required for molecular graph featurization. "
            "Install with `pip install rdkit` (or `pip install caddack[gnn]`)."
        ) from exc
    return Chem


def _atom_features(atom, rich: bool = False) -> list[float]:
    """Compact atom-level feature vector from common medicinal chemistry priors.

    With ``rich=True``, appends 18 further features. The motivation is that the
    seven base features hand the network *magnitudes* where it needs
    *identities*: atomic number arrives as 6, 7, 8 and hybridization as the
    integer value of an enum, so "oxygen" is encoded as "one more than
    nitrogen". A GINE MLP can learn to carve that axis into bins, but it is
    being asked to spend capacity on something a one-hot gives for free — and
    it has only ~3k complexes to do it with.

    The additions are:

    * one-hot element over :data:`_RICH_ELEMENTS` plus an "other" slot (10),
      replacing the ordinal reading of atomic number;
    * one-hot hybridization, SP/SP2/SP3 plus other (4), likewise;
    * H-bond donor and acceptor flags (2) under the usual crude definition —
      N/O carrying a hydrogen donates, N/O without a positive formal charge
      accepts. Binding is largely about these two and the base features only
      imply them;
    * Gasteiger partial charge (1), clipped to [-1, 1]. Electrostatics are the
      one major term no other feature here even approximates;
    * Crippen logP atomic contribution (1), a per-atom hydrophobicity that the
      descriptor tower only sees summed over the whole molecule.

    Gasteiger charges and Crippen contributions must be precomputed on the
    parent molecule; :func:`smiles_to_graph_arrays` does that once per
    molecule and stashes them on the atom's property dict.
    """
    Chem = _require_rdkit()

    atomic_num = atom.GetAtomicNum()
    degree = atom.GetDegree()
    formal_charge = atom.GetFormalCharge()
    aromatic = float(atom.GetIsAromatic())
    hybridization = float(int(atom.GetHybridization()))
    num_h = float(atom.GetTotalNumHs())
    in_ring = float(atom.IsInRing())
    base = [
        float(atomic_num),
        float(degree),
        float(formal_charge),
        aromatic,
        hybridization,
        num_h,
        in_ring,
    ]
    if not rich:
        return base

    elem_onehot = [1.0 if atomic_num == e else 0.0 for e in _RICH_ELEMENTS]
    elem_onehot.append(0.0 if atomic_num in _RICH_ELEMENTS else 1.0)

    hyb = atom.GetHybridization()
    hyb_onehot = [
        float(hyb == Chem.rdchem.HybridizationType.SP),
        float(hyb == Chem.rdchem.HybridizationType.SP2),
        float(hyb == Chem.rdchem.HybridizationType.SP3),
    ]
    hyb_onehot.append(0.0 if any(hyb_onehot) else 1.0)

    is_no = atomic_num in (7, 8)
    donor = float(is_no and num_h > 0)
    acceptor = float(is_no and formal_charge <= 0)

    # RDKit writes NaN for atoms whose charge did not converge; a NaN here
    # silently poisons every gradient in the batch, so it has to be caught.
    try:
        charge = float(atom.GetDoubleProp("_GasteigerCharge"))
    except (KeyError, RuntimeError):
        charge = 0.0
    if charge != charge or charge in (float("inf"), float("-inf")):
        charge = 0.0
    charge = max(-1.0, min(1.0, charge))

    try:
        logp = float(atom.GetDoubleProp("_CrippenLogP"))
    except (KeyError, RuntimeError):
        logp = 0.0
    if logp != logp:
        logp = 0.0

    return base + elem_onehot + hyb_onehot + [donor, acceptor, charge, logp]


def _bond_features(bond) -> list[float]:
    Chem = _require_rdkit()
    bt = bond.GetBondType()
    bt_single = float(bt == Chem.rdchem.BondType.SINGLE)
    bt_double = float(bt == Chem.rdchem.BondType.DOUBLE)
    bt_triple = float(bt == Chem.rdchem.BondType.TRIPLE)
    bt_aromatic = float(bt == Chem.rdchem.BondType.AROMATIC)
    conjugated = float(bond.GetIsConjugated())
    in_ring = float(bond.IsInRing())
    stereo = float(int(bond.GetStereo()))
    return [bt_single, bt_double, bt_triple, bt_aromatic, conjugated, in_ring, stereo]


def smiles_to_graph_arrays(smiles: str, rich: bool = False) -> GraphArrays:
    """Featurise one SMILES into a framework-agnostic graph.

    ``rich=True`` widens the node features from :data:`ATOM_FEAT_DIM` to
    :data:`ATOM_FEAT_DIM_RICH`; see :func:`_atom_features`. It is off by default
    because the width is baked into every trained checkpoint, so flipping it
    would invalidate them.
    """
    Chem = _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    if mol.GetNumAtoms() == 0:
        # e.g. the empty string parses to a valid 0-atom Mol; reject it so
        # build_pyg_dataset's skip_invalid path can drop the row cleanly.
        raise ValueError(f"SMILES has no atoms: {smiles!r}")

    if rich:
        # Both are per-molecule computations that write onto the atoms, so they
        # run once here rather than per atom in the featuriser.
        from rdkit.Chem import Crippen, rdPartialCharges  # type: ignore

        try:
            rdPartialCharges.ComputeGasteigerCharges(mol)
        except Exception:  # pragma: no cover - rare valence failures
            logger.debug("Gasteiger charges failed for %r; using 0.0", smiles)
        try:
            for atom, (logp, _mr) in zip(mol.GetAtoms(),
                                         Crippen._GetAtomContribs(mol)):
                atom.SetDoubleProp("_CrippenLogP", float(logp))
        except Exception:  # pragma: no cover - rare typing failures
            logger.debug("Crippen contributions failed for %r; using 0.0", smiles)

    node_features = [_atom_features(atom, rich=rich) for atom in mol.GetAtoms()]

    edge_index: list[tuple[int, int]] = []
    edge_features: list[list[float]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = _bond_features(bond)
        edge_index.extend([(i, j), (j, i)])
        edge_features.extend([feat, feat])

    return GraphArrays(
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
    )


def graphs_from_smiles(smiles_list: Sequence[str]) -> list[GraphArrays]:
    return [smiles_to_graph_arrays(s) for s in smiles_list]


def to_pyg_data(graph: GraphArrays, y: float | int | None = None):
    """Convert :class:`GraphArrays` to torch-geometric ``Data`` lazily."""

    try:
        import torch
        from torch_geometric.data import Data  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency path
        raise ImportError(
            "PyTorch + torch-geometric are required for GNN training."
        ) from exc

    x = torch.tensor(graph.node_features, dtype=torch.float)
    if graph.edge_index:
        edge_index = torch.tensor(graph.edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(graph.edge_features, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, BOND_FEAT_DIM), dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if y is not None:
        data.y = torch.tensor([y], dtype=torch.float)
    return data


def build_pyg_dataset(
    smiles: Sequence[str],
    targets: Sequence[float | int],
    skip_invalid: bool = True,
):
    """Build a list of torch-geometric ``Data`` objects from SMILES + targets.

    Real-world datasets (e.g. MoleculeNet) contain a handful of SMILES that
    RDKit cannot parse. When ``skip_invalid`` is True (default) such rows are
    dropped with a warning instead of raising, so a single bad row does not
    abort training. Set ``skip_invalid=False`` to restore strict behaviour.
    """
    if len(smiles) != len(targets):
        raise ValueError("smiles and targets must have equal length")
    dataset = []
    n_skipped = 0
    for s, y in zip(smiles, targets):
        try:
            graph = smiles_to_graph_arrays(s)
        except ValueError:
            if not skip_invalid:
                raise
            n_skipped += 1
            continue
        dataset.append(to_pyg_data(graph, y=y))
    if n_skipped:
        warnings.warn(
            f"build_pyg_dataset skipped {n_skipped} unparseable SMILES "
            f"out of {len(smiles)}.",
            stacklevel=2,
        )
    return dataset
