#!/usr/bin/env python3
"""Train the two-tower Bayesian affinity model and export the fusion demo page's data.

Produces ``docs/fusion.json``: per-complex predictions with their uncertainty
decomposition on a held-out scaffold split, plus 3D coordinates for a subset of
complexes so the page can show the actual binding site.

    # one-time, ~2 GB download and a few minutes of parsing
    python scripts/benchmark_pdbbind.py --data-dir /path/to/pdbbind --download --build

    python scripts/build_fusion_demo.py --data-dir /path/to/pdbbind --epochs 25

Unlike the solubility demo, this model is *not* evaluated in the browser. It
needs a protein-ligand complex with 3D coordinates, which a visitor cannot
supply by typing, and the Bayesian head needs Monte Carlo sampling over weight
posteriors. So the page is an explorer over precomputed predictions, and it says
so. What it shows that a static table could not: whether the uncertainty the
model reports actually tracks the errors it makes.

Training resumes from ``<prefix>_ckpt.pt`` so a long run can be interrupted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_NAME = "pdbbind_examples.pkl"


def build_pairs(examples, y_mean, y_std, with_neighbors: bool = True,
                vina_lookup=None, vina_stats=None, rich_atoms: bool = False,
                extended_neighbors: bool = False, fp_bits: int = 0,
                with_rotors: bool = False):
    """Tensorise complexes, keeping examples and pairs aligned.

    The benchmark script drops unparseable rows without recording which, which
    is fine when only aggregate metrics are wanted. Here every prediction has to
    be attributable to a named PDB entry, so the surviving examples come back
    alongside their tensors.
    """
    import torch

    from caddack.gnn.datasets import smiles_to_graph_arrays, to_pyg_data
    from caddack.gnn.train import _build_geo_pyg
    from caddack.qsar.descriptors import mol_to_ecfp_array, parse_smiles

    pairs, kept = [], []
    for ex in examples:
        try:
            lig = to_pyg_data(
                smiles_to_graph_arrays(ex.ligand_smiles, rich=rich_atoms),
                y=ex.affinity)
            geo = _build_geo_pyg(ex, with_neighbors=with_neighbors,
                                 extended_neighbors=extended_neighbors)
            if fp_bits:
                mol = parse_smiles(ex.ligand_smiles)
                if mol is None:
                    continue
                bits = np.unpackbits(mol_to_ecfp_array(mol, n_bits=fp_bits))
                # The fingerprint rides on the geometry graph because the head
                # reads its per-complex inputs off that batch; it is a property
                # of the ligand either way.
                geo.fp = torch.tensor(bits[None, :], dtype=torch.float)
            if with_rotors:
                # The physics head divides its energy sum by an entropy term, so
                # that binding more atoms is not automatically binding harder.
                # Rotatable bonds are the standard proxy, as in Vina's rotor
                # penalty. Counted here because RDKit is available on this side
                # of the pipeline and the geometry record carries no bond orders.
                from rdkit.Chem import Descriptors

                mol = parse_smiles(ex.ligand_smiles)
                n_rot = (0.0 if mol is None
                         else float(Descriptors.NumRotatableBonds(mol)))
                geo.n_rotor = torch.tensor([n_rot], dtype=torch.float)
            geo.y = torch.tensor([(float(ex.affinity) - y_mean) / y_std], dtype=torch.float)
            if vina_lookup is not None:
                raw = vina_lookup.get(ex.pdb_id)
                if raw is None:
                    continue
                mean, sd = vina_stats
                # Standardised with train statistics: the terms span very
                # different magnitudes (gauss1 in the hundreds, vina_inter
                # around -10) and would otherwise swamp the tower outputs.
                geo.gfeat = torch.tensor(
                    ((np.asarray(raw, dtype=float) - mean) / sd)[None, :],
                    dtype=torch.float)
        except Exception:
            continue
        pairs.append((lig, geo))
        kept.append(ex)
    return pairs, kept


def complex_vina_terms(data_dir: Path, pdb_id: str, cutoff: float = 8.0,
                       with_contacts: bool = False, smiles: str | None = None):
    """Vina's interaction terms for one complex, from the raw pocket file.

    Deliberately not from the cached GeometryRecord: that keeps only ATOM
    records within 6 A, dropping cofactors and metals and truncating the
    longer-range gauss2 term. Measured against affinity, the cache gives
    r = 0.26 and the raw files 0.47, so the difference is not cosmetic.
    """
    import numpy as np

    from caddack.docking.scoring import TERM_NAMES, contact_features, vina_terms
    from caddack.gnn.geometry import load_ligand, parse_pdb_atoms
    from caddack.qsar.descriptors import mol_to_basic_features, smiles_to_mol_clean
    from caddack.qsar.train_qsar import NUM_DESC

    base = data_dir / "v2015" / pdb_id
    protein = parse_pdb_atoms(base / f"{pdb_id}_pocket.pdb")
    ligand = load_ligand(base / f"{pdb_id}_ligand.mol2")
    if not protein or not ligand:
        return None
    lig_pos = np.array([[a.x, a.y, a.z] for a in ligand])
    lig_z = [a.atomic_num for a in ligand]
    pro_pos = np.array([[a.x, a.y, a.z] for a in protein])
    pro_z = np.array([a.atomic_num for a in protein])
    near = np.sqrt(((pro_pos[:, None, :] - lig_pos[None, :, :]) ** 2).sum(-1)).min(1) <= cutoff
    z = list(lig_z) + list(pro_z[near])
    xyz = np.vstack([lig_pos, pro_pos[near]])
    t = vina_terms(z, xyz, n_ligand=len(lig_z))
    out = [t[k] for k in TERM_NAMES] + [t["vina_inter"]]
    if with_contacts:
        # Same 115 the descriptor baseline uses, so the comparison is like for
        # like: six descriptors, six Vina terms, a hundred binned contact counts.
        mol = smiles_to_mol_clean(smiles) if smiles else None
        if mol is None:
            return None
        desc = mol_to_basic_features(mol)
        out = [desc[k] for k in NUM_DESC] + out
        out += contact_features(z, xyz, n_ligand=len(lig_z)).tolist()
    return out


def structure_payload(ex, decimals: int = 2) -> dict:
    """Coordinates for the 3D viewer: ligand atoms first, then pocket."""
    Z_SYMBOL = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 12: "Mg",
                14: "Si", 15: "P", 16: "S", 17: "Cl", 19: "K", 20: "Ca", 25: "Mn",
                26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 34: "Se",
                35: "Br", 53: "I"}
    geo = ex.geo
    xyz = []
    for (x, y, z) in geo.positions:
        xyz += [round(float(x), decimals), round(float(y), decimals), round(float(z), decimals)]
    return {
        "elements": [Z_SYMBOL.get(z, "C") for z in geo.atomic_nums],
        "xyz": xyz,
        "n_ligand": geo.n_ligand,
        "smiles": ex.ligand_smiles,
    }


def pick_showcase(records, n: int) -> list[str]:
    """Choose complexes spanning the range of behaviour.

    A random sample would mostly show typical cases. The interesting ones are the
    extremes: confident and right, confident and wrong, and openly uncertain.
    """
    by = {r["id"]: r for r in records}
    err = sorted(records, key=lambda r: abs(r["pred"] - r["measured"]))
    unc = sorted(records, key=lambda r: r["epi"] + r["ale"])
    k = max(1, n // 4)
    chosen: list[str] = []
    for group in (err[:k],                      # most accurate
                  err[-k:],                     # worst misses
                  unc[:k],                      # model claims confidence
                  unc[-k:]):                    # model admits doubt
        for r in group:
            if r["id"] not in chosen:
                chosen.append(r["id"])
    return [c for c in chosen if c in by][:n]


def _pocket_residues(data_dir: Path, pdb_id: str):
    """The residues lining one pocket, as (resname, resseq) pairs.

    Identity by residue *name and number* rather than by element composition:
    two structures of the same protein share these, and 60-residue pockets do
    not match by chance. Measured on random pairs, median Jaccard is 0.009 and
    0.39% exceed 0.5 -- which is why the default threshold can be that low and
    still be far above noise. An earlier attempt using element composition
    failed precisely because it could not beat its own random-pair control.
    """
    f = data_dir / "v2015" / pdb_id / f"{pdb_id}_pocket.pdb"
    if not f.exists():
        return None
    return {(line[17:20].strip(), line[22:26].strip())
            for line in f.read_text().splitlines()
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 27} or None


def _union_groups(n: int, pairs):
    """Single-linkage groups over ``n`` items given connected pairs."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]        # path halving
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return [find(i) for i in range(n)]


def _protein_pairs(examples, data_dir: Path, threshold: float):
    """Indices of example pairs whose pockets are the same protein.

    Candidates come from an inverted residue index rather than all pairs: a
    pocket can only match another that shares at least one (resname, resseq),
    so the quadratic sweep is avoided.
    """
    sets = [_pocket_residues(data_dir, ex.pdb_id) for ex in examples]
    by_res: dict = {}
    for i, s in enumerate(sets):
        for key in s or ():
            by_res.setdefault(key, []).append(i)
    pairs = []
    for i, s in enumerate(sets):
        if not s:
            continue
        cand: set = set()
        for key in s:
            cand.update(by_res.get(key, ()))
        for j in cand:
            if j <= i or not sets[j]:
                continue
            inter = len(s & sets[j])
            if inter and inter / len(s | sets[j]) >= threshold:
                pairs.append((i, j))
    return pairs, sum(1 for s in sets if not s)


def _scaffold_keys(examples):
    """Per-index Bemis-Murcko scaffold key, or None where RDKit failed."""
    from caddack.qsar import canonicalize_smiles
    from caddack.qsar.split import murcko_scaffold

    keys = []
    for ex in examples:
        try:
            keys.append(murcko_scaffold(canonicalize_smiles(ex.ligand_smiles)))
        except Exception:
            keys.append(None)
    return keys


def _scaffold_pairs(examples):
    """Indices of example pairs sharing a Bemis-Murcko scaffold."""
    from caddack.qsar import canonicalize_smiles
    from caddack.qsar.split import murcko_scaffold

    by_scaf: dict = {}
    for i, ex in enumerate(examples):
        try:
            key = murcko_scaffold(canonicalize_smiles(ex.ligand_smiles))
        except Exception:
            key = None
        if key:
            by_scaf.setdefault(key, []).append(i)
    pairs = []
    for members in by_scaf.values():
        first = members[0]
        for other in members[1:]:
            pairs.append((first, other))
    return pairs


def grouped_split(examples, data_dir: Path, mode: str, test_size: float,
                  seed: int, threshold: float):
    """Split so that whole similarity groups fall on one side.

    Why this exists. A Bemis-Murcko scaffold split controls ligand novelty and
    nothing else, and in PDBbind protein overlap is the bigger leak by a factor
    of six: filtering the general set against a test set drops 1,887 complexes
    for sharing a test pocket against 293 for sharing a test scaffold. So the
    scaffold split constrains the less important variable, and a model can still
    meet a test protein it was trained on with a different ligand.

    This matters beyond honesty about one number. Leak-aware benchmarks report
    that method *rankings* reverse between canonical and no-leak splits -- the
    same prior that helps in-distribution can hurt out of it -- so a conclusion
    drawn on the easy split is not transferable to the hard one. Every arm
    measured in this project so far used ``scaffold``.

    ``protein`` groups pockets at ``threshold`` Jaccard over lining residues.
    ``both`` takes that same protein-disjoint test set and then removes training
    complexes whose ligand shares a scaffold with any test ligand, which is the
    construction ``scripts/protein_split.py`` uses for the random forest, so the
    two models' numbers are comparable.

    It is *not* done by merging the two relations and clustering the union.
    Single linkage over "shares a protein" plus "shares a scaffold" chains
    through both: A shares a pocket with B, B shares a scaffold with C, and the
    component grows until it swallows the set. Measured here, that produced 833
    groups whose largest held 1,945 of 3,699 complexes -- 53%. The giant
    component cannot fit in a 20% test target, so it lands wholly in train and
    the test set is drawn from the leftover small groups, which are the atypical
    complexes. That is a biased test set rather than a strict one, and the r it
    reports is not comparable to anything.
    """
    import random

    n = len(examples)
    pairs, missing = _protein_pairs(examples, data_dir, threshold)
    groups = _union_groups(n, pairs)

    by_group: dict = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    keys = sorted(by_group)
    random.Random(seed).shuffle(keys)

    # Whole groups only: trimming a group to hit the target is precisely the
    # leak this split exists to prevent. Two passes, so the achieved size lands
    # near the target without ever splitting a group. The first takes shuffled
    # groups that still fit; the second tops up with the smallest of what is
    # left. Every group is smaller than the target on the full set (largest 127
    # against a target of 740), so nothing is systematically excluded.
    target = int(round(test_size * n))
    test: list = []
    taken: set = set()
    for k in keys:
        if len(test) + len(by_group[k]) <= target:
            test.extend(by_group[k])
            taken.add(k)
    if len(test) < 0.9 * target:
        for k in sorted((k for k in keys if k not in taken),
                        key=lambda k: len(by_group[k])):
            if len(test) >= target:
                break
            test.extend(by_group[k])
            taken.add(k)
    train = [i for k in keys if k not in taken for i in by_group[k]]
    largest = max(len(v) for v in by_group.values())
    dropped = 0
    if mode == "both":
        # Test set stays the protein-disjoint one; scaffold leakage comes out of
        # train. Fewer training rows lower the score on their own, so a drop
        # count is printed: protein_split.py runs a same-size random-drop
        # control alongside, and the difference there is the leakage proper.
        scaf = _scaffold_keys(examples)
        test_scaf = {scaf[i] for i in test if scaf[i] is not None}
        keep = [i for i in train if scaf[i] not in test_scaf]
        dropped = len(train) - len(keep)
        train = keep
    print(f"  {mode} split: {len(by_group)} protein groups over {n} complexes "
          f"(largest {largest}, {missing} without a pocket file); "
          f"train={len(train)} test={len(test)} "
          f"achieved={len(test) / max(n, 1):.3f}"
          + (f"; {dropped} training complexes dropped for sharing a test scaffold"
             if mode == "both" else ""))
    return sorted(train), sorted(test)


def _filter_pretrain_pool(general_ex, test_ex, data_dir: Path, threshold: float):
    """General-set complexes that leak nothing about the test set.

    Drops a complex if its ligand shares a Bemis-Murcko scaffold with any test
    ligand, or if its pocket matches any test pocket above ``threshold``
    Jaccard. Both filters are needed: the scaffold split controls ligands only,
    and protein-level overlap separately accounts for about 0.047 in r.
    """
    from caddack.qsar import canonicalize_smiles
    from caddack.qsar.split import murcko_scaffold

    def scaf(s):
        if not s:
            return None
        return murcko_scaffold(s) or canonicalize_smiles(s) or s

    test_scaffolds = {s for s in (scaf(e.ligand_smiles) for e in test_ex) if s}

    # Invert the test pockets by residue so each candidate is only compared
    # against test pockets it could plausibly match. All-pairs would be
    # 8139 x 740 set intersections.
    test_pockets, by_residue = {}, {}
    for e in test_ex:
        r = _pocket_residues(data_dir, e.pdb_id)
        if r is None:
            continue
        test_pockets[e.pdb_id] = r
        for key in r:
            by_residue.setdefault(key, set()).add(e.pdb_id)

    kept, drop_scaffold, drop_protein, no_pocket = [], 0, 0, 0
    for ex in general_ex:
        if scaf(ex.ligand_smiles) in test_scaffolds:
            drop_scaffold += 1
            continue
        r = _pocket_residues(data_dir, ex.pdb_id)
        if r is None:
            # Cannot prove it is disjoint, so do not use it.
            no_pocket += 1
            continue
        candidates: set = set()
        for key in r:
            candidates.update(by_residue.get(key, ()))
        if any(len(r & test_pockets[c]) / len(r | test_pockets[c]) >= threshold
               for c in candidates):
            drop_protein += 1
            continue
        kept.append(ex)

    print(f"  pretraining pool: {len(kept)} of {len(general_ex)} general-set "
          f"complexes (dropped {drop_scaffold} sharing a test scaffold, "
          f"{drop_protein} sharing a test protein at Jaccard >= {threshold}, "
          f"{no_pocket} with no pocket file)")
    return kept


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="directory holding the cached pdbbind_examples.pkl")
    # Two checkpoints out of one codebase, because the two pages ask the model
    # different questions and the settings that answer one cost the other.
    #
    #   affinity  predicts a pK for a crystal structure. The parity plot, the
    #             reliability curve and the applicability domain all read this.
    #   pose      ranks poses of one complex against each other, which is what
    #             a pocket-to-ligand generator needs and what a random forest on
    #             fixed descriptors structurally cannot do at all. The decoy
    #             hinge buys that and costs roughly 0.02 in r, so it is the
    #             right trade for this page and the wrong one for the other.
    #
    # The role only sets defaults; an explicit flag still wins.
    ap.add_argument("--role", choices=("affinity", "pose"), default="affinity",
                    help="which page's checkpoint to build. 'affinity' predicts "
                         "pK for crystal structures; 'pose' adds the decoy hinge "
                         "so the score responds to coordinates, for ranking "
                         "generated poses.")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: docs/fusion.json, or docs/fusion_pose.json "
                         "with --role pose")
    ap.add_argument("--prefix", default=None,
                    help="default: fusion_demo, or fusion_pose with --role pose")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    # The N << P regime makes the KL term dominate the likelihood; tempering it
    # accounted for most of the achievable R2 on this split.
    ap.add_argument("--kl-weight", type=float, default=0.01)
    ap.add_argument("--kl-warmup", type=int, default=5)
    ap.add_argument("--prior-sigma", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--mc-samples", type=int, default=30)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0,
                    help="controls the scaffold split; keep it fixed when "
                         "training ensemble members, or they are scored on "
                         "different test sets and cannot be compared")
    ap.add_argument("--init-seed", type=int, default=None,
                    help="weight initialisation and batch shuffling, separate "
                         "from the split. Defaults to --seed. Vary this to build "
                         "a deep ensemble.")
    ap.add_argument("--neighbor-features", dest="neighbor_features",
                    action="store_true", default=True,
                    help="give the geometry tower first-neighbour chemistry and a "
                         "ligand/pocket flag (default)")
    ap.add_argument("--no-neighbor-features", dest="neighbor_features",
                    action="store_false",
                    help="element identity only, the original behaviour")
    ap.add_argument("--no-mc-dropout", dest="mc_dropout", action="store_false",
                    default=True,
                    help="sample only the Bayesian head, leaving the encoders "
                         "deterministic (reproduces the rho=0.07 result)")
    ap.add_argument("--calibration-frac", type=float, default=0.0,
                    help="fraction of TRAIN held out, by scaffold, to fit a linear "
                         "rescale of the predictions. Off by default: measured at "
                         "0.15 it cost more than it returned, dropping r from 0.648 "
                         "to 0.592 by removing 444 training complexes, while the "
                         "fitted slope came out at 1.01 and changed almost nothing. "
                         "Least-squares rescaling is slope = r * sd(y)/sd(pred), so "
                         "with moderate correlation it keeps predictions compressed "
                         "on purpose -- only compression beyond that is recoverable, "
                         "and how much there is varies between runs")
    ap.add_argument("--contact-features", action="store_true",
                    help="give the head the full 115-feature set the descriptor "
                         "baseline uses -- descriptors, Vina terms and binned "
                         "contact counts. Implies --vina-features.")
    ap.add_argument("--vina-features", action="store_true",
                    help="hand Vina's five interaction terms to the Bayesian head "
                         "alongside the two towers. On a random forest these lift "
                         "r from 0.585 to 0.636 over nine descriptors alone, so "
                         "they carry signal the towers were not extracting")
    ap.add_argument("--bayesian-towers", action="store_true",
                    help="Give the encoders Gaussian weights too, not only the head. "
                         "Every MC draw then changes the representation, not just the "
                         "map applied to it. Costs KL on ~520k parameters.")
    ap.add_argument("--geo-readout", choices=["pair", "interaction", "sum"],
                    default="interaction",
                    help="'interaction' pools over protein-ligand contacts; 'sum' "
                         "pools an undifferentiated bag of atoms, which is a "
                         "learned atom count and was matched by nine descriptors")
    ap.add_argument("--ad-bits", type=int, default=1024,
                    help="fingerprint length for the applicability-domain signal")
    ap.add_argument("--fp-bits", type=int, default=0,
                    help="width of an ECFP4 fingerprint given to the model as a "
                         "third tower. Off by default. The network has never "
                         "been shown a fingerprint -- --ad-bits builds one only "
                         "for the applicability domain -- yet fingerprints plus "
                         "contacts beating either alone (p=0.006) is the "
                         "best-supported result in this project.")
    ap.add_argument("--fp-hidden", type=int, default=128,
                    help="width of the deterministic encoder the fingerprint "
                         "passes through before reaching the Bayesian head")
    ap.add_argument("--rich-atom-features", action="store_true",
                    help="widen ligand atom features from 7 to 25: one-hot "
                         "element and hybridization instead of their ordinal "
                         "values, H-bond donor/acceptor flags, Gasteiger charge "
                         "and per-atom Crippen logP")
    ap.add_argument("--extended-neighbors", action="store_true",
                    help="widen geometry node features from 9 to 13, adding "
                         "donor/acceptor flags and burial counts at 4.5 and 8 A")
    ap.add_argument("--deterministic-head", action="store_true",
                    help="replace the Bayesian head with a plain MLP and drop "
                         "the KL entirely, leaving heteroscedastic NLL. The "
                         "variational head's epistemic uncertainty does not "
                         "track error (rho -0.08 against +0.207 for forest tree "
                         "spread) and its prior demonstrably fights the fit.")
    ap.add_argument("--val-frac", type=float, default=0.0,
                    help="fraction of TRAIN held out by scaffold for checkpoint "
                         "selection. Off by default to keep comparisons with "
                         "earlier runs honest. Without it the checkpoint is "
                         "chosen on TRAINING loss, i.e. effectively the last "
                         "epoch, and nothing can be tuned without reading test.")
    ap.add_argument("--pose-jitter", type=float, default=0.0,
                    help="sigma in A of Gaussian coordinate noise added to each "
                         "training complex, label unchanged")
    ap.add_argument("--decoy-margin", type=float, default=None,
                    help="weight of a hinge requiring the crystal pose to score "
                         "above a rigidly displaced one. Asserts an ordering "
                         "only, never a pK for a pose nobody measured. "
                         "Default: 0.5 with --role pose, 0.0 otherwise.")
    ap.add_argument("--decoy-shift", type=float, default=3.0,
                    help="how far, in A, the decoy ligand is translated")
    ap.add_argument("--split-mode", choices=("scaffold", "protein", "both"),
                    default="scaffold",
                    help="what the held-out set is novel in. 'scaffold': new "
                         "ligand chemistry, the default and what every arm in "
                         "this project has used. 'protein': new pockets, "
                         "clustered at --protein-jaccard. 'both': neither "
                         "shared, the strictest. Protein overlap in PDBbind is "
                         "6x the ligand overlap, so 'scaffold' constrains the "
                         "smaller leak and its numbers are the optimistic ones.")
    ap.add_argument("--physics-head", action="store_true",
                    help="predict affinity as a sum over protein-ligand atom "
                         "pairs of Lennard-Jones, hydrogen-bond, hydrophobic and "
                         "metal terms whose parameters the network emits, after "
                         "PIGNet, instead of regressing it from a pooled vector. "
                         "Makes the score respond to coordinates by construction. "
                         "Expect pose discrimination to improve and r to stay put.")
    # On by default, on the measurement. Cutting mu off from the Vina terms cost
    # 0.210 in r (0.440 against the baseline's 0.650); adding them back as a
    # linear term recovers 0.151 of that, landing at 0.591, while the learned
    # pose margin stays physically scaled at +0.865 pK. The worry that a
    # crystal-pose-constant term would dilute the pose signal is real but small:
    # pose accuracy goes 0.930 to 0.846, for three times the affinity gain.
    ap.add_argument("--physics-offset", dest="physics_offset",
                    action="store_true", default=True,
                    help="add a learned linear term in the Vina features to the "
                         "physics energy (default). Recovers most of the "
                         "accuracy the pairwise-only mean gives up.")
    ap.add_argument("--no-physics-offset", dest="physics_offset",
                    action="store_false",
                    help="pairwise energy only. The Vina terms are precomputed "
                         "for the crystal pose, so they are constant under "
                         "displacement; removing them makes the mean a pure "
                         "function of coordinates, at a cost of about 0.15 in r.")
    ap.add_argument("--pose-mc", type=int, default=4,
                    help="weight draws averaged per pose comparison. Each draw "
                         "scores the native and the decoy under the SAME "
                         "weights, so the posterior width cancels out of the "
                         "comparison instead of being added to it.")
    ap.add_argument("--pose-sweep", action="store_true",
                    help="also score decoys over a range of displacements. "
                         "Distinguishes a pose scorer, which penalises smoothly "
                         "with distance, from a detector that only notices that "
                         "coordinates were perturbed at all.")
    ap.add_argument("--pose-controls", type=int, default=4,
                    help="untrained twins averaged for the pose-discrimination "
                         "control. One is not enough: a single twin's margin "
                         "ranged over 2.5 pK across measured inits, which swamps "
                         "the effect being corrected for.")
    ap.add_argument("--pretrain-general", action="store_true",
                    help="pretrain on the general set before fine-tuning on "
                         "refined. The cache holds 8139 general-set complexes "
                         "beyond the 3699 refined ones. Complexes sharing a test "
                         "ligand scaffold or a test protein group are dropped "
                         "first; the test set is untouched, so numbers stay "
                         "comparable with every other run.")
    ap.add_argument("--pretrain-epochs", type=int, default=0,
                    help="epochs on the general set before fine-tuning "
                         "(defaults to --epochs when --pretrain-general is set)")
    ap.add_argument("--limit", type=int, default=0,
                    help="use only the first N refined complexes (and N general "
                         "ones). For exercising the pipeline quickly; the "
                         "resulting metrics are meaningless.")
    ap.add_argument("--protein-jaccard", type=float, default=0.5,
                    help="pocket-residue Jaccard above which two complexes count "
                         "as the same protein when filtering the pretraining "
                         "set. Random pairs have median 0.009 and 0.39%% exceed "
                         "0.5, so this is far above chance.")
    ap.add_argument("--n-structures", type=int, default=28,
                    help="complexes shipped with 3D coordinates")
    args = ap.parse_args(argv)

    # Resolve the role's defaults. Only values left unset are filled in, so an
    # explicit flag always wins over the role.
    _pose_role = args.role == "pose"
    if args.decoy_margin is None:
        args.decoy_margin = 0.5 if _pose_role else 0.0
    if args.out is None:
        args.out = REPO_ROOT / "docs" / (
            "fusion_pose.json" if _pose_role else "fusion.json")
    if args.prefix is None:
        args.prefix = "fusion_pose" if _pose_role else "fusion_demo"
    if _pose_role:
        # The sweep is the only evidence that separates a pose scorer from a
        # detector of tampered coordinates, so this role always reports it.
        args.pose_sweep = True
    print(f"  role: {args.role} (decoy margin {args.decoy_margin}) -> {args.out}")

    import torch
    from torch_geometric.data import Batch
    from torch_geometric.loader import DataLoader

    from caddack.gnn.bayes import elbo_loss
    from caddack.gnn.datasets import ATOM_FEAT_DIM, ATOM_FEAT_DIM_RICH
    from caddack.gnn.geometry import NEIGHBOR_FEAT_DIM, NEIGHBOR_FEAT_DIM_EXTENDED
    from caddack.gnn.models import FusionAffinityNet
    from caddack.gnn.pose import displace_ligand, jitter_positions, margin_loss
    from caddack.qsar.applicability import SimilarityAD
    from caddack.qsar.descriptors import mol_to_ecfp_array, parse_smiles
    from caddack.qsar.split import scaffold_split

    # The split seed and the initialisation seed are deliberately separate: an
    # ensemble needs different weights on the *same* held-out set.
    init_seed = args.seed if args.init_seed is None else args.init_seed
    torch.manual_seed(init_seed)
    with open(args.data_dir / CACHE_NAME, "rb") as fh:
        all_examples = pickle.load(fh)
    examples = [e for e in all_examples if getattr(e, "is_refined", True)]
    general_ex = [e for e in all_examples if not getattr(e, "is_refined", True)]
    if args.limit:
        examples = examples[: args.limit]
        general_ex = general_ex[: args.limit]
        print(f"  --limit {args.limit}: SMOKE TEST, metrics are meaningless")
    print(f"  refined complexes: {len(examples)}")
    if args.pretrain_general:
        print(f"  general-set complexes available: {len(general_ex)}")

    # How the held-out set is chosen, which decides what every number below
    # means. "scaffold" makes test ligands chemically novel and says nothing
    # about their proteins; "protein" makes test pockets novel and says nothing
    # about their ligands; "both" is the strict one. See grouped_split.
    frame = pd.DataFrame({"smiles": [e.ligand_smiles for e in examples]})
    report = None
    if args.split_mode == "scaffold":
        tr_idx, te_idx, report = scaffold_split(frame, smiles_col="smiles",
                                                test_size=args.test_size,
                                                seed=args.seed,
                                                return_report=True)
    else:
        tr_idx, te_idx = grouped_split(examples, args.data_dir,
                                       args.split_mode, args.test_size,
                                       args.seed, args.protein_jaccard)
    train_ex = [examples[i] for i in tr_idx]
    test_ex = [examples[i] for i in te_idx]

    # Carve the calibration slice out of TRAIN, by scaffold, and keep it out of
    # the gradient updates. Fitting the rescale on data the model trained on
    # would read a shrinkage smaller than the one it shows on unseen complexes,
    # and under-correct; fitting it on test would simply be cheating.
    calib_ex: list = []
    if args.calibration_frac > 0:
        sub = pd.DataFrame({"smiles": [e.ligand_smiles for e in train_ex]})
        fit_idx, cal_idx = scaffold_split(sub, smiles_col="smiles",
                                          test_size=args.calibration_frac,
                                          seed=args.seed)
        calib_ex = [train_ex[i] for i in cal_idx]
        train_ex = [train_ex[i] for i in fit_idx]
        print(f"  calibration slice: {len(calib_ex)} held out of train, "
              f"{len(train_ex)} left to train on")
    # A second scaffold slice out of TRAIN, for choosing the checkpoint. Without
    # it the "best" checkpoint is the one with the lowest TRAINING loss, which
    # after the KL ramp is simply the last epoch -- so there is no way to stop
    # early, and no way to compare two settings without reading the test set.
    # Kept small: the calibration experiment showed a 15% slice cost 0.056 in r
    # purely by removing training complexes, and that cost applies here too.
    val_ex: list = []
    if args.val_frac > 0:
        sub = pd.DataFrame({"smiles": [e.ligand_smiles for e in train_ex]})
        fit_idx, val_idx = scaffold_split(sub, smiles_col="smiles",
                                          test_size=args.val_frac,
                                          seed=args.seed + 7919)
        val_ex = [train_ex[i] for i in val_idx]
        train_ex = [train_ex[i] for i in fit_idx]
        print(f"  validation slice: {len(val_ex)} held out of train, "
              f"{len(train_ex)} left to train on")
    if report is not None:
        print(f"  scaffold split: train={len(train_ex)} test={len(test_ex)} "
              f"achieved={report.achieved_test_size:.3f} "
              f"groups={report.n_scaffold_groups}")

    # Filter the pretraining pool against the test set before anything is
    # tensorised. Two kinds of overlap matter and both have to go: a general-set
    # complex whose ligand shares a Bemis-Murcko scaffold with a test ligand,
    # and one whose pocket is the same protein as a test pocket. Leaving either
    # in would let the pretraining stage see the answers.
    pretrain_ex: list = []
    if args.pretrain_general:
        pretrain_ex = _filter_pretrain_pool(
            general_ex, test_ex, args.data_dir, args.protein_jaccard)

    # Train-only statistics; standardising removes the offset the zero-mean
    # Bayesian prior otherwise leaves in the predictions.
    train_aff = np.array([e.affinity for e in train_ex], dtype=float)
    y_mean, y_std = float(train_aff.mean()), float(train_aff.std(ddof=1)) or 1.0
    print(f"  target standardisation: mean={y_mean:.3f} std={y_std:.3f}")

    nf = args.neighbor_features
    print(f"  geometry features: {'element + first neighbours' if nf else 'element only'}")

    vina_lookup, vina_stats, n_vina = None, None, 0
    if args.contact_features:
        args.vina_features = True
    if args.vina_features:
        # Parsing every pocket file takes about as long as a training epoch, so
        # the terms are cached: they depend only on the structures, never on the
        # split or the model, and this script is routinely resumed.
        cache = args.data_dir / ("structure_features.json" if args.contact_features
                                 else "vina_terms.json")
        vina_lookup = {}
        if cache.exists():
            vina_lookup = json.loads(cache.read_text())
            print(f"  vina terms: loaded {len(vina_lookup)} from {cache.name}")
        # Top the cache up rather than trusting it to be complete. The cache
        # shipped here was built over the refined set only, so every
        # general-set complex misses -- and build_pairs drops a complex with no
        # terms *silently*, which turned the whole pretraining stage into a
        # no-op that still printed a pool size and still trained.
        needed = [ex for ex in (list(examples) + list(pretrain_ex))
                  if ex.pdb_id not in vina_lookup]
        if needed:
            print(f"  vina terms: computing {len(needed)} missing "
                  f"(parsing pocket files, a few minutes)", flush=True)
            for ex in needed:
                terms = complex_vina_terms(
                    args.data_dir, ex.pdb_id,
                    with_contacts=args.contact_features, smiles=ex.ligand_smiles)
                if terms is not None:
                    vina_lookup[ex.pdb_id] = terms
            cache.write_text(json.dumps(vina_lookup))
            print(f"  vina terms: cached {len(vina_lookup)} total")
        if pretrain_ex:
            have = sum(1 for ex in pretrain_ex if ex.pdb_id in vina_lookup)
            if have < 0.5 * len(pretrain_ex):
                raise SystemExit(
                    f"only {have} of {len(pretrain_ex)} pretraining complexes "
                    "have interaction terms; they would be dropped silently "
                    "and the pretraining stage would do nothing")
        # Train-set statistics only; using the test set here would leak.
        train_rows = np.array([vina_lookup[e.pdb_id] for e in train_ex
                               if e.pdb_id in vina_lookup], dtype=float)
        mean = train_rows.mean(axis=0)
        sd = train_rows.std(axis=0, ddof=1)
        sd[sd == 0] = 1.0
        vina_stats = (mean, sd)
        n_vina = train_rows.shape[1]
        print(f"  vina terms: {n_vina} features standardised on train statistics")

    kw = {"with_neighbors": nf, "vina_lookup": vina_lookup, "vina_stats": vina_stats,
          "rich_atoms": args.rich_atom_features,
          "extended_neighbors": args.extended_neighbors,
          "fp_bits": args.fp_bits,
          "with_rotors": args.physics_head}
    train_pairs, _ = build_pairs(train_ex, y_mean, y_std, **kw)
    test_pairs, test_kept = build_pairs(test_ex, y_mean, y_std, **kw)
    calib_pairs, _ = build_pairs(calib_ex, y_mean, y_std, **kw) if calib_ex else ([], [])
    val_pairs, _ = build_pairs(val_ex, y_mean, y_std, **kw) if val_ex else ([], [])
    pretrain_pairs: list = []
    if pretrain_ex:
        # Standardised with the *refined* train statistics, not the general
        # set's own: the fine-tuning stage and the test set both live on the
        # refined scale, so a second scale here would make the pretrained
        # weights start from the wrong offset.
        pretrain_pairs, _ = build_pairs(pretrain_ex, y_mean, y_std, **kw)
        if len(pretrain_pairs) < 0.5 * len(pretrain_ex):
            raise SystemExit(
                f"only {len(pretrain_pairs)} of {len(pretrain_ex)} pretraining "
                "complexes tensorised; refusing to report a pretraining result "
                "based on a fraction of the pool")
    n_train = len(train_pairs)
    print(f"  tensorised: train={n_train} test={len(test_pairs)}"
          + (f" val={len(val_pairs)}" if val_pairs else "")
          + (f" pretrain={len(pretrain_pairs)}" if pretrain_pairs else ""))

    def collate(batch):
        ligs, geos = zip(*batch)
        return Batch.from_data_list(list(ligs)), Batch.from_data_list(list(geos))

    train_loader = DataLoader(train_pairs, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate)
    test_loader = DataLoader(test_pairs, batch_size=64, shuffle=False, collate_fn=collate)
    val_loader = (DataLoader(val_pairs, batch_size=64, shuffle=False,
                             collate_fn=collate) if val_pairs else None)

    geo_feat_dim = 0
    if nf:
        geo_feat_dim = (NEIGHBOR_FEAT_DIM_EXTENDED if args.extended_neighbors
                        else NEIGHBOR_FEAT_DIM)
    lig_in = ATOM_FEAT_DIM_RICH if args.rich_atom_features else ATOM_FEAT_DIM
    model = FusionAffinityNet.build(
        ligand_in_channels=lig_in, ligand_edge_dim=7, hidden_channels=args.hidden,
        num_gine_layers=3, num_geo_interactions=2, num_rbf=24, cutoff=6.0,
        geo_node_feat_dim=geo_feat_dim,
        geo_readout=args.geo_readout,
        bayesian_towers=args.bayesian_towers,
        global_feat_dim=n_vina,
        fp_dim=args.fp_bits, fp_hidden=args.fp_hidden,
        deterministic_head=args.deterministic_head,
        physics_head=args.physics_head, physics_offset=args.physics_offset,
        bayesian_hidden=[256, 128], prior_sigma=args.prior_sigma, dropout=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Every one of these changes a tensor shape or the objective, so a
    # checkpoint written under different settings cannot be resumed from. It
    # would either raise deep inside load_state_dict or, worse, load cleanly
    # and train something other than what was asked for.
    arch = {"hidden": args.hidden, "geo_feat_dim": geo_feat_dim,
            "lig_in": lig_in, "readout": args.geo_readout,
            "bayesian_towers": args.bayesian_towers, "n_vina": n_vina,
            "fp_bits": args.fp_bits, "fp_hidden": args.fp_hidden,
            "deterministic_head": args.deterministic_head,
            "physics_head": args.physics_head,
            "physics_offset": args.physics_offset,
            # Not architecture, but they decide which complexes are in the
            # training set, and this dict is what the resume guard compares. A
            # checkpoint trained on one split must not be resumed for another:
            # the weights would be fine and the data wrong, which is silent.
            "split_mode": args.split_mode,
            "split_seed": args.seed}

    def train_epochs(loader, n_epochs, label, n_for_kl, select_on_val):
        """Run ``n_epochs`` over ``loader``; return the best checkpoint path."""
        nonlocal_best = {"loss": float("inf")}
        best_path = f"{args.prefix}_{label}_best.pt"
        ckpt = f"{args.prefix}_{label}_ckpt.pt"
        start_epoch = 0
        if os.path.exists(ckpt):
            state = torch.load(ckpt, map_location="cpu")
            if state.get("arch") != arch:
                print(f"  {label}: checkpoint architecture differs from this "
                      "run's; starting fresh")
            else:
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["opt"])
                start_epoch = state["epoch"]
                nonlocal_best["loss"] = state.get("best_loss", float("inf"))
                print(f"  {label}: resumed from epoch {start_epoch}")

        for epoch in range(start_epoch, n_epochs):
            model.train()
            t0, total = time.perf_counter(), 0.0
            beta = args.kl_weight * min(1.0, (epoch + 1) / max(args.kl_warmup, 1))
            for lig_b, geo_b in loader:
                opt.zero_grad()
                pos = geo_b.pos
                base = (jitter_positions(pos, args.pose_jitter)
                        if args.pose_jitter > 0 else pos)
                geo_b.pos = base
                mu, log_var = model(lig_b, geo_b)
                loss = elbo_loss(mu, log_var, geo_b.y.view(-1), model.kl(),
                                 n_train=n_for_kl, kl_weight=beta)
                if args.decoy_margin > 0:
                    # Same ligand, same pocket, wrong pose. Node features are
                    # deliberately not recomputed, so the only thing that
                    # differs is geometry -- which is the whole point.
                    n_graphs = int(geo_b.batch.max()) + 1
                    geo_b.pos = displace_ligand(
                        base, geo_b.is_ligand, geo_b.batch, n_graphs,
                        shift=args.decoy_shift)
                    mu_decoy, _ = model(lig_b, geo_b)
                    loss = loss + args.decoy_margin * margin_loss(
                        mu, mu_decoy, margin=1.0)
                geo_b.pos = pos
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                total += loss.item()
            avg = total / max(len(loader), 1)

            # Selection metric. On validation it is plain NLL with no KL: the
            # KL is a property of the weights, not of held-out fit, and letting
            # it into the comparison would pick the epoch with the tamest
            # posterior rather than the one that generalises best.
            score, shown = avg, f"loss={avg:.4f}"
            if select_on_val and val_loader is not None:
                model.eval()
                with torch.no_grad():
                    vt, vn = 0.0, 0
                    for lig_b, geo_b in val_loader:
                        mu, log_var = model(lig_b, geo_b)
                        y = geo_b.y.view(-1)
                        vt += float(((mu - y) ** 2).sum())
                        vn += y.numel()
                score = vt / max(vn, 1)
                shown = f"loss={avg:.4f} val_mse={score:.4f}"
            print(f"  [{label}] epoch {epoch+1:3d}/{n_epochs}  {shown}"
                  f"  beta={beta:.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)

            # Before the ramp finishes the objective is still changing, so
            # those epochs are not comparable with later ones.
            ramped = beta >= args.kl_weight or args.deterministic_head
            if (select_on_val and val_loader is not None) or ramped:
                if score < nonlocal_best["loss"]:
                    nonlocal_best["loss"] = score
                    torch.save(model.state_dict(), best_path)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "epoch": epoch + 1, "best_loss": nonlocal_best["loss"],
                        "arch": arch}, ckpt)
        return best_path

    if pretrain_pairs:
        pre_epochs = args.pretrain_epochs or args.epochs
        pretrain_loader = DataLoader(pretrain_pairs, batch_size=args.batch_size,
                                     shuffle=True, collate_fn=collate)
        print(f"  pretraining on {len(pretrain_pairs)} general-set complexes "
              f"for {pre_epochs} epochs")
        pre_best = train_epochs(pretrain_loader, pre_epochs, "pretrain",
                                n_for_kl=len(pretrain_pairs), select_on_val=False)
        if os.path.exists(pre_best):
            model.load_state_dict(torch.load(pre_best, map_location="cpu"))
        # Fine-tuning starts from the pretrained weights but a fresh optimiser:
        # Adam's second-moment estimates are scaled to the pretraining
        # gradients and a 3x smaller dataset changes them.
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        print("  fine-tuning on the refined train split")

    best_path = train_epochs(train_loader, args.epochs, "finetune",
                             n_for_kl=n_train,
                             select_on_val=args.val_frac > 0)

    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location="cpu"))
    model.eval()

    def mc_predict(loader):
        """Mean, epistemic and aleatoric over a loader, in standardised units."""
        mu_all, epi_all, ale_all, y_all = [], [], [], []
        with torch.no_grad():
            for lig_b, geo_b in loader:
                m, e, a = model.predict_with_uncertainty(
                    lig_b, geo_b, n_samples=args.mc_samples, mc_dropout=args.mc_dropout)
                mu_all += m.tolist()
                epi_all += e.tolist()
                ale_all += a.tolist()
                y_all += geo_b.y.view(-1).tolist()
        return (np.array(mu_all), np.array(epi_all), np.array(ale_all), np.array(y_all))

    # Fit the rescale on the held-out slice, in standardised units, before the
    # test set is touched.
    calibration = None
    if calib_pairs:
        cal_loader = DataLoader(calib_pairs, batch_size=64, shuffle=False,
                                collate_fn=collate)
        cal_mu, _, _, cal_y = mc_predict(cal_loader)
        if cal_mu.std() > 1e-6:
            slope, intercept = np.polyfit(cal_mu, cal_y, 1)
            calibration = {"slope": float(slope), "intercept": float(intercept),
                           "n_calibration": int(len(cal_mu)),
                           "spread_ratio_before": float(cal_mu.std(ddof=1) /
                                                        cal_y.std(ddof=1))}
            print(f"  calibration fitted on held-out slice: slope {slope:.2f}, "
                  f"intercept {intercept:+.2f} "
                  f"(predictions were {100 * (1 - calibration['spread_ratio_before']):.0f}% compressed)")

    preds, epis, ales, truth = [], [], [], []
    with torch.no_grad():
        for lig_b, geo_b in test_loader:
            m, e, a = model.predict_with_uncertainty(
                lig_b, geo_b, n_samples=args.mc_samples, mc_dropout=args.mc_dropout)
            preds += m.tolist()
            epis += e.tolist()
            ales += a.tolist()
            truth += geo_b.y.view(-1).tolist()

    preds = np.array(preds)
    if calibration is not None:
        # Applied in standardised units, where it was fitted. The uncertainties
        # are scaled by the same slope so the intervals stay consistent with the
        # widened predictions.
        preds = calibration["slope"] * preds + calibration["intercept"]
        epis = [e * abs(calibration["slope"]) for e in epis]
        ales = [a * abs(calibration["slope"]) for a in ales]

    # Back to affinity units. Uncertainties scale but carry no offset.
    preds = preds * y_std + y_mean
    truth = np.array(truth) * y_std + y_mean
    epis, ales = np.array(epis) * y_std, np.array(ales) * y_std
    total_sd = np.sqrt(epis ** 2 + ales ** 2)

    assert len(preds) == len(test_kept), "predictions and complexes fell out of step"

    # Distance to training chemistry, as an uncertainty signal independent of the
    # model. The Bayesian head answers "given this embedding, how sure is the
    # final map?"; this answers "has anything like this ligand been seen at all?".
    # They turn out to be complementary: on this split each ranks errors at about
    # rho = 0.1 alone, and their rank average reaches 0.15.
    def _fp(smiles):
        mol = parse_smiles(smiles)
        return (np.unpackbits(mol_to_ecfp_array(mol, n_bits=args.ad_bits))
                if mol is not None else None)

    train_fps = [f for f in (_fp(e.ligand_smiles) for e in train_ex) if f is not None]
    ad = SimilarityAD.fit(np.stack(train_fps), percentile=5.0)
    # Round the threshold to the same precision as the similarities below. Keeping
    # it at full precision while rounding the records puts complexes within half a
    # thousandth of the boundary on different sides depending on who does the
    # comparison, so the page would disagree with this script by a few counts.
    ad_threshold = round(float(ad.threshold), 3)
    ad_sims = []
    for ex in test_kept:
        f = _fp(ex.ligand_smiles)
        ad_sims.append(round(float(ad.similarity(f[None, :])[0]), 3)
                       if f is not None else None)
    n_out = sum(1 for s_ in ad_sims if s_ is not None and s_ < ad_threshold)
    print(f"  applicability domain: threshold={ad.threshold:.3f}, "
          f"{n_out}/{len(ad_sims)} test ligands outside it")

    records = [{"id": ex.pdb_id,
                "measured": round(float(t), 3),
                "pred": round(float(p), 3),
                "epi": round(float(e), 3),
                "ale": round(float(a), 3),
                "ad_sim": s_,
                "n_ligand": ex.geo.n_ligand,
                "n_pocket": ex.geo.n_pocket}
               for ex, p, t, e, a, s_ in
               zip(test_kept, preds, truth, epis, ales, ad_sims)]

    metrics = {
        "n_train": n_train,
        "n_test": len(preds),
        "mae": float(np.mean(np.abs(preds - truth))),
        "rmse": float(np.sqrt(np.mean((preds - truth) ** 2))),
        "r2": float(1 - np.sum((preds - truth) ** 2) / np.sum((truth - truth.mean()) ** 2)),
        "pearson": float(np.corrcoef(preds, truth)[0, 1]),
        "baseline_mae": float(np.mean(np.abs(y_mean - truth))),
        "coverage_1sigma": float(np.mean(np.abs(preds - truth) <= total_sd)),
        "coverage_2sigma": float(np.mean(np.abs(preds - truth) <= 2 * total_sd)),
    }
    print("  test:", {k: round(v, 3) for k, v in metrics.items() if isinstance(v, float)})

    # Shrinkage check. The KL term pulls the head toward a zero-mean prior, which
    # compresses the output range: ranking survives but MAE and R2 do not, since
    # both punish scale error. A spread far below the target's is a calibration
    # problem, not a ranking one, and a linear rescale fitted on held-out data
    # recovers most of it.
    spread = float(preds.std(ddof=1) / truth.std(ddof=1))
    metrics["prediction_spread_ratio"] = spread
    if spread < 0.8:
        print(f"  NOTE predictions span {spread:.2f} of the measured spread "
              f"({100 * (1 - spread):.0f}% compressed); MAE and R2 understate "
              f"what the ranking supports -- see docs/README.md")

    # Does claimed uncertainty track actual error? Binned, so the page can show it.
    order = np.argsort(total_sd)
    bins = np.array_split(order, 5)
    reliability = [{"mean_uncertainty": round(float(total_sd[b].mean()), 3),
                    "mean_abs_error": round(float(np.abs(preds[b] - truth[b]).mean()), 3),
                    "n": int(len(b))} for b in bins]
    print("  uncertainty vs error by quintile:",
          [(r["mean_uncertainty"], r["mean_abs_error"]) for r in reliability])

    # Can the model tell a crystal pose from a wrong one? Nothing above answers
    # that: r and MAE are computed on crystal poses only, so a model that
    # ignores coordinates entirely and reads affinity off ligand identity
    # scores just as well. For scoring a *generated* pose that is the only
    # question that matters, and 0.5 here means the geometry tower is decorative.
    # Two decoys, because the obvious one is confounded. Translating the ligand
    # out of the site removes contacts, and any readout that pools over
    # contacts falls monotonically as they disappear -- so a model that has
    # learned nothing about pose still "wins" on a translated decoy, by a tiny
    # margin, on essentially every complex. The rotation-only decoy keeps the
    # ligand centred where it was, so the contact count barely changes and the
    # model has to judge the arrangement. That is the number to read.
    # The Bayesian head samples its weights on EVERY forward pass, eval
    # included -- that is what Bayes-by-Backprop inference is, and the main
    # metrics average `--mc-samples` draws. A pose comparison must therefore
    # draw the weights ONCE and score both poses under them. Scoring native and
    # decoy in two separate passes compares f_t1(native) against f_t2(decoy)
    # with t1 != t2, so the posterior width lands directly in the comparison.
    #
    # That error made the untrained control unfair as well as noisy. rho
    # initialises at -5, so sigma ~ 0.0067 and an untrained twin is effectively
    # deterministic, while a trained model's posterior has widened to about
    # 0.33 pK. The control was being measured almost noise-free and the trained
    # model through ~0.47 pK of weight noise, which is how a trained baseline
    # came out "worse than its own untrained architecture" and how a 0.25 A
    # displacement scored below chance.
    #
    # Reseeding the global RNG to the same value before each of the two passes
    # pairs the draws exactly. Dropout does not interfere: it is gated on
    # self.training and the net is in eval mode, so the Bayesian layers are the
    # only consumers of randomness here.
    def _pose_scores(net, shift, max_angle):
        correct, gap, n = 0, 0.0, 0
        net.eval()
        # A generator reseeded to the same value for every network, so the
        # trained model and each untrained control are judged on the *same*
        # decoy poses. Without it each call draws fresh rotations and the
        # model-minus-control difference carries the difference between two
        # random decoy sets as well as the difference between two networks.
        gen = None
        with torch.no_grad():
            for lig_b, geo_b in test_loader:
                native = geo_b.pos
                if gen is None:
                    # Seeded once per call, not per batch: the draws advance
                    # across batches so each complex gets its own perturbation,
                    # while the whole sequence repeats for the next network.
                    gen = torch.Generator(device=native.device)
                    gen.manual_seed(20_260_101)
                n_graphs = int(geo_b.batch.max()) + 1
                moved = displace_ligand(native, geo_b.is_ligand, geo_b.batch,
                                        n_graphs, shift=shift,
                                        max_angle=max_angle, generator=gen)
                nat_sum = dec_sum = None
                for k in range(args.pose_mc):
                    seed = 50_000 + k
                    geo_b.pos = native
                    torch.manual_seed(seed)
                    mu_n, _ = net(lig_b, geo_b)
                    geo_b.pos = moved
                    torch.manual_seed(seed)       # the same weight draw
                    mu_d, _ = net(lig_b, geo_b)
                    nat_sum = mu_n if nat_sum is None else nat_sum + mu_n
                    dec_sum = mu_d if dec_sum is None else dec_sum + mu_d
                geo_b.pos = native
                mu_native = nat_sum / args.pose_mc
                mu_decoy = dec_sum / args.pose_mc
                correct += int((mu_native > mu_decoy).sum())
                gap += float((mu_native - mu_decoy).sum())
                n += int(mu_native.numel())
        return correct / max(n, 1), gap / max(n, 1) * y_std

    # Untrained twins of the same architecture, as a control. A control is
    # needed because the test has an architectural bias: perturbing a ligand
    # changes its contact pattern, and a readout that pools over contacts moves
    # when it does, so an untrained net is not neutral between the two poses.
    #
    # One twin is not enough. Measured over six runs, a single untrained twin
    # scored anywhere from 0.139 to 0.805 accuracy, with margins from -1.04 to
    # +1.43 pK -- the sign depends on which way the random head weights happen
    # to point. Subtracting one draw of a quantity that noisy adds about a pK of
    # noise to `learned_margin_pk` rather than removing a bias, which is why
    # several twins are averaged and the spread is reported alongside. Read
    # `untrained_margin_sd` before trusting `learned_margin_pk`: if it is of the
    # same order as the margin, the corrected number carries no information and
    # the raw `acc` against chance (0.5) and `margin_pk` against zero are the
    # honest readings.
    controls = []
    for k in range(args.pose_controls):
        # `init_seed` is the resolved value; args.init_seed may be None.
        torch.manual_seed(10_000 + 97 * k + init_seed)
        controls.append(FusionAffinityNet.build(
            ligand_in_channels=lig_in, ligand_edge_dim=7, hidden_channels=args.hidden,
            num_gine_layers=3, num_geo_interactions=2, num_rbf=24, cutoff=6.0,
            geo_node_feat_dim=geo_feat_dim, geo_readout=args.geo_readout,
            bayesian_towers=args.bayesian_towers, global_feat_dim=n_vina,
            fp_dim=args.fp_bits, fp_hidden=args.fp_hidden,
            deterministic_head=args.deterministic_head,
            physics_head=args.physics_head, physics_offset=args.physics_offset,
            bayesian_hidden=[256, 128], prior_sigma=args.prior_sigma,
            dropout=args.dropout))

    pose = {"n_controls": len(controls)}
    modes = {"translate": (args.decoy_shift, 0.0), "rotate": (0.0, math.pi)}
    for mode, (shift, max_angle) in modes.items():
        acc, gap = _pose_scores(model, shift, max_angle)
        c = [_pose_scores(net, shift, max_angle) for net in controls]
        c_accs = [a for a, _ in c]
        c_gaps = [g for _, g in c]
        c_acc = sum(c_accs) / len(c_accs)
        c_gap = sum(c_gaps) / len(c_gaps)
        # None, not NaN, with a single control: the bundle is written with
        # allow_nan=False so a NaN here would abort the whole run at the last
        # step, after an hour of training.
        c_sd = statistics.stdev(c_gaps) if len(c_gaps) > 1 else None
        pose[mode] = {"acc": round(acc, 4), "margin_pk": round(gap, 4),
                      "untrained_acc": round(c_acc, 4),
                      "untrained_margin_pk": round(c_gap, 4),
                      "untrained_margin_sd": None if c_sd is None else round(c_sd, 4),
                      "learned_margin_pk": round(gap - c_gap, 4)}
        print(f"  pose ({mode}): native preferred {acc:.3f} of complexes "
              f"(chance 0.500), margin {gap:+.3f} pK; "
              f"{len(controls)} untrained twins {c_acc:.3f} / {c_gap:+.3f}"
              f"+-{'n/a' if c_sd is None else format(c_sd, '.3f')} pK, "
              f"learned {gap - c_gap:+.3f}")

    # How the penalty grows with how far the ligand was moved. This is the
    # measurement that separates a pose scorer from an artefact detector, and
    # it is the only one that speaks to the actual job of ranking docked poses.
    #
    # A model trained with --decoy-margin reaches ~1.0 accuracy against the
    # decoy it was trained on, which proves nothing on its own: the training
    # decoys and the test decoys come from the same displace_ligand call at the
    # same shift, so only the complexes are held out, not the perturbation. The
    # first margin run also opened a gap of +33 pK, far past the 1.0 standardised
    # (~2 pK) hinge, which is not a physical binding-energy difference and hints
    # that displaced coordinates simply fall off the training manifold and the
    # network extrapolates without bound.
    #
    # So sweep the displacement. A pose scorer penalises smoothly: a 0.5 A error
    # should cost far less than a 5 A one, because that monotone ramp is what
    # ranking near-native poses requires. A detector is a step -- near zero at
    # 0.5 A and already saturated by 1 A -- which would mean the model answers
    # "were these coordinates tampered with" rather than "is this pose good",
    # and is useless for choosing among plausible docked poses.
    if args.pose_sweep:
        sweep = {"translate_A": {}, "rotate_rad": {}}
        for s in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0):
            acc, gap = _pose_scores(model, s, 0.0)
            sweep["translate_A"][f"{s}"] = {"acc": round(acc, 4),
                                            "margin_pk": round(gap, 4)}
            print(f"  sweep translate {s:4.2f} A: acc {acc:.3f}  margin {gap:+.3f} pK")
        for a in (math.pi / 16, math.pi / 8, math.pi / 4, math.pi / 2, math.pi):
            acc, gap = _pose_scores(model, 0.0, a)
            sweep["rotate_rad"][f"{a:.4f}"] = {"acc": round(acc, 4),
                                               "margin_pk": round(gap, 4)}
            print(f"  sweep rotate {math.degrees(a):5.1f} deg: acc {acc:.3f}  "
                  f"margin {gap:+.3f} pK")
        pose["sweep"] = sweep

    showcase = pick_showcase(records, args.n_structures)
    by_id = {ex.pdb_id: ex for ex in test_kept}
    structures = {pid: structure_payload(by_id[pid]) for pid in showcase if pid in by_id}

    # The scaffold report only exists for the scaffold split; the grouped
    # splits describe themselves by mode and sizes instead.
    split_payload = (report.as_dict() if report is not None
                     else {"mode": args.split_mode,
                           "protein_jaccard": args.protein_jaccard,
                           "n_train": len(train_ex), "n_test": len(test_ex),
                           "achieved_test_size": round(
                               len(test_ex) / max(len(examples), 1), 4)})
    bundle = {"metrics": metrics, "split": split_payload, "complexes": records,
              "calibration": calibration,
              "ad": {"threshold": ad_threshold, "percentile": float(ad.percentile),
                     "n_train": len(train_fps), "n_bits": args.ad_bits,
                     "n_outside": n_out},
              "reliability": reliability, "structures": structures,
              "target": "-log Kd/Ki (pK units)",
              "dataset": "PDBbind v2015 refined set",
              "config": {"epochs": args.epochs, "kl_weight": args.kl_weight,
                         "bayesian_towers": args.bayesian_towers,
                         "mc_samples": args.mc_samples, "hidden": args.hidden,
                         "neighbor_features": nf, "mc_dropout": args.mc_dropout,
                         "seed": args.seed, "init_seed": init_seed,
                         "geo_readout": args.geo_readout,
                         "vina_features": bool(args.vina_features),
                         "fp_bits": args.fp_bits,
                         "rich_atom_features": args.rich_atom_features,
                         "extended_neighbors": args.extended_neighbors,
                         "deterministic_head": args.deterministic_head,
                         "val_frac": args.val_frac,
                         "pose_jitter": args.pose_jitter,
                         "decoy_margin": args.decoy_margin,
                         "decoy_shift": args.decoy_shift,
                         "pose_controls": args.pose_controls,
                         "pose_mc": args.pose_mc,
                         "split_mode": args.split_mode,
                         "physics_head": args.physics_head,
                         "physics_offset": args.physics_offset,
                         "role": args.role,
                         "pretrain_general": bool(pretrain_pairs),
                         "pretrain_size": len(pretrain_pairs),
                         "n_train": n_train},
              "pose": {"decoy_shift": args.decoy_shift, **pose}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, allow_nan=False), encoding="utf-8")
    print(f"  wrote {args.out} ({args.out.stat().st_size/1e6:.2f} MB, "
          f"{len(structures)} structures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
