"""Scoring a proposed pharmacophore against the one the real ligand made.

Read the location caveat first. PDBbind carves each pocket out as the residues
near its ligand, so the pocket file already says where the ligand is: the pocket
centroid sits a median 2.19 A from the ligand centroid, inside the ligand's own
radius of gyration 74% of the time, against 10.23 A for a random pocket atom. A
model conditioned on such a pocket is handed the hardest part. Everything here is
therefore reported against baselines that exploit that same leak, and a model
that cannot beat ``centroid_blob`` has shown nothing.

Two numbers rather than one, because they fail in opposite directions. Recall
rewards covering the true points and is trivially gamed by proposing many;
precision rewards proposing only real ones and is gamed by proposing one. Both
are type-aware: a donor predicted where an acceptor belongs is wrong, and that is
the whole point of typing the output.
"""
from __future__ import annotations

import numpy as np

from caddack.denovo.pharmacophore import N_FAMILIES, Pharmacophore

DEFAULT_TOLERANCE = 1.5


def _pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.empty((len(a), len(b)))
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


def type_aware_recall(pred: Pharmacophore, true: Pharmacophore,
                      tolerance: float = DEFAULT_TOLERANCE) -> float:
    """Fraction of true points with a predicted point of the same type nearby."""
    if len(true) == 0:
        return float("nan")
    hit = 0
    for t in range(N_FAMILIES):
        ti = np.flatnonzero(true.types == t)
        pi = np.flatnonzero(pred.types == t)
        if len(ti) == 0:
            continue
        if len(pi) == 0:
            continue
        d = _pairwise(true.pos[ti], pred.pos[pi])
        hit += int((d.min(axis=1) <= tolerance).sum())
    return hit / len(true)


def type_aware_precision(pred: Pharmacophore, true: Pharmacophore,
                         tolerance: float = DEFAULT_TOLERANCE) -> float:
    """Fraction of predicted points that land on a true point of the same type."""
    if len(pred) == 0:
        return float("nan")
    return type_aware_recall(true, pred, tolerance)


def chamfer(pred: Pharmacophore, true: Pharmacophore) -> float:
    """Mean nearest-neighbour distance both ways, ignoring type.

    Type-blind on purpose: it answers whether the proposed cloud has the right
    shape and place at all, which is worth separating from whether the points are
    labelled correctly.
    """
    if len(pred) == 0 or len(true) == 0:
        return float("nan")
    d = _pairwise(pred.pos, true.pos)
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def score(pred: Pharmacophore, true: Pharmacophore,
          tolerance: float = DEFAULT_TOLERANCE) -> dict:
    r = type_aware_recall(pred, true, tolerance)
    p = type_aware_precision(pred, true, tolerance)
    f1 = 0.0 if (not r or not p or np.isnan(r) or np.isnan(p)) else 2 * r * p / (r + p)
    return {"recall": r, "precision": p, "f1": f1,
            "chamfer": chamfer(pred, true),
            "n_pred": len(pred), "n_true": len(true)}


def aggregate(rows: list[dict]) -> dict:
    """Mean of each metric over complexes, ignoring the ones that scored NaN."""
    out = {}
    for k in ("recall", "precision", "f1", "chamfer", "n_pred", "n_true"):
        v = np.array([r[k] for r in rows], dtype=float)
        v = v[~np.isnan(v)]
        out[k] = float(v.mean()) if len(v) else float("nan")
    out["n_complexes"] = len(rows)
    return out
