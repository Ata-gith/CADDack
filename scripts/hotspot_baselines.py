#!/usr/bin/env python3
"""The bar a pocket hotspot detector has to clear.

    python scripts/hotspot_baselines.py --data-dir /path/to/pdbbind [-n 300]

Before any probe mapping: what do trivial predictors already achieve at "where
in this pocket does the ligand sit"? The same order as the pharmacophore work,
and for the same reason -- PDBbind carves each pocket out around its own ligand,
so the pocket file already gives the answer away. docs/README.md measures that
leak directly: the pocket centroid sits a median 2.19 A from the ligand centroid
and inside the ligand's radius of gyration 74% of the time.

A detector that beats "a random point in the cavity" has shown something. One
that only beats "a random point in the bounding box" has rediscovered the leak.

**Predictors, none of which look at the ligand.**

  centroid      the mean of the pocket atoms
  random        a uniformly drawn cavity point: inside the box, at least
                --clash A from every pocket atom, and buried (see below)
  buried        the cavity point with the most pocket atoms within 8 A
  deep          the cavity point furthest from the nearest pocket atom, i.e.
                the middle of the largest empty space

**Scored two ways, because a site can be well placed or well shaped.**

  dist    distance from the predicted site to the nearest ligand heavy atom.
          Low is good. This asks whether the site is on the ligand at all.
  cover   fraction of ligand heavy atoms within --near A of the site. This
          asks whether the site sits where the ligand's bulk is rather than at
          one end of it.

Cavity points are the grid the detector will also use, so the baselines and the
detector see exactly the same candidate set and differ only in how they choose
from it.
"""
from __future__ import annotations

import argparse
import pathlib
import pickle
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def cavity_grid(pocket: np.ndarray, spacing: float, clash: float,
                burial_radius: float, min_burial: int,
                pad: float = 2.0) -> np.ndarray:
    """Grid points inside the pocket that a probe atom could occupy.

    Inside the pocket's bounding box, far enough from every pocket atom not to
    clash, and buried enough to be in a cavity rather than out in solvent.
    """
    lo, hi = pocket.min(axis=0) - pad, pocket.max(axis=0) + pad
    axes = [np.arange(lo[i], hi[i] + 1e-9, spacing) for i in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if not len(g):
        return g
    from scipy.spatial import cKDTree

    tree = cKDTree(pocket)
    nearest, _ = tree.query(g, k=1)
    cand = np.flatnonzero(nearest >= clash)
    if not len(cand):
        return g[:0]
    counts = np.fromiter(
        (len(n) for n in tree.query_ball_point(g[cand], burial_radius)),
        dtype=int, count=len(cand))
    return g[cand[counts >= min_burial]]


def enclosure_fraction(grid: np.ndarray, pocket: np.ndarray, *,
                       reach: float = 12.0, step: float = 1.5,
                       block: float = 2.4) -> np.ndarray:
    """Fraction of directions in which a grid point is walled in by protein.

    The problem this solves: a probe atom fits anywhere, so burial alone sends a
    whole-protein search into interior crevices -- the most enclosed points in a
    structure are inside its core, not in its binding site. Burial cannot tell
    the two apart because both are surrounded.

    Direction can. This is LIGSITE's protein-solvent-protein idea: cast rays from
    the point and ask how many escape. A buried core point has every ray blocked.
    A surface point has almost none blocked. A pocket is in between -- enclosed
    enough to hold a ligand, open enough to let one in.

    14 rays (6 axes + 8 diagonals), marched to ``reach`` in ``step`` increments,
    a ray counting as blocked when any protein atom comes within ``block``.
    """
    from scipy.spatial import cKDTree

    dirs = np.array([d for d in np.ndindex(3, 3, 3)], float) - 1.0
    dirs = dirs[(np.abs(dirs).sum(axis=1) == 1) | (np.abs(dirs).sum(axis=1) == 3)]
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    steps = np.arange(step, reach + 1e-9, step)

    tree = cKDTree(pocket)
    out = np.empty(len(grid))
    # Chunked over grid points: the probe array is n_points x n_dirs x n_steps.
    chunk = max(1, int(4e6 // (len(dirs) * len(steps))))
    for s0 in range(0, len(grid), chunk):
        g = grid[s0:s0 + chunk]
        pts = (g[:, None, None, :] + dirs[None, :, None, :] * steps[None, None, :, None])
        d, _ = tree.query(pts.reshape(-1, 3), k=1)
        hit = (d.reshape(len(g), len(dirs), len(steps)) <= block).any(axis=2)
        out[s0:s0 + chunk] = hit.mean(axis=1)
    return out


def nearest_dist(point: np.ndarray, lig: np.ndarray) -> float:
    return float(np.linalg.norm(lig - point[None, :], axis=1).min())


def coverage(point: np.ndarray, lig: np.ndarray, near: float) -> float:
    return float((np.linalg.norm(lig - point[None, :], axis=1) <= near).mean())


def load_pool(data_dir: pathlib.Path, n: int, seed: int):
    """Refined complexes with geometry, sampled at random.

    The cache is ordered by affinity, so a prefix would select the weakest
    binders and the smallest ligands. Sampled, not sliced.
    """
    allex = pickle.load(open(data_dir / "pdbbind_examples.pkl", "rb"))
    pool = [e for e in allex
            if getattr(e, "is_refined", True) and getattr(e, "geo", None) is not None
            and e.geo.n_ligand and e.geo.n_pocket]
    idx = np.random.default_rng(seed).permutation(len(pool))[:n]
    return [pool[i] for i in sorted(idx)]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=pathlib.Path,
                    default=pathlib.Path("/home/user/pdbbind"))
    ap.add_argument("-n", "--n-complexes", type=int, default=200)
    ap.add_argument("--spacing", type=float, default=1.0, help="grid spacing, A")
    ap.add_argument("--clash", type=float, default=2.6,
                    help="a probe atom must stay this far from every pocket atom")
    ap.add_argument("--burial-radius", type=float, default=8.0)
    ap.add_argument("--min-burial", type=int, default=25,
                    help="pocket atoms within the burial radius for a point to "
                         "count as inside a cavity rather than in solvent")
    ap.add_argument("--near", type=float, default=3.0,
                    help="a ligand atom this close to a site counts as covered")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    pool = load_pool(args.data_dir, args.n_complexes, args.seed)
    print(f"{len(pool)} complexes sampled at random from the refined set")
    rng = np.random.default_rng(args.seed)

    names = ["centroid", "random", "buried", "deep"]
    dist = {k: [] for k in names}
    cover = {k: [] for k in names}
    grid_sizes, skipped = [], 0

    for e in pool:
        g = e.geo
        p = np.asarray(g.positions, float)
        nlig = int(g.n_ligand)
        lig, pocket = p[:nlig], p[nlig:]
        grid = cavity_grid(pocket, args.spacing, args.clash,
                           args.burial_radius, args.min_burial)
        if len(grid) < 10:
            skipped += 1
            continue
        grid_sizes.append(len(grid))

        # Distances from every grid point to the pocket, computed once and
        # reused by the two geometric predictors.
        dmin = np.empty(len(grid))
        ncount = np.empty(len(grid), dtype=int)
        for s in range(0, len(grid), 4096):
            d = np.linalg.norm(grid[s:s + 4096, None, :] - pocket[None, :, :], axis=-1)
            dmin[s:s + 4096] = d.min(axis=1)
            ncount[s:s + 4096] = (d <= args.burial_radius).sum(axis=1)

        picks = {
            "centroid": pocket.mean(axis=0),
            "random": grid[rng.integers(len(grid))],
            "buried": grid[int(np.argmax(ncount))],
            "deep": grid[int(np.argmax(dmin))],
        }
        for k, pt in picks.items():
            dist[k].append(nearest_dist(pt, lig))
            cover[k].append(coverage(pt, lig, args.near))

    n = len(grid_sizes)
    print(f"  {n} scored, {skipped} skipped for an empty cavity grid")
    print(f"  cavity grid: median {int(np.median(grid_sizes))} points "
          f"(10th {int(np.percentile(grid_sizes, 10))}, "
          f"90th {int(np.percentile(grid_sizes, 90))})")
    print(f"\n{'predictor':<12}{'dist to ligand (A)':>26}{'coverage within ' + str(args.near) + ' A':>26}")
    print(f"{'':<12}{'median':>10}{'mean':>8}{'<2A':>8}{'median':>12}{'mean':>8}")
    for k in names:
        d, c = np.array(dist[k]), np.array(cover[k])
        print(f"{k:<12}{np.median(d):>10.2f}{d.mean():>8.2f}{(d < 2).mean():>8.2f}"
              f"{np.median(c):>12.2f}{c.mean():>8.2f}")
    print("\n'random' is the floor a detector must clear. 'centroid' is the "
          "pocket-carving leak:\nbeating the box is not evidence, beating these is.")


if __name__ == "__main__":
    main()
