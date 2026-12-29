#!/usr/bin/env python3
"""Find candidate binding sites in a PDB file. No ligand needed.

    python scripts/find_sites.py receptor.pdb
    python scripts/find_sites.py receptor.pdb --out sites.pdb --top 5

Takes any protein structure and returns ranked candidate sites: a centre, a
size, and a score. `--out` writes the centres as dummy atoms in a PDB so they
can be loaded next to the structure in PyMOL or Chimera.

The method and its measured accuracy are in docs/hotspot_math.md. In short:
lay a lattice over the structure, discard points that clash or sit in solvent,
score what is left on burial, enclosure and benzene-probe affinity, keep the
best few percent, and cluster them. On whole proteins the true site is in the
top 3 candidates about two thirds of the time, so treat the output as a short
list to try rather than an answer.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hotspot_baselines import cavity_grid  # noqa: E402
from hotspot_map import (  # noqa: E402
    cluster_centre,
    cluster_indexed,
    rank_clusters,
    site_score,
)


def read_receptor(path: pathlib.Path, keep_hetatm: bool = False):
    """Heavy atoms from a PDB. Waters are dropped; a probe may sit where one did.

    HETATM records are skipped by default, because a structure solved WITH its
    ligand still contains it, and leaving it in would have the detector find the
    hole the ligand is sitting in -- which is not the question being asked.
    """
    from caddack.gnn.geometry import parse_pdb_atoms

    atoms = [a for a in parse_pdb_atoms(path)
             if a.atomic_num and a.atomic_num > 1
             and a.resname not in ("HOH", "WAT", "DOD")
             and (keep_hetatm or a.record == "ATOM")]
    if not atoms:
        raise SystemExit(
            f"no usable heavy atoms in {path}. Expected PDB ATOM records; "
            "pass --keep-hetatm to include HETATM too.")
    xyz = np.array([(a.x, a.y, a.z) for a in atoms], float)
    return xyz, [a.atomic_num for a in atoms]


def find_sites(xyz, z, *, spacing=1.5, clash=2.8, burial_radius=8.0,
               min_burial=10, keep_frac=0.03, link_scale=1.1, probe="benzene",
               centre="weighted", rank="size", max_grid=60000):
    """Ranked candidate sites: list of (centre, n_points, summed score)."""
    grid = cavity_grid(xyz, spacing, clash, burial_radius, min_burial)
    if len(grid) < 10:
        return [], 0
    if len(grid) > max_grid:                      # cost cap, keeps the most buried
        from scipy.spatial import cKDTree
        tr = cKDTree(xyz)
        nb = np.fromiter((len(q) for q in tr.query_ball_point(grid, burial_radius)),
                         dtype=int, count=len(grid))
        grid = grid[np.argsort(-nb)[:max_grid]]

    sc = site_score(grid, xyz, z, probe=None if probe == "atom" else probe)
    k = max(1, int(len(grid) * keep_frac))
    order = np.argsort(-sc)[:k]
    top, top_sc = grid[order], sc[order]
    groups = rank_clusters(cluster_indexed(top, link_scale * spacing),
                           top_sc, rank)
    return [(cluster_centre(g, top, top_sc, centre), len(g), float(top_sc[g].sum()))
            for g in groups], len(grid)


def write_pdb(path: pathlib.Path, sites) -> None:
    """Site centres as dummy atoms, one per site, B-factor carrying the score."""
    lines = []
    for i, (c, _n, s) in enumerate(sites, 1):
        lines.append(
            f"HETATM{i:>5}  O   SIT X{i:>4}    "
            f"{c[0]:>8.3f}{c[1]:>8.3f}{c[2]:>8.3f}{1.0:>6.2f}{s:>6.2f}"
            f"          O")
    path.write_text("\n".join(lines) + "\nEND\n")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdb", type=pathlib.Path, help="receptor structure")
    ap.add_argument("--top", type=int, default=5, help="sites to report")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="write site centres as a PDB of dummy atoms")
    ap.add_argument("--spacing", type=float, default=1.5)
    ap.add_argument("--keep-frac", type=float, default=0.03)
    ap.add_argument("--probe", default="benzene",
                    help="benzene, ethanol, methanol, formamide, water, or atom")
    ap.add_argument("--centre", choices=["mean", "best", "weighted"],
                    default="weighted")
    ap.add_argument("--keep-hetatm", action="store_true",
                    help="include HETATM records; off by default so a bound "
                         "ligand does not reveal its own site")
    args = ap.parse_args(argv)

    xyz, z = read_receptor(args.pdb, args.keep_hetatm)
    box = xyz.max(axis=0) - xyz.min(axis=0)
    print(f"{args.pdb.name}: {len(xyz)} heavy atoms, "
          f"box {box[0]:.0f} x {box[1]:.0f} x {box[2]:.0f} A")

    sites, n_grid = find_sites(xyz, z, spacing=args.spacing,
                               keep_frac=args.keep_frac, probe=args.probe,
                               centre=args.centre)
    if not sites:
        raise SystemExit("no cavity found; try a smaller --spacing")
    print(f"cavity lattice: {n_grid} points at {args.spacing} A spacing")
    print(f"candidate sites: {len(sites)}\n")
    print(f"{'rank':>4} {'points':>7} {'score':>9}   centre (x, y, z)")
    for i, (c, n, s) in enumerate(sites[:args.top], 1):
        print(f"{i:>4} {n:>7} {s:>9.1f}   {c[0]:8.2f} {c[1]:8.2f} {c[2]:8.2f}")
    print("\nThe true site is in the top 3 about two thirds of the time "
          "(docs/hotspot_math.md),\nso try them in order rather than trusting "
          "rank 1.")
    if args.out:
        write_pdb(args.out, sites[:args.top])
        print(f"\nwrote {args.out} -- load it alongside the structure")


if __name__ == "__main__":
    main()
