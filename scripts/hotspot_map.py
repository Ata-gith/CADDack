#!/usr/bin/env python3
"""Find pocket hotspots by probe mapping, and score them against the baselines.

    python scripts/hotspot_map.py --data-dir /path/to/pdbbind [-n 200]

The first step of a fragment-growing search: given a pocket and no ligand, where
should the first fragment go? This is the classical functional-group mapping of
GRID (1985) and MCSS (1991), with the ranking criterion FTMap introduced.

**How it works.** A probe atom is placed at every point of the same cavity grid
scripts/hotspot_baselines.py uses, and scored with `caddack.docking.scoring`'s
Vina terms -- the one scorer in this project measured to rank clash-free poses
(see "Ranking clash-free poses" in docs/README.md: pairwise accuracy 0.89-0.999,
rho +0.66 against RMSD). Three probe elements give three interaction types that
Vina distinguishes:

    carbon    hydrophobic contact
    oxygen    acceptor, and polar contact
    nitrogen  donor, and polar contact

**The ranking is consensus, not depth.** FTMap's finding is that a site's
importance tracks how many chemically DISTINCT probes favour it, not how deep
any one probe's well is, and that the probe-cluster count is what correlates
with druggability. So each probe type's most favourable points are clustered
separately, and sites are ranked by how many different types put a cluster
there. A deep carbon-only well ranks below a shallower place all three like.

That choice is the answer to "what makes a well good enough", which is otherwise
an arbitrary energy threshold.

**What is reported.** The same two measures as the baselines -- distance from
the top site to the nearest ligand heavy atom, and the fraction of ligand atoms
within --near of it -- so the comparison is like for like. The detector sees
only receptor atoms; the ligand is used for scoring the answer and never for
finding it.

**--whole-protein is the honest setting, and the default.** PDBbind's
`_pocket.pdb` is carved out around its own ligand, which hands a detector most of
the answer: on those files the most buried cavity point alone lands within 2 A of
the ligand 98% of the time and a median 0.89 A away (scripts/hotspot_baselines.py,
250 complexes). Nothing can show skill against a baseline that strong, because
the task has already been solved by the file format. Reading `_protein.pdb`
instead makes the detector search the entire structure and find the site itself,
which is the problem a de novo pipeline actually faces. Pass --pocket-only to
reproduce the leak-bound numbers for comparison.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import NamedTuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hotspot_baselines import (  # noqa: E402
    cavity_grid,
    coverage,
    load_pool,
    nearest_dist,
)

# One atom each, chosen so Vina's element gating separates them: carbon scores
# through the hydrophobic term, nitrogen and oxygen through hbond.
PROBES = {"C": 6, "N": 7, "O": 8}


def receptor_atoms(data_dir: pathlib.Path, pdb_id: str):
    """Every heavy atom of the full protein, from <pdb_id>_protein.pdb.

    Waters are dropped: they are displaceable, and a probe sitting where a water
    sits is a hit rather than a clash.
    """
    from caddack.gnn.geometry import parse_pdb_atoms

    f = data_dir / "v2015" / pdb_id / f"{pdb_id}_protein.pdb"
    atoms = [a for a in parse_pdb_atoms(f)
             if a.atomic_num and a.atomic_num > 1 and a.resname not in ("HOH", "WAT")]
    if not atoms:
        return None, None
    xyz = np.array([(a.x, a.y, a.z) for a in atoms], float)
    return xyz, [a.atomic_num for a in atoms]


def probe_energies(grid: np.ndarray, pocket: np.ndarray,
                   z_pocket: list[int], z_probe: int) -> np.ndarray:
    """Vina interaction energy of a single probe atom at each grid point.

    Vectorised over ALL (grid point, receptor atom) pairs at once, via a sparse
    neighbour matrix, because the per-point loop this replaced cost about 1.4 ms
    a point -- fine for a few thousand, hopeless for the hundreds of thousands a
    molecular probe with orientation sampling needs.

    The weights, radii and typing come from caddack.docking.scoring rather than
    being restated; only the summation is local. tests/test_hotspot_map.py checks
    it reproduces vina_terms point by point, which is what makes that safe.
    """
    from scipy.spatial import cKDTree

    from caddack.docking.scoring import (
        _BOND_CUTOFF,
        _PAIR_CUTOFF,
        _POLAR,
        WEIGHTS,
        _hydrophobic_mask,
        _radii,
    )

    zp = np.asarray(z_pocket, dtype=int)
    r_poc = _radii(zp)
    r_probe = float(_radii(np.array([z_probe]))[0])
    hydro_poc = _hydrophobic_mask(zp, pocket)
    polar_poc = np.isin(zp, list(_POLAR))
    probe_polar = bool(np.isin([z_probe], list(_POLAR))[0])
    probe_hydro_base = bool(_hydrophobic_mask(np.array([z_probe]),
                                              np.zeros((1, 3)))[0])

    out = np.zeros(len(grid))
    if not len(grid) or not len(pocket):
        return out

    pairs = cKDTree(grid).sparse_distance_matrix(
        cKDTree(pocket), _PAIR_CUTOFF, output_type="coo_matrix")
    gi, pj, rr = pairs.row, pairs.col, pairs.data
    if not len(gi):
        return out
    # sparse_distance_matrix drops exact zeros, which only arise when a probe
    # sits exactly on an atom; those are clashes and are handled below.
    d = rr - (r_probe + r_poc[pj])

    np.add.at(out, gi, WEIGHTS["gauss1"] * np.exp(-((d / 0.5) ** 2)))
    np.add.at(out, gi, WEIGHTS["gauss2"] * np.exp(-(((d - 3.0) / 2.0) ** 2)))
    np.add.at(out, gi, WEIGHTS["repulsion"] * np.where(d < 0, d, 0.0) ** 2)
    if probe_polar:
        m = polar_poc[pj]
        np.add.at(out, gi[m], WEIGHTS["hbond"] * np.clip(-d[m] / 0.7, 0.0, 1.0))
    if probe_hydro_base:
        # A carbon probe within a bond length of a pocket N/O is not hydrophobic,
        # which is how _hydrophobic_mask types it when the probe is in the system.
        disq = np.zeros(len(grid), dtype=bool)
        bad = (rr < _BOND_CUTOFF) & polar_poc[pj]
        disq[gi[bad]] = True
        m = hydro_poc[pj] & ~disq[gi]
        np.add.at(out, gi[m],
                  WEIGHTS["hydrophobic"] * np.clip(1.5 - d[m], 0.0, 1.0))
    return out


def cluster(points: np.ndarray, link: float) -> list[np.ndarray]:
    """Single-linkage clusters of grid points, by index groups."""
    if not len(points):
        return []
    parent = list(range(len(points)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    for i, j in zip(*np.where(d <= link)):
        if i < j:
            a, b = find(i), find(j)
            if a != b:
                parent[a] = b
    groups: dict = {}
    for i in range(len(points)):
        groups.setdefault(find(i), []).append(i)
    return [points[np.array(v)] for v in groups.values()]


# Rigid molecular probes, heavy atoms only, as (atomic number, offset) from the
# probe's own centre. The point of these is size: a lone carbon fits in any
# crevice, including the interior ones that sank the single-atom version, while
# a benzene ring can only sit where a fragment could. FTMap's sixteen probes are
# whole organic molecules for exactly this reason.
def _benzene():
    r, out = 1.39, []
    for k in range(6):
        a = k * np.pi / 3.0
        out.append((6, (r * np.cos(a), r * np.sin(a), 0.0)))
    return out


PROBE_MOLECULES = {
    "water": [(8, (0.0, 0.0, 0.0))],
    "methanol": [(6, (-0.71, 0.0, 0.0)), (8, (0.71, 0.0, 0.0))],
    "ethanol": [(6, (-1.25, -0.2, 0.0)), (6, (0.2, 0.3, 0.0)),
                (8, (1.15, -0.75, 0.0))],
    "formamide": [(6, (0.0, -0.35, 0.0)), (8, (1.15, 0.3, 0.0)),
                  (7, (-1.15, 0.3, 0.0))],
    "benzene": _benzene(),
}


def random_rotations(n: int, seed: int = 0) -> np.ndarray:
    """n uniform random rotation matrices, fixed by seed so runs compare."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, 3, 3))
    for i in range(n):
        u1, u2, u3 = rng.random(3)
        q = np.array([np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
                      np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
                      np.sqrt(u1) * np.sin(2 * np.pi * u3),
                      np.sqrt(u1) * np.cos(2 * np.pi * u3)])
        w, x, y, z = q
        out[i] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    return out


class Field(NamedTuple):
    origin: np.ndarray
    shape: tuple
    spacing: float
    values: dict          # atomic number -> flat array over the lattice


def element_fields(pocket: np.ndarray, z_pocket: list[int], spacing: float,
                   elements=(6, 7, 8), pad: float = 4.0) -> Field:
    """Single-atom energy on a REGULAR lattice, one array per element.

    A molecular probe's energy is then the sum of its atoms' field values, which
    is the GRID construction and what makes orientation sampling affordable: the
    expensive part is paid once per element instead of once per (point,
    orientation). Probe atoms land anywhere, including inside the protein, so the
    lattice has to cover clashing positions too -- which is the mechanism that
    rejects a bulky probe from a crevice, since every orientation then clashes.
    """
    lo = pocket.min(axis=0) - pad
    hi = pocket.max(axis=0) + pad
    shape = tuple(int(np.floor((hi[i] - lo[i]) / spacing)) + 1 for i in range(3))
    axes = [lo[i] + np.arange(shape[i]) * spacing for i in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    vals = {z: probe_energies(pts, pocket, z_pocket, z) for z in elements}
    return Field(origin=lo, shape=shape, spacing=spacing, values=vals)


def _lookup(field: Field, z: int, pos: np.ndarray) -> np.ndarray:
    """Nearest-lattice-point field value; outside the lattice reads as zero."""
    idx = np.rint((pos - field.origin) / field.spacing).astype(int)
    nx, ny, nz = field.shape
    inside = ((idx >= 0).all(axis=1) & (idx[:, 0] < nx)
              & (idx[:, 1] < ny) & (idx[:, 2] < nz))
    flat = np.zeros(len(pos))
    ii = idx[inside]
    flat[inside] = field.values[z][(ii[:, 0] * ny + ii[:, 1]) * nz + ii[:, 2]]
    return flat


def molecular_probe_energy(points: np.ndarray, field: Field, probe: list,
                           rotations: np.ndarray) -> np.ndarray:
    """Best energy over orientations for a rigid probe centred at each point.

    A point where no orientation fits scores badly, because every orientation
    puts an atom inside the protein and the repulsion term is in the field.
    """
    best = np.full(len(points), np.inf)
    for R in rotations:
        total = np.zeros(len(points))
        for z, off in probe:
            total += _lookup(field, z, points + (R @ np.asarray(off)))
        best = np.minimum(best, total)
    return best


def cluster_indexed(points: np.ndarray, link: float) -> list[np.ndarray]:
    """Single-linkage clusters as INDEX arrays, so scores can follow the points.

    The distance-matrix version this replaces allocated n^2 and returned
    coordinates only, which made it impossible to weight a cluster by the score
    of its members or to rank clusters by anything but their size.
    """
    from scipy.spatial import cKDTree

    n = len(points)
    if not n:
        return []
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = cKDTree(points)
    for i, j in tree.query_pairs(link):
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
    groups: dict = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [np.array(v) for v in groups.values()]


def cluster_centre(idx: np.ndarray, points: np.ndarray, scores: np.ndarray,
                   how: str) -> np.ndarray:
    """One representative point for a cluster.

    "mean" is the plain centroid, which for a long or curved pocket can land
    outside it -- between two lobes rather than in either. "best" returns the
    highest-scoring member, and measured WORST of the three: top-3 0.600 against
    0.725 for the plain centroid, because the single best point sits in whatever
    narrow crevice scores highest rather than in the body of the pocket.
    Averaging is doing real work. "weighted" pulls the centroid toward the
    favourable end and was marginally best at top-3 0.750.
    """
    if how == "best":
        return points[idx[int(np.argmax(scores[idx]))]]
    if how == "weighted":
        w = scores[idx] - scores[idx].min() + 1e-9
        return (points[idx] * w[:, None]).sum(axis=0) / w.sum()
    return points[idx].mean(axis=0)


def rank_clusters(groups: list[np.ndarray], scores: np.ndarray,
                  how: str) -> list[np.ndarray]:
    """Order clusters best first.

    Measured on 40 whole proteins: "size" and "score" are indistinguishable
    (top-3 0.725 against 0.725), while "mean-score" collapses to top-3 0.050 --
    barely above nothing. The reason is worth keeping: a cluster's mean score is
    maximised by a cluster of ONE, the single best point, so mean-score
    systematically picks singletons over pockets. Volume is not a tie-breaker in
    this detector; it is most of the signal.
    """
    if how == "score":
        return sorted(groups, key=lambda g: -scores[g].sum())
    if how == "mean-score":
        return sorted(groups, key=lambda g: -scores[g].mean())
    return sorted(groups, key=len, reverse=True)


def site_score(grid: np.ndarray, pocket: np.ndarray, z_pocket: list[int],
               burial_far: float = 12.0, reach: float = 20.0,
               density_radius: float = 8.0, probe: str | None = "benzene",
               n_orient: int = 12) -> np.ndarray:
    """Per-grid-point score for "a ligand binds here". Higher is better.

    Three terms: how much protein sits within 12 A, how many directions are
    walled off (LIGSITE's protein-solvent-protein idea, see enclosure_fraction),
    and a probe-affinity term integrated over an 8 A neighbourhood. Each is
    z-scored within the structure so proteins of different size compare.

    **The probe defaults to benzene, and the route to that is worth recording,
    because the obvious screen pointed the wrong way.**

    Features were first ranked by how well each separates grid points within 4 A
    of a crystal ligand from the rest, as AUC over 94,146 points on 18 whole
    proteins. Benzene came LAST of twelve at 0.551, behind every small probe
    (0.66-0.71) and far behind geometry (0.857-0.862). Read naively that says
    bulk is a liability.

    End to end on 60 whole proteins it is the opposite -- benzene is the best
    probe on nearly every measure:

        probe       median    <2A   top-1  top-3  top-5  top-10
        single-O     6.57 A  0.30   0.417  0.600  0.717  0.817
        methanol     6.13 A  0.33   0.433  0.650  0.717  0.833
        benzene      3.95 A  0.43   0.517  0.667  0.717  0.917

    The screen and the system disagree because they ask different questions. AUC
    asks how well a feature labels INDIVIDUAL points across the whole structure.
    This detector never labels points: it keeps the best few percent, clusters
    them, and takes the largest cluster. Benzene is a poor pointwise classifier
    that nevertheless concentrates its favourable points inside real pockets
    rather than smearing them along every groove -- badly calibrated per point,
    well shaped per region, and shape is what clustering consumes.

    The lesson generalises past this script: screen a component with the metric
    the system will actually apply to it, not with whichever proxy is cheap.

    Geometry still carries most of the signal, and the chemistry term only helps
    when integrated over a neighbourhood; adding a point energy instead drops the
    combination below geometry alone. A favourable point is a crevice, a
    neighbourhood of them is a pocket.
    """
    from hotspot_baselines import enclosure_fraction
    from scipy.spatial import cKDTree

    tree = cKDTree(pocket)
    burial = np.fromiter((len(q) for q in tree.query_ball_point(grid, burial_far)),
                         dtype=float, count=len(grid))
    enc = enclosure_fraction(grid, pocket, reach=reach, step=2.0)
    if probe:
        # A rigid molecular probe, best orientation per point, via the field.
        fld = element_fields(pocket, z_pocket, spacing=2.0)
        e_probe = molecular_probe_energy(grid, fld, PROBE_MOLECULES[probe],
                                         random_rotations(n_orient, seed=0))
    else:
        e_probe = probe_energies(grid, pocket, z_pocket, 8)     # oxygen: polar probe
    gtree = cKDTree(grid)
    density = np.fromiter((e_probe[q].sum() for q in gtree.query_ball_point(
        grid, density_radius)), dtype=float, count=len(grid))

    def z(v):
        return (v - v.mean()) / (v.std() + 1e-9)

    return z(burial) + z(enc) + z(-density)


def consensus_sites(grid: np.ndarray, pocket: np.ndarray, z_pocket: list[int],
                    keep_frac: float, link: float, merge: float):
    """Rank cavity sites by how many distinct probe types favour them.

    Returns a list of (centre, n_probe_types, mean_energy), best first.
    """
    per_type = {}
    for sym, z in PROBES.items():
        e = probe_energies(grid, pocket, z_pocket, z)
        k = max(1, int(len(grid) * keep_frac))
        best = np.argsort(e)[:k]                       # most favourable, lower is better
        # Each cluster carries its centre, its mean energy AND its size. Size is
        # what FTMap actually ranks on: a druggable site is a volume many probes
        # like, while a one-point crevice is a deep well that holds nothing.
        per_type[sym] = [(c.mean(axis=0), float(e[best].mean()), len(c))
                         for c in cluster(grid[best], link)]

    # A consensus site is a place where clusters of different types overlap.
    centres = [(c, sym, en, sz)
               for sym, cl in per_type.items() for c, en, sz in cl]
    used, sites = set(), []
    for i, (ci, _si, _ei, _zi) in enumerate(centres):
        if i in used:
            continue
        members = [i]
        for j in range(i + 1, len(centres)):
            if j not in used and np.linalg.norm(centres[j][0] - ci) <= merge:
                members.append(j)
        used.update(members)
        types = {centres[m][1] for m in members}
        pts = np.stack([centres[m][0] for m in members])
        sites.append(Site(centre=pts.mean(axis=0),
                          n_types=len(types),
                          energy=float(np.mean([centres[m][2] for m in members])),
                          size=int(sum(centres[m][3] for m in members))))
    return sites


class Site(NamedTuple):
    centre: np.ndarray
    n_types: int
    energy: float
    size: int


# Three ways to pick the best site from the same set, so the ranking criterion
# can be measured rather than argued about. "types" is what FTMap says in
# summary -- how many distinct probes agree. "size" is what its consensus
# clusters are actually ordered by. "energy" is the naive choice.
TOPK = (1, 3, 5, 10)

RANKERS = {
    "types": lambda s: (-s.n_types, s.energy),
    "size": lambda s: (-s.size, s.energy),
    "types+size": lambda s: (-s.n_types, -s.size),
    "energy": lambda s: (s.energy,),
}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=pathlib.Path,
                    default=pathlib.Path("/home/user/pdbbind"))
    ap.add_argument("-n", "--n-complexes", type=int, default=100)
    ap.add_argument("--spacing", type=float, default=1.5)
    ap.add_argument("--clash", type=float, default=2.6)
    ap.add_argument("--burial-radius", type=float, default=8.0)
    ap.add_argument("--min-burial", type=int, default=25)
    ap.add_argument("--near", type=float, default=3.0)
    ap.add_argument("--keep-frac", type=float, default=0.05,
                    help="fraction of grid points kept per probe type")
    ap.add_argument("--link", type=float, default=0.0,
                    help="single-linkage distance; 0 derives it from the grid "
                         "spacing via --link-scale, which is what you want when "
                         "the spacing changes")
    ap.add_argument("--link-scale", type=float, default=1.1,
                    help="link distance as a multiple of the spacing. 1.1 joins "
                         "face neighbours only; 1.8 also joins face diagonals")
    ap.add_argument("--centre", choices=["mean", "best", "weighted"],
                    default="weighted",
                    help="how a cluster is reduced to one point. 'weighted' is "
                         "the default only in combination with a 1.5 A grid; at "
                         "2.0 A it is indistinguishable from 'mean'.")
    ap.add_argument("--rank-clusters", choices=["size", "score", "mean-score"],
                    default="size",
                    help="how candidate clusters are ordered for top-k")
    ap.add_argument("--merge", type=float, default=3.0,
                    help="distance at which clusters of different types are "
                         "called the same consensus site")
    ap.add_argument("--pocket-only", action="store_true",
                    help="search PDBbind's pre-carved _pocket.pdb instead of the "
                         "full protein. Reproduces the leak-bound numbers: those "
                         "pockets are cut around their own ligand.")
    ap.add_argument("--max-grid", type=int, default=60000,
                    help="cap on cavity points per structure; a whole protein "
                         "box is large and most of it is solvent")
    ap.add_argument("--probe", choices=[*sorted(PROBE_MOLECULES), "atom"],
                    default="benzene",
                    help="rigid molecular probe for the chemistry term, best "
                         "orientation per point; 'atom' uses a single oxygen "
                         "instead. Benzene is the default because it measured "
                         "best end to end -- see site_score.")
    ap.add_argument("--hit", type=float, default=4.0,
                    help="a candidate site counts as a hit when it lands this "
                         "close to a ligand heavy atom")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    pool = load_pool(args.data_dir, args.n_complexes, args.seed)
    rng = np.random.default_rng(args.seed)
    where = "pre-carved pocket (LEAK-BOUND)" if args.pocket_only else "whole protein"
    print(f"{len(pool)} complexes sampled at random from the refined set")
    print(f"searching: {where}")
    print(f"probes: {', '.join(PROBES)}  |  grid {args.spacing} A  |  "
          f"keep {args.keep_frac:.0%} per type")

    # Every predictor chooses from the SAME cavity grid, in the same run, so the
    # comparison cannot drift on grid settings the way two scripts would.
    topk_hits, topk_n = {}, 0
    order = ["score:largest", "score:best-point",
             *(f"rank:{k}" for k in RANKERS),
             "buried", "centroid", "random", "deep"]
    res = {k: {"dist": [], "cover": []} for k in order}
    ntypes, nsites, skipped = [], [], 0

    for e in pool:
        g = e.geo
        p = np.asarray(g.positions, float)
        z = list(g.atomic_nums)
        nlig = int(g.n_ligand)
        lig = p[:nlig]
        if args.pocket_only:
            pocket, z_pocket = p[nlig:], z[nlig:]
        else:
            pocket, z_pocket = receptor_atoms(args.data_dir, e.pdb_id)
            if pocket is None:
                skipped += 1
                continue
        grid = cavity_grid(pocket, args.spacing, args.clash,
                           args.burial_radius, args.min_burial)
        if len(grid) < 10:
            skipped += 1
            continue
        if len(grid) > args.max_grid:
            # Keep the most buried points: a probe cannot help in open solvent,
            # and this is a cap on cost, not a choice about where the site is.
            nb = np.empty(len(grid), dtype=int)
            for sidx in range(0, len(grid), 4096):
                dd = np.linalg.norm(grid[sidx:sidx + 4096, None, :]
                                    - pocket[None, :, :], axis=-1)
                nb[sidx:sidx + 4096] = (dd <= args.burial_radius).sum(axis=1)
            grid = grid[np.argsort(-nb)[:args.max_grid]]
        link_d = args.link if args.link else args.link_scale * args.spacing
        sites = consensus_sites(grid, pocket, z_pocket, args.keep_frac,
                                link_d, args.merge)
        if not sites:
            skipped += 1
            continue
        nsites.append(len(sites))
        ntypes.append(max(st.n_types for st in sites))

        # Every ranking criterion picks from the SAME site set, so a
        # difference between them is the criterion and nothing else.
        picked = {f"rank:{k}": min(sites, key=fn).centre
                  for k, fn in RANKERS.items()}

        # The measured detector: score every point, keep the best few percent,
        # and take the centre of the largest connected group of them.
        sc = site_score(grid, pocket, z_pocket,
                        probe=None if args.probe == "atom" else args.probe)
        k_top = max(1, int(len(grid) * args.keep_frac))
        order_top = np.argsort(-sc)[:k_top]
        top, top_sc = grid[order_top], sc[order_top]
        # Single linkage at a fixed distance is wrong when the spacing changes:
        # at 2.0 A a 2.0 A link joins face-neighbours only, at 1.0 A it joins
        # everything two steps away. Tie it to the lattice instead.
        groups = cluster_indexed(top, link_d)
        ranked = rank_clusters(groups, top_sc, args.rank_clusters)
        picked["score:largest"] = cluster_centre(ranked[0], top, top_sc, args.centre)
        # And the single best point, to show whether clustering earns its place.
        picked["score:best-point"] = grid[int(np.argmax(sc))]

        # Top-k, which is how pocket finders are actually scored: a protein has
        # several pockets and the ligand sits in one, so insisting the largest
        # cluster be that one understates a detector that offers it third. A de
        # novo pipeline can grow a fragment in each candidate and rank at the end.
        for kk in TOPK:
            hit = any(nearest_dist(cluster_centre(c, top, top_sc, args.centre),
                                   lig) < args.hit
                      for c in ranked[:kk])
            topk_hits[kk] = topk_hits.get(kk, 0) + int(hit)
        topk_n += 1

        # The geometric baselines, on this same grid.
        from scipy.spatial import cKDTree
        tr = cKDTree(pocket)
        nearest, _ = tr.query(grid, k=1)
        nb = np.fromiter((len(q) for q in tr.query_ball_point(grid, args.burial_radius)),
                         dtype=int, count=len(grid))

        for key, pt in (*picked.items(),
                        ("buried", grid[int(np.argmax(nb))]),
                        ("centroid", pocket.mean(axis=0)),
                        ("random", grid[rng.integers(len(grid))]),
                        ("deep", grid[int(np.argmax(nearest))])):
            res[key]["dist"].append(nearest_dist(pt, lig))
            res[key]["cover"].append(coverage(pt, lig, args.near))

    n = len(nsites)
    if not n:
        raise SystemExit("no complex produced a site; loosen the grid settings")
    print(f"  {n} scored, {skipped} skipped")
    print(f"  consensus sites per pocket: median {int(np.median(nsites))}; "
          f"top site agreed by {np.mean(ntypes):.2f} of {len(PROBES)} probe types")
    print(f"\n{'predictor':<18}{'dist to ligand (A)':>26}"
          f"{'coverage within ' + str(args.near) + ' A':>26}")
    print(f"{'':<18}{'median':>10}{'mean':>8}{'<2A':>8}{'median':>12}{'mean':>8}")
    for k in order:
        d, c = np.array(res[k]["dist"]), np.array(res[k]["cover"])
        print(f"{k:<18}{np.median(d):>10.2f}{d.mean():>8.2f}{(d < 2).mean():>8.2f}"
              f"{np.median(c):>12.2f}{c.mean():>8.2f}")
    if topk_n:
        print(f"\ntop-k: a candidate within {args.hit} A of the ligand, over "
              f"{topk_n} proteins")
        for kk in TOPK:
            print(f"  best of top {kk:<2}  {topk_hits.get(kk, 0) / topk_n:.3f}")

    print("\n'random' is the floor. 'buried' and 'centroid' are what a probe map has\n"
          "to beat: on a pre-carved pocket they are nearly unbeatable, which is why\n"
          "the whole protein is the default here.")


if __name__ == "__main__":
    main()
