#!/usr/bin/env python3
"""What a pocket-to-pharmacophore model has to beat.

    python scripts/pharmacophore_baselines.py --data /path/to/pharmacophore_data.pkl

Four baselines, none of which learn anything. They exist because this project has
repeatedly found a trivial method matching a sophisticated one, and because
PDBbind pockets are carved around their ligand -- the pocket centroid sits a
median 2.19 A from the ligand centroid -- so a model is handed the location for
free. Every baseline here is handed it too.

    centroid_blob    every point on the pocket centroid, types by frequency
    cavity_random    points scattered in the open space the pocket encloses
    oracle_count     the true number and types, positions still random
    retrieval        the nearest training pocket's points, copied across

oracle_count is the interesting one: it is given exactly what a model would have
to infer about composition, and only has to place the points. The gap between it
and a model says whether the model learned geometry or just counting.
"""
from __future__ import annotations

import argparse
import pickle
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from caddack.denovo import N_FAMILIES, Pharmacophore, aggregate, score  # noqa: E402

CAVITY_RADIUS = 8.0
CLEARANCE = 3.0


def cavity_samples(pocket_pos, n, rng, radius=CAVITY_RADIUS, clearance=CLEARANCE):
    """Random points inside the pocket's open space, near the centroid.

    Rejection sampling: inside ``radius`` of the centroid and at least
    ``clearance`` from every pocket atom, which is roughly where a ligand atom
    can sit without clashing.
    """
    out, guard = [], 0
    while len(out) < n and guard < 200 * n:
        guard += 1
        p = rng.normal(0.0, radius / 2.0, 3)
        if np.linalg.norm(p) > radius:
            continue
        if len(pocket_pos) and np.linalg.norm(pocket_pos - p, axis=1).min() < clearance:
            continue
        out.append(p)
    while len(out) < n:                       # a tight pocket; fall back to centre
        out.append(np.zeros(3))
    return np.asarray(out)


def shape_descriptor(rec, n_bins=12, rmax=14.0):
    """Rotation-invariant pocket descriptor: distance histogram per element.

    Retrieval needs some notion of a similar pocket, and the cache holds no
    residue names. Distances from the centroid are unchanged by rotation, which
    matters because nothing here is structurally aligned.
    """
    d = np.linalg.norm(rec["pocket_pos"], axis=1)
    el = rec["pocket_el"]
    out = []
    for e in range(10):
        h, _ = np.histogram(d[el == e], bins=n_bins, range=(0.0, rmax))
        out.append(h)
    v = np.concatenate(out).astype(np.float64)
    return v / (np.linalg.norm(v) + 1e-9)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path,
                    default=Path("/home/user/pdbbind/pharmacophore_data.pkl"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tolerance", type=float, default=1.5)
    args = ap.parse_args(argv)

    with open(args.data, "rb") as fh:
        records = pickle.load(fh)
    print(f"  {len(records)} complexes")

    # Type frequencies over the whole set, for the baselines that guess composition.
    counts = np.zeros(N_FAMILIES)
    for r in records:
        counts += np.bincount(r["point_type"], minlength=N_FAMILIES)
    freq = counts / counts.sum()
    median_n = int(np.median([len(r["point_type"]) for r in records]))
    print("  type frequencies: "
          + ", ".join(f"{f:.2f}" for f in freq) + f"   median points {median_n}")

    desc = np.stack([shape_descriptor(r) for r in records])
    groups = np.array([r["id"] for r in records])   # placeholder, replaced below

    # Protein-disjoint split by pocket-residue identity is done in
    # scripts/protein_split.py; here the cache has no residues, so hold out whole
    # SHAPE clusters instead -- pockets whose descriptors are near-identical are
    # almost certainly the same protein, and keeping them together stops a test
    # pocket being scored against its own twin.
    sim = desc @ desc.T
    parent = list(range(len(records)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    close = np.argwhere(sim > 0.995)
    for a, b in close:
        if a < b:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
    groups = np.array([find(i) for i in range(len(records))])
    n_grouped = len(records) - len(set(groups.tolist()))
    print(f"  near-identical pocket shapes merged: {n_grouped} complexes")

    results = {k: [] for k in
               ("centroid_blob", "cavity_random", "oracle_count", "retrieval")}
    for seed in range(args.seeds):
        rng_py = random.Random(seed)
        rng = np.random.default_rng(seed)
        uniq = sorted(set(groups.tolist()))
        rng_py.shuffle(uniq)
        test_groups, n = set(), 0
        for g in uniq:
            if n >= 0.2 * len(records):
                break
            test_groups.add(g)
            n += int((groups == g).sum())
        te = np.flatnonzero(np.isin(groups, list(test_groups)))
        tr = np.flatnonzero(~np.isin(groups, list(test_groups)))

        tr_desc = desc[tr]
        rows = {k: [] for k in results}
        for i in te:
            rec = records[i]
            true = Pharmacophore(rec["point_pos"].astype(np.float64),
                                 rec["point_type"].astype(np.int64))

            types = rng.choice(N_FAMILIES, size=median_n, p=freq)
            rows["centroid_blob"].append(score(
                Pharmacophore(np.zeros((median_n, 3)), types), true, args.tolerance))

            rows["cavity_random"].append(score(
                Pharmacophore(cavity_samples(rec["pocket_pos"], median_n, rng), types),
                true, args.tolerance))

            rows["oracle_count"].append(score(
                Pharmacophore(cavity_samples(rec["pocket_pos"], len(true), rng),
                              true.types.copy()),
                true, args.tolerance))

            j = tr[int(np.argmax(tr_desc @ desc[i]))]
            nb = records[j]
            rows["retrieval"].append(score(
                Pharmacophore(nb["point_pos"].astype(np.float64),
                              nb["point_type"].astype(np.int64)),
                true, args.tolerance))

        for k in results:
            results[k].append(aggregate(rows[k]))
        print(f"  seed {seed}: test {len(te)}, train {len(tr)}", flush=True)

    print(f"\n{'baseline':<16}{'F1':>16}{'recall':>9}{'precision':>11}"
          f"{'chamfer':>10}{'n_pred':>8}")
    for k, v in results.items():
        f1 = np.array([x["f1"] for x in v])
        print(f"{k:<16}{f1.mean():>10.3f} +-{f1.std(ddof=1):.3f}"
              f"{np.mean([x['recall'] for x in v]):>9.3f}"
              f"{np.mean([x['precision'] for x in v]):>11.3f}"
              f"{np.mean([x['chamfer'] for x in v]):>10.2f}"
              f"{np.mean([x['n_pred'] for x in v]):>8.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
