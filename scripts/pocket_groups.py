#!/usr/bin/env python3
"""Group PDBbind complexes by protein, using pocket residues alone.

    python scripts/pocket_groups.py --data-dir /path/to/pdbbind [--threshold 0.5]

No UniProt index ships with the data, so identity has to come from the
structures. Two structures of the same protein share the residues lining the
site, by NAME AND AUTHOR NUMBER. Matching 60 such residues by chance is
impossible, so a high Jaccard is sufficient evidence that two complexes are the
same protein: the groups need no external labels, only a threshold that chance
cannot reach. This script measures where that threshold is, by sampling random
pairs, and then reports the grouping it produces.

``scripts/protein_split.py`` and ``scripts/build_fusion_demo.py --split-mode``
both construct the same groups; this is the script that justifies the threshold
they use. ``--save-labels`` writes one group label per complex, in the cache's
own order, for anything that wants to reuse the grouping.
"""
from __future__ import annotations

import argparse
import pickle
import random
from pathlib import Path

import numpy as np


def pocket_residues(data_dir: Path, pdb_id: str, with_chain: bool = False):
    """The residues lining one pocket, as (name, number) or (name, chain, number).

    Author numbering is what makes this work as an identity key, so the field is
    taken verbatim from columns 23-26 rather than renumbered.
    """
    f = data_dir / "v2015" / pdb_id / f"{pdb_id}_pocket.pdb"
    if not f.exists():
        f = data_dir / pdb_id / f"{pdb_id}_pocket.pdb"
    if not f.exists():
        return None
    out = set()
    for line in f.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 27:
            key = ((line[17:20].strip(), line[21], line[22:26].strip())
                   if with_chain else (line[17:20].strip(), line[22:26].strip()))
            out.add(key)
    return out or None


def jaccard(a, b) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def chance_level(res: dict, n_pairs: int, seed: int) -> np.ndarray:
    """Jaccard over random pairs: the distribution a threshold has to clear."""
    rng = random.Random(seed)
    keys = list(res)
    return np.array([jaccard(res[a], res[b]) for a, b in
                     ((rng.choice(keys), rng.choice(keys)) for _ in range(n_pairs))
                     if a != b])


def group(res: dict, threshold: float, max_members: int | None = None):
    """Single-linkage over residue Jaccard, blocked by shared residue.

    All-pairs would be ~7M set intersections on the refined set, so pockets are
    only compared when they share at least one residue key. That blocking is
    exact: two pockets with no residue in common have Jaccard 0.

    ``max_members`` additionally skips residue keys held by more than that many
    pockets. It is NOT exact and defaults to off. The reasoning for it was that
    ubiquitous residues generate most of the candidate pairs and link none of
    them, but a protein family with more members than the cap has all of its own
    defining residues above it, so its members are never compared to each other.
    On the refined set at Jaccard 0.5 a cap of 60 loses 195 of 1,975 links and
    splits the largest family from 169 members into 127, which is why
    build_fusion_demo.py -- which applies no cap -- reports 1,724 groups where a
    capped run reports 1,919.
    """
    parent = {k: k for k in res}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    index: dict = {}
    for k, v in res.items():
        for r in v:
            index.setdefault(r, []).append(k)

    cand = set()
    for members in index.values():
        if max_members is not None and len(members) > max_members:
            continue
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                cand.add((a, b) if a < b else (b, a))

    linked = 0
    for a, b in cand:
        if jaccard(res[a], res[b]) >= threshold:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
                linked += 1
    return {k: find(k) for k in res}, len(cand), linked


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="directory holding pdbbind_examples.pkl and the v2015 tree")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Jaccard at which two pockets count as the same protein")
    ap.add_argument("--n-random-pairs", type=int, default=20_000,
                    help="random pairs sampled to establish the chance level")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-members", type=int, default=None,
                    help="skip residue keys held by more than N pockets. Off by "
                         "default: it is a speed approximation that under-links "
                         "large protein families, whose own residues all exceed "
                         "any useful cap.")
    ap.add_argument("--general", action="store_true",
                    help="group the general set too, not only refined")
    ap.add_argument("--save-labels", type=Path, default=None,
                    help="write one group label per complex (.npy, object dtype)")
    args = ap.parse_args(argv)

    with open(args.data_dir / "pdbbind_examples.pkl", "rb") as fh:
        examples = pickle.load(fh)
    if not args.general:
        examples = [e for e in examples if getattr(e, "is_refined", True)]
    ids = [e.pdb_id for e in examples]

    res = {}
    for p in ids:
        r = pocket_residues(args.data_dir, p)
        if r is not None:
            res[p] = r
    if not res:
        raise SystemExit(f"no pocket files found under {args.data_dir}")
    sizes = [len(v) for v in res.values()]
    print(f"{len(res)} pockets of {len(ids)} complexes, "
          f"median {np.median(sizes):.0f} residues")

    rnd = chance_level(res, args.n_random_pairs, args.seed)
    print(f"\nrandom pairs (n={len(rnd)}): median {np.median(rnd):.3f}, "
          f"99th {np.percentile(rnd, 99):.3f}, "
          f"99.9th {np.percentile(rnd, 99.9):.3f}")
    for t in (0.3, 0.5, 0.7, 0.9):
        print(f"  fraction of random pairs above {t}: {(rnd > t).mean() * 100:.2f}%")
    above = (rnd > args.threshold).mean() * 100
    print(f"  => at the chosen {args.threshold}, chance reaches {above:.2f}%")

    labels, n_cand, linked = group(res, args.threshold, args.max_members)
    print(f"\ncandidate pairs after blocking: {n_cand:,}")
    print(f"pairs linked at Jaccard >= {args.threshold}: {linked:,}")
    groups: dict = {}
    for k, g in labels.items():
        groups.setdefault(g, []).append(k)
    gs = sorted((len(v) for v in groups.values()), reverse=True)
    multi = sum(s for s in gs if s > 1)
    print(f"groups: {len(groups)} for {len(res)} complexes")
    print(f"  largest groups: {gs[:12]}")
    print(f"  complexes in a group of 2+: {multi} ({multi / len(res) * 100:.0f}%)")

    if args.save_labels:
        # Complexes with no pocket file get their own id as a label, so they are
        # singletons rather than silently merged.
        out = np.array([labels.get(p, p) for p in ids], dtype=object)
        np.save(args.save_labels, out, allow_pickle=True)
        print(f"wrote {args.save_labels} ({len(out)} labels)")


if __name__ == "__main__":
    main()
