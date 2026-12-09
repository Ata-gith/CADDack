#!/usr/bin/env python3
"""The fusion network on three held-out sets: ligands, proteins, or both.

    python scripts/split_comparison.py --data-dir /path/to/pdbbind [--seeds 0 1]

A single accuracy figure does not say what it is accuracy *at*. These three arms
train the same architecture on the same data and differ only in which complexes
are held out:

  scaffold  whole Bemis-Murcko scaffolds, so test ligands are chemically novel
            and nothing is said about their proteins
  protein   whole pocket groups, so test proteins are novel and nothing is said
            about their ligands
  both      the protein-disjoint test set, with the training complexes sharing a
            test scaffold dropped as well

The third arm trains on fewer complexes than the other two -- removing the shared
scaffolds costs about 890 rows -- so part of any drop it shows is the missing
data rather than the removed overlap. ``scripts/protein_split.py`` measures that
split for the random forest against a same-size random-drop control, which puts
roughly two thirds of the forest's equivalent drop down to the lost data.

The results are not interchangeable with each other and the arms are not ranked:
a feature helps on the axis it covers, and in this repo the ligand fingerprint
costs accuracy under the scaffold split while gaining it under the protein split.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _fusion_arms import read_metrics, report, run_arm   # noqa: E402

MODES = ["scaffold", "protein", "both"]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, default=Path("runs/split_comparison"),
                    help="where arm JSON and logs go; existing arms are reused")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1],
                    help="split seeds; differences are read within a seed")
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--protein-jaccard", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    results: dict = {}
    for seed in args.seeds:
        for mode in args.modes:
            path, _ran = run_arm(
                f"{mode}_s{seed}",
                ["--split-mode", mode, "--seed", str(seed),
                 "--test-size", str(args.test_size),
                 "--protein-jaccard", str(args.protein_jaccard)],
                args.data_dir, args.outdir, args.threads)
            results[(mode, seed)] = read_metrics(path)

    report(list(args.modes), results, args.seeds, baseline="scaffold")
    if "both" in args.modes and "scaffold" in args.modes:
        lost = [results[("scaffold", s)]["n_train"] - results[("both", s)]["n_train"]
                for s in args.seeds
                if ("both", s) in results and ("scaffold", s) in results]
        if lost:
            print(f"\n  the 'both' arm trains on {min(lost)}-{max(lost)} fewer "
                  "complexes, so its difference mixes lost overlap with lost data")


if __name__ == "__main__":
    main()
