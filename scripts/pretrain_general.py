#!/usr/bin/env python3
"""Does pretraining on PDBbind's general set help the fusion network?

    python scripts/pretrain_general.py --data-dir /path/to/pdbbind [--seeds 0 1]

The refined set gives 2,959 training complexes. The general set holds 8,139 more
with weaker affinity labels, which is the obvious thing to try when a model looks
data-limited. This script trains a baseline arm and a pretrained arm at each
seed and reports the difference within each seed.

Two things it does before training, both of which have bitten this experiment
before:

1. **The pool is filtered against the test set, on ligands AND proteins.** A
   general-set complex is dropped if it shares a Bemis-Murcko scaffold with any
   test ligand, or a pocket with any test protein above ``--protein-jaccard``.
   The protein filter is the one that matters: it removes about 1,887 complexes
   against the scaffold filter's 293, so filtering on scaffolds alone would hand
   the pretraining stage a sixth of the test set's proteins.

2. **The interaction-term cache is warmed first.** ``build_fusion_demo`` drops a
   complex with no cached Vina terms, and the shipped cache was built over the
   refined set only, so every general-set complex would be dropped -- making the
   pretraining stage a no-op that still printed a pool size. The script now
   refuses rather than reporting such a run, but computing the terms up front is
   what keeps a seed inside one sitting, and the cache is shared across seeds.

``--pretrain-epochs`` defaults to a matched gradient budget rather than a tuned
number: 6 epochs over a ~5,959-complex pool is about 35,750 complex-updates,
against the 35,508 the 12-epoch fine-tune does over 2,959. A null result at this
budget is a null result at this budget, which is worth stating as such.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _fusion_arms import read_metrics, report, run_arm   # noqa: E402


def warm_vina_cache(data_dir: Path, seeds: list[int], test_size: float,
                    threshold: float) -> None:
    """Compute and cache interaction terms for every complex the arms will use.

    Uses ``build_fusion_demo``'s own pool filter and term function, so the cache
    written here is exactly the one a run would have built for itself.
    """
    from build_fusion_demo import (CACHE_NAME, _filter_pretrain_pool,
                                   complex_vina_terms)
    from caddack.qsar.split import scaffold_split
    import pandas as pd

    with open(data_dir / CACHE_NAME, "rb") as fh:
        allex = pickle.load(fh)
    refined = [e for e in allex if getattr(e, "is_refined", True)]
    general = [e for e in allex if not getattr(e, "is_refined", True)]
    print(f"refined {len(refined)}, general {len(general)}", flush=True)

    # The pool depends on the test set, so it depends on the split seed. Size it
    # for every seed the run will use and cache the union.
    need = {e.pdb_id: e for e in refined}
    for seed in seeds:
        frame = pd.DataFrame({"smiles": [e.ligand_smiles for e in refined]})
        _tr, te = scaffold_split(frame, smiles_col="smiles",
                                 test_size=test_size, seed=seed)
        pool = _filter_pretrain_pool(general, [refined[i] for i in te],
                                     data_dir, threshold)
        print(f"  seed {seed}: pool {len(pool)}", flush=True)
        for e in pool:
            need.setdefault(e.pdb_id, e)

    cache = data_dir / "vina_terms.json"
    lookup = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [e for pid, e in need.items() if pid not in lookup]
    print(f"interaction terms: {len(lookup)} cached, {len(todo)} to compute",
          flush=True)
    if not todo:
        return
    t0, failed = time.time(), 0
    for i, ex in enumerate(todo, 1):
        terms = complex_vina_terms(data_dir, ex.pdb_id, with_contacts=False,
                                   smiles=ex.ligand_smiles)
        if terms is None:
            failed += 1
        else:
            lookup[ex.pdb_id] = terms
        if i % 1000 == 0:
            cache.write_text(json.dumps(lookup))   # partial progress survives
            print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    cache.write_text(json.dumps(lookup))
    print(f"interaction terms: {len(lookup)} cached "
          f"({len(todo) - failed} new, {failed} with none) "
          f"in {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, default=Path("runs/pretrain_general"),
                    help="where arm JSON and logs go; existing arms are reused")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1],
                    help="split seeds; differences are read within a seed")
    ap.add_argument("--pretrain-epochs", type=int, default=6,
                    help="epochs over the general-set pool (default: a matched "
                         "gradient budget against the 12-epoch fine-tune)")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--protein-jaccard", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-warm", action="store_true",
                    help="assume the interaction-term cache already covers the pool")
    args = ap.parse_args(argv)

    if not args.skip_warm:
        warm_vina_cache(args.data_dir, args.seeds, args.test_size,
                        args.protein_jaccard)

    pre = f"pretrained_{args.pretrain_epochs}ep"
    arms = {
        "baseline": [],
        pre: ["--pretrain-general",
              "--pretrain-epochs", str(args.pretrain_epochs),
              "--protein-jaccard", str(args.protein_jaccard)],
    }

    results: dict = {}
    for seed in args.seeds:
        for arm, flags in arms.items():
            path, _ran = run_arm(f"{arm}_s{seed}",
                                 [*flags, "--seed", str(seed),
                                  "--split-mode", "scaffold",
                                  "--test-size", str(args.test_size)],
                                 args.data_dir, args.outdir, args.threads)
            results[(arm, seed)] = read_metrics(path)

    pooled = {r["pretrain_size"] for (a, _s), r in results.items() if a == pre}
    if pooled:
        print(f"\npretraining pool actually used: "
              f"{sorted(x for x in pooled if x)} complexes")
    report(list(arms), results, args.seeds, baseline="baseline")


if __name__ == "__main__":
    main()
