#!/usr/bin/env python3
"""Combine several fusion runs into a deep ensemble and score it.

Takes the JSON files written by ``build_fusion_demo.py`` for runs that differ
only in ``--init-seed``, averages their per-complex predictions, and measures
whether the *spread between members* tracks error.

That last part is the point. The variational head's epistemic term does not
work on this problem: Spearman 's -0.08 against absolute error, i.e. very
slightly worse than useless. Random-forest tree spread, which is the same idea
computed over bagged members rather than weight samples, reaches +0.207 and is
what the shipped uncertainty panel describes. A deep ensemble is the network's
version of tree spread, so if disagreement between independently initialised
networks tracks error, the network gets a usable uncertainty estimate for the
first time — and if it does not, that needs establishing before anything is
built on top of it.

Works off the exported predictions rather than the checkpoints deliberately:
it needs no model-construction arguments, so it keeps working when the
architecture flags change.

    python scripts/ensemble_fusion.py run_s0.json run_s1.json run_s2.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def spearman(a, b):
    """Rank correlation without scipy, average ranks for ties."""
    import pandas as pd

    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom else float("nan")


def load(paths):
    """Per-complex predictions from each run, aligned on the shared ids.

    Runs are only comparable when they were scored on the same split, so the
    split seed is checked rather than assumed: averaging predictions made on
    different test sets would produce a number that means nothing.
    """
    runs, seeds = [], set()
    for p in paths:
        j = json.loads(Path(p).read_text())
        cfg = j.get("config", {})
        seeds.add(cfg.get("seed"))
        runs.append({c["id"]: c for c in j["complexes"]})
    if len(seeds) > 1:
        raise SystemExit(
            f"runs use different split seeds {sorted(seeds)}; they were scored "
            "on different test sets and cannot be ensembled")
    shared = set(runs[0])
    for r in runs[1:]:
        shared &= set(r)
    ids = sorted(shared)
    if not ids:
        raise SystemExit("no complexes in common across the given runs")
    dropped = max(len(r) for r in runs) - len(ids)
    if dropped:
        print(f"note: {dropped} complexes missing from at least one run, dropped")
    return ids, runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path,
                    help="fusion JSON files differing only in --init-seed")
    ap.add_argument("--out", type=Path, default=None,
                    help="write the ensembled predictions here")
    args = ap.parse_args(argv)

    if len(args.runs) < 2:
        raise SystemExit("an ensemble needs at least two runs")

    ids, runs = load(args.runs)
    y = np.array([runs[0][i]["measured"] for i in ids], dtype=float)
    preds = np.array([[r[i]["pred"] for i in ids] for r in runs], dtype=float)
    ale = np.array([[r[i]["ale"] for i in ids] for r in runs], dtype=float)
    epi = np.array([[r[i]["epi"] for i in ids] for r in runs], dtype=float)

    mean = preds.mean(axis=0)
    # Disagreement between members. ddof=1 because these are a sample of the
    # initialisations we could have drawn, not the whole population; with 3
    # members the difference is not cosmetic.
    spread = preds.std(axis=0, ddof=1)
    # Variances average, not standard deviations.
    ale_mean = np.sqrt((ale ** 2).mean(axis=0))

    def report(name, p):
        err = np.abs(p - y)
        r = float(np.corrcoef(p, y)[0, 1])
        mae = float(err.mean())
        rmse = float(np.sqrt(((p - y) ** 2).mean()))
        ss = 1.0 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f"  {name:<22} r={r:.3f}  MAE={mae:.3f}  RMSE={rmse:.3f}  "
              f"R2={float(ss):.3f}  span={p.std(ddof=1)/y.std(ddof=1):.2f}")
        return r, mae

    print(f"{len(ids)} complexes, {len(runs)} members")
    for k, p in enumerate(preds):
        report(f"member {k}", p)
    member_r = [float(np.corrcoef(p, y)[0, 1]) for p in preds]
    ens_r, _ = report("ENSEMBLE", mean)
    print(f"  best member r={max(member_r):.3f}  mean member r="
          f"{np.mean(member_r):.3f}  ensemble gain over mean member "
          f"{ens_r - float(np.mean(member_r)):+.3f}")

    err = np.abs(mean - y)
    print("\nuncertainty vs absolute error (Spearman):")
    print(f"  ensemble spread        {spearman(spread, err):+.3f}"
          "   <- the network's analogue of forest tree spread (+0.207)")
    print(f"  variational epistemic  {spearman(epi.mean(axis=0), err):+.3f}"
          "   <- measured at -0.08 on a single run")
    print(f"  aleatoric              {spearman(ale_mean, err):+.3f}")
    print(f"  spread + aleatoric     "
          f"{spearman(np.sqrt(spread ** 2 + ale_mean ** 2), err):+.3f}")

    # A spread that tracks error is only useful if it is also calibrated, so
    # report coverage alongside: a perfect ranking with the wrong scale still
    # produces intervals nobody can act on.
    total = np.sqrt(spread ** 2 + ale_mean ** 2)
    for k in (1, 2):
        print(f"  coverage at {k} sigma     {float((err <= k * total).mean()):.3f}"
              f"   (nominal {0.683 if k == 1 else 0.954:.3f})")

    if args.out:
        args.out.write_text(json.dumps({
            "n_members": len(runs),
            "sources": [str(p) for p in args.runs],
            "complexes": [
                {"id": i, "measured": float(yy), "pred": round(float(m), 3),
                 "spread": round(float(s), 3), "ale": round(float(a), 3)}
                for i, yy, m, s, a in zip(ids, y, mean, spread, ale_mean)],
        }, indent=1))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
