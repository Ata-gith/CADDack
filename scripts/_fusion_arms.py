"""Shared plumbing for the experiments that train the fusion network in arms.

An "arm" is one invocation of ``build_fusion_demo.py`` with a named set of extra
flags. An experiment runs the same arms at several split seeds and reads the
difference *within* each seed, because the seed-to-seed noise on this setup is
0.024 in Pearson r -- larger than most of the effects being measured, so an
unpaired comparison of two single runs says almost nothing.

Arms are skipped when their output JSON already exists, which makes a run
resumable and lets previously computed baselines count without recomputing them.
Nothing here hardcodes a result: a table is only printed for arms that are on
disk, and a missing arm is reported as missing rather than filled in.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "scripts" / "build_fusion_demo.py"

# Flags shared by every arm of every experiment here: the configuration the
# shipped docs/fusion.json was built with. An experiment adds to this, so a
# difference it reports is attributable to what it added.
BASE_FLAGS = [
    "--epochs", "12",
    "--vina-features",
    "--geo-readout", "interaction",
    # The pose control twins and MC draws cost real time and do not affect the
    # affinity metrics, which are computed before any pose work begins.
    "--pose-controls", "1",
    "--pose-mc", "2",
]


def run_arm(tag: str, flags: list[str], data_dir: Path, outdir: Path,
            threads: int = 4) -> tuple[Path, bool]:
    """Train one arm unless its output is already there. Returns (json, ran)."""
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{tag}.json"
    log = outdir / f"{tag}.log"
    if out.exists():
        print(f"  [have] {tag}", flush=True)
        return out, False

    cmd = [sys.executable, str(BUILD), "--data-dir", str(data_dir),
           *BASE_FLAGS, *flags,
           "--prefix", str(outdir / tag), "--out", str(out)]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    print(f"  [run ] {tag}  ({time.strftime('%H:%M')})", flush=True)
    t0 = time.time()
    with log.open("w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    mins = (time.time() - t0) / 60
    if rc != 0 or not out.exists():
        # Surface the tail rather than a bare code: the script exits non-zero on
        # purpose when a guard trips, and the message is the useful part.
        tail = "\n".join(log.read_text().splitlines()[-12:])
        raise SystemExit(f"arm {tag} failed (rc={rc}) after {mins:.0f} min\n"
                         f"--- tail of {log} ---\n{tail}")
    print(f"  [done] {tag}  {mins:.0f} min", flush=True)
    return out, True


def read_metrics(path: Path) -> dict:
    d = json.loads(path.read_text())
    m, c = d["metrics"], d.get("config", {})
    return {"pearson": m["pearson"], "mae": m["mae"], "r2": m["r2"],
            "n_train": m.get("n_train"), "n_test": m.get("n_test"),
            "split_mode": c.get("split_mode"), "seed": c.get("seed"),
            "pretrain_size": c.get("pretrain_size", 0)}


def _agg(vals: list[float]) -> str:
    if len(vals) == 1:
        return f"{vals[0]:.3f}       "
    return f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}"


def report(arm_order: list[str], results: dict[tuple[str, int], dict],
           seeds: list[int], baseline: str, noise: float = 0.024) -> None:
    """Print each arm's mean, then its paired difference against ``baseline``."""
    print(f"\n{'arm':<28}{'Pearson r':>16}{'MAE':>16}{'R2':>16}{'n_train':>10}")
    for arm in arm_order:
        rows = [results[(arm, s)] for s in seeds if (arm, s) in results]
        if not rows:
            print(f"{arm:<28}{'(not run)':>16}")
            continue
        ns = {r["n_train"] for r in rows}
        n = str(min(ns)) if len(ns) == 1 else f"{min(ns)}-{max(ns)}"
        print(f"{arm:<28}{_agg([r['pearson'] for r in rows]):>16}"
              f"{_agg([r['mae'] for r in rows]):>16}"
              f"{_agg([r['r2'] for r in rows]):>16}{n:>10}")

    print(f"\npaired against '{baseline}', within seed "
          f"(seed noise on this setup is {noise:.3f} in r):")
    for arm in arm_order:
        if arm == baseline:
            continue
        d = [results[(arm, s)]["pearson"] - results[(baseline, s)]["pearson"]
             for s in seeds
             if (arm, s) in results and (baseline, s) in results]
        if not d:
            print(f"  {arm:<26} (no paired seeds)")
            continue
        sd = f" ± {statistics.stdev(d):.3f}" if len(d) > 1 else ""
        mean = statistics.mean(d)
        verdict = ("above the noise" if abs(mean) > noise else
                   "inside the noise, so not a measured effect")
        print(f"  {arm:<26}{mean:+.3f}{sd}  over {len(d)} seed(s) — {verdict}")
    if len(seeds) < 3:
        print(f"\n  {len(seeds)} seeds is enough to see the sign of a large effect "
              "and not enough to put a tight interval on it.")
