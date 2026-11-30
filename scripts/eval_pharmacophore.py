#!/usr/bin/env python3
"""Score a pharmacophore checkpoint against the baselines, without disturbing training.

    python scripts/eval_pharmacophore.py [--n 60]

Reads models/pharmacophore/checkpoint.pt, which the trainer rewrites every
epoch, and reproduces the trainer's own split so the held-out complexes are the
same ones. Useful because the trainer's own evaluation only prints every few
epochs, and because a reading should be obtainable from the artefact rather than
only from the run that produced it.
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
sys.path.insert(0, str(REPO / "scripts"))

from train_pharmacophore_diffusion import (  # noqa: E402
    count_features,
    nearest_pocket,
    shape_descriptor,
)

from caddack.denovo import Pharmacophore, aggregate, score  # noqa: E402
from caddack.denovo.diffusion import encode_pocket_pos, sample  # noqa: E402
from caddack.denovo.egnn import Denoiser, PocketEncoder  # noqa: E402
from caddack.denovo.schedule import cosine_schedule  # noqa: E402

BASELINE_ORACLE = 0.322      # true count and types, random positions in the cavity
BASELINE_RANDOM = 0.258      # random count, random types, random positions


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path,
                    default=Path("/home/user/pdbbind/pharmacophore_data.pkl"))
    ap.add_argument("--ckpt", type=Path,
                    default=REPO / "models" / "pharmacophore" / "checkpoint.pt")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch

    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = state["arch"]
    print(f"  checkpoint: epoch {state['epoch']}, {arch}")

    with open(args.data, "rb") as fh:
        records = pickle.load(fh)

    desc = np.stack([shape_descriptor(r) for r in records])
    parent = list(range(len(records)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in np.argwhere(desc @ desc.T > 0.995):
        if a < b:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
    groups = np.array([find(i) for i in range(len(records))])
    rng_py = random.Random(args.seed)
    uniq = sorted(set(groups.tolist()))
    rng_py.shuffle(uniq)
    test_groups, n = set(), 0
    for g in uniq:
        if n >= 0.2 * len(records):
            break
        test_groups.add(g)
        n += int((groups == g).sum())
    te = np.flatnonzero(np.isin(groups, list(test_groups)))

    coef = state["coef"]
    A = np.hstack([np.stack([count_features(records[i]) for i in te]),
                   np.ones((len(te), 1))])
    pred_n = np.clip(np.round(A @ coef), 4, 70).astype(int)

    encoder = PocketEncoder.build(hidden=arch["hidden"], layers=arch["pocket_layers"])
    model = Denoiser.build(hidden=arch["hidden"], layers=arch["layers"])
    encoder.load_state_dict(state["encoder"])
    model.load_state_dict(state["model"])
    encoder.eval()
    model.eval()
    schedule = cosine_schedule(arch["timesteps"])
    torch.manual_seed(args.seed)

    rows_true, rows_pred = [], []
    for k, i in enumerate(te[:args.n]):
        rec = records[i]
        pos, el = nearest_pocket(rec, 128)
        ppos = encode_pocket_pos(pos, torch)
        with torch.no_grad():
            ph = encoder(ppos, torch.tensor(el))
        truth = Pharmacophore(rec["point_pos"].astype(np.float64),
                              rec["point_type"].astype(np.int64))
        for n_pts, bucket in ((len(truth), rows_true), (int(pred_n[k]), rows_pred)):
            p, t = sample(model, ph, ppos, n_pts, schedule, torch,
                          steps=args.sample_steps)
            bucket.append(score(Pharmacophore(p, t), truth))

    for label, rows, bar in (("given the true count", rows_true, BASELINE_ORACLE),
                             ("count predicted from the pocket", rows_pred,
                              BASELINE_RANDOM)):
        a = aggregate(rows)
        verdict = "BEATS" if a["f1"] > bar else "below"
        print(f"  {label:<32} F1 {a['f1']:.3f}  recall {a['recall']:.3f}  "
              f"precision {a['precision']:.3f}  chamfer {a['chamfer']:.2f} A"
              f"   [{verdict} baseline {bar}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
