#!/usr/bin/env python3
"""Train the pocket-conditioned pharmacophore denoiser.

    python scripts/train_pharmacophore_diffusion.py --data ... --epochs 40

Reported against the baselines in scripts/pharmacophore_baselines.py, which this
has to beat to mean anything: F1 0.258 for random points scattered in the cavity,
and 0.322 for an oracle told the true count and types that only has to place
them. The model is scored both ways -- given the true count, and given a count
predicted from the pocket -- so it is compared with each baseline on that
baseline's own terms.
"""
from __future__ import annotations

import argparse
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from caddack.denovo import Pharmacophore, aggregate, score  # noqa: E402
from caddack.denovo.diffusion import (  # noqa: E402
    encode_pocket_pos,
    encode_points,
    loss_on,
    sample,
)
from caddack.denovo.egnn import Denoiser, PocketEncoder  # noqa: E402
from caddack.denovo.schedule import cosine_schedule  # noqa: E402


def nearest_pocket(rec, k: int):
    """The k pocket atoms closest to the centroid.

    A pocket averages 396 atoms and the messages are dense, so cost grows with
    every one of them. The ligand sits near the centroid -- a median 2.19 A from
    it -- so the far shell contributes little and costs most.
    """
    d = np.linalg.norm(rec["pocket_pos"], axis=1)
    idx = np.argsort(d)[:k]
    return rec["pocket_pos"][idx], rec["pocket_el"][idx].astype(np.int64)


def shape_descriptor(rec, n_bins=12, rmax=14.0):
    d = np.linalg.norm(rec["pocket_pos"], axis=1)
    el = rec["pocket_el"]
    v = np.concatenate([np.histogram(d[el == e], bins=n_bins, range=(0.0, rmax))[0]
                        for e in range(10)]).astype(np.float64)
    return v / (np.linalg.norm(v) + 1e-9)


def count_features(rec):
    """Pocket size and crowding -- the two numbers that predict how many points.

    n_points correlates +0.55 with total pocket atoms and -0.53 with atoms packed
    within 8 A of the centroid: a bigger pocket holds a bigger ligand, and a
    crowded centre leaves less room.
    """
    d = np.linalg.norm(rec["pocket_pos"], axis=1)
    return np.array([len(d), (d < 8.0).sum(), (d < 5.0).sum()], dtype=np.float64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path,
                    default=Path("/home/user/pdbbind/pharmacophore_data.pkl"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--pocket-layers", type=int, default=2)
    ap.add_argument("--pocket-atoms", type=int, default=128)
    ap.add_argument("--timesteps", type=int, default=500)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8, help="complexes per optimiser step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-n", type=int, default=120,
                    help="held-out complexes scored each evaluation")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--out", type=Path, default=REPO / "models" / "pharmacophore")
    args = ap.parse_args(argv)

    import torch

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    with open(args.data, "rb") as fh:
        records = pickle.load(fh)
    print(f"  {len(records)} complexes")

    # Hold out whole clusters of near-identical pocket shape, so no test pocket is
    # scored against its own twin sitting in training.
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
    tr = np.flatnonzero(~np.isin(groups, list(test_groups)))
    print(f"  train {len(tr)}  test {len(te)}")

    # Count model: ordinary least squares on three pocket numbers. Deliberately
    # the simplest thing that uses the correlations measured earlier.
    A = np.stack([count_features(records[i]) for i in tr])
    A = np.hstack([A, np.ones((len(A), 1))])
    b = np.array([len(records[i]["point_type"]) for i in tr], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    Ate = np.hstack([np.stack([count_features(records[i]) for i in te]),
                     np.ones((len(te), 1))])
    pred_n = np.clip(np.round(Ate @ coef), 4, 70).astype(int)
    true_n = np.array([len(records[i]["point_type"]) for i in te])
    print(f"  count model: MAE {np.abs(pred_n - true_n).mean():.1f} points "
          f"(predicting the median would give "
          f"{np.abs(np.median(true_n) - true_n).mean():.1f})")

    schedule = cosine_schedule(args.timesteps)
    encoder = PocketEncoder.build(hidden=args.hidden, layers=args.pocket_layers)
    model = Denoiser.build(hidden=args.hidden, layers=args.layers)
    params = list(encoder.parameters()) + list(model.parameters())
    print(f"  parameters: {sum(p.numel() for p in params):,}")
    opt = torch.optim.Adam(params, lr=args.lr)

    cache = {}

    def pocket_of(i):
        if i not in cache:
            pos, el = nearest_pocket(records[i], args.pocket_atoms)
            cache[i] = (encode_pocket_pos(pos, torch), torch.tensor(el))
        return cache[i]

    def evaluate(tag):
        idx = te[:args.eval_n]
        rows_true, rows_pred = [], []
        encoder.eval()
        for k, i in enumerate(idx):
            rec = records[i]
            ppos, pel = pocket_of(i)
            with torch.no_grad():
                ph = encoder(ppos, pel)
            truth = Pharmacophore(rec["point_pos"].astype(np.float64),
                                  rec["point_type"].astype(np.int64))
            for n_pts, bucket in ((len(truth), rows_true), (int(pred_n[k]), rows_pred)):
                pos, typ = sample(model, ph, ppos, n_pts, schedule, torch,
                                  steps=args.sample_steps)
                bucket.append(score(Pharmacophore(pos, typ), truth))
        encoder.train()
        model.train()
        a_true, a_pred = aggregate(rows_true), aggregate(rows_pred)
        print(f"    [{tag}] given true count : F1 {a_true['f1']:.3f} "
              f"(recall {a_true['recall']:.3f}, precision {a_true['precision']:.3f}, "
              f"chamfer {a_true['chamfer']:.2f})   vs oracle baseline 0.322")
        print(f"    [{tag}] predicted count  : F1 {a_pred['f1']:.3f} "
              f"(recall {a_pred['recall']:.3f}, precision {a_pred['precision']:.3f}, "
              f"chamfer {a_pred['chamfer']:.2f})   vs random-cavity baseline 0.258",
              flush=True)
        return a_true, a_pred

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / "checkpoint.pt"
    # The checkpoint carries the shape of the model that wrote it. Resuming into
    # a different architecture raises a wall of size-mismatch errors, and a
    # restart loop will repeat it forever: a leftover checkpoint from a smaller
    # smoke-test run did exactly that. Mismatches start fresh and say so.
    arch = {"hidden": args.hidden, "layers": args.layers,
            "pocket_layers": args.pocket_layers, "timesteps": args.timesteps}
    start = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state.get("arch") != arch:
            print(f"  checkpoint was written by a different architecture "
                  f"({state.get('arch')} vs {arch}); starting fresh")
        else:
            encoder.load_state_dict(state["encoder"])
            model.load_state_dict(state["model"])
            if "opt" in state:
                opt.load_state_dict(state["opt"])
            start = int(state["epoch"])
            print(f"  resumed from epoch {start}")

    order = np.array(tr)
    for epoch in range(start, args.epochs):
        rng.shuffle(order)
        t0, total, nb = time.perf_counter(), 0.0, 0
        opt.zero_grad()
        for step, i in enumerate(order):
            rec = records[i]
            ppos, pel = pocket_of(i)
            ph = encoder(ppos, pel)
            z0 = encode_points(rec["point_pos"].astype(np.float64),
                               rec["point_type"].astype(np.int64), torch)
            loss = loss_on(model, ph, ppos, z0, schedule, rng, torch) / args.accum
            loss.backward()
            total += float(loss) * args.accum
            nb += 1
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                opt.zero_grad()
        print(f"  epoch {epoch + 1:3d}/{args.epochs}  loss {total / nb:.4f}  "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
        torch.save({"encoder": encoder.state_dict(), "model": model.state_dict(),
                    "opt": opt.state_dict(), "epoch": epoch + 1, "arch": arch,
                    "args": {k: str(v) for k, v in vars(args).items()}, "coef": coef},
                   ckpt)
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            evaluate(f"epoch {epoch + 1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
