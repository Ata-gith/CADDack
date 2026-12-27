#!/usr/bin/env python3
"""Can anything here rank CLASH-FREE poses? The de novo go/no-go test.

    python scripts/pose_gradient.py [--data-dir DIR] [--n-complexes N] [--decoys K]

scripts/pose_ranking.py showed that the pose margins in this project come from
steric clash: Vina's terms separate a crystal pose from a rigidly displaced one
perfectly, and with the repulsion term zeroed they drop to chance. Clash
detection is a hard constraint, and useful as one, but a fragment-growing search
needs something else -- a score that keeps improving as a partly-built ligand
gets closer to right. That is a gradient over poses that do not clash.

This measures whether any scorer available here has one.

**Decoys.** Rigid-body perturbations of the crystal ligand -- a random rotation
about its centroid plus a random translation -- kept only when no ligand atom
comes closer to a pocket atom than --clash-min-dist. The clash signal is removed
by construction, so a scorer that reads only clash scores at chance here. Decoys
are drawn across a spread of RMSD so the gradient, not just the argmax, is
visible. Acceptance rate and achieved RMSD are reported: if clash-free decoys
cannot be generated at all beyond about an angstrom, that is itself the answer,
and it means clash and binding mode are not separable at this scale.

The threshold is GEOMETRIC and DATASET-LEVEL, not per-complex, and that matters.
The first version of this script rejected any decoy whose Vina repulsion exceeded
its own native's. Every surviving decoy then had repulsion <= native by
construction, so the repulsion term argued *for* the decoys and the full-Vina arm
scored its own natives down -- top-1 0.119 against 0.424 for the same score with
repulsion removed. That was an artefact of the sampler, not a property of Vina.
The default 1.61 A is the 5th percentile of the closest ligand-pocket contact
across 400 refined crystal poses (median 1.89 A), so an accepted decoy is at
least as uncrowded as 95% of real structures, and the same bar applies to every
complex.

**Two numbers, because a reward needs both.**

  top-1   how often the native pose scores best of all candidates. Chance is
          1/(K+1). An argmax that is right is necessary for the search to stop
          in the right place.
  rho     Spearman between score and RMSD-from-native, per complex, averaged.
          Positive means the score worsens as the pose does. This is the one
          that matters for growing: an argmax with no gradient gives a search
          nothing to climb.

**Kill criterion, fixed before the first run.**

  PASS      top-1 >= 0.50 AND rho >= +0.30
            Calibrated against this repo's own re-docking result, 60% top-1
            within 2 A. Identifying a crystal pose among K rigid clash-free
            decoys should be no harder than that, so a scorer below it is worse
            than the docking already shipped.
  MARGINAL  top-1 >= 0.20 OR rho >= +0.15
            Some signal. Usable only with a much narrower search than fragment
            growing, and not on its own.
  KILL      below both
            No scorer here provides a usable pose gradient. Fragment growing on
            this stack cannot work as proposed: the generator would be steered
            by a clash filter alone, which rejects impossible poses and cannot
            prefer good ones. The de novo direction then needs an external or
            purpose-trained pose scorer BEFORE any generator is written, and
            that -- not the generator -- is the next piece of work.

A KILL is a real outcome, not a failure of the experiment. It is cheaper to
find here than after building a search that optimises a constraint.

**What this does not test.** Decoys are rigid transforms of the crystal
conformer, so torsional error is absent and RMSD needs no symmetry correction.
A real grown ligand differs in both. This is therefore the easy version of the
question, and a scorer that fails it fails the harder one too.
"""
from __future__ import annotations

import argparse
import base64
import json
import pathlib
import pickle
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from caddack.affinity import features_from_atoms  # noqa: E402

# Vina's published weights over gauss1, gauss2, repulsion, hydrophobic, hbond,
# which occupy feature indices 7..11.
VINA_IDX = slice(7, 12)
VINA_W = np.array([-0.0356, -0.00516, 0.840, -0.0351, -0.587])
REPULSION_I = 9


def load_forest(bundle_path: pathlib.Path):
    B = json.loads(bundle_path.read_text())
    F = B["forest"]

    def dec(k, dt):
        return np.frombuffer(base64.b64decode(F[k]), dtype=dt)

    feat, thr = dec("feature", np.int16), dec("threshold", np.float32)
    left, right = dec("left", np.int32), dec("right", np.int32)
    val, off, n = dec("value", np.float32), F["offsets"], F["n_trees"]

    def predict(x):
        tot = 0.0
        for t in range(n):
            b = off[t]
            node = 0
            while left[b + node] != -1:
                node = (left[b + node] if x[feat[b + node]] <= thr[b + node]
                        else right[b + node])
            tot += val[b + node]
        return tot / n

    return predict, B["fingerprint_bits"]


def random_rotation(rng) -> np.ndarray:
    """Uniform random rotation matrix via a random quaternion."""
    u1, u2, u3 = rng.random(3)
    q = np.array([np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
                  np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
                  np.sqrt(u1) * np.sin(2 * np.pi * u3),
                  np.sqrt(u1) * np.cos(2 * np.pi * u3)])
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def perturb(lig: np.ndarray, rng, max_shift: float, max_angle: float) -> np.ndarray:
    """Rotate about the centroid by up to max_angle, then translate."""
    c = lig.mean(axis=0)
    R = random_rotation(rng)
    # Interpolate toward the identity so small angles are reachable.
    frac = rng.random() * (max_angle / np.pi)
    R = np.eye(3) * (1 - frac) + R * frac
    u, _, vt = np.linalg.svd(R)                      # re-orthonormalise
    R = u @ vt
    d = rng.normal(size=3)
    d = d / np.linalg.norm(d) * (rng.random() * max_shift)
    return (lig - c) @ R.T + c + d


def _min_contact(lig: np.ndarray, pocket: np.ndarray) -> float:
    """Closest ligand-pocket atom distance, the clash test."""
    d = np.linalg.norm(lig[:, None, :] - pocket[None, :, :], axis=-1)
    return float(d.min())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))


_SYMBOL_Z = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Na": 11, "Mg": 12, "P": 15,
    "S": 16, "Cl": 17, "K": 19, "Ca": 20, "Mn": 25, "Fe": 26, "Co": 27,
    "Ni": 28, "Cu": 29, "Zn": 30, "As": 33, "Se": 34, "Br": 35, "Cd": 48,
    "I": 53, "Hg": 80,
}


def load_complexes(data_dir: pathlib.Path | None, limit: int,
                   sample_seed: int = 0):
    """Crystal complexes as (id, z, xyz, n_ligand, smiles).

    Prefers the full PDBbind cache; falls back to the coordinates shipped in the
    demo bundles, which is enough to run this but a much smaller sample.
    """
    cache = (data_dir / "pdbbind_examples.pkl") if data_dir else None
    if cache and cache.exists():
        allex = pickle.load(open(cache, "rb"))
        out = []
        for e in allex:
            g = getattr(e, "geo", None)
            if (not getattr(e, "is_refined", True) or not e.ligand_smiles
                    or g is None or not g.n_ligand):
                continue
            out.append((e.pdb_id, list(g.atomic_nums),
                        np.asarray(g.positions, float), int(g.n_ligand),
                        e.ligand_smiles))
        print(f"source: {cache} ({len(out)} refined complexes)")
        if limit and limit < len(out):
            idx = np.random.default_rng(sample_seed).permutation(len(out))[:limit]
            out = [out[i] for i in sorted(idx)]
            print(f"  sampled {len(out)} at random (the cache is ordered by "
                  f"affinity, so a prefix is not a sample)")
        return out

    out, seen = [], set()
    for name in ("fusion.json", "fusion_protein.json", "fusion_both.json"):
        p = ROOT / "docs" / name
        if not p.exists():
            continue
        for pid, s in json.loads(p.read_text()).get("structures", {}).items():
            if pid in seen:
                continue
            seen.add(pid)
            xyz = np.asarray(s["xyz"], float).reshape(-1, 3)
            # The bundles store element symbols for the 3D viewer; the feature
            # code wants atomic numbers.
            z = [_SYMBOL_Z.get(str(e).strip().capitalize(), 6) for e in s["elements"]]
            out.append((pid, z, xyz, int(s["n_ligand"]), s["smiles"]))
    print(f"source: shipped demo bundles ({len(out)} complexes with coordinates)")
    return out[:limit] if limit else out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=pathlib.Path, default=None,
                    help="PDBbind directory holding pdbbind_examples.pkl; "
                         "without it the demo bundles' coordinates are used")
    ap.add_argument("--n-complexes", type=int, default=60)
    ap.add_argument("--decoys", type=int, default=20,
                    help="clash-free decoys per complex")
    ap.add_argument("--max-shift", type=float, default=6.0)
    ap.add_argument("--max-tries", type=int, default=400,
                    help="rejection-sampling attempts per decoy")
    ap.add_argument("--clash-mode", choices=["absolute", "at-least-native"],
                    default="absolute",
                    help="absolute: a decoy must clear --clash-min-dist, a "
                         "dataset-level bar, so a decoy may still be more "
                         "crowded than its own native and the repulsion term "
                         "legitimately penalises that. at-least-native: a decoy "
                         "must be no more crowded than its own native, so "
                         "repulsion cannot favour the native at all and any "
                         "discrimination left is shape and chemistry. The two "
                         "bracket the answer; report both.")
    ap.add_argument("--clash-min-dist", type=float, default=1.61,
                    help="reject a decoy with any ligand-pocket contact closer "
                         "than this. Default is the 5th percentile of native "
                         "crystal contacts, so the bar is dataset-level rather "
                         "than per-complex and no scored term is selected on.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    predict, nbits = load_forest(ROOT / "docs" / "affinity.json")
    complexes = load_complexes(args.data_dir, args.n_complexes, args.seed)
    rng = np.random.default_rng(args.seed)

    scorers = {
        "forest (1,137 feat)": lambda x: -predict(x),       # higher pK = better, so negate
        "Vina, all terms": lambda x: float(VINA_W @ x[VINA_IDX]),
        "Vina, no repulsion": lambda x: float(
            np.r_[VINA_W[:2], 0.0, VINA_W[3:]] @ x[VINA_IDX]),
    }
    # Every scorer is oriented so that LOWER is better, like an energy.
    stats = {k: {"top1": 0, "rho": [], "band": {}} for k in scorers}
    # Pairwise accuracy by how wrong the decoy is. top-1 over a decoy set whose
    # median sits at half an angstrom mostly asks whether the score can separate
    # a pose from itself; a growth reward needs to separate 2 A wrong from right.
    BANDS = [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 99.0)]
    n_done, tries_used, accepted, rmsds = 0, 0, 0, []

    for _pid, z, xyz, nlig, smi in complexes:
        xn = features_from_atoms(z, [tuple(p) for p in xyz], nlig, smi, fp_bits=nbits)
        if xn is None:
            continue
        native, pocket = xyz[:nlig], xyz[nlig:]
        if not len(pocket):
            continue
        bar = (args.clash_min_dist if args.clash_mode == "absolute"
               else _min_contact(native, pocket))

        feats, rms = [], []
        for _ in range(args.decoys):
            for _t in range(args.max_tries):
                tries_used += 1
                moved = perturb(native, rng, args.max_shift, np.pi)
                cand = xyz.copy()
                cand[:nlig] = moved
                xd = features_from_atoms(z, [tuple(p) for p in cand], nlig, smi,
                                         fp_bits=nbits)
                if xd is None:
                    continue
                if _min_contact(moved, pocket) < bar:
                    continue                        # too crowded to be a real pose
                feats.append(xd)
                rms.append(float(np.sqrt(((moved - native) ** 2).sum(axis=1).mean())))
                accepted += 1
                break
        if len(feats) < 3:
            continue
        n_done += 1
        rmsds.extend(rms)
        rms_arr = np.array(rms)
        for name, fn in scorers.items():
            s_native = fn(xn)
            s_dec = np.array([fn(f) for f in feats])
            stats[name]["top1"] += int(s_native < s_dec.min())
            stats[name]["rho"].append(spearman(s_dec, rms_arr))
            for lo, hi in BANDS:
                m = (rms_arr >= lo) & (rms_arr < hi)
                if not m.any():
                    continue
                w, t = stats[name]["band"].get((lo, hi), (0, 0))
                stats[name]["band"][(lo, hi)] = (
                    w + int((s_native < s_dec[m]).sum()), t + int(m.sum()))

    if not n_done:
        raise SystemExit("no complex yielded enough clash-free decoys; "
                         "raise --max-tries or --clash-tol")

    acc = accepted / max(tries_used, 1)
    r = np.array(rmsds)
    print(f"\nclash mode: {args.clash_mode}"
          + (f" (>= {args.clash_min_dist} A)" if args.clash_mode == "absolute"
             else " (>= each complex's own native contact)"))
    print(f"{n_done} complexes scored, {accepted} clash-free decoys "
          f"({acc * 100:.1f}% of {tries_used} attempts accepted)")
    print(f"decoy RMSD from native: median {np.median(r):.2f} A, "
          f"10th {np.percentile(r, 10):.2f}, 90th {np.percentile(r, 90):.2f}")
    chance = 1.0 / (args.decoys + 1)
    print(f"\n{'scorer':<24}{'top-1':>9}{'(chance)':>10}{'rho(score,RMSD)':>18}")
    verdicts = {}
    for name in scorers:
        t = stats[name]["top1"] / n_done
        rho = float(np.nanmean(stats[name]["rho"]))
        print(f"{name:<24}{t:>9.3f}{chance:>10.3f}{rho:>+18.3f}")
        verdicts[name] = ("PASS" if (t >= 0.50 and rho >= 0.30)
                          else "MARGINAL" if (t >= 0.20 or rho >= 0.15)
                          else "KILL")
    print("\npairwise accuracy, native vs one decoy, by how wrong the decoy is "
          "(chance 0.500):")
    hdr = "".join(f"{f'{lo:g}-{hi:g} A' if hi < 99 else '4+ A':>12}" for lo, hi in BANDS)
    print(f"{'scorer':<24}{hdr}{'  (n decoys)':>14}")
    for name in scorers:
        cells, tot = "", 0
        for b in BANDS:
            w, t = stats[name]["band"].get(b, (0, 0))
            cells += f"{(w / t):>12.3f}" if t else f"{'-':>12}"
            tot += t
        print(f"{name:<24}{cells}{tot:>14}")

    print("\nagainst the criterion fixed in this script's docstring:")
    for name, v in verdicts.items():
        print(f"  {name:<24} {v}")
    best = min(verdicts.values(), key=["PASS", "MARGINAL", "KILL"].index)
    print(f"\nOVERALL: {best}")
    if best == "KILL":
        print("  No scorer here gives a usable pose gradient. Fragment growing")
        print("  on this stack would be steered by a clash filter alone. Build a")
        print("  pose scorer before any generator.")


if __name__ == "__main__":
    main()
