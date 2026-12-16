#!/usr/bin/env python3
"""Whether the shipped forest, or Vina's terms, can rank a pose.

    python scripts/pose_ranking.py --data-dir /path/to/pdbbind [n_complexes]

docs/README.md asserted "the forest cannot rank poses" with nothing behind it,
and the answer decides what a fragment-growing search could use as a reward: 107
of the forest's 1,137 features come from coordinates alone, plus six Vina
interaction terms, so it is not obvious either way.

The pocket is held fixed and the whole ligand is displaced rigidly by a set
distance in a random direction. Reported as the fraction of complexes where the
native pose scores better (chance 0.5) and the mean margin.

**The repulsion control is the point of this script.** A rigid translation drives
the ligand into the protein, so a score that merely notices a steric clash wins
every comparison without knowing anything about binding modes. Re-running with
Vina's repulsion term zeroed separates the two. build_fusion_demo.py already
controls for the related confound of contact *loss*, with a rotation-only decoy
that keeps the ligand centred; it does not control for clash, and a 180-degree
rotation in a tight pocket clashes as surely as a translation does.
"""
import base64
import json
import pathlib
import pickle
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from caddack.affinity import features_from_atoms  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = pathlib.Path(next((a for i, a in enumerate(sys.argv)
                          if i and sys.argv[i - 1] == "--data-dir"),
                         "/home/user/pdbbind"))
if any(a in ("-h", "--help") for a in sys.argv[1:]):
    print(__doc__)
    raise SystemExit(0)

B = json.load(open(ROOT / "docs" / "affinity.json"))
F = B["forest"]
NB = B["fingerprint_bits"]


def _dec(k, dt):
    return np.frombuffer(base64.b64decode(F[k]), dtype=dt)


feat_i, thr = _dec("feature", np.int16), _dec("threshold", np.float32)
left, right, val = _dec("left", np.int32), _dec("right", np.int32), _dec("value", np.float32)
OFF = F["offsets"]


def predict(x):
    out = np.empty(F["n_trees"])
    for t in range(F["n_trees"]):
        b = OFF[t]
        node = 0
        while left[b + node] != -1:
            node = left[b + node] if x[feat_i[b + node]] <= thr[b + node] else right[b + node]
        out[t] = val[b + node]
    return out


allex = pickle.load(open(DATA / "pdbbind_examples.pkl", "rb"))
pool = [e for e in allex
        if getattr(e, "is_refined", True) and e.ligand_smiles
        and getattr(e, "geo", None) is not None and e.geo.n_ligand]
N = next((int(a) for a in sys.argv[1:] if a.isdigit()), 120)
rng = np.random.default_rng(0)
pool = [pool[i] for i in rng.permutation(len(pool))[:N]]
print(f"{len(pool)} complexes, forest with {F['n_trees']} trees, {NB} fingerprint bits",
      flush=True)

SHIFTS = [0.5, 1.0, 2.0, 3.0, 5.0]
rows = {s: {"win": 0, "margin": [], "n": 0,
            "vwin": 0, "vmargin": [],
            "awin": 0, "amargin": [], "rep": []} for s in SHIFTS}
native_ok = 0

# AutoDock Vina's published weights over the five steric/chemical terms, which
# sit at feature indices 7..11 (gauss1, gauss2, repulsion, hydrophobic, hbond).
VINA_W = np.array([-0.0356, -0.00516, 0.840, -0.0351, -0.587])
VINA_IDX = slice(7, 12)


def vina_energy(x):
    """Vina interaction energy, kcal/mol. More negative is more favourable."""
    return float(VINA_W @ x[VINA_IDX])


# Control: the same score with the repulsion term removed. A rigid translation
# drives the ligand into the protein, so a large margin may only mean the score
# has detected a steric clash rather than a worse binding mode. Dropping
# repulsion asks whether the attractive terms alone still prefer the native pose.
VINA_W_NOREP = VINA_W.copy()
VINA_W_NOREP[2] = 0.0


def vina_attractive(x):
    return float(VINA_W_NOREP @ x[VINA_IDX])


def repulsion_only(x):
    return float(0.840 * x[9])

for ex in pool:
    g = ex.geo
    z = list(g.atomic_nums)
    pos = np.asarray(g.positions, float)
    n = int(g.n_ligand)
    xn = features_from_atoms(z, [tuple(p) for p in pos], n, ex.ligand_smiles, fp_bits=NB)
    if xn is None:
        continue
    native_ok += 1
    pn = predict(xn).mean()
    for s in SHIFTS:
        d = rng.normal(size=3)
        d = d / np.linalg.norm(d) * s
        moved = pos.copy()
        moved[:n] += d                      # rigid ligand shift, pocket untouched
        xd = features_from_atoms(z, [tuple(p) for p in moved], n, ex.ligand_smiles,
                                 fp_bits=NB)
        if xd is None:
            continue
        pd_ = predict(xd).mean()
        rows[s]["n"] += 1
        rows[s]["win"] += int(pn > pd_)
        rows[s]["margin"].append(pn - pd_)
        # The same question of the physics terms alone, with no model on top.
        en, ed = vina_energy(xn), vina_energy(xd)
        rows[s]["vwin"] += int(en < ed)          # native should be LOWER energy
        rows[s]["vmargin"].append(ed - en)       # positive = native favoured
        an, ad = vina_attractive(xn), vina_attractive(xd)
        rows[s]["awin"] += int(an < ad)
        rows[s]["amargin"].append(ad - an)
        rows[s]["rep"].append(repulsion_only(xd) - repulsion_only(xn))

print(f"featurised {native_ok} native poses\n")
print(f"{'':>10}{'forest 1,137':>22}{'Vina, all terms':>24}"
      f"{'Vina, no repulsion':>26}{'repulsion':>12}")
print(f"{'shift A':>10}{'pref':>10}{'pK':>12}{'pref':>10}{'kcal':>14}"
      f"{'pref':>12}{'kcal':>14}{'kcal':>12}")
for s in SHIFTS:
    r = rows[s]
    if not r["n"]:
        continue
    m, v = np.array(r["margin"]), np.array(r["vmargin"])
    a, rep = np.array(r["amargin"]), np.array(r["rep"])
    print(f"{s:>10.1f}{r['win']/r['n']:>10.3f}{m.mean():>+12.3f}"
          f"{r['vwin']/r['n']:>10.3f}{v.mean():>+14.2f}"
          f"{r['awin']/r['n']:>12.3f}{a.mean():>+14.2f}{rep.mean():>+12.2f}")
print("\nchance is 0.500; a margin near 0 means the score ignores the pose")
