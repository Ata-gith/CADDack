#!/usr/bin/env python3
"""Cache pocket atoms and ligand pharmacophore points, one record per complex.

    python scripts/build_pharmacophore_data.py --data-dir /path/to/pdbbind

Everything is stored in the pocket's own centroid frame. That is not a
convenience: PDBbind carves pockets out around their ligand, so the pocket
centroid already sits a median 2.19 A from the ligand centroid. Centring on it
makes that leak explicit rather than letting a model quietly exploit it, and the
baselines in scripts/pharmacophore_baselines.py exploit it too so the comparison
is fair.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from caddack.denovo import from_ligand_file  # noqa: E402

ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "other")
ELEMENT_INDEX = {e: i for i, e in enumerate(ELEMENTS)}


def pocket_atoms(path: Path):
    """(positions, element indices) from a pocket PDB, hydrogens dropped.

    Hydrogens are omitted because PDBbind structures carry them inconsistently --
    the same inconsistency that inflated a pocket atom count by 24% earlier in
    this project and got that feature removed.
    """
    pos, el = [], []
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")) or len(line) < 54:
            continue
        symbol = (line[76:78].strip() or line[12:16].strip()[:1]).title()
        if symbol == "H":
            continue
        try:
            pos.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            continue
        el.append(ELEMENT_INDEX.get(symbol, ELEMENT_INDEX["other"]))
    return (np.asarray(pos, dtype=np.float32),
            np.asarray(el, dtype=np.int8)) if pos else (None, None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--refined-only", action="store_true", default=True)
    ap.add_argument("--all", dest="refined_only", action="store_false",
                    help="include the general set as well as the refined one")
    args = ap.parse_args(argv)
    out = args.out or args.data_dir / "pharmacophore_data.pkl"

    with open(args.data_dir / "pdbbind_examples.pkl", "rb") as fh:
        examples = pickle.load(fh)
    if args.refined_only:
        examples = [e for e in examples if getattr(e, "is_refined", True)]
    print(f"  {len(examples)} complexes")

    records, skipped, t0 = [], {"pocket": 0, "ligand": 0}, time.perf_counter()
    for i, ex in enumerate(examples):
        base = args.data_dir / "v2015" / ex.pdb_id
        pdb = base / f"{ex.pdb_id}_pocket.pdb"
        if not pdb.exists():
            skipped["pocket"] += 1
            continue
        pos, el = pocket_atoms(pdb)
        if pos is None:
            skipped["pocket"] += 1
            continue
        ph = from_ligand_file(base / f"{ex.pdb_id}_ligand.mol2")
        if ph is None:
            skipped["ligand"] += 1
            continue
        centre = pos.mean(axis=0)
        records.append({
            "id": ex.pdb_id,
            "pocket_pos": (pos - centre).astype(np.float32),
            "pocket_el": el,
            "point_pos": (ph.pos - centre).astype(np.float32),
            "point_type": ph.types.astype(np.int8),
            "affinity": float(ex.affinity) if ex.affinity is not None else float("nan"),
        })
        if (i + 1) % 1000 == 0:
            print(f"    ...{i + 1}/{len(examples)} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)

    n_pts = np.array([len(r["point_type"]) for r in records])
    n_atoms = np.array([len(r["pocket_el"]) for r in records])
    print(f"  kept {len(records)}  (skipped: {skipped['pocket']} pockets, "
          f"{skipped['ligand']} ligands)")
    print(f"  points per complex: median {np.median(n_pts):.0f}, "
          f"10-90% {np.percentile(n_pts, 10):.0f}-{np.percentile(n_pts, 90):.0f}")
    print(f"  pocket atoms:       median {np.median(n_atoms):.0f}, "
          f"10-90% {np.percentile(n_atoms, 10):.0f}-{np.percentile(n_atoms, 90):.0f}")
    with open(out, "wb") as fh:
        pickle.dump(records, fh)
    print(f"  wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
