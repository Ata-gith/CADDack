#!/usr/bin/env python3
"""Train the two-tower Bayesian affinity model and export the fusion demo page's data.

Produces ``docs/fusion.json``: per-complex predictions with their uncertainty
decomposition on a held-out scaffold split, plus 3D coordinates for a subset of
complexes so the page can show the actual binding site.

    # one-time, ~2 GB download and a few minutes of parsing
    python scripts/benchmark_pdbbind.py --data-dir /path/to/pdbbind --download --build

    python scripts/build_fusion_demo.py --data-dir /path/to/pdbbind --epochs 25

Unlike the solubility demo, this model is *not* evaluated in the browser. It
needs a protein-ligand complex with 3D coordinates, which a visitor cannot
supply by typing, and the Bayesian head needs Monte Carlo sampling over weight
posteriors. So the page is an explorer over precomputed predictions, and it says
so. What it shows that a static table could not: whether the uncertainty the
model reports actually tracks the errors it makes.

Training resumes from ``<prefix>_ckpt.pt`` so a long run can be interrupted.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_NAME = "pdbbind_examples.pkl"


def build_pairs(examples, y_mean, y_std, with_neighbors: bool = True,
                vina_lookup=None, vina_stats=None):
    """Tensorise complexes, keeping examples and pairs aligned.

    The benchmark script drops unparseable rows without recording which, which
    is fine when only aggregate metrics are wanted. Here every prediction has to
    be attributable to a named PDB entry, so the surviving examples come back
    alongside their tensors.
    """
    import torch

    from caddack.gnn.datasets import smiles_to_graph_arrays, to_pyg_data
    from caddack.gnn.train import _build_geo_pyg

    pairs, kept = [], []
    for ex in examples:
        try:
            lig = to_pyg_data(smiles_to_graph_arrays(ex.ligand_smiles), y=ex.affinity)
            geo = _build_geo_pyg(ex, with_neighbors=with_neighbors)
            geo.y = torch.tensor([(float(ex.affinity) - y_mean) / y_std], dtype=torch.float)
            if vina_lookup is not None:
                raw = vina_lookup.get(ex.pdb_id)
                if raw is None:
                    continue
                mean, sd = vina_stats
                # Standardised with train statistics: the terms span very
                # different magnitudes (gauss1 in the hundreds, vina_inter
                # around -10) and would otherwise swamp the tower outputs.
                geo.gfeat = torch.tensor(
                    [(np.asarray(raw) - mean) / sd], dtype=torch.float)
        except Exception:
            continue
        pairs.append((lig, geo))
        kept.append(ex)
    return pairs, kept


def complex_vina_terms(data_dir: Path, pdb_id: str, cutoff: float = 8.0,
                       with_contacts: bool = False, smiles: str | None = None):
    """Vina's interaction terms for one complex, from the raw pocket file.

    Deliberately not from the cached GeometryRecord: that keeps only ATOM
    records within 6 A, dropping cofactors and metals and truncating the
    longer-range gauss2 term. Measured against affinity, the cache gives
    r = 0.26 and the raw files 0.47, so the difference is not cosmetic.
    """
    import numpy as np

    from caddack.docking.scoring import TERM_NAMES, contact_features, vina_terms
    from caddack.gnn.geometry import load_ligand, parse_pdb_atoms
    from caddack.qsar.descriptors import mol_to_basic_features, smiles_to_mol_clean
    from caddack.qsar.train_qsar import NUM_DESC

    base = data_dir / "v2015" / pdb_id
    protein = parse_pdb_atoms(base / f"{pdb_id}_pocket.pdb")
    ligand = load_ligand(base / f"{pdb_id}_ligand.mol2")
    if not protein or not ligand:
        return None
    lig_pos = np.array([[a.x, a.y, a.z] for a in ligand])
    lig_z = [a.atomic_num for a in ligand]
    pro_pos = np.array([[a.x, a.y, a.z] for a in protein])
    pro_z = np.array([a.atomic_num for a in protein])
    near = np.sqrt(((pro_pos[:, None, :] - lig_pos[None, :, :]) ** 2).sum(-1)).min(1) <= cutoff
    z = list(lig_z) + list(pro_z[near])
    xyz = np.vstack([lig_pos, pro_pos[near]])
    t = vina_terms(z, xyz, n_ligand=len(lig_z))
    out = [t[k] for k in TERM_NAMES] + [t["vina_inter"]]
    if with_contacts:
        # Same 115 the descriptor baseline uses, so the comparison is like for
        # like: six descriptors, six Vina terms, a hundred binned contact counts.
        mol = smiles_to_mol_clean(smiles) if smiles else None
        if mol is None:
            return None
        desc = mol_to_basic_features(mol)
        out = [desc[k] for k in NUM_DESC] + out
        out += contact_features(z, xyz, n_ligand=len(lig_z)).tolist()
    return out


def structure_payload(ex, decimals: int = 2) -> dict:
    """Coordinates for the 3D viewer: ligand atoms first, then pocket."""
    Z_SYMBOL = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 12: "Mg",
                14: "Si", 15: "P", 16: "S", 17: "Cl", 19: "K", 20: "Ca", 25: "Mn",
                26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 34: "Se",
                35: "Br", 53: "I"}
    geo = ex.geo
    xyz = []
    for (x, y, z) in geo.positions:
        xyz += [round(float(x), decimals), round(float(y), decimals), round(float(z), decimals)]
    return {
        "elements": [Z_SYMBOL.get(z, "C") for z in geo.atomic_nums],
        "xyz": xyz,
        "n_ligand": geo.n_ligand,
        "smiles": ex.ligand_smiles,
    }


def pick_showcase(records, n: int) -> list[str]:
    """Choose complexes spanning the behaviour worth looking at.

    A random sample would mostly show typical cases. The interesting ones are the
    extremes: confident and right, confident and wrong, and openly uncertain.
    """
    by = {r["id"]: r for r in records}
    err = sorted(records, key=lambda r: abs(r["pred"] - r["measured"]))
    unc = sorted(records, key=lambda r: r["epi"] + r["ale"])
    k = max(1, n // 4)
    chosen: list[str] = []
    for group in (err[:k],                      # most accurate
                  err[-k:],                     # worst misses
                  unc[:k],                      # model claims confidence
                  unc[-k:]):                    # model admits doubt
        for r in group:
            if r["id"] not in chosen:
                chosen.append(r["id"])
    return [c for c in chosen if c in by][:n]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="directory holding the cached pdbbind_examples.pkl")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "fusion.json")
    ap.add_argument("--prefix", default="fusion_demo")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    # The N << P regime makes the KL term dominate the likelihood; tempering it
    # was worth most of the achievable R2 on this split.
    ap.add_argument("--kl-weight", type=float, default=0.01)
    ap.add_argument("--kl-warmup", type=int, default=5)
    ap.add_argument("--prior-sigma", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--mc-samples", type=int, default=30)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0,
                    help="controls the scaffold split; keep it fixed when "
                         "training ensemble members, or they are scored on "
                         "different test sets and cannot be compared")
    ap.add_argument("--init-seed", type=int, default=None,
                    help="weight initialisation and batch shuffling, separate "
                         "from the split. Defaults to --seed. Vary this to build "
                         "a deep ensemble.")
    ap.add_argument("--neighbor-features", dest="neighbor_features",
                    action="store_true", default=True,
                    help="give the geometry tower first-neighbour chemistry and a "
                         "ligand/pocket flag (default)")
    ap.add_argument("--no-neighbor-features", dest="neighbor_features",
                    action="store_false",
                    help="element identity only, the original behaviour")
    ap.add_argument("--no-mc-dropout", dest="mc_dropout", action="store_false",
                    default=True,
                    help="sample only the Bayesian head, leaving the encoders "
                         "deterministic (reproduces the rho=0.07 result)")
    ap.add_argument("--calibration-frac", type=float, default=0.0,
                    help="fraction of TRAIN held out, by scaffold, to fit a linear "
                         "rescale of the predictions. Off by default: measured at "
                         "0.15 it cost more than it returned, dropping r from 0.648 "
                         "to 0.592 by removing 444 training complexes, while the "
                         "fitted slope came out at 1.01 and changed almost nothing. "
                         "Least-squares rescaling is slope = r * sd(y)/sd(pred), so "
                         "with moderate correlation it keeps predictions compressed "
                         "on purpose -- only compression beyond that is recoverable, "
                         "and how much there is varies between runs")
    ap.add_argument("--contact-features", action="store_true",
                    help="give the head the full 115-feature set the descriptor "
                         "baseline uses -- descriptors, Vina terms and binned "
                         "contact counts. Implies --vina-features.")
    ap.add_argument("--vina-features", action="store_true",
                    help="hand Vina's five interaction terms to the Bayesian head "
                         "alongside the two towers. On a random forest these lift "
                         "r from 0.585 to 0.636 over nine descriptors alone, so "
                         "they carry signal the towers were not extracting")
    ap.add_argument("--bayesian-towers", action="store_true",
                    help="Give the encoders Gaussian weights too, not only the head. "
                         "Every MC draw then changes the representation, not just the "
                         "map applied to it. Costs KL on ~520k parameters.")
    ap.add_argument("--geo-readout", choices=["pair", "interaction", "sum"],
                    default="interaction",
                    help="'interaction' pools over protein-ligand contacts; 'sum' "
                         "pools an undifferentiated bag of atoms, which is a "
                         "learned atom count and was matched by nine descriptors")
    ap.add_argument("--ad-bits", type=int, default=1024,
                    help="fingerprint length for the applicability-domain signal")
    ap.add_argument("--n-structures", type=int, default=28,
                    help="complexes shipped with 3D coordinates")
    args = ap.parse_args(argv)

    import torch
    from torch_geometric.data import Batch
    from torch_geometric.loader import DataLoader

    from caddack.gnn.bayes import elbo_loss
    from caddack.gnn.geometry import NEIGHBOR_FEAT_DIM
    from caddack.gnn.models import FusionAffinityNet
    from caddack.qsar.applicability import SimilarityAD
    from caddack.qsar.descriptors import mol_to_ecfp_array, parse_smiles
    from caddack.qsar.split import scaffold_split

    # The split seed and the initialisation seed are deliberately separate: an
    # ensemble needs different weights on the *same* held-out set.
    init_seed = args.seed if args.init_seed is None else args.init_seed
    torch.manual_seed(init_seed)
    with open(args.data_dir / CACHE_NAME, "rb") as fh:
        examples = pickle.load(fh)
    examples = [e for e in examples if getattr(e, "is_refined", True)]
    print(f"  refined complexes: {len(examples)}")

    # Scaffold split on the ligands: test ligands are chemically novel, which is
    # the honest test for a model meant to generalise to new chemistry.
    frame = pd.DataFrame({"smiles": [e.ligand_smiles for e in examples]})
    tr_idx, te_idx, report = scaffold_split(frame, smiles_col="smiles",
                                            test_size=args.test_size,
                                            seed=args.seed, return_report=True)
    train_ex = [examples[i] for i in tr_idx]
    test_ex = [examples[i] for i in te_idx]

    # Carve the calibration slice out of TRAIN, by scaffold, and keep it out of
    # the gradient updates. Fitting the rescale on data the model trained on
    # would read a shrinkage smaller than the one it shows on unseen complexes,
    # and under-correct; fitting it on test would simply be cheating.
    calib_ex: list = []
    if args.calibration_frac > 0:
        sub = pd.DataFrame({"smiles": [e.ligand_smiles for e in train_ex]})
        fit_idx, cal_idx = scaffold_split(sub, smiles_col="smiles",
                                          test_size=args.calibration_frac,
                                          seed=args.seed)
        calib_ex = [train_ex[i] for i in cal_idx]
        train_ex = [train_ex[i] for i in fit_idx]
        print(f"  calibration slice: {len(calib_ex)} held out of train, "
              f"{len(train_ex)} left to train on")
    print(f"  scaffold split: train={len(train_ex)} test={len(test_ex)} "
          f"achieved={report.achieved_test_size:.3f} groups={report.n_scaffold_groups}")

    # Train-only statistics; standardising removes the offset the zero-mean
    # Bayesian prior otherwise leaves in the predictions.
    train_aff = np.array([e.affinity for e in train_ex], dtype=float)
    y_mean, y_std = float(train_aff.mean()), float(train_aff.std(ddof=1)) or 1.0
    print(f"  target standardisation: mean={y_mean:.3f} std={y_std:.3f}")

    nf = args.neighbor_features
    print(f"  geometry features: {'element + first neighbours' if nf else 'element only'}")

    vina_lookup, vina_stats, n_vina = None, None, 0
    if args.contact_features:
        args.vina_features = True
    if args.vina_features:
        # Parsing every pocket file takes about as long as a training epoch, so
        # the terms are cached: they depend only on the structures, never on the
        # split or the model, and this script is routinely resumed.
        cache = args.data_dir / ("structure_features.json" if args.contact_features
                                 else "vina_terms.json")
        if cache.exists():
            vina_lookup = json.loads(cache.read_text())
            print(f"  vina terms: loaded {len(vina_lookup)} from {cache.name}")
        else:
            vina_lookup = {}
            for ex in examples:
                terms = complex_vina_terms(
                    args.data_dir, ex.pdb_id,
                    with_contacts=args.contact_features, smiles=ex.ligand_smiles)
                if terms is not None:
                    vina_lookup[ex.pdb_id] = terms
            cache.write_text(json.dumps(vina_lookup))
            print(f"  vina terms: computed and cached {len(vina_lookup)}")
        # Train-set statistics only; using the test set here would leak.
        train_rows = np.array([vina_lookup[e.pdb_id] for e in train_ex
                               if e.pdb_id in vina_lookup], dtype=float)
        mean = train_rows.mean(axis=0)
        sd = train_rows.std(axis=0, ddof=1)
        sd[sd == 0] = 1.0
        vina_stats = (mean, sd)
        n_vina = train_rows.shape[1]
        print(f"  vina terms: {n_vina} features standardised on train statistics")

    kw = {"with_neighbors": nf, "vina_lookup": vina_lookup, "vina_stats": vina_stats}
    train_pairs, _ = build_pairs(train_ex, y_mean, y_std, **kw)
    test_pairs, test_kept = build_pairs(test_ex, y_mean, y_std, **kw)
    calib_pairs, _ = build_pairs(calib_ex, y_mean, y_std, **kw) if calib_ex else ([], [])
    n_train = len(train_pairs)
    print(f"  tensorised: train={n_train} test={len(test_pairs)}")

    def collate(batch):
        ligs, geos = zip(*batch)
        return Batch.from_data_list(list(ligs)), Batch.from_data_list(list(geos))

    train_loader = DataLoader(train_pairs, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate)
    test_loader = DataLoader(test_pairs, batch_size=64, shuffle=False, collate_fn=collate)

    model = FusionAffinityNet.build(
        ligand_in_channels=7, ligand_edge_dim=7, hidden_channels=args.hidden,
        num_gine_layers=3, num_geo_interactions=2, num_rbf=24, cutoff=6.0,
        geo_node_feat_dim=NEIGHBOR_FEAT_DIM if nf else 0,
        geo_readout=args.geo_readout,
        bayesian_towers=args.bayesian_towers,
        global_feat_dim=n_vina,
        bayesian_hidden=[256, 128], prior_sigma=args.prior_sigma, dropout=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt, best_path = f"{args.prefix}_ckpt.pt", f"{args.prefix}_best.pt"
    start_epoch, best_loss = 0, float("inf")
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_epoch, best_loss = state["epoch"], state.get("best_loss", float("inf"))
        print(f"  resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, total = time.perf_counter(), 0.0
        beta = args.kl_weight * min(1.0, (epoch + 1) / max(args.kl_warmup, 1))
        for lig_b, geo_b in train_loader:
            opt.zero_grad()
            mu, log_var = model(lig_b, geo_b)
            loss = elbo_loss(mu, log_var, geo_b.y.view(-1), model.kl(),
                             n_train=n_train, kl_weight=beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item()
        avg = total / len(train_loader)
        print(f"  epoch {epoch+1:3d}/{args.epochs}  loss={avg:.4f}  beta={beta:.3f}"
              f"  ({time.perf_counter()-t0:.0f}s)", flush=True)
        if beta >= args.kl_weight and avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch + 1, "best_loss": best_loss}, ckpt)

    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location="cpu"))
    model.eval()

    def mc_predict(loader):
        """Mean, epistemic and aleatoric over a loader, in standardised units."""
        mu_all, epi_all, ale_all, y_all = [], [], [], []
        with torch.no_grad():
            for lig_b, geo_b in loader:
                m, e, a = model.predict_with_uncertainty(
                    lig_b, geo_b, n_samples=args.mc_samples, mc_dropout=args.mc_dropout)
                mu_all += m.tolist()
                epi_all += e.tolist()
                ale_all += a.tolist()
                y_all += geo_b.y.view(-1).tolist()
        return (np.array(mu_all), np.array(epi_all), np.array(ale_all), np.array(y_all))

    # Fit the rescale on the held-out slice, in standardised units, before the
    # test set is touched.
    calibration = None
    if calib_pairs:
        cal_loader = DataLoader(calib_pairs, batch_size=64, shuffle=False,
                                collate_fn=collate)
        cal_mu, _, _, cal_y = mc_predict(cal_loader)
        if cal_mu.std() > 1e-6:
            slope, intercept = np.polyfit(cal_mu, cal_y, 1)
            calibration = {"slope": float(slope), "intercept": float(intercept),
                           "n_calibration": int(len(cal_mu)),
                           "spread_ratio_before": float(cal_mu.std(ddof=1) /
                                                        cal_y.std(ddof=1))}
            print(f"  calibration fitted on held-out slice: slope {slope:.2f}, "
                  f"intercept {intercept:+.2f} "
                  f"(predictions were {100 * (1 - calibration['spread_ratio_before']):.0f}% compressed)")

    preds, epis, ales, truth = [], [], [], []
    with torch.no_grad():
        for lig_b, geo_b in test_loader:
            m, e, a = model.predict_with_uncertainty(
                lig_b, geo_b, n_samples=args.mc_samples, mc_dropout=args.mc_dropout)
            preds += m.tolist()
            epis += e.tolist()
            ales += a.tolist()
            truth += geo_b.y.view(-1).tolist()

    preds = np.array(preds)
    if calibration is not None:
        # Applied in standardised units, where it was fitted. The uncertainties
        # are scaled by the same slope so the intervals stay consistent with the
        # widened predictions.
        preds = calibration["slope"] * preds + calibration["intercept"]
        epis = [e * abs(calibration["slope"]) for e in epis]
        ales = [a * abs(calibration["slope"]) for a in ales]

    # Back to affinity units. Uncertainties scale but carry no offset.
    preds = preds * y_std + y_mean
    truth = np.array(truth) * y_std + y_mean
    epis, ales = np.array(epis) * y_std, np.array(ales) * y_std
    total_sd = np.sqrt(epis ** 2 + ales ** 2)

    assert len(preds) == len(test_kept), "predictions and complexes fell out of step"

    # Distance to training chemistry, as an uncertainty signal independent of the
    # model. The Bayesian head answers "given this embedding, how sure is the
    # final map?"; this answers "has anything like this ligand been seen at all?".
    # They turn out to be complementary: on this split each ranks errors at about
    # rho = 0.1 alone, and their rank average reaches 0.15.
    def _fp(smiles):
        mol = parse_smiles(smiles)
        return (np.unpackbits(mol_to_ecfp_array(mol, n_bits=args.ad_bits))
                if mol is not None else None)

    train_fps = [f for f in (_fp(e.ligand_smiles) for e in train_ex) if f is not None]
    ad = SimilarityAD.fit(np.stack(train_fps), percentile=5.0)
    # Round the threshold to the same precision as the similarities below. Keeping
    # it at full precision while rounding the records puts complexes within half a
    # thousandth of the boundary on different sides depending on who does the
    # comparison, so the page would disagree with this script by a few counts.
    ad_threshold = round(float(ad.threshold), 3)
    ad_sims = []
    for ex in test_kept:
        f = _fp(ex.ligand_smiles)
        ad_sims.append(round(float(ad.similarity(f[None, :])[0]), 3)
                       if f is not None else None)
    n_out = sum(1 for s_ in ad_sims if s_ is not None and s_ < ad_threshold)
    print(f"  applicability domain: threshold={ad.threshold:.3f}, "
          f"{n_out}/{len(ad_sims)} test ligands outside it")

    records = [{"id": ex.pdb_id,
                "measured": round(float(t), 3),
                "pred": round(float(p), 3),
                "epi": round(float(e), 3),
                "ale": round(float(a), 3),
                "ad_sim": s_,
                "n_ligand": ex.geo.n_ligand,
                "n_pocket": ex.geo.n_pocket}
               for ex, p, t, e, a, s_ in
               zip(test_kept, preds, truth, epis, ales, ad_sims)]

    metrics = {
        "n_train": n_train,
        "n_test": len(preds),
        "mae": float(np.mean(np.abs(preds - truth))),
        "rmse": float(np.sqrt(np.mean((preds - truth) ** 2))),
        "r2": float(1 - np.sum((preds - truth) ** 2) / np.sum((truth - truth.mean()) ** 2)),
        "pearson": float(np.corrcoef(preds, truth)[0, 1]),
        "baseline_mae": float(np.mean(np.abs(y_mean - truth))),
        "coverage_1sigma": float(np.mean(np.abs(preds - truth) <= total_sd)),
        "coverage_2sigma": float(np.mean(np.abs(preds - truth) <= 2 * total_sd)),
    }
    print("  test:", {k: round(v, 3) for k, v in metrics.items() if isinstance(v, float)})

    # Shrinkage check. The KL term pulls the head toward a zero-mean prior, which
    # compresses the output range: ranking survives but MAE and R2 do not, since
    # both punish scale error. A spread far below the target's is a calibration
    # problem, not a ranking one, and a linear rescale fitted on held-out data
    # recovers most of it.
    spread = float(preds.std(ddof=1) / truth.std(ddof=1))
    metrics["prediction_spread_ratio"] = spread
    if spread < 0.8:
        print(f"  NOTE predictions span {spread:.2f} of the measured spread "
              f"({100 * (1 - spread):.0f}% compressed); MAE and R2 understate "
              f"what the ranking supports -- see docs/README.md")

    # Does claimed uncertainty track actual error? Binned, so the page can show it.
    order = np.argsort(total_sd)
    bins = np.array_split(order, 5)
    reliability = [{"mean_uncertainty": round(float(total_sd[b].mean()), 3),
                    "mean_abs_error": round(float(np.abs(preds[b] - truth[b]).mean()), 3),
                    "n": int(len(b))} for b in bins]
    print("  uncertainty vs error by quintile:",
          [(r["mean_uncertainty"], r["mean_abs_error"]) for r in reliability])

    showcase = pick_showcase(records, args.n_structures)
    by_id = {ex.pdb_id: ex for ex in test_kept}
    structures = {pid: structure_payload(by_id[pid]) for pid in showcase if pid in by_id}

    bundle = {"metrics": metrics, "split": report.as_dict(), "complexes": records,
              "calibration": calibration,
              "ad": {"threshold": ad_threshold, "percentile": float(ad.percentile),
                     "n_train": len(train_fps), "n_bits": args.ad_bits,
                     "n_outside": n_out},
              "reliability": reliability, "structures": structures,
              "target": "-log Kd/Ki (pK units)",
              "dataset": "PDBbind v2015 refined set",
              "config": {"epochs": args.epochs, "kl_weight": args.kl_weight,
                         "bayesian_towers": args.bayesian_towers,
                         "mc_samples": args.mc_samples, "hidden": args.hidden,
                         "neighbor_features": nf, "mc_dropout": args.mc_dropout,
                         "seed": args.seed, "init_seed": init_seed,
                         "geo_readout": args.geo_readout,
                         "vina_features": bool(args.vina_features)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, allow_nan=False), encoding="utf-8")
    print(f"  wrote {args.out} ({args.out.stat().st_size/1e6:.2f} MB, "
          f"{len(structures)} structures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
