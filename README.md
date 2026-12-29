# CADDack

A computational drug-design toolkit: fetch molecules, featurise them, train models
that predict binding affinity, and generate docked poses. Every metric below names
the split that produced it and carries a spread across repeats.

**[→ Try the live demos](https://ata-gith.github.io/CADDack/)** — two pages, no install:

- **[Molecule similarity](https://ata-gith.github.io/CADDack/)** — paste a structure, see
  the closest matches in a 902-molecule reference set ranked by Tanimoto, plus a solubility
  estimate. Fingerprinting and search run in your browser.
- **[Binding affinity](https://ata-gith.github.io/CADDack/fusion.html)** — held-out
  predictions from the recommended model, a random forest on interaction features, with
  the Bayesian two-tower network alongside it as an uncertainty experiment that does not
  beat it. The page also tests whether each model's reported uncertainty tracks its
  errors: the forest's tree spread does, the network's does not.

---

## What it does

```
src/caddack/
├── qsar/      SMILES → features, scaffold splitting, curation, applicability domain
├── affinity/  protein-ligand binding affinity (the recommended model)
├── gnn/       molecular graphs, GCN/GINE, a Bayesian two-tower affinity model
├── docking/   AutoDock Vina pose generation
└── fetch/     ChEMBL / UniProt / RCSB downloads
```

## Evaluation practices

- **Structurally novel test sets.** Splits hold out whole Bemis–Murcko scaffolds, so
  test molecules are not close analogues of training ones. For protein-ligand affinity
  that controls ligand novelty alone, so protein overlap is measured separately by
  clustering pockets on residue identity and holding out whole clusters. Measured
  against a same-size random-drop control, it costs the forest 0.047 ± 0.018 in *r*,
  the same figure at two independent clustering thresholds
  ([details](docs/README.md#protein-level-leakage-measured)).
- **Uncertainty validated against error.** Every prediction carries an interval, and the
  intervals are checked rather than assumed. The recommended model uses the spread across
  forest trees, which does track error (Spearman +0.21). A Bayesian two-tower variant
  separating *epistemic* from *aleatoric* uncertainty is kept in `caddack.gnn` as an
  experiment: its epistemic term is 2.7% of predictive variance and correlates −0.07
  with error, so it is reported as a negative result rather than a feature.
- **Applicability domain.** Predictions on chemistry outside the training distribution
  are flagged instead of extrapolated.
- **Repeated splits.** Metrics come from several splits with a standard deviation, and
  each number records which split produced it.

## Install

```bash
pip install -e .              # core
pip install -e ".[gnn]"       # + torch, torch-geometric, rdkit
pip install -e ".[docking]"   # + vina, meeko, rdkit
```

Or `conda env create -f environment.yml` — conda-forge ships RDKit, PyTorch and Vina
as binaries, which avoids building Vina from source. Pinned versions in
`requirements.lock`.

Optional dependencies are lazy: every module imports without them and raises a clear
install hint only when you call something that needs them.

## Quickstart

```bash
# featurise a CSV of SMILES, then train a baseline with repeated scaffold CV
caddack qsar-descriptors --csv mols.csv --smiles-col SMILES --out feats.parquet
caddack qsar-train --parquet feats.parquet --target pIC50 --n-repeats 5

# dock a ligand into a receptor
caddack dock --receptor protein.pdb --smiles "CC(=O)Oc1ccccc1C(=O)O" \
             --reference-ligand crystal_ligand.sdf
```

```python
from caddack.qsar.applicability import SimilarityAD

ad = SimilarityAD.fit(train_fingerprints)
ad.in_domain(query_fingerprints)      # False => don't trust the prediction
```

Run `caddack --help` for all subcommands: `fetch`, `qsar-descriptors`, `qsar-train`,
`train-gnn`, `train-fusion`, `dock`.

## Results

**Solubility (ESOL, 1,128 molecules, scaffold split)** — the live demo's model:

| R² | MAE | Pearson *r* |
|---|---|---|
| 0.78 | 0.74 log units | 0.90 |

**Binding affinity (held out by scaffold from PDBbind refined, p*K* units)** — three
splits, mean ± sd. The test set is refined-only throughout, so the rows are comparable
even where the training set differs:

| Model | MAE | R² | Pearson *r* |
|---|---|---|---|
| **random forest, 1,137 features, trained with the general set — what ships** | **1.040 ± 0.005** | **0.502 ± 0.012** | **0.718 ± 0.010** |
| random forest, 113 interaction features, refined only | 1.069 ± 0.002 | 0.476 ± 0.015 | 0.693 ± 0.011 |
| Bayesian two-tower network, the same 113 features | 1.150 | 0.387 | 0.626 |
| Bayesian two-tower network, towers only | 1.238 ± 0.086 | 0.306 ± 0.083 | 0.602 ± 0.038 |
| *predict the mean* | 1.587 | 0.00 | — |

The first row is what `caddack.affinity` ships and what `docs/affinity.json` records:
1,137 features — 113 structural plus 1024 ECFP4 bits — over 10,805 training complexes
from the refined and general sets. The browser serves an 80-tree copy of it at *r* 0.698,
capped to keep the bundle under 2 MB. The network came first and remains in
`caddack.gnn`, but it trails on every metric and continues to trail when given the same
features, so it is not the recommended path. Most of the forest's advantage comes from
features describing atom **pairs** across the interface — Vina's interaction terms plus
contact counts binned by element pair and distance — rather than from the model class.

Interval coverage for that forest is 74% at ±1σ and 96% at ±2σ, against 68% and 95%
ideal. The 80-tree browser copy's own spread runs narrower — 53% at ±1σ, because depth
caps make its trees agree with each other more than the full forest's do — so the page
quotes the full forest's interval and says so on the upload panel. For context, on CASF-style core
holdouts classical scoring functions reach Pearson *r* ≈ 0.57–0.61 and tuned deep models
0.78–0.86; this sits between them, which is a fair reflection of an untuned model with a
deliberately simple feature set. That comparison is approximate — the core set differs —
and those benchmarks are
[known to overlap with PDBbind training data](https://www.nature.com/articles/s42256-025-01124-5),
so published figures and these alike should be read with that caveat. The scaffold-split
row is the one to judge this by.

**Re-docking (30 PDBbind complexes)** — fraction reproducing the crystal pose below 2 Å:

| Protocol | Top pose | Any of 9 |
|---|---|---|
| re-embedded ligand, `exhaustiveness=8` | 43% | 70% |
| **crystal conformer, `exhaustiveness=32`** | **60%** | **90%** |

The gap between those rows is a sampling limitation rather than a scoring one: Vina
samples torsions but holds ring conformations fixed, so starting from a re-embedded
conformer costs real accuracy. Thirty complexes is an internal re-docking check, not a
CASF-2016 core-set evaluation, which uses 285.

**2D GNNs on MoleculeNet.** Both splits are reported because they are not comparable:
the published leaderboards use a random split, and the standard elsewhere in this repo
is scaffold splitting. GINE, 40 epochs, three seeds per cell, mean ± sd:

| dataset | metric | random split | scaffold split |
|---|---|---|---|
| ESOL (1,128) | R² | 0.787 ± 0.035 | **0.582 ± 0.126** |
| FreeSolv (642) | R² | 0.395 ± 0.072 | **0.033 ± 0.023** |
| BBBP (2,050) | AUC | 0.820 ± 0.021 | 0.817 ± 0.020 |
| BACE (1,513) | AUC | 0.741 ± 0.034 | 0.715 ± 0.013 |

The cost of scaffold splitting falls almost entirely on the regression sets. ESOL loses
0.205 in R² and FreeSolv loses 0.362, ending at 0.033 — no usable predictive power on
642 molecules once its scaffolds are held out. The two classification sets barely move,
−0.003 and −0.026, both inside or near one standard deviation, so for BBBP and BACE the
choice of split is not what decides the number.

**The 2D GNN is not the strongest model here.** On a matched scaffold split of the same
dataset, GINE reaches R² 0.582 ± 0.126 on ESOL against the classical descriptor model's
**0.78**. The classical QSAR model is the result to judge this repo by, and it is the one
the live demo ships.

Every number above comes from a script in `scripts/`; see
[the inventory](docs/README.md#training-and-experiment-scripts) for which produces which.

## Tests

```bash
pip install -e ".[gnn]" && pytest
```

Tests requiring optional dependencies skip cleanly without them. CI builds a wheel and
tests *that*, with and without the `[gnn]` extra, so the installed package is what gets
checked rather than the working tree.

## Further reading

- **[`docs/README.md`](docs/README.md)** — how the browser demos work, and why feature
  parity between Python and RDKit.js is load-bearing.
- **[`docs/hotspot_math.md`](docs/hotspot_math.md)** — the hotspot scorer end to end:
  Vina's five terms, the GRID field construction, the three components of the site
  score, and a stage-by-stage walkthrough on one real pocket.
- **[`docs/elbo_math.pdf`](docs/elbo_math.pdf)** — the ELBO objective end to end: what
  enters it and how it is minimised.
- **[`docs/caddack_gnn_math.pdf`](docs/caddack_gnn_math.pdf)** — full layer mathematics
  for both towers.
- **[`docs/autodock_tutorial.pdf`](docs/autodock_tutorial.pdf)** — a practical docking
  guide, including nine pitfalls found while building this.
- **[`CHANGELOG.md`](CHANGELOG.md)** — development history.

## Licence

MIT.
