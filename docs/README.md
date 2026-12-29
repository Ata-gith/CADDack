# The browser demos

Two static pages, live at **https://ata-gith.github.io/CADDack/**.

| Page | Model | Runs where |
|---|---|---|
| `index.html` | Tanimoto search over 902 ECFP4 fingerprints, plus a RandomForest solubility estimate | **live in the browser** |
| `fusion.html` | Random forest on 1,137 features, with the two-tower network alongside | precomputed |

The similarity page takes any SMILES, fingerprints it and searches the reference
set live. The affinity page cannot run its model in the browser:
`FusionAffinityNet` needs a protein–ligand complex with 3D coordinates, which a
visitor cannot type in, and its Bayesian head needs Monte Carlo sampling over
weight posteriors. So that page explores predictions computed offline by
`scripts/build_fusion_demo.py`, and it uses the room that buys to ask something a
live predictor could not: whether the uncertainty the model reports actually
tracks the errors it makes.

Everything runs client-side. RDKit is compiled to WebAssembly and the random
forest is walked in JavaScript, so nothing is uploaded and there is no server to
run. GitHub Pages serves this directory as-is.

## Files

| File | What it is |
|---|---|
| `index.html` / `app.js` | Similarity page: fingerprinting, Tanimoto search, forest evaluation, rendering |
| `model.json` | Trained forest + training fingerprints, from `scripts/build_demo_model.py` |
| `fusion.html` / `fusion.js` | Affinity page: parity plot, reliability chart, 3D viewer |
| `affinity.json` | Forest + held-out predictions, from `scripts/train_affinity_rf.py` |
| `fusion.json` | Network predictions, uncertainty and 3D coordinates, from `scripts/build_fusion_demo.py` |
| `fusion_protein.json` | The same network trained with `--split-mode protein`, for the split panel |
| `fusion_both.json` | The same network trained with `--split-mode both`, for the split panel |
| `style.css` | Design tokens and components shared by both pages |
| `3Dmol-min.js` | 3Dmol.js, vendored from npm, for the binding-site viewer |
| `RDKit_minimal.js` / `.wasm` | RDKit's MinimalLib, vendored from npm (see below) |
| `.nojekyll` | Stops Jekyll filtering files and slowing the Pages build |
| `*.tex` / `*.pdf` | The mathematics write-ups, unrelated to the demo |

## Rebuilding the model

```bash
python scripts/build_demo_model.py      # downloads ESOL, writes docs/model.json
```

Trains on [ESOL](https://pubs.acs.org/doi/10.1021/ci034243x) (1,128 molecules)
using CADDack's own featurisation, `scaffold_split` and `SimilarityAD`. Held out
by Bemis–Murcko scaffold, so the test molecules are structurally novel:

| | |
|---|---|
| R² | 0.78 |
| MAE | 0.74 log units |
| Pearson *r* | 0.90 |
| Train / test | 902 / 226 across 268 scaffold groups |

## Rebuilding the affinity predictions

```bash
# one-time: ~2 GB download, then parse ~12,000 complexes
python scripts/benchmark_pdbbind.py --data-dir /path/to/pdbbind --download --build
python scripts/build_fusion_demo.py --data-dir /path/to/pdbbind --epochs 25
```

Trains on the PDBbind v2015 refined set with a Bemis–Murcko scaffold split, so the
test ligands are chemically novel rather than close analogues. Training resumes
from `fusion_demo_ckpt.pt` if interrupted. The export ships per-complex
predictions for the whole test set plus 3D coordinates for a subset chosen to span
a spread of behaviour — the most accurate calls, the worst misses, and the
cases where the model was most and least certain.

The pocket is everything within 6 Å of the ligand, so the model never sees the
wider protein.

## Training and experiment scripts

Everything in this file was produced by a script in `scripts/`, not by hand. The
ones that train something:

| Script | What it trains, and what it writes |
|---|---|
| `build_demo_model.py` | the similarity page's forest on ESOL → `docs/model.json` |
| `train_affinity_rf.py` | the recommended affinity forest → `docs/affinity.json` |
| `build_fusion_demo.py` | the Bayesian two-tower network, one run → `docs/fusion.json` |
| `train_gnn.py` / `train_fusion.py` | the library entry points behind `caddack train-gnn` / `train-fusion` |
| `train_pharmacophore_diffusion.py` | the conditional diffusion model over typed point sets |

The ones that train *several* arms and report a comparison. Each skips an arm
whose output JSON is already on disk, so a run is resumable and an arm measured
earlier still counts:

| Script | The question it answers |
|---|---|
| `split_comparison.py` | what the network scores when ligands, proteins, or both are held out |
| `pretrain_general.py` | whether pretraining on the general set helps, with the pool filtered against the test set on ligands *and* proteins |
| `protein_split.py` | the same splits for the forest, against a same-size random-drop control |
| `pocket_groups.py` | where chance tops out on pocket-residue Jaccard, which is what makes the protein groups defensible |
| `pose_ranking.py` | whether the forest or Vina's terms can rank a pose, with a control that separates clash detection from binding-mode ranking |
| `pose_gradient.py` | whether any scorer here ranks CLASH-FREE poses, the go/no-go test for fragment growing, with its criterion fixed before the first run |
| `hotspot_baselines.py` | what trivial predictors already achieve at locating a binding site, and the pocket-carving leak that makes PDBbind pockets untestable |
| `hotspot_map.py` | probe mapping with a measured ranking score, evaluated top-k on whole proteins |
| `benchmark_molnet.py` | the 2D GNNs on MoleculeNet, under either split |
| `dataset_size.py` | how much of the error is the amount of data |
| `ensemble_fusion.py` / `ensemble_eval.py` | whether an ensemble of networks beats one |
| `rho_stability.py` / `bayes_tower_rho.py` | how the Bayesian posterior width behaves |
| `rf_spread_signal.py` | whether forest tree spread predicts its own error |
| `benchmark_redocking.py` | re-docking success against crystal poses |
| `pharmacophore_baselines.py` / `eval_pharmacophore.py` | the floor a pocket-to-ligand generator has to clear, and where the model sits |

Arm outputs land under `runs/` by default and are not committed: they are a few
hundred kB of predictions each and are cheaper to regenerate than to version.

A comparison script reads its differences **within** a seed. Seed-to-seed noise on
the network is 0.024 in Pearson *r*, which is larger than several of the effects
measured here, so two single runs at different seeds cannot be subtracted and the
scripts do not let a table imply otherwise — an arm that was not run prints as
not run rather than as a blank.

## The two affinity models

Both predict the same quantity from the same complexes on the same split. They
read different things and answer different questions, so they are kept side by
side rather than ranked.

**Random forest.** Reads the complex as 1,137 precomputed numbers: ECFP4 bits,
molecular descriptors, size terms, Vina's five interaction terms and ordered
ligand-class x pocket-class contact counts. Exported tree-by-tree and runs in the
browser, so it scores an uploaded pose client-side. Its uncertainty is the spread
across trees, which is the one signal here that tracks error (Spearman +0.207
against absolute error). Because its inputs are computed once and then fixed, it
cannot distinguish two poses of the same complex: the features move only if the
feature code is re-run.

**Fusion network.** Reads the structure. A GINE tower over the ligand's bonded
graph, a message-passing tower over every ligand-pocket atom pair within 6 A,
Vina's terms into the head, and a Bayesian head emitting a mean and a variance.
524,346 parameters on 2,959 training complexes. Zeroing both towers at inference
drops r from 0.650 to 0.511, so they carry signal the scalar features do not.
Its predictions respond to coordinates, which is what scoring a generated pose
requires, and `--physics-head` makes that response structural by summing
Lennard-Jones, hydrogen-bond, hydrophobic and metal terms over atom pairs
instead of regressing from a pooled vector.

On the scaffold split the forest leads by roughly 0.05 in r. For scale, the best
reported Pearson r on strictly leak-controlled PDBbind splits is **0.497**, and
the same methods score 0.66-0.75 on CASF-2016; both models here sit inside that
band. The accuracy ceiling in this regime is set by the number of labelled
complexes and the noise in the labels, not by which of the two architectures is
used.

What each one cannot do is the sharper distinction. **The forest cannot rank
poses, now measured rather than asserted**: displacing a whole ligand rigidly and
asking which pose scores higher, it prefers the native one on 0.547 of complexes
at 1 A and 0.607 at 5 A, with margins of 0.014 and 0.331 pK, against a chance
level of 0.500. At the half-angstrom-to-two-angstrom resolution that matters for
building a ligand it is indistinguishable from a coin. That is not a flaw: 1,030
of its 1,137 features describe the ligand's identity rather than its placement.
The network's uncertainty is almost entirely the learned noise term: measured on
the shipped bundle, its epistemic component is 2.7% of predictive variance (median
1.8% per complex) and correlates -0.072 with absolute error, so the forest is the
model to ask for a confidence estimate and the network is the model to ask about
geometry. The figure of 0.07% reported here previously was measured before Monte
Carlo dropout was switched on, with only the head's weights varying; the fix is
described below, and it raised the epistemic share without making it informative.

## Two fixes to the affinity model, and what they changed

**Monte Carlo dropout during sampling.** `predict_with_uncertainty` previously
called `.eval()`, which disabled dropout in the encoders. Across 30 samples only
the Bayesian head's ~198k weights varied; the ~204k encoder parameters produced
an identical embedding every pass. The epistemic term could therefore describe
uncertainty about the final linear map, but never that a complex was unlike
anything in training. It now keeps dropout live (`mc_dropout=True`, the default);
pass `--no-mc-dropout` to reproduce the old behaviour.

**First-neighbour geometry features.** The tower embedded atomic number alone, so
a backbone carbonyl oxygen, a serine hydroxyl and a buried water were one token —
and nothing told it which atoms were ligand and which were protein. Each atom now
also carries its coordination number, the element composition of its bonded
neighbours, their distances, and a ligand flag. Bond length does most of the work:
on PDBbind, oxygens with a single carbon neighbour split 82% below 1.30 Å
(carbonyl, acceptor) and 17% above 1.36 Å (hydroxyl, also a donor). Computed from
coordinates in `neighbor_features`, so existing caches stay valid.

Measured on the same scaffold split:

| | before | after |
|---|---|---|
| 1σ coverage (ideal 68%) | 60.5% | **69.1%** |
| 2σ coverage (ideal 95%) | 91.9% | **96.9%** |
| R² | 0.303 | 0.336 |
| MAE (pK) | 1.255 | 1.228 |
| Pearson *r* | 0.604 | 0.601 |
| Spearman ρ(σ, error) | 0.071 | 0.100 |

Calibration is the clear win and it is what MC dropout was expected to fix: the
intervals were too narrow because a whole source of variance was switched off.

**The accuracy column is not a result.** Training the same architecture on the
same split with five different initialisations gives R² 0.306 ± 0.083 (range
0.176–0.390), MAE 1.238 ± 0.086 and *r* 0.602 ± 0.038. The apparent gains above —
R² +0.033, MAE −0.027 — are a third of a standard deviation, so first-neighbour
features did **not** measurably improve accuracy. Two single runs were compared
when seed noise is several times the effect. Only the calibration change is
demonstrated.

Ranking is unchanged either way, consistent with earlier findings that more data,
more epochs, standardisation and KL tempering all left *r* near 0.58-0.60. That
ceiling looks like a representation limit; explicit interaction features are the
next thing to try.

Per-prediction discrimination is still poor (ρ = 0.10, and the quintile trend is
not monotonic). One split, so read it as indicative.

### Interaction features

Vina's five terms describe atom *pairs* across the interface. Splitting those
pairs out by element class and distance shell -- 100 counts, five classes squared
by four shells, normalised per ligand atom -- keeps information the five terms
average away. On a random forest, over three split seeds:

| features | r | R² | MAE |
|---|---|---|---|
| 9 descriptors | 0.589 | 0.343 | 1.211 |
| + 6 Vina terms | 0.636 | 0.400 | 1.156 |
| **+ 100 contact counts** | **0.696** | **0.478** | **1.067** |

Every seed improved, by a consistent margin, and this is the largest effect
measured anywhere in this work. It also puts a random forest on 113 scalars well
ahead of the two-tower Bayesian network, which reaches r 0.644 and MAE 1.268 on
the same split.

The consistent pattern: **describing atom pairs beats describing atoms**. The
learned encoders are given atoms and have to infer pairwise structure from 2,959
examples. Handing it to them directly works; expecting them to find it does not.

### Adding the similarity page's fingerprints

The contact counts describe the interface but throw away *which ligand made it*:
two unrelated scaffolds producing the same contact pattern are indistinguishable.
The similarity demo's representation supplies exactly what is missing — 1024
ECFP4 bits of ligand identity. Five scaffold splits, 300 trees:

| features | Pearson *r* | MAE |
|---|---|---|
| 113 structural (contacts, Vina, descriptors) | 0.686 ± 0.019 | 1.077 ± 0.025 |
| 1024 fingerprint bits alone | 0.524 ± 0.025 | 1.262 ± 0.023 |
| **both, 1,137** | **0.704 ± 0.019** | **1.057 ± 0.024** |

+0.019 in *r*, positive on 5/5 splits, paired *t* = 5.31, *p* = 0.006. The bits
are much worse alone, so they are complementary rather than redundant. The
browser copy gains the same amount (+0.016 ± 0.008, 5/5, *p* = 0.011), and the
exported bundle got slightly *smaller* — 73,100 nodes against 75,518 — because
the trees find cleaner splits, not because anything was truncated.

**One trap.** The gain needs every column available at each
split. With `max_features="sqrt"`, 34 of 1,137 columns are sampled and rarely
include the informative contacts; the gain vanishes entirely (−0.001 ± 0.004,
2/5 splits). sklearn's regression default is all features, so this works by
default — but it is the kind of thing that silently disappears under a tuning
sweep.

**What this is not.** A page scoring the same molecule for *both* affinity and
solubility was the obvious version of "combine the two demos", and it does not
work: PDBbind ligands have median MW 351 against ESOL's 163, and **83.4% fall
outside the solubility model's applicability domain** (median nearest-ESOL
Tanimoto 0.231 against a 0.321 threshold). That page would print a confident
solubility number for five ligands in six with no basis for one. What combines
is the representation, not the predictions.

### Enlarging the training set: coverage, not accuracy

PDBbind ships a quality-filtered *refined* set of 3,699 complexes and a *general*
set of 11,838. The shipped model trains on the refined 2,959; adding the general
set takes that to 10,802, a 3.7x increase. The test set is held at the refined
scaffold split so the numbers stay comparable, and any general complex sharing a
Bemis-Murcko scaffold with a test ligand is dropped first — without that filter
the extra data leaks the answer. Five splits:

| | Pearson *r* | MAE |
|---|---|---|
| refined only (2,959) | 0.704 ± 0.019 | 1.057 ± 0.024 |
| refined + general (10,802) | 0.709 ± 0.014 | 1.049 ± 0.021 |

**Aggregate accuracy barely moves**: +0.005 in *r* (4/5 splits, *p* = 0.17) and
−0.008 MAE (4/5, *p* = 0.066). Neither clears significance. For scale, the 1,024
fingerprint columns bought +0.019 at *p* = 0.006 on these same splits — **the
extra 7,800 complexes bought less than the extra features did.**

What the data does buy is **reach**. Grouping the test set by the baseline
model's applicability domain, so both arms are scored on the same molecules:

| | refined only | + general | |
|---|---|---|---|
| in-domain MAE (≈556 complexes) | 1.026 | 1.021 | 4/5, *p* = 0.29 |
| **out-of-domain MAE (≈184)** | 1.150 | **1.132** | **5/5, *p* = 0.027** |
| test ligands outside the domain | 184 | **85** | of 740 |
| mean nearest-training similarity | 0.463 | 0.532 | |

The extra data helps exactly where it should — on the hardest quarter of the test
set, improving on every split — but by 0.017 pK, which is why the aggregate stays
flat. The large effect is coverage: **more than half the complexes that had no
close training analogue now have one.** On a page whose warning signal is "nothing
similar in training", halving that group is the real change, and it is a count
rather than a marginal *p*-value.

A caveat on provenance: general-set affinities come from more varied assays and
lower-resolution structures than the refined set, so this trades measurement
quality for chemical breadth. The test set stays refined-only throughout, so the
evaluation is unaffected, but a model trained this way is trained on noisier
labels.

**This is what ships**, via `--augment-general`: *r* 0.718 ± 0.010, MAE 1.040 ±
0.005 over three splits, trained on 10,805 complexes.

Two things had to change to ship it, both caught by measurement rather than
assumed:

*The browser copy got smaller, not bigger.* 3.7× the data makes unconstrained
trees much larger — the bundle went to 4.97 MB at the old 100-tree/depth-18
setting. Sweeping the cap found 80 trees at depth 14, leaf 8: **1.75 MB, below
the 1.82 MB it replaces, at *r* 0.698 against the old copy's 0.694.** More data
bought a smaller, slightly better browser model.

*The per-complex predictions now come from the full forest, not the browser
copy.* Depth caps make the capped trees agree with each other far more than the
full forest's do, so the capped copy's spread is too narrow to read as a standard
deviation — 53% of measurements inside ±1 at depth 14, against 74% unconstrained.
Since the page quotes the full forest's metrics, the uncertainty panel now
describes the full forest too: ρ(spread, error) +0.219, coverage 74% and 96%. The
browser copy's own calibration is recorded in `demo_metrics` and the upload panel
says its spread runs narrower.

Reproduce with `scripts/dataset_size.py`; retrain with
`python scripts/train_affinity_rf.py --data-dir ... --augment-general`.

### Protein-level leakage, measured

Scaffold splitting separates ligands but not proteins, so the same pocket can sit
on both sides of the split. This was flagged as a caveat for a long time without
a number attached. An earlier attempt to quantify it compared pocket *element
composition* and found 21% of test pockets above 0.99 cosine to a training
pocket — but a random-pair control gave 13% with a four-times-smaller pool, so
composition was too blunt to separate real redundancy from chance.

**Identifying proteins without UniProt.** PDBbind ships no name index here and the
container cannot reach RCSB, so identity has to come from the structures. A pocket
PDB lists the residues lining the site with their author numbering; two structures
of the same protein share those residues by *name and number*, which 60-residue
pockets cannot match by chance. Random pairs have median Jaccard 0.009 and only
0.39% exceed 0.5, 0.01% exceed 0.7. Single-linkage clustering above that gives
protein groups needing no external labels. (A first positive control was invalid:
the `*gs` PDB codes are not one protein family, the suffix is coincidental, so
that run tested nothing.)

**One correction, which moved the answer.** The clustering here originally
skipped any residue key held by more than 60 pockets, as a speed measure: common
residues generate most of the candidate pairs. That is not a safe shortcut. A
protein family with more members than the cap has *every* one of its own defining
residues above it, so its members were never compared to each other. At threshold
0.5 the cap lost 195 of 1,975 links and split the largest family from 169 members
into 127, which also made this script disagree with `build_fusion_demo.py`, which
never applied a cap. The numbers below are from the uncapped clustering, and the
two now agree at 1,724 groups with a largest of 169.

**The measurement.** Enforcing disjointness also removes training rows, and less
data alone lowers the score, so a same-size random-drop control runs alongside.
Five splits, 1,137 features, threshold 0.5:

| split | Pearson *r* | MAE |
|---|---|---|
| scaffold (as shipped) | 0.704 ± 0.019 | 1.057 ± 0.024 |
| protein groups only | 0.658 ± 0.047 | 1.156 ± 0.064 |
| both disjoint | 0.598 ± 0.062 | 1.241 ± 0.074 |
| control: same training size, random drop | 0.645 ± 0.045 | 1.176 ± 0.058 |

**Leakage, net of the data it costs to remove: −0.047 ± 0.018 in *r*, *p* =
0.005.** At threshold 0.7 it is −0.047 ± 0.031, *p* = 0.028 — the same figure to
three decimals from an independent threshold, which is the part to trust.

What does *not* survive the correction is the previous claim that a protein split
on its own scores **higher** than a scaffold split. Under the capped clustering it
did, by +0.035 at *p* = 0.039. Uncapped it goes the other way at threshold 0.5
(−0.046, *p* = 0.097) and keeps the old direction at 0.7 (+0.034, *p* = 0.180),
and neither reaches significance over five splits. The protein-only arm is
therefore not reliably a weaker test or a stricter one; it is dominated by which
groups the draw happens to hold out, and the only stable reading here is the
leakage figure, which is measured against its own control.

So: the caveat is real and accounts for about 0.047 in *r*, roughly 7% relative.
It does not overturn anything here — the scaffold split was already doing most of
the work — but the shipped numbers are optimistic by about that much, which is
half again what this section reported before the clustering was fixed.

Reproduce the forest arms with `scripts/protein_split.py [threshold]`, and the
threshold itself with `scripts/pocket_groups.py --data-dir <dir>`, which samples
random pocket pairs and reports where chance tops out before grouping anything.

### Finding the pocket: hotspot detection on whole proteins

Step one of a fragment-growing search. Given a receptor and no ligand, where
should the first fragment go?

**PDBbind's pockets cannot test this.** `_pocket.pdb` is carved around its own
ligand, and at the grid settings used here its cavity grid has a median of 31
points, all where the ligand was — so a *random* grid point lands within 2 Å of
the ligand on 67% of complexes and a median 1.47 Å away. Nothing can show skill
against that. Every number below is from `_protein.pdb`, the whole structure,
where the detector has to find the site itself.

**The ranking criterion, measured rather than argued.** Three versions were
built. Ranking consensus sites by how many distinct probe types agree — how
FTMap is usually described — reached 16.74 Å median distance to the nearest
ligand atom, no better than chance. Ranking by cluster *size*, which is what its
consensus clusters are actually ordered by, reached 11.36 Å. Neither beat the
protein centroid at 9.50 Å.

So the features were measured directly: how well does each separate grid points
within 4 Å of the crystal ligand from the rest, over 132,692 points on 25 whole
proteins?

| score | AUC |
|---|---|
| **burial₁₂ + enclosure₂₀ + probe density₈** | **0.907** |
| burial₁₂ + enclosure₂₀ | 0.899 |
| enclosure₂₀ alone | 0.898 |
| burial₁₂ alone | 0.887 |
| probe density₈ alone | 0.707 |
| probe point energy alone | 0.682 |

Two readings, both against the version built first. **Geometry carries almost
all of it** — how much protein sits within 12 Å and how many directions are
walled off reach 0.899 between them, while probe chemistry manages 0.68 alone.
And **the chemistry helps only integrated over a neighbourhood**: adding the
point energy to geometry *drops* the combination to 0.872, below geometry alone,
while adding the neighbourhood sum raises it to 0.907. A favourable point is a
crevice; a neighbourhood of them is a pocket. The same lesson as cluster size.

`enclosure_fraction` is LIGSITE's protein-solvent-protein idea: cast 14 rays and
count how many escape. Burial alone cannot separate a binding site from the
protein core, because both are surrounded; direction can, since a core point has
every ray blocked and a surface point almost none.

**Where it lands.** 60 whole proteins, a candidate counting as a hit within 4 Å
of a ligand heavy atom:

| configuration | top-1 | top-3 | top-5 | top-10 |
|---|---|---|---|---|
| **1.5 Å grid, weighted centre** *(default)* | **0.500** | **0.725** | **0.800** | 0.875 |
| 2.0 Å grid, weighted centre | 0.475 | 0.675 | 0.738 | 0.900 |
| 2.0 Å grid, plain centroid | 0.463 | 0.662 | 0.738 | **0.912** |

All three on the *same* 80 proteins, so the comparison is paired and far more
sensitive than the spread between independent samples, which runs to about 0.06
on top-3. The differences above are 3 to 5 proteins each.

The gain is an **interaction**, which is why the sweep missed it. At 2.0 Å a
weighted centroid is indistinguishable from a plain one — every difference is a
single protein. At 1.5 Å it is worth 0.063 on top-3 and 0.062 on top-5, because
a weighted mean needs enough points per cluster for the weights to resolve
anything, and a coarse grid does not supply them. Neither change helps alone;
together they do.

The trade is real and goes the other way at top-10, 0.875 against 0.912. For a
growing pipeline that starts a fragment in each of a few candidates, top-3 and
top-5 are what matter, so the default takes it.

Top-k is the right measure: a protein has several pockets and the ligand sits in
one, so demanding the largest cluster be that one penalises a detector that
offers it third — and a growing pipeline can start a fragment in each candidate
and rank at the end. Keeping fewer points is also better; widening the net from
3% to 8% costs about 7 points at every k, because it merges distinct pockets
into one sprawling cluster.

On single-site distance the measured score reaches 6.57 Å median against the
centroid's 9.50 and lands within 2 Å on 30% of proteins against the centroid's
5%.

**A bulky probe does better, and the screen that said otherwise was the wrong
instrument.** Single-atom probes were the suspect — FTMap uses sixteen whole
organic molecules, and a lone carbon fits in interior crevices no fragment
could. Rigid molecular probes were added to test that, and ranked by the same
AUC screen benzene came **last of twelve features** at 0.551, behind every small
probe and far behind geometry. Read naively, bulk is a liability.

End to end it is the reverse. 60 whole proteins, benzene against the single
oxygen atom and a two-atom methanol:

| probe | median | <2 Å | top-1 | top-3 | top-5 | top-10 |
|---|---|---|---|---|---|---|
| single O atom | 6.57 Å | 0.30 | 0.417 | 0.600 | 0.717 | 0.817 |
| methanol | 6.13 Å | 0.33 | 0.433 | 0.650 | 0.717 | 0.833 |
| **benzene** | **3.95 Å** | **0.43** | **0.517** | **0.667** | 0.717 | **0.917** |

Median distance falls by 40% and top-10 rises from 0.817 to 0.917. Benzene is
now the default.

The two measurements disagree because they ask different questions. AUC asks how
well a feature labels *individual grid points* across a whole structure. This
detector never labels points: it keeps the best few percent, clusters them, and
takes the largest cluster. Benzene is a poor pointwise classifier that
nevertheless concentrates its favourable points inside real pockets instead of
smearing them along every groove — badly calibrated per point, well shaped per
region, and shape is what clustering consumes. The screen was adopted precisely
to stop guessing, and it pointed the wrong way; the lesson is to screen a
component with the metric the system will apply to it.

Even so, this is a usable first stage rather than a strong detector: two times
in three the true pocket is among the top three candidates, against top-3 rates
in the eighties for dedicated pocket finders on bound structures.

Reproduce with

```bash
python scripts/hotspot_baselines.py --data-dir /path/to/pdbbind
python scripts/hotspot_map.py --data-dir /path/to/pdbbind --keep-frac 0.03
python scripts/hotspot_map.py --data-dir /path/to/pdbbind --probe atom   # the single-atom arm
```

### Baselines a pocket-to-ligand generator must clear

Before building anything generative, the trivial answer: given a pocket, retrieve
the most similar training pocket and propose *its* ligand. No generation, no
model. Scored by ECFP4 Tanimoto to the true ligand, on a protein-disjoint split —
on a random split the nearest training pocket is often the same protein and
retrieval flatters itself:

| | Tanimoto to the true ligand |
|---|---|
| nearest training pocket's ligand | **0.228 ± 0.012** |
| random training ligand | 0.107 ± 0.002 |
| best ligand anywhere in training | 0.618 ± 0.042 *(retrieval ceiling)* |

Pocket similarity carries real signal — twice random — but captures only about a
quarter of the achievable range, and just 14% of retrievals clear Tanimoto 0.4.
That is the bar.

A caveat on the metric itself: similarity to the one ligand that happens to be in
the crystal structure is a weak measure of a generator. A different, equally good
binder scores badly on it. A serious evaluation needs a physics score on the
generated pose as well — `caddack.docking.scoring` already provides Vina terms,
which are independent of anything learned here.

Reproduce with `scripts/pocket_retrieval_baseline.py`.

### The two models on the same features

The obvious objection to the table above is that it compares a forest with good
features against a network with worse ones. So the network was given the same
set — six descriptors, six Vina terms, a hundred contact counts — straight to its
head alongside the two towers:

| model | features | r | MAE | R² |
|---|---|---|---|---|
| **random forest** | 115 | **0.696** | **1.067** | **0.478** |
| network, towers only (5 seeds) | 0 | 0.602 | 1.238 | 0.306 |
| network + Vina terms (3 seeds) | 6 | 0.644 | 1.268 | 0.289 |
| network + all features (1 seed) | 112 | 0.626 | 1.150 | 0.387 |

The features clearly help the network — MAE 1.268 → 1.150, R² 0.289 → 0.387 — but
it stays behind the forest on all three, by about 0.07 in r against a seed spread
of 0.013. The two towers are adding 420,000 parameters and are not buying
anything the hand-built features do not already provide.

(One seed for the last row, and 112 features against the forest's 115: the three
missing are atom counts, which the towers observe directly. The gap is large
enough relative to seed noise to report now, but a second seed would
firm it up.)

On 2,959 training examples that outcome is unsurprising. Gradient-boosted and
bagged trees on well-constructed features are a strong baseline in this regime,
and a 420k-parameter network needs either far more data or features that cannot
be written down by hand.

### Uncertainty signals, compared against error

Comparing every available signal against the errors the model made, by rank
correlation over the held-out complexes, as shipped in `fusion.json`:

| signal | ρ vs \|error\| |
|---|---|
| epistemic σ — the Bayesian head | **−0.061** |
| aleatoric σ — predicted noise | +0.069 |
| both, as the model reports them | +0.049 |
| distance from training chemistry | +0.091 |
| the last two, rank-averaged | **+0.112** |

Two results. The **epistemic** term — the thing the Bayesian
machinery exists to produce — is slightly *negative*, so even after its calibration
was fixed it does not rank errors. And **`SimilarityAD`, which ignores the model
entirely**, does better than anything the model reports about itself: the 195 test
ligands outside the domain average 1.38 pK of error against 1.18 for those inside.

Averaging their ranks beats either alone. It is still modest, and the better half
of it needs no neural network.

### Tree spread as an uncertainty signal

Everything above is about the network. The forest is the shipped model, and it has
an uncertainty estimate of its own that nobody had measured: the standard deviation
across its 300 trees, which falls out of bagging without being trained. Five scaffold
splits, 300 trees, the same features as the shipped model:

| signal | ρ vs \|error\| | per-split range |
|---|---|---|
| spread across the 300 trees | **+0.207 ± 0.028** | +0.180 … +0.251 |
| distance from training chemistry | +0.078 ± 0.019 | +0.051 … +0.100 |

The tree spread is positive on every split, never close to crossing zero, and
about 2.7× the model-free lookup. Treated as a standard deviation it covers 73% ±
1% of measurements at ±1 and 97.5% ± 0.4% at ±2, against 68% and 95% ideal —
slightly conservative, with nothing fitted to make it so. Complexes outside the
applicability domain average 1.148 ± 0.024 pK of error against 1.054 ± 0.031
inside, a smaller gap than the network's because the forest degrades more
gracefully off its training chemistry.

So the earlier conclusion — that the model-free lookup beats anything the model
says about itself — holds **for the network only**. Given a model whose internal
disagreement is driven by data rather than by injected noise, the model's own
estimate wins comfortably. Bagged trees disagree most where they saw least; a
Gaussian weight posterior does not, which is the whole difference.

Reproduce with `scripts/rf_spread_signal.py`.

**What the page shows.** The forest's two signals, ranked, plus the coverage and
the in/out-of-domain split. The five-row chart that used to sit here invited
readers to rank numbers that are not distinguishable. The network's epistemic
failure is kept as a closing note under the chart, since it is the contrast that
explains why the forest's version works.

**How stable are these?** The uncertainty estimate is stochastic, so the
comparison was repeated over eight independent Monte Carlo passes of the same
trained model:

| signal | mean ρ | sd | range |
|---|---|---|---|
| epistemic σ | −0.069 | 0.016 | −0.094 … −0.048 |
| aleatoric σ | +0.089 | 0.013 | +0.078 … +0.118 |
| both, as reported | +0.087 | 0.022 | +0.063 … +0.134 |
| distance from training chemistry | +0.093 | **0.004** | +0.089 … +0.098 |
| the two, rank-averaged | +0.128 | 0.017 | +0.101 … +0.159 |

Two orderings hold in **every** pass: epistemic never crosses zero, and the
combination beats both of its parts (8/8 against each). The middle three sit
within noise of one another, so nothing should be read into their order.

The applicability-domain signal is also by far the most *reproducible* — its sd
is a quarter of the others', because it does not depend on Monte Carlo sampling
at all. For deciding whether to trust a prediction, that matters as much as the
correlation itself.

Reproduce with `scripts/rho_stability.py`.

### Sampling the encoders

The spreads above are over Monte Carlo passes of **one** trained model. Retraining
moves ρ far more: across five seeds the head-only model gave ρ = −0.078 ± **0.037**,
twice the ±0.016 within a single model. Anything claimed about ρ needs multiple
seeds.

The standing explanation for the negative epistemic ρ was that only the head is
sampled, so every draw reuses one fixed representation and an unfamiliar complex
arrives looking ordinary. `--bayesian-towers` tests that: it builds the geometry
tower's five projections and the ligand tower's GINE MLPs from `BayesianLinear`
and adds their KL to the objective, taking the sampled share of the weights from
21% to 97%. Twelve epochs, five seeds, matched splits:

| | ρ(epistemic, \|error\|) | Pearson *r* | MAE |
|---|---|---|---|
| head only | −0.078 ± 0.037 | 0.530 ± 0.059 | 1.308 ± 0.081 |
| encoders sampled too | −0.071 ± 0.045 | 0.538 ± 0.032 | 1.283 ± 0.053 |

**Nothing improved.** ρ stayed negative, and paired by seed the accuracy
difference is +0.008 in *r* (paired *t* = 0.26, *p* = 0.81). So the
fixed-representation story was wrong: it was not the binding constraint.

The actual obstacle is that weight noise is isotropic. Sampling a Gaussian weight
matrix spreads the output in proportion to ‖input‖, not to the input's distance
from the training distribution, and no term in the ELBO rewards a wider posterior
where data is absent — the KL pulls every σ toward the prior uniformly and the
likelihood pushes every σ down uniformly. In the trained geometry tower σ/|μ|
settles at 0.43, so the noise sits below the signal everywhere, evenly. Bayes-by-
backprop answers *how tightly did the training set pin these weights down*; it was
never constructed to answer *does this complex resemble the training set*. Two
further hypotheses were checked and rejected: ρ(epistemic, |prediction − centre|)
and ρ(epistemic, |measured − centre|) are both ≈ 0 across every run, so the
epistemic term is not merely tracking prediction extremity.

#### A two-seed result, remeasured at five

The first two seeds looked like the flag bought **seed stability**: Pearson *r*
varied by sd 0.076 head-only against 0.003 with the encoders sampled, which reads
as weight noise acting as a regulariser. Three more seeds dissolved it:

| seeds used | head sd | towers sd |
|---|---|---|
| 2 | 0.076 | **0.004** |
| 3 | 0.082 | 0.005 |
| 4 | 0.068 | 0.021 |
| 5 | 0.059 | 0.032 |

Seeds 0 and 1 happened to land at *r* 0.560 and 0.565; seed 4 came in at 0.492,
the worst run in either arm. The remaining variance ratio of 3.4 sits well inside
F(4,4) noise (*p* = 0.13, critical value 6.39).

So `--bayesian-towers` buys nothing measurable — not calibration, not accuracy,
not stability — and it doubles the parameter count. It stays off by default, and
the flag is kept so the negative result stays reproducible.
The lesson is the one this repository keeps relearning: **two seeds is not a
result.** The sd on a two-sample estimate is itself enormously variable, and it
was quoted to three decimal places.

### Handing the model Vina's interaction terms

The towers were reproducible by nine scalar descriptors, and adding Vina's five
interaction terms to those descriptors lifted a random forest from r 0.585 to
0.636. So the terms were given to the Bayesian head directly, standardised on
train statistics, alongside the tower outputs. On the same scaffold split, one
seed:

| | r | MAE | R² |
|---|---|---|---|
| 9-descriptor RF | 0.585 | 1.208 | 0.339 |
| **+ Vina terms RF — the bar** | **0.636** | **1.154** | **0.403** |
| towers alone, 5 seeds | 0.602 | 1.238 | 0.306 |
| towers + Vina, as predicted | **0.648** | 1.267 | 0.309 |
| towers + Vina, recalibrated | **0.648** | **1.137** | **0.416** |

Ranking improved clearly — r 0.648 is the best measured here and the first time
the network has passed the physics baseline. MAE did not, and the reason is
separable from the ranking: **the predictions are compressed to 0.80 of
the measured spread**, a 57% shrinkage from the Bayesian head's zero-mean prior.
Rescaling cannot change r, but MAE and R² both punish scale error, so they
understate what the ranking supports. Fitting a linear rescale on half the test
set and scoring the other half, over 200 repeats, gives MAE 1.137 ± 0.030 and
R² 0.416 ± 0.029.

**Confirmed over three seeds**, which is what the single-seed result needed:

| | r | MAE | R² |
|---|---|---|---|
| towers alone, 5 seeds | 0.602 ± 0.038 | 1.238 ± 0.086 | 0.306 ± 0.083 |
| **towers + Vina, 3 seeds** | **0.644 ± 0.013** | 1.268 ± 0.091 | 0.289 ± 0.087 |
| RF + Vina terms — the bar | 0.636 | **1.154** | **0.403** |

The ranking gain is real: +0.042 in r over the towers alone, 2.3 standard errors,
with all three seeds above the towers-alone mean. It is also the only change in
this investigation that survived replication.

But **accuracy did not follow**. MAE and R² are unchanged within noise, and both
remain clearly behind the random forest — 1.268 against 1.154. Against the bar
the network is level on ranking (+0.008 in r, inside noise) and worse on
accuracy. A random forest on fifteen scalars still matches or beats a two-tower
Bayesian network with full 3D geometry, so the network is not yet earning its
complexity.

**That reading of the shrinkage was too strong, and testing it properly corrected
it.** The least-squares rescale is `slope = r * sd(y)/sd(pred)`, so with imperfect
correlation it deliberately keeps predictions compressed: expanding them further
raises the error. Shrinkage toward the mean is the MSE-optimal response to limited
correlation, not purely a defect. Only compression beyond that is recoverable, and
how much there is varies between runs — the model above needed a slope of 1.51,
a retrained one needed 1.02.

Fitting the rescale properly, on a scaffold-held-out slice of the *training* set
rather than on test data, is implemented behind `--calibration-frac` but is off by
default, because it measured worse:

| | train | r | MAE | R² |
|---|---|---|---|---|
| no calibration slice | 2,959 | **0.648** | 1.267 | 0.309 |
| 15% calibration slice | 2,515 | 0.592 | 1.214 | 0.346 |

Removing 444 complexes from training cost 0.056 in r, and the fitted slope came
out at 1.01, so the calibration itself changed almost nothing. Doing this without
losing training data needs out-of-fold predictions across a k-fold split of the
training set, which costs k trainings; that is the version to build if the
compression is revisited.

### Six candidate improvements, measured against a seed-noise floor

Six changes were implemented and measured: richer ligand atom typing and
extended geometry node features, the similarity page's ECFP4 fingerprint as a
third tower, validation-based checkpoint selection, a deterministic head and
ensemble aggregation, pose jitter plus a decoy margin loss, and general-set
pretraining with scaffold and pocket leakage filters. All are off by default,
each behind its own flag.

**First, the measuring stick.** Three runs differing only in initialisation gave
r 0.658, 0.636 and 0.683: a standard deviation of **0.024**. That is large
enough to have manufactured most of the effects chased earlier in this document,
so arms below are read as *paired* differences at matched split seeds, never as
differences of means at n=3.

**The fingerprint tower costs accuracy, and costs more than accuracy.** The
prediction was that it would help, because fingerprints plus interaction terms
beat either alone in a random forest at p=0.006. Paired at three seeds:

| seed | baseline r | `--fp-bits 1024` r | Δ |
|---|---|---|---|
| 0 | 0.665 | 0.619 | −0.046 |
| 1 | 0.650 | 0.615 | −0.035 |
| 2 | 0.683\* | 0.640 | −0.043 |

\*`--kl-weight 0` run, within 0.014 of the matched baseline at both other seeds.

Mean −0.041 with a paired scatter of 0.006, so this is settled rather than
suggestive. The forest gains from fingerprints because bagging and feature
subsampling regularise it hard, whereas the fingerprint tower takes the network
from 524,346 parameters to 737,594 — a 41% increase, on 2,959 training
complexes — and buys more memorising. The same lesson as
`--kl-weight 0`, which let training loss fall 10× further and changed test r by
−0.007: **extra fitting capacity in this regime goes into the training set.**

The worse cost shows up in the pose test below — fingerprints are a route to the
affinity that never touches a coordinate, so the head leans on them and geometry
stops mattering.

**Richer features: no effect.** Ten one-hot elements, four hybridisation slots,
donor and acceptor flags, Gasteiger charge and Crippen logP per ligand atom,
plus donor/acceptor and two burial shells per geometry node — 18 extra features
per atom. Paired: +0.015 at seed 1, −0.008 at seed 0, mean +0.004. Opposite
signs, well inside the noise floor. The model is not short of features.

**General-set pretraining: no effect at a matched budget.** The refined set gives
2,959 training complexes; the general set holds 8,139 more with weaker labels,
which is the obvious thing to try on a model this data-limited. Two seeds, the
pretrained arm paired against its own baseline at the same split seed:

| seed | baseline *r* | pretrained *r* | Δ |
|---|---|---|---|
| 0 | 0.654 | 0.698 | **+0.044** |
| 1 | 0.650 | 0.636 | −0.014 |

Mean **+0.015 ± 0.041** against a noise floor of 0.024, so this is a null. The
spreads are the tell: 0.044 across the pretrained arm against 0.003 across the
baseline. Pretraining did not move the mean, it made the outcome unstable, and
the two runs straddle the baseline rather than sitting above it. MAE goes 1.137 ±
0.022 to 1.108 ± 0.085 and R² 0.407 ± 0.018 to 0.425 ± 0.088 — the same pattern.
1σ coverage does not improve either: 0.684 and 0.607 against baselines of 0.701
and 0.714.

Seed 0 alone would have read as a result. +0.044 clears the 0.034 expected
scatter of a difference between two runs, which is what clearing a noise bar once
in twenty looks like, and it is the reason the arms here are paired at two seeds
rather than reported singly.

**What the filtering costs, and why it matters more than the result.** The pool
is filtered against the test set on ligands *and* proteins before any training:
at seed 0, 5,959 of 8,139 general-set complexes survive, with 293 dropped for
sharing a test scaffold and **1,887 for sharing a test pocket** above Jaccard
0.5. The protein filter removes six times what the scaffold filter does. An
implementation that filtered on scaffolds alone — the obvious one — would hand
the pretraining stage a sixth of the test set's proteins and produce a confident
gain that was leakage.

**What this is not.** It is a null at a *matched gradient budget*: 6 epochs over
~5,959 complexes is 35,754 complex-updates against the 35,508 the 12-epoch
fine-tune performs over 2,959. That budget was chosen to keep a seed near ninety
minutes, not because it is optimal. Two seeds at ±0.041 only rule out effects
larger than about 0.08. Untested: 12 pretraining epochs, and a lower fine-tuning
learning rate — the fine-tune stage uses the same 1e-3 as the baseline with a
fresh optimiser, so twelve epochs on 2,959 complexes may simply overwrite
whatever the general set taught.

Reproduce with

```bash
python scripts/pretrain_general.py --data-dir /path/to/pdbbind --seeds 0 1
```

It warms the interaction-term cache over the pool first, because
`build_fusion_demo` drops a complex with no cached terms and the shipped cache
covered the refined set only — which would have made the whole pretraining stage
a no-op that still printed a pool size. The script refuses rather than reporting
such a run.

### What the pose numbers are actually measuring

The decoys in this section are rigid displacements, and a rigid displacement
drives the ligand into the protein. A score that notices only a steric clash
therefore wins every comparison without knowing anything about binding modes.
The contact-loss confound was already controlled for above, with a rotation-only
decoy that keeps the ligand centred; clash was not, and a 180-degree rotation in
a tight pocket clashes as surely as a translation does.

Separating the two, on 150 refined complexes:

| shift (Å) | forest, preferred | Vina all terms | Vina, repulsion removed |
|---|---|---|---|
| 0.5 | 0.567 | **0.980** | 0.567 |
| 1.0 | 0.547 | **1.000** | 0.640 |
| 2.0 | 0.567 | **1.000** | 0.560 |
| 3.0 | 0.580 | **1.000** | 0.427 |
| 5.0 | 0.607 | **1.000** | 0.500 |

(The reading that the attractive terms are simply at chance is qualified by the
clash-free measurement above: it holds on these unfiltered decoys, because every
attractive term rewards proximity and so prefers a pose jammed into the protein,
and it reverses once the decoys are filtered for clash.)

Vina's terms look flawless and are not. Repulsion accounts for the entire margin
— +2.19 of +2.46 kcal/mol at 0.5 Å, +178.70 of +178.44 at 5 Å, the latter plainly
not a binding energy. Remove it and the attractive terms sit at chance, and at
3 Å they *prefer the displaced pose*. The terms detect clash; they do not rank
binding modes.

This qualifies rather than overturns the margins reported above, and the
qualification applies to the network too, whose decoys are the same rigid
displacements. A pose score that clears a clash test has shown it can reject an
atom sitting inside a backbone, which is a hard constraint and useful as one. It
has not shown it can choose between two clash-free arrangements. **The honest
estimate of that ability in this repo is the re-docking result — 60% top-1 within
2 Å — because Vina's own search produces clash-free alternatives and the score has
to rank them.**

Reproduce with `python scripts/pose_ranking.py --data-dir /path/to/pdbbind`.

### Ranking clash-free poses: the de novo go/no-go test

The section below establishes that the pose margins here come from steric clash.
A fragment-growing search needs more than that: a score that keeps improving as
a partly-built ligand gets closer to right, over poses that do not clash. Whether
any scorer here has one was measured before any generator was written, against a
criterion committed before the first run.

**Decoys.** Rigid-body perturbations of the crystal ligand, rejected unless no
ligand-pocket contact falls below 1.61 Å — the 5th percentile of the closest
contact across 400 refined crystal poses, whose median is 1.89 Å. The bar is
dataset-level, so no scored term is selected on. `--clash-mode at-least-native`
tightens it to each complex's own closest contact; the two bracket the answer.
300 complexes sampled at random, about 6,000 accepted decoys per mode.

**Pairwise accuracy, native against one decoy, by how wrong the decoy is**
(chance 0.500; the stringent mode in brackets):

| scorer | 0–1 Å | 1–2 Å | 2–4 Å | 4+ Å | top-1 of 20 | ρ(score, RMSD) |
|---|---|---|---|---|---|---|
| forest, 1,137 features | 0.576 (0.589) | 0.560 (0.598) | 0.493 (0.449) | 0.420 (0.405) | 0.083 (0.093) | +0.064 (+0.087) |
| **Vina, all terms** | **0.948 (0.886)** | **0.999 (0.998)** | **0.998 (0.996)** | **0.994 (0.994)** | **0.743 (0.567)** | **+0.677 (+0.660)** |
| Vina, repulsion removed | 0.648 (0.747) | 0.681 (0.812) | 0.816 (0.911) | 0.965 (0.983) | 0.050 (0.157) | +0.501 (+0.555) |

**Vina's full term set passes in both modes**; the forest fails in both. Chance
top-1 is 0.048.

**The forest is insensitive, not inverted.** Its ρ is about +0.07 and its
pairwise accuracy drifts from 0.58 near the native to 0.42 far from it: no usable
signal in either direction. That is what 1,030 of its 1,137 features not
depending on placement looks like. An earlier run put ρ at −0.40 and read as an
active preference for displaced poses; that run had taken the first 300
complexes from a cache ordered by affinity, so it described the 300 weakest
binders — mean p*K* 2.91 against 6.38, ligands of 16.5 heavy atoms against 26.2.
The loader now samples at random and says so.

**The two halves of Vina do different jobs.** Repulsion supplies the fine
discrimination, which is why removing it collapses top-1 from 0.743 to 0.050
while leaving ρ at +0.50: the attractive terms know the pose is roughly right but
cannot pick the native out of near-native company. The attractive terms supply
the coarse gradient, rising from 0.65 at sub-ångström to 0.97 beyond 4 Å. A
search needs both, and the clash term is doing positional work rather than only
rejecting the impossible.

**This also corrects the reading below that the attractive terms are at chance.**
They are, on *unfiltered* decoys, and for a reason worth keeping in mind: gauss1,
gauss2, hydrophobic and hbond all reward proximity, so a pose jammed into the
protein looks excellent to them. Strip repulsion and a clashing decoy scores
*better* the harder it clashes — which is why that measurement got worse with
displacement, 0.567 at 0.5 Å down to 0.427 at 3 Å. On clash-filtered poses the
pathology is gone and the ordering reverses. "Vina minus repulsion" is therefore
not a scorer anyone should use in the wild; it is interpretable only on poses
already filtered.

**Verdict: PASS.** Fragment growing is not blocked for want of a pose score,
provided the reward is Vina's interaction terms. The forest must not be the
reward: it would leave a search with nothing to climb.

Two limits of this test, both making it the easy version. Decoys are rigid
transforms of the crystal conformer, so there is no torsional error and RMSD
needs no symmetry correction, while a grown ligand has both. And
`at-least-native` constrains the single closest contact, not total repulsion, so
a decoy can clear it and still be more crowded overall — the stringent end of the
bracket is less stringent than its name.

Clash-free decoys are also scarce: 7.4% of attempts were accepted at the
dataset-level bar and 2.3% at the stringent one. In a tight pocket there are few
alternative placements that do not collide, which is a point in favour of the
clash filter rather than against it.

Reproduce with

```bash
python scripts/pose_gradient.py --data-dir /path/to/pdbbind --clash-mode absolute
python scripts/pose_gradient.py --data-dir /path/to/pdbbind --clash-mode at-least-native
```

### Pose discrimination

Every training complex is a crystal structure, so nothing in the objective says
that *geometry* is what makes a pose good. The model can reach a low training
loss by reading affinity off ligand identity, which the descriptor and
fingerprint paths do better anyway. That is harmless while it only ever scores
crystal poses and fatal the moment it scores a generated one — which is exactly
what the pocket-to-ligand generator needs from it.

The test: rigidly displace each test ligand inside its own pocket, leaving node
features untouched so native and decoy differ *only* in coordinates, and ask how
often the crystal pose scores higher.

**Three defects in the measurement had to be fixed first.**

*The control was noise.* Perturbing a ligand changes its contact pattern, and a
readout that pools over contacts moves when it does, so an untrained network is
not neutral between the two poses. A single untrained twin was used to subtract
that bias — and across six runs a single twin scored anywhere from 0.139 to
0.805 accuracy, with margins from −1.04 to +1.43 pK, the sign following wherever
the random head weights happened to point. One arm came out with a "learned"
margin of −1.44 pK purely from its control draw. `--pose-controls` now averages
four twins and reports `untrained_margin_sd` beside the correction. Read that sd
first: if it is the size of the margin, the corrected number says nothing.

*Model and control were judged on different decoys.* Each scoring pass drew
fresh random rotations, so the difference between two networks carried the
difference between two random decoy sets as well. A generator seeded once per
pass fixes it.

*The two poses were scored under different weights.* The Bayesian head samples
its weights on every forward pass, eval included — that is what Bayes-by-Backprop
inference is, and the main metrics average 30 draws. But the pose test scored the
native pose in one forward and the decoy in another, so each comparison was
`f(t1, native)` against `f(t2, decoy)` with `t1 != t2`, putting the whole
posterior width into the comparison. It also biased the control: `rho`
initialises at −5, so sigma is about 0.0067 and an untrained twin is nearly
deterministic, while a trained model's posterior has widened to roughly 0.33 pK.
The control was measured almost noise-free and the trained model through about
0.47 pK of weight noise. Each comparison now reseeds to the same value before
both passes, and `--pose-mc` averages several such paired draws.

**With all three fixed, the baseline has no learned pose sensitivity:**

| | translate acc | margin |
|---|---|---|
| untrained twins | 0.873 | +0.655 ± 0.061 pK |
| baseline, trained | 0.668 | +0.207 pK |

The trained baseline is *worse* than its own untrained architecture at preferring
native poses. Its 0.67 looks like discrimination only if compared against chance
0.5; the right reference is the architectural bias, and against that it is
clearly behind. Training on crystal poses alone teaches the model nothing about
pose, because the affinity label contains nothing about pose.

Pairing the draws sharpened this rather than softening it: before the fix the
control read 0.685 ± 0.169 pK and the gap looked marginal. The fingerprint arm's
0.42 was measured under the unpaired comparison and has not been remeasured.

**The decoy margin loss is the one change that worked.** `--decoy-margin 0.5`
adds a hinge requiring the crystal pose to outscore a rigidly displaced one by a
margin, asserting an ordering only and never a pK for a pose nobody measured.
Accuracy near 1.0 against the trained decoy would prove little on its own: the
training and test decoys come from the same displacement, so only the complexes
are held out, not the perturbation. That is what `--pose-sweep` is for, and it
answers the objection. Translating by a range of distances, three seeds each:

| displacement | baseline acc / margin | `--decoy-margin 0.5` acc / margin |
|---|---|---|
| 0.25 Å | 0.451 / −0.01 pK | 0.609–0.731 / +0.04 to +0.09 pK |
| 0.50 Å | 0.592 / +0.05 | 0.700–0.786 / +0.13 to +0.31 |
| 1.0 Å | 0.604 / +0.09 | **0.888–0.955 / +0.73 to +1.52** |
| 2.0 Å | 0.631 / +0.16 | 0.991–0.999 / +7.2 to +11.9 |
| 3.0 Å | 0.669 / +0.22 | 0.993–1.000 / +17.7 to +32.4 |
| 5.0 Å | 0.686 / +0.38 | 0.997–1.000 / +32.9 to +76.3 |

Training showed decoys at **3 Å only**, yet the response is a smooth monotone
ramp from 0.25 Å to 5 Å, and from 11° to 180° in rotation, in all three runs.
Nothing told the model that 1 Å should cost less than 3 Å; that ordering is
emergent, and it is the property that ranking near-native docked poses requires.
In the band docking actually operates in, ≤2 Å, accuracy goes from 0.60 to 0.89
and above.

**It is not free, though, and the first seed measured was the flattering one.**
Paired against matched baselines:

| seed | Δr | Δ MAE | Δ R² | Δ span |
|---|---|---|---|---|
| 0 | −0.022 | **+0.180** | **−0.173** | +0.065 |
| 1 | +0.007 | −0.010 | +0.009 | +0.068 |
| 2 | −0.041 | +0.045 | −0.047 | +0.021 |

Mean Δr is −0.019 with a paired scatter of 0.024, so about 1.4 standard errors:
a cost somewhere between nothing and 0.04, not separable from the noise floor at
three seeds. Reporting it as free, as the single seed-1 run suggested, was wrong.

The MAE and R² damage has a visible mechanism, and it is scale error rather than
lost ranking. **Prediction spread rose in all three runs**, by 0.02 to 0.07.
The MSE-optimal spread is `r`, around 0.65; the baselines sit just under it at
0.59–0.62, and the margin runs sit at or above it, worst at seed 0 with span
0.685 against r 0.643. Driving decoy scores far negative stretches the output
scale past the point where shrinkage helps, and MAE and R² both punish scale
error while r ignores it. That is recoverable by the linear rescale discussed
above; the ranking cost is the part that is not.

One limit stands whatever the seed: the magnitude is unphysical — up to 76 pK at
5 Å, growing superlinearly, because displaced coordinates fall off the training
manifold and the network extrapolates without bound. The output is a ranking over
poses of one complex, never a pK for a non-crystal pose, which is exactly the
claim the hinge is built to make and no more.

**Not yet measured:** general-set pretraining (`--pretrain-general`), validation
checkpoint selection (`--val-frac`), and a same-initialisation deep ensemble.
The pretraining path sprang one trap already: the Vina term
cache held only the 3,699 refined ids, and a complex with no terms is dropped
silently, so the entire general-set pool was discarded and the stage trained on
nothing while printing a pool size and an epoch count. It would have produced a
confident "pretraining doesn't help". The cache is now topped up for every needed
id, and the stage refuses to run if more than half its pool is missing.

The leakage filters built for it apply independently.
Filtering the 8,139 general-set complexes against the seed-0 test set:

| filter | dropped | pool left |
|---|---|---|
| shares a test ligand scaffold | 293 | 7,846 |
| + shares a test pocket (Jaccard ≥ 0.5) | +1,887 | **5,959** |

Protein overlap in PDBbind is **six times more pervasive than ligand overlap**,
so a scaffold split alone does not control it. Both filters are needed, and the
pocket one is the expensive half of the leak.

### A physics-informed head

`--physics-head` replaces the pooled-vector regression with a sum over
cross-interface atom pairs, after PIGNet:

```
E = (E_vdw + E_hbond + E_hydrophobic + E_metal) / T_rotor
E_vdw = sum_ij c_ij [ (d'_ij/d_ij)^12 - 2 (d'_ij/d_ij)^6 ]
d'_ij = r_i + r_j + c . b_ij
```

The functional forms are fixed; the network emits their parameters from the two
atoms' states. `r` comes from X-Score van der Waals radii, the remaining terms
use Vina's piecewise-linear ramps, and each is gated by element so an
unconditional hydrogen-bond term cannot become a second van der Waals term.
Softplus on the well depths fixes each interaction's sign.

The property this buys is structural rather than learned. Moving a ligand 20 A
out of its pocket changes the pooled head's prediction by **0.0004** and the
physics head's by its entire binding energy, because the energy decays to the
bias when there are no contacts left. The displacement response is monotone and
bounded: the penalty saturates at losing all the binding the complex had, where
the pooled head under a decoy hinge reached +76 pK at 5 A with nothing
constraining it.

Two initialisation defects showed up only in an end-to-end run, both passing a
green unit-test suite because the tests checked the head's internal consistency
rather than its relationship to the target:

- *Sign.* A favourable interaction is a negative energy; a strong binder is a
  high pK. With the scale initialised positive the head started with the physics
  inverted and preferred the displaced pose at every distance — accuracy 0.04,
  margin −9.5 pK at 3 A — with a correct monotone response underneath. The scale
  is now softplus-constrained with the minus sign in `forward`, because learning
  the flip means dragging the scale through zero, where the energy terms give no
  gradient.
- *Scale.* An energy summed over contacts is extensive. A complex has around 520
  cross-interface contacts at a 6 A cutoff, so depths of order 1 give a total of
  order 100 against a standardised target of order 1. Starting 500x out opened at
  loss 319 and still had MAE 5.7 pK after three epochs, with the variance head
  pinned at a constant because widening the interval is the only way to cover an
  error that size. Depths and the scale now start small.

**Measured, seed 1, against the 0.650 baseline:**

| arm | r | MAE | R² | pose acc / margin | learned margin |
|---|---|---|---|---|---|
| baseline, pooled head | **0.650** | 1.121 | 0.420 | 0.668 / +0.207 pK | −0.448 |
| `--physics-head --no-physics-offset` | 0.440 | 1.348 | 0.182 | 0.930 / +1.739 pK | +1.431 |
| `--physics-head` (offset on, default) | 0.591 | 1.195 | 0.336 | 0.846 / +1.174 pK | **+0.865** |

Cutting the mean off from the Vina terms cost 0.210 in r, which is the largest
effect measured in this project and far more than the "r stays put" the PIGNet
result suggested. The diagnosis was that the pairwise form was not the problem:
the tower ablation had already shown those six scalars alone carry the head to
r 0.511, so removing them removed a pathway of known value. Adding them back as
a linear term alongside the pairwise energy recovers 0.151 of the 0.210, and the
learned pose margin stays physically scaled at +0.865 pK. **The offset is
therefore the default**, and `--no-physics-offset` reproduces the pairwise-only
arm.

The trade that remains is explicit. Against the pooled head, the physics head
gives up 0.059 in r and gains a learned pose margin of +0.865 pK where the
pooled head's is negative. Against the decoy hinge, which reaches a +32.9 pK
margin for the same job, it gives up raw discrimination and gains a number on a
physical scale: a 3 Å error costing about 1 pK is a quantity that means
something, and 32.9 pK is not a binding energy.

### Splitting on the protein, not only the ligand

Every arm above used a Bemis-Murcko scaffold split, which controls ligand
novelty and nothing else. Protein overlap in PDBbind is the larger leak by a
factor of six (1,887 general-set complexes share a test pocket against 293
sharing a test scaffold), so the scaffold split constrains the smaller one and a
model can still meet a test protein it trained on holding a different ligand.

`--split-mode protein` groups pockets by single-linkage over residue Jaccard and
holds out whole groups. On the refined set it yields **1,724 groups over 3,699
complexes**, largest 169, and reaches train 2,959 / test 740 — the same sizes as
the scaffold split, so the comparison isolates the grouping. Whole groups land on
one side: trimming a group to hit the target fraction would reintroduce the leak
the split exists to prevent, so the fill takes shuffled groups that fit, tops up
with the smallest remaining, and reports what it achieved.

`--split-mode both` builds on that test set rather than on a combined grouping.
It takes the protein-disjoint test set, then drops the *training* complexes
sharing a test scaffold — 882 of 2,959 at seed 0. Clustering on the union of the
two relations instead does not work: A shares a pocket with B and B shares a
scaffold with C, so single linkage chains through both and one component absorbs
1,945 of 3,699 complexes. A component that large cannot fit a 20% test target, so
it lands entirely in training and the test set is drawn from the small leftover
groups, which is a biased sample rather than a strict one. The first
implementation did exactly that and reported *r* 0.486; that number measured the
bug and is not in the table below. `scripts/protein_split.py` had the right
construction all along, and the two now match.

**What the network scores.** Two seeds per arm, same architecture, same
twelve epochs, differences taken within a seed. The seed noise measured on this
setup is 0.024 in *r*, which is the bar a difference has to clear:

| split | Pearson *r* | MAE | training complexes |
|---|---|---|---|
| scaffold (as shipped) | 0.652 ± 0.003 | 1.137 ± 0.022 | 2,959 |
| protein groups only | 0.583 ± 0.014 | 1.242 ± 0.023 | 2,959 |
| both disjoint | 0.575 ± 0.014 | 1.287 ± 0.047 | 2,072 ± 7 |

Paired within seed, the protein split costs the network **−0.069 ± 0.017** and
the both-disjoint split **−0.077 ± 0.011**. Both clear the noise bar; with two
seeds the interval around them is wide, so read them as the size of an effect
rather than a precise one.

**A contrast reported here previously does not hold.** This section used to say
that the forest was untouched by a protein split (+0.004, *p* = 0.821) while the
network lost 0.069, and read that as the network leaning on protein identity in a
way the forest does not. That comparison was between two different clusterings:
the forest's arms came from `protein_split.py`, which capped the residue index and
so under-linked large families, while the network's came from
`build_fusion_demo.py`, which never capped. With both uncapped the forest also
moves on the protein-only arm — −0.046 at threshold 0.5, +0.034 at 0.7, neither
significant — so the clean asymmetry was partly an artefact of comparing unlike
groupings, and the mechanism it was used to argue for is not established by these
numbers.

What can still be said: the network's own protein-arm drop of −0.069 ± 0.017 is
paired within seed against its own scaffold arm, on one clustering, so it stands
on its own. The forest's leakage against its same-size control, −0.047 ± 0.018 at
both thresholds, likewise stands on its own. Both models lose accuracy when
proteins are held out. Whether the network loses *more* is not resolved by two
seeds against five on differently drawn test sets, and nothing here should be read
as settling it.

The forest stays ahead on every arm: 0.052 in *r* on the scaffold arm, 0.023 on
both-disjoint. Those are approximate — the two models were split by different code
on different seed counts, so the arms are not the same held-out sets. The
network's both-disjoint row also trains on about 2,072 complexes rather than
2,959, so part of its drop is the missing data; the forest's same-size control
attributes rather less than half of its own equivalent drop to that
(−0.106 total, −0.047 net of the control).

This is not only about one number. Leak-aware benchmarks report that method
rankings reverse between canonical and no-leak splits, the same prior helping
in-distribution and hurting out of it. Results above were measured on the
scaffold split and do not automatically transfer.

Reproduce the network arms with

```bash
python scripts/split_comparison.py --data-dir /path/to/pdbbind --seeds 0 1
```

It trains one arm per split per seed, skips any arm whose output is already on
disk, and prints the differences paired within each seed against the 0.024 seed
noise. Nothing in it carries a stored result: an arm that has not been run is
reported as not run.

## Scoring an uploaded pose

The affinity page takes a receptor and a docked ligand as PDBQT and scores them
client-side. This is possible because the shipped model is a forest: `docs/dock.js`
parses the files, rebuilds all 1,137 features and walks the trees, the same route
the similarity page uses. The graph network could not be served this way at all —
its topology is constructed inside the forward pass — which is part of why the
forest is what ships.

107 features come from coordinates alone. The six ligand descriptors and the 1024
fingerprint bits need bonding, which PDBQT does not record, so the ligand SMILES
is required. It used to be optional, with the six descriptors zeroed and the
result flagged as indicative; that was defensible when it meant 6 placeholder
columns out of 113, and is not when it means 1,030 out of 1,137. The page now
refuses rather than printing a number built mostly from zeros.

Both pages take the SMILES through the same `stripSalts` + `ligandFeatures`
helper in `dock.js`, so the parity script exercises the code the page runs. The
affinity page previously skipped salt stripping while Python always did it — a
latent disagreement on any multi-fragment SMILES that the fingerprint would have
turned from 6 wrong columns into 1,030.

**The JavaScript is checked against Python, not assumed to agree.**

```bash
python scripts/check_browser_features.py --data-dir /path/to/pdbbind
```

It writes PDBQT fixtures from real complexes, computes the features both ways and
compares. Current agreement is 7e-13, i.e. floating-point noise. The first run of
that check failed, which is the point of having it: the fixture writer had
mis-counted PDB columns, putting coordinates one column left of where the parser
reads them.

Two caveats are shown on the page. The model was trained on crystal structures,
so a docked pose is out of distribution to the extent the pose is wrong; and the
answer describes *this pose*, not how well the molecule binds in general.

## Updating RDKit

The WASM build is vendored rather than loaded from a CDN, so the page keeps
working if a CDN changes or is unreachable:

```bash
npm pack @rdkit/rdkit
tar xzf rdkit-rdkit-*.tgz
cp package/dist/RDKit_minimal.{js,wasm} docs/
```

**Re-run the parity check afterwards.** See below — an upgrade can change
featurisation silently.

## Forest export format

The demo needs a per-prediction uncertainty estimate, and the spread across trees
is one. ONNX Runtime Web returns only the ensemble mean and costs ~10 MB of
runtime to do it; walking the trees in JavaScript is about fifteen lines and
gives per-tree predictions for free.

Trees are flattened into five typed arrays with an offset table and
base64-encoded, so the browser decodes flat buffers instead of a JSON object
graph. Training fingerprints ship bit-packed at 128 bytes per molecule rather
than 8 KB, which is what makes shipping the whole training set practical.

## Feature parity between Python and JavaScript

The browser must build *exactly* the feature vector the Python model was trained
on. If it does not, the page serves confident, wrong numbers with nothing to
indicate anything is amiss.

Three details matter:

1. **Fingerprints need chirality.** RDKit.js spells the flag `useChirality`. It
   silently ignores `includeChirality` — the spelling the Python API uses — and
   returns different bits with no error. Chiral alanine scored a Jaccard of
   0.714 against Python before this was caught.
2. **Feature order** is `[MolWt, LogP, TPSA, NumHBD, NumHBA, NumRotBonds,
   ECFP4_0 … ECFP4_1023]`.
3. **Salts must be stripped to the largest fragment**, as `strip_salts` does in
   Python. Featurising `[Na+].[Cl-]` whole rather than its parent fragment changes
   the prediction — this one actually shipped briefly and was caught by comparing
   against Python on multi-fragment inputs.

`tests/test_demo_parity.py` guards the Python half and the shape of the shipped
bundle. The JavaScript half was verified by running this page in headless
Chromium and comparing against the Python model directly — predictions and
similarities agreed to **0.000000** across a spread of molecules including
chiral, ionic and organometallic inputs. Re-run that comparison after upgrading
RDKit.

## Known limits

The applicability-domain check is nearest-neighbour Tanimoto, and it has blind
spots. Long aliphatic chains saturate the fingerprint — a 30-carbon chain sets
the same bits as a 20-carbon one — so the gauge reports a close match it has not
earned. Rather than hide that, the page detects the case and contradicts its own
gauge, because a domain check that never admits its own failure modes is the
thing being argued against.

ESOL is small and skews drug-like. Inorganics, salts and polymers are outside
its scope by construction, which is why the gauge exists.

## Inverse design: pocket to pharmacophore

A generator is a much harder thing to evaluate than a predictor, so the target,
the metric and the baselines were built first, before any model.

**The target is a pharmacophore, not a molecule.** A ligand is reduced to its
typed interaction points — donor, acceptor, anion, cation, aromatic, hydrophobe —
which is a median of 20 points against 396 pocket atoms, with no bonds or
valences to keep legal. That makes a model small enough to train on four CPU
cores, and directly checkable: the true ligand's points are known for every
held-out complex.

**The pocket gives the location away.** PDBbind carves each pocket out as the
residues near its ligand, so the pocket file already says where the ligand is:
the pocket centroid sits a median **2.19 Å** from the ligand centroid, inside the
ligand's own radius of gyration 74% of the time, against 10.23 Å for a random
pocket atom. Any model conditioned on such a pocket is handed the hardest part,
so every baseline below is handed it too.

**The metric is type-aware, in two directions.** Recall rewards covering the true
points and is gamed by proposing many; precision rewards proposing only real ones
and is gamed by proposing one. A test carpets the pocket with a 1.5 Å grid of all
six types: recall goes to 1.00 and precision to 0.011, F1 0.023. If that ever
passes, the metric has stopped measuring anything.

**The baselines.** Three seeds, pockets of near-identical shape held out together
so no test pocket is scored against its own twin:

| baseline | F1 | recall | precision | chamfer (Å) |
|---|---|---|---|---|
| every point on the pocket centroid | 0.074 ± 0.011 | 0.052 | 0.198 | 3.16 |
| random points in the cavity | 0.258 ± 0.004 | 0.279 | 0.261 | 1.60 |
| **true count and types, random positions** | **0.322 ± 0.004** | 0.328 | 0.325 | 1.59 |
| nearest training pocket's points, copied | 0.239 ± 0.021 | 0.246 | 0.242 | 2.66 |

Three things follow. Stacking everything on the centroid fails, so the location
leak alone is not enough. **Scattering points at random in the cavity already
scores 0.258** — the pocket's open space is small, and 49% of real points are
hydrophobes, so guessing is not as bad as it sounds. And retrieval is *worse*
than random scatter: copying a similar pocket's points without structural
alignment is actively unhelpful.

So a model has to clear **0.258** to show it learned anything at all, and
**0.322** — the oracle that is told the composition and only has to place the
points — to show it learned geometry rather than counting.

Reproduce with `scripts/build_pharmacophore_data.py` then
`scripts/pharmacophore_baselines.py`.

### The diffusion model, as it stands

`scripts/train_pharmacophore_diffusion.py` trains a conditional denoising
diffusion model over the typed point set: 500 timesteps, a 4-layer denoiser with
a 2-layer pocket encoder at hidden 128, conditioned on 128 pocket atoms, sampled
in 50 steps. `models/pharmacophore/checkpoint.pt` holds **epoch 25 of 60** and
training is stopped.

Measured at that checkpoint, against the baselines above:

| | F1 | recall | precision | chamfer (Å) |
|---|---|---|---|---|
| random points in the cavity — the floor | 0.258 | 0.279 | 0.261 | 1.60 |
| true count and types, random positions — the oracle | 0.322 | 0.328 | 0.325 | 1.59 |
| diffusion, given the true count | 0.225 | 0.215 | 0.253 | 1.95 |
| diffusion, count predicted from the pocket | 0.233 | 0.284 | 0.222 | 2.15 |

The model is below the random-scatter floor on both F1 and chamfer, so on this
metric it has not yet learned to place points better than guessing inside the
cavity. Overfitting 8 complexes deliberately reaches F1 0.279, which is above
the model's held-out score but still under the floor, so the denoiser is not
expressing the target well even when memorising is permitted — the limit is the
model or the point representation rather than the amount of data.

Nothing from this model is exported to the website, and the de novo page is not
built. Reproduce the numbers above with `scripts/eval_pharmacophore.py`.
