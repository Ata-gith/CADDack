# Fragment growing: what the method is, and what it costs

A design note, not a result. Nothing here is implemented.

## The method already has a name

The pipeline of *find the hotspots, anchor a fragment in one, grow outward with a
minimisation after each addition, and link two anchors when a pocket offers two
good wells* is *structure-based de novo design by fragment growing*. Each step is
a named technique with thirty years of literature, and the proposal reinvents the
sequence almost exactly.

| Step | Established name | First described |
|---|---|---|
| Find charged or otherwise favourable sub-pockets | functional-group mapping, computational solvent mapping | GRID (Goodford, 1985); MCSS (Miranker & Karplus, 1991); FTMap (2009) |
| Place a small fragment in a well and minimise | multiple-copy simultaneous search | MCSS (Miranker & Karplus, 1991) |
| Add fragments outward, minimising at each step | fragment growing, anchor-and-grow, incremental construction | GROW (1991); LUDI (Böhm, 1992); SPROUT (Gillet, 1993); DOCK's de novo mode |
| Join two anchored fragments | fragment linking | CAVEAT (Bartlett, 1989); HOOK (Eisen, 1994); SAR by NMR (Shuker & Fesik, 1996) |

**MCSS is the closest single match to the first two steps.** It replicates copies
of a small functional group across the site and minimises all of them
simultaneously in the protein's field, discarding any copy whose interaction
energy stays above a cutoff. That is the proposal's "bind a fragment at the
hotspot, then minimise", as a method from 1991.

FTMap is the modern form of the mapping step. It docks a set of small organic
probes on a grid and takes **consensus sites** — places where clusters of
*different* probe types overlap — as hotspots, ranking them by how many probe
clusters they contain. That count tracks druggability, which gives a principled
answer to the proposal's open question of "a criterion for a well being
sufficiently good": *rank wells by how many chemically distinct probes favour
them, not by the depth of any one probe's energy.* FTFlex adds side-chain
flexibility; FTSite turns hotspots into whole binding-site predictions.

The reinforcement-learning layer is the genuinely modern part. The closest
published work:

- **FREED** (NeurIPS 2021) — fragment-based RL with an error-prioritised replay
  buffer. Notably, its PPO variant performed *worst* of the algorithms tested;
  the soft actor-critic variants did better.
- **FREED++** (2024) — a reproduction that found the original training tends to
  diverge, and simplified it.
- **AMG** (*Briefings in Bioinformatics*, 2025) — fragment-by-fragment 3D
  generation conditioned on the pocket, with a PPO interaction agent. This is the
  nearest thing to the proposal as stated.
- **3D-MCTS** (*Chem. Sci.*, 2023) — the same search, driven by Monte Carlo tree
  search rather than a policy gradient, with fragments recombined under
  retrosynthetic rules and real-time energy pruning.

Tree search deserves a serious look before RL. 3D-MCTS gets the same
sequential-decision structure without a policy to train, which matters when the
compute budget is four CPU cores.

## What the literature says goes wrong

These are the failure modes to design against, not incidental caveats.

**A docking score rewards size.** Affinity scores grow with heavy-atom count, so
any search that maximises a raw score grows molecules until they stop being
drugs. The standard correction is **ligand efficiency**, LE = ΔG / heavy atoms,
and for lipophilicity **LLE = pIC50 − logP**, where above about 5 is considered
developable. Growth must be scored per atom added, or it produces what the
fragment community calls *molecular obesity*. AutoGrow4's own PARP-1 result —
compounds with better predicted affinity than the approved inhibitors — reads as a
warning about the objective rather than a success.

**LE is only comparable between molecules of similar size**, so it cannot be used
directly to compare a 12-atom fragment with a 30-atom grown ligand; *fit quality*
exists to normalise that.

**The search space explodes.** Roughly ten-fold per heavy atom added. Pruning is
not an optimisation, it is the method.

**Fragment poses are the weak link.** Fragment docking is markedly less reliable
than drug-like docking because the energetics are too subtle for the scoring
function to resolve. One benchmark found ligand efficiency, not affinity, was
what separated well-docked from badly-docked compounds. Every anchor placement is
therefore a hypothesis, and a wrong anchor poisons everything grown from it.

**Linking is much harder than growing.** Reviews are consistent that the vast
majority of real fragment optimisation is growing, and that linking has succeeded
in only a few cases. Superadditivity — the linked compound beating the sum of its
parts, in one Factor XI case by about 2.3 orders of magnitude — depends on the
linker preserving *both* parents' binding modes while adding little entropic or
desolvation penalty. The proposal's "connect these fragments in the middle" is
the step most likely to fail, and should be the last thing built, not the second.

## The minimisation step, concretely

The proposal's requirement — cheap, whole box, pocket frozen, ligand free — is
exactly what **Fragmenstein** does, and it is open source. It stitches fragment
atoms into a merged conformer and energy-minimises in place under heavy
constraints, freezing protein atoms beyond a distance cutoff and minimising only
the ligand, via RDKit's `AddFixedPoint`. On the COVID Moonshot set it modelled 82%
of compounds under 2 Å RMSD, against 22% for pharmacophore-constrained docking.
That is a strong result for the placement half of the proposal and a reason to
build on it rather than from scratch.

Three options for the minimiser, in order of what this project can actually
afford:

1. **RDKit MMFF94s with fixed pocket atoms.** Fragmenstein's approach. One
   constrained run is reported at around 17 seconds, which is affordable for
   hundreds of steps but not for millions.
2. **`smina --minimize`.** Fast, and a fork specifically built for the
   minimise-rather-than-dock workflow. The catch is that it samples **torsions
   only** — the same limitation this repo already documents for re-docking, where
   starting from a re-embedded conformer cost 17 percentage points of top-1
   accuracy. For growing, where each addition changes bond geometry, torsion-only
   refinement is not a real minimisation.
3. **A machine-learned potential such as MACE-OFF.** Attractive and probably not
   affordable here. Published MACE-OFF timings are GPU-only; the nearest CPU
   figures are for a different model on 16 cores. There is also a specific trap:
   the standard MACE-OFF23 checkpoint was trained on dispersion-inclusive
   reference data, so adding D3 on top double-counts it. Benchmark before
   believing any timeline.

## What this project already has, and what the bar is

Much of the scaffolding exists:

- pocket extraction, 1,137 interaction features, and Vina terms in both Python and
  JavaScript, checked against each other to 7e-13
- a forest at *r* 0.718 that scores a complex in milliseconds
- an uploaded-pose scoring path that already refuses inputs it cannot feature
- protein-clustered splits, so a generator can be evaluated without leaking
- pharmacophore baselines with a measured floor

**The baselines in `docs/README.md` are the bar, and they are not generous.**
Scattering points at random in the cavity already reaches F1 0.258; an oracle
told the true composition reaches 0.322. The diffusion model sits at 0.225,
*below the random floor*. Any fragment-growing proposal has to clear 0.258 to
have shown anything at all.

Two cautions specific to this repo:

**The pocket file gives the location away.** PDBbind carves pockets around their
ligands, so the pocket centroid sits a median 2.19 Å from the ligand centroid.
Hotspot detection scored on PDBbind pockets will look better than it is.

**The forest is the obvious reward and it is out of distribution.** It was trained
on crystal poses. A grown pose is a prediction, and the repo already says so on
the upload panel. Using it as a growth reward optimises the model's errors as
readily as the chemistry.

## What a first version should do

Narrow, and evaluated against the existing floor:

1. Hotspot detection by probe mapping, scored by *consensus across probe types* in
   FTMap's sense, not by one probe's best energy. Validate against where the
   crystal ligand's interaction points actually sit, on a protein-clustered split.
2. Single-anchor growing only. No linking until growing beats the floor.
3. Reward on **ligand efficiency**, never raw predicted affinity.
4. Greedy or beam search first. Add MCTS before RL; add RL only if the search is
   the bottleneck, and if so prefer SAC over PPO, which is what FREED measured.
5. Minimise with RDKit MMFF and fixed pocket atoms, reusing Fragmenstein's
   pattern rather than reimplementing it.

The honest prior: this is a well-trodden method whose classical implementations
were mostly abandoned because the scoring functions could not rank what they
generated. Nothing in this repo's measurements suggests its own scoring is better
than those were — the affinity model reaches *r* 0.718 on crystal poses and the
best published strictly-no-leak Pearson is about 0.50. A fragment grower built on
it will generate plausible-looking molecules whose ranking is close to unverified.
That is a reason to build the evaluation first, as was done for the diffusion
model, and to treat the generator as the easy half.
