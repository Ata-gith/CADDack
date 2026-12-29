# The hotspot scorer, end to end

Where the first fragment of a de novo ligand should go, given a protein and no
ligand. Every number quoted here is measured; `docs/README.md` has the
evaluation and the arms that failed.

## 1. The probe energy

Everything rests on one quantity: how favourable it is to put an atom at a point
in space. That is AutoDock Vina's intermolecular score, reused unchanged from
`caddack.docking.scoring`, and it is the only scorer in this project measured to
rank clash-free poses.

For a probe atom *p* and a receptor atom *j*, work in the **surface distance**

$$d_{pj} = r_{pj} - (R_p + R_j)$$

where $r_{pj}$ is the centre separation and $R$ are van der Waals radii, so
$d=0$ means the two are just touching and $d<0$ means they overlap. Summing over
receptor atoms within 8 Å:

| term | form | meaning |
|---|---|---|
| gauss₁ | $\sum e^{-(d/0.5)^2}$ | contact, sharply peaked at touching |
| gauss₂ | $\sum e^{-((d-3)/2)^2}$ | a broader shell about 3 Å out |
| repulsion | $\sum d^2 \;[d<0]$ | overlap, quadratic, one-sided |
| hydrophobic | $\sum \mathrm{clip}(1.5-d,\,0,\,1)$ | only for hydrophobic–hydrophobic pairs |
| H-bond | $\sum \mathrm{clip}(-d/0.7,\,0,\,1)$ | only for N/O–N/O pairs |

$$E(\mathbf{x}) = \textstyle\sum_t w_t \, T_t(\mathbf{x}), \qquad
w = (-0.0356,\; -0.00516,\; +0.840,\; -0.0351,\; -0.587)$$

Only repulsion has a positive weight, so it is the only term that can make a
position bad. Element gating matters: a carbon within a bond length (1.95 Å) of
a receptor N or O stops counting as hydrophobic, which cost about
0.09 kcal/mol per affected contact when a first implementation typed the probe
in isolation instead of within the system.

## 2. Molecular probes, by field lookup

A single atom fits anywhere, so the probe is a rigid molecule — benzene by
default, six carbons on a 1.39 Å ring. Its energy at centre $\mathbf{c}$ under
rotation $R$ is the sum over its atoms:

$$E_{\text{probe}}(\mathbf{c}) = \min_{R \in \mathcal{R}} \;
\sum_{i} E_{z_i}\!\left(\mathbf{c} + R\,\mathbf{o}_i\right)$$

over $|\mathcal{R}| = 12$ fixed random rotations. Evaluating that directly would
cost one Vina sum per (point, orientation, atom). Instead $E_z$ is precomputed
once per element on a regular lattice — GRID's construction — and each term
above becomes an array lookup. The lattice deliberately covers positions
*inside* the protein, because that is the mechanism that rejects a bulky probe
from a crevice: every orientation puts an atom in a clash, repulsion dominates,
and the minimum stays high.

## 3. The site score

Three z-scored components, each normalised within the structure so proteins of
different size compare:

$$S(\mathbf{x}) = z\big(B_{12}(\mathbf{x})\big) + z\big(\Omega(\mathbf{x})\big)
+ z\big(-D_8(\mathbf{x})\big)$$

- **$B_{12}$ — burial.** Receptor heavy atoms within 12 Å.
- **$\Omega$ — enclosure.** Fraction of 14 rays (6 axes, 8 diagonals), marched
  to 20 Å, that strike the protein. LIGSITE's protein-solvent-protein idea.
  Burial alone cannot separate a binding site from the protein core because both
  are surrounded; direction can, since a core point has every ray blocked.
- **$D_8$ — integrated probe affinity.** $\sum_{\|y-x\|\le 8} E_{\text{probe}}(y)$.

The integration is load-bearing. Substituting the *point* energy drops the
combination from AUC 0.907 to 0.872, below geometry alone. A favourable point is
a crevice; a neighbourhood of favourable points is a pocket.

## 4. Candidates

Keep the top 3% of points by $S$, single-link them at 1.1 × the grid spacing,
and order the clusters by size. Each cluster is reduced to one point by a
score-weighted centroid, $\sum_i w_i \mathbf{x}_i / \sum_i w_i$ with
$w_i = S_i - \min_j S_j$.

That weighting only pays at a fine grid. On 80 proteins it is worth 0.063 on
top-3 at 1.5 Å spacing and nothing at all at 2.0 Å, where every difference from
a plain centroid is one protein — a weighted mean needs enough points per
cluster for the weights to resolve anything.

Three alternatives were measured and are worse. Ranking by *mean* score collapses
to top-3 0.050, because a cluster's mean is maximised by a cluster of one.
Taking the best-scoring member as the centre instead of the centroid costs 0.125
on top-3. A finer grid is worse, not better. Volume is not a tie-breaker in this
detector; it is most of the signal.

## 5. A worked example: 1n4h

Measured p*K* 6.55, ligand of 22 heavy atoms. The detector never sees it.

```
receptor 1n4h_protein.pdb      1,976 heavy atoms, waters dropped
bounding box                   41 x 53 x 57 A

STAGE 1  lattice @2.0 A                      20,677 points
         keep >=2.8 A clearance, >=10 atoms within 8 A -> 3,756 survive

STAGE 2  components, over those 3,756 points
           burial B12            min   20.00   median   95.00   max  368.00
           enclosure Omega       min    0.07   median    0.43   max    1.00
           benzene D8 (kcal)     min  -48.11   median   -2.40   max  123.72
           site score S          min   -4.08   median   -0.19   max    7.62

STAGE 3  keep best 3%                           112 points
STAGE 4  single-linkage @2.2 A                   43 clusters

STAGE 5  rank by size
           rank  points  sum score      dist to true ligand
              1      32      185.3       0.55 A   <- hit
              2      13       57.6      11.19 A
              3       6       25.8      14.56 A
              4       4       18.0       9.87 A
              5       4       18.1      11.74 A

         baseline, protein centroid              6.07 A
```

The shape of the answer is typical: one cluster far larger than the rest, and
when the detector is right that cluster is the binding site. The failure mode is
not a near miss but a confident hit on the wrong pocket — rank 2 here is 11 Å
away, not 5 — which is why the detector is scored at top-k and why a growing
pipeline should start a fragment in each of the top few.

Benzene's $D_8$ spans −48 to +124 kcal/mol across this pocket. The positive end
is not a binding energy; it is a ring that cannot be placed without overlapping
the protein in any of its twelve orientations. That saturation is the signal.

## 6. Running it on your own PDB

```bash
python scripts/find_sites.py receptor.pdb --out sites.pdb --top 5
```

`sites.pdb` holds one dummy atom per candidate, B-factor carrying the score, so
it loads straight into PyMOL or Chimera next to the structure.

What happens between the file and the answer:

1. **Read heavy atoms.** Waters are dropped — a probe may legitimately sit where
   one did. HETATM records are skipped unless `--keep-hetatm`, because a
   structure solved with its ligand still contains it, and leaving it in has the
   detector find the hole the ligand is already sitting in.
2. **Lay the lattice.** A regular grid at `--spacing` (2.0 Å) over the bounding
   box plus a margin.
3. **Carve the cavity.** Keep points at least 2.8 Å from every atom, so a probe
   atom fits, and with at least 10 atoms within 8 Å, so the point is not out in
   solvent. For a 1,976-atom protein that is 20,677 lattice points down to 3,756.
4. **Score, keep, cluster, rank** — sections 3 and 4 above.

The whole thing is geometry plus a reused scoring function; nothing is trained,
so there is no model to load and no data to supply beyond the structure itself.

## 7. Where it stands

On 80 whole proteins: **top-1 0.500, top-3 0.725, top-5 0.800, top-10 0.875**,
against about 0.90 at top-3 for dedicated pocket finders. Reproduce with

```bash
python scripts/hotspot_map.py --data-dir /path/to/pdbbind
```
