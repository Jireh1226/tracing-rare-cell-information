# Analysis G: a certificate for superposition

Written 19 November 2026 before any computation for this analysis. Exploratory, on donors
that have been used before. It responds to two things: the request to answer the proposal's
superposition question, and the co-reviewer's point that my earlier criteria were signatures
of one control regime read through the model's own decoder.

## What is necessary, what is a signature

The anchor's definition has two necessary properties:

1. **Recoverability.** The features are represented: some decoder can recover them from the
   code. Nothing in the definition says the model's own tied decoder must be that decoder.
2. **More features than dimensions.** The recovered features cannot fit in the code's m
   dimensions without sharing directions.

Everything I used before is a signature of one regime, uniform independent superposition read
through the tied decoder: squared column norm near one, a large own-input benefit, recovery
after decoupling, harmful context. In correlated or mixed regimes, which the anchor allows, a
feature in superposition can have a small norm and helpful context. Those statistics can
support a call. They cannot refute superposition.

## The certificate

For a set of K features F (any functions of the cell, or measurements on it), standardized on
the evaluation cells, and a code z = Wx with m dimensions:

- R2_k is feature k's held-out R2 under a readout fitted on fitting donors.
- S = sum over k of R2_k is the number of feature dimensions recovered.
- **Linear ceiling.** Any affine readout from any m-dimensional code gives predictions of rank
  at most m + 1. By Eckart-Young, S cannot exceed L = the sum of the top m + 1 eigenvalues of
  the feature correlation matrix on the evaluation cells. This holds for every linear code and
  every linear readout, however they were obtained.
- **Excess.** E = S_nl - L, where S_nl uses a nonlinear readout (a small MLP).

**E > 0 certifies both necessary properties at once:** the code delivers more feature variance
than m + 1 linear dimensions can carry, so more features are recovered than fit without
sharing, and the recovery needs nonlinear filtering. This is the anchor's "compression beyond
what a linear model would do". The bound is exact and applies to any subset of features, so I
also report the largest excess over prefixes of features ordered by their validation R2.

**E <= 0 does not prove absence.** The recovered features may simply fit in m linear
dimensions (pooling suffices), or the readout may be too weak, or the ceiling, which is
computed on the evaluation cells themselves, may be too generous to the linear side. Its power
is measured on controls before the biological results are read.

## Controls (run first)

Tied ReLU models and exact PCA on synthetic features with known structure, K = 200, m = 50:
uniform superposition; unequal-strength superposition; correlated superposition (shared
activation within groups, independent magnitudes); a mixture of dense low-rank structure with
sparse features on top; pure low-rank pooling; dense independent features; neglect. For each I
report the excess with the model's own decoder and with the MLP readout, and the earlier
decoder-based statistics, so their sensitivity across regimes is visible. A second control
passes simulated programs through genes with count noise and recovers them with NMF, to test
the whole pipeline used on the Hao data.

## Biological applications

1. **cDC2, genes as features** (the proposal's own models; 2,000 genes, 5% dense, widths 8 and
   128): all 135 saved models with their own decoder; an MLP readout for seed 0.
2. **Hao, marker genes with trained readouts**: ridge and MLP readouts of each marker from the
   code, with and without the marker's own contribution to the code. No use of the tied decoder.
3. **Hao, genes as features**, width 50.
4. **Hao, gene programs as features**: NMF programs (K = 100 and 200) fitted on fitting donors
   from 4,000 variable genes; activations for held-out cells by non-negative projection.
5. **Hao, proteins as features**: the 228 surface proteins measured on the same cells, which
   the model never sees.

Codes: exact PCA, the study's selected ReLU and linear models, and the ReLU models trained
from PCA. Readouts are fitted on fitting donors, selected on validation donors and scored once
on test donors.

## Rules

- **Certified** for a feature set and code if the excess is at least 1 feature dimension in
  every fold.
- **Not certified** otherwise, reported with the control regimes in which the same procedure
  does and does not certify.
- **Rarity link.** For gamma-delta-enriched programs and gamma-delta proteins: held-out R2 at
  5%, 0.5% and reweighted, for exact PCA and for the ReLU model trained from PCA.
- Folds share training donors, so fold-level summaries are a sensitivity analysis and every
  fold's value is shown.

## Addendum H: Hao in the proposal's input regime

Added 19 November 2026 after the cDC2 certificate results and the first Hao fold were seen, and
before any computation for this part. Reason: cDC2 has an easy rare population in an input
regime where the certificate can fire (2,000 genes, 5% dense, widths 8 and 128); the Hao
extension has a hard rare population in a regime where it cannot (all genes, 8% dense with
about 1,700 active genes per cell, width 50). This run puts the hard population in the
proposal's regime.

- Input: 10,000 counts per cell and log1p, as in the proposal. 2,000 genes chosen on fitting
  donors by binned dispersion, with the six published markers forced in, as the proposal
  forced its marker panels.
- Samples: the study's own 10,000-cell samples for 5%, 0.5% and reweighted (seed-0 draws).
- Models: exact PCA, and the tied ReLU model with the original study's locked training settings
  (random start, Adam 1e-3, batch 512, 400 epochs, checkpoint with the lowest validation
  error). Widths 8 and 50. Three training seeds.
- Measures on test donors: the variance certificate with the model's own decoder; the
  trained-readout certificate over genes (seed 0); gamma-delta AP with the logistic readout;
  TRDC recovery by trained readouts with and without its own contribution.
- Rules: certified if the own-decoder variance excess is positive in all four folds, or the
  trained-readout excess is at least 1 in all four folds. Rarity link: AP of the ReLU code
  minus AP of the PCA code at each prevalence, shown per fold.
