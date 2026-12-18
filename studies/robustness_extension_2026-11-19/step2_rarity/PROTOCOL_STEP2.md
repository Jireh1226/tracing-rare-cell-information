# Step 2 protocol: separating population share, target count and loss weighting

Written 19 November 2026, about 20:55 CST (hash recorded in `PRE_RUN_HASHES.txt`). The cell audit and one timing check (fits only, nothing
held out was computed) were done first. No Step 2 model has been evaluated. Separately
labelled follow-up; the original H1/H2 decisions are unchanged. Exploratory: the eight Hao
donors have all served as test donors before, and folds share fitting donors.

## Question

Which of the Hao findings depend on the target's population share, on its absolute number
of training cells, or on how distinct the population is?

Terms used here, kept separate:

- **Population share** p = n_target / N in the encoder's training sample.
- **Target count** n_target, the number of distinct target cells in that sample.
- **Total count** N, which fixes the number of background cells N - n_target.
- **Loss share**, the target cells' share of the reconstruction loss. It equals p under a
  uniform loss and is 5% in the weighted conditions.
- **Gene-activation sparsity**, how often a gene is non-zero. It is a property of a gene, not
  of a population, and is not what "rare" means here.

0.5% and 5% are the two shares the study has used throughout. Neither is a general
definition of rare.

## What the audit showed (fitting-donor cells only; `AUDIT_CELLS.json`)

- The pool the encoders sample from has 29,980 to 42,279 cells per fold. It holds 964 to
  2,485 gamma-delta cells and 602 to 1,982 MAIT cells.
- Target support across fitting donors is uneven. Gamma-delta cells per donor range from 45
  to 1,019; in fold 2 one donor supplies 65% of them. MAIT cells range from 37 to 998.
- Marker detection in gamma-delta cells: TRDC 93%, TRGV9 12% to 27%, TRDV2 8% to 25%. In
  other T cells: TRDC 2% to 6%, the other two under 2%. TRDC is mostly a detected/undetected
  signal; TRGV9 and TRDV2 are sparse even inside the population.
- Distinctiveness, as squared distance between mean expression vectors (corrected for
  sampling noise): gamma-delta against all other T cells 746 to 1,047, against its nearest
  type (CD8 TEM) 182 to 296. MAIT against all other T cells 916 to 980, against its nearest
  type 479 to 603. The two populations are about equally far from the bulk; MAIT is two to
  three times farther from its nearest neighbour.
- A group that makes up a share p of the sample adds variance p(1-p) x distance along the
  direction of its mean difference. At 0.5% that is 3.7 to 5.2, below the 50th eigenvalue of
  the 28,000-cell sample (10.5 to 10.7). At 5% it is 35 to 50, above it. The crossover is at
  a share of 1.0% to 1.5%. This is an expectation for the linear code, recorded before the
  fits. It is not a decision threshold.
- Evaluation prevalence of gamma-delta cells in test donors is 4.1%, 1.5%, 7.6% and 6.7% by
  fold. AP is compared only within a fold, where the test set is the same for every condition.

## Conditions

Numbers were set from the cell counts above and from the conditions that already exist.

| Name | Target cells | Total cells | Share | Loss share | Source of the numbers |
|---|---:|---:|---:|---:|---|
| A | 140 | 28,000 | 0.5% | 0.5% | largest round size every fold supports (smallest pool has 28,754 non-target cells) |
| AW | 140 | 28,000 | 0.5% | 5% | A with the existing loss weighting |
| B | 140 | 2,800 | 5% | 5% | the same 140 target cells at 5% |
| C | 50 | 10,000 | 0.5% | 0.5% | the original study's rare condition |
| CW | 50 | 10,000 | 0.5% | 5% | C with the existing loss weighting |
| E | 500 | 10,000 | 5% | 5% | the original study's 5% condition |

Not included, decided now: 5% at 28,000 cells (needs 1,400 target cells; one fold has 964),
and 50 target cells at 5% (a 1,000-cell sample, where several donor-by-type groups would be
empty and the code width would be 5% of the cell count).

## What each contrast changes

| Contrast | Held fixed | What changes |
|---|---|---|
| B - A: share at fixed target count | the same 140 target cells, uniform loss | share 0.5% to 5%; background cells 27,860 to 2,660 |
| A - C: count at fixed share (0.5%) | share, uniform loss | target cells 50 to 140; total 10,000 to 28,000 |
| E - B: count at fixed share (5%) | share, uniform loss | target cells 140 to 500; total 2,800 to 10,000 |
| E - C: count and share together | total 10,000 | target cells 50 to 500 and share 0.5% to 5% (the original contrast) |
| AW - A, CW - C: loss weighting | every cell | target loss share 0.5% to 5% |
| B - AW: background at fixed loss share | the same 140 target cells, loss share 5% | background cells 27,860 to 2,660; per-cell weight 10.5 to 1 |

Because p = n_target / N, a fixed count at a new share is a new background size. B - A does
not isolate frequency. Fewer background cells also means a noisier estimate of the common
T-cell structure, so the 50th and 51st eigenvalues of each sample are recorded, and a
non-target population and non-target reconstruction error are tracked as controls.

B - AW is the check on that confound. Both give the same 140 cells 5% of the loss. If B - A
and AW - A agree and B - AW is small beside them, the share effect is reproduced by loss
share alone with the data held fixed. If B - AW is large, background size matters.

## Samples

- One nested family per fold and draw, from the study's representation pool:
  target cells 50 within 140 within 500; background cells 2,660 within 9,500 within 9,950
  within 27,860. Target cells are stratified by donor, background cells by donor and
  annotated type, with the existing sampler. Subsets keep the same proportions.
- Draw 0 of the 28,000-cell sample is the sample of the earlier 140-cell follow-up, so
  conditions A and AW of draw 0 re-run that experiment and should reproduce it.
- Donor splits, genes (all genes, log1p CPM), and non-target composition are unchanged.

## Models and training exposure

- Exact weighted PCA at width 50 (closed form; no training choices).
- The existing tied ReLU model started from that PCA solution: Adam 3e-4, batch 1,024, as in
  the 140-cell follow-up. No architecture or hyperparameter search.
- Changing N makes "same epochs" and "same updates" different. Primary: the same number of
  cell presentations, 11.2 million (400 epochs at 28,000 cells; 1,120 epochs at 10,000; 4,000
  at 2,800), which is 11,200 to 12,000 updates. Sensitivity, from the same run: the
  checkpoint at 400 epochs (1,200 to 4,000 updates). Both checkpoints are fixed here; neither
  is chosen by an outcome. At a 5% share the target cells receive ten times the
  presentations they receive at 0.5%. That is part of what share means, not a mismatch.
- Seeds: three draws per fold. The draw index sets the cell sample and the ReLU minibatch
  order (an encoder seed). PCA has no training randomness. The readouts below are
  deterministic, so there are no readout seeds.

## Outcomes, reported separately

On test donors, per donor and per fold, for PCA and for the ReLU model:

1. **Identification.** AP of the existing logistic readout for the target population (all
   fitting-donor labels, penalty chosen on validation donors).
2. **Measured marker expression.** Original-decoder marker MSE with offset and centred parts;
   ridge readout correlation, detection AUC and MSE, with the Step 1 protocol.
3. **Dependence on the markers' own inputs.** The ridge readout with the marker's own
   contribution removed (Step 1), and identification AP with the three markers' contributions
   removed from the code. The AP version was added after the Step 1 result and before any
   Step 2 fit. It separates "the identification gain passes through the markers' own inputs"
   from "it is carried by other genes".
4. **Controls.** AP for a non-target population (MAIT when gamma-delta is the target) and
   whole-cell error on 2,000 non-target test cells.
5. **Training-side description.** Marker column norms, the 50th and 51st eigenvalues, the
   dimensions taken by the target cells (sum of their leverages), between-group variance.

Readout label budget: all fitting-donor cells, as in the existing protocol. No label-budget
sensitivity is run.

## Reading the results

- Every contrast is paired within fold and draw. Reported: all 12 values, the mean over
  draws within each fold, the four fold means, per-donor values, and how many share a sign.
- Folds share fitting donors and draws share cells, so these are not 12 independent
  replicates. No interval or test is computed. Seed spread describes sampling and training
  variation on these donors, not new cohorts.
- No outcome is required to move with another. Identification, expression prediction and
  geometry are different outcomes and are not summarized into one.
- A contrast near zero is reported as such. No condition is added because of it.

## Second population (needs approval)

Distinctiveness cannot be tested with one population. The same six conditions with MAIT as
the target (markers SLC4A10, TRAV1-2, LTK; gamma-delta as the control population) give one
within-dataset comparison of two populations that are similarly far from the bulk and differ
in distance to their nearest neighbour. Two populations differ in more than that, so the
comparison can show whether the gamma-delta pattern is specific to gamma-delta cells; it
cannot attribute a difference to distinctiveness. Feasible in every fold (smallest pool has
602 MAIT cells and 27,998 non-MAIT cells). TRAV1-2 is detected in only 1% to 2% of MAIT
cells, so its per-donor measures will often be undefined.

## Run count and compute

| | Gamma-delta | With MAIT added |
|---|---:|---:|
| Exact PCA fits | 72 | 144 |
| ReLU fits | 72 | 144 |
| Representations evaluated (incl. 400-epoch checkpoints) | 192 | 384 |
| Logistic selections (3 per representation) | 576 | 1,152 |
| Ridge fits (6 per representation, 7 penalties each) | 1,152 | 2,304 |
| GPU time (measured: ReLU fit 35 s, PCA 1 to 60 s) | about 2.6 h | about 5.2 h |
| Wall time on both GPUs | about 1.3 h | about 2.6 h |

Stop conditions: a failed reproduction of the 140-cell follow-up in draw 0 (A and AW) stops
the grid for diagnosis. Nothing is added after outcomes are seen.
