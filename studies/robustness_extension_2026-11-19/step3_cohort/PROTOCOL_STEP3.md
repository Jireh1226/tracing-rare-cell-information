# Step 3 protocol: independent-cohort replication of the decoder-versus-information result

Written 19 November 2026, about 21:30 CST, before the cohort's expression data was
downloaded and before any outcome from it exists. Hash and time are recorded in
`PRE_RUN_HASHES.txt`. Separately labelled follow-up; the original H1/H2 decisions are
unchanged. Cohort choice: [COHORT_SELECTION.md](COHORT_SELECTION.md).

## Claim being replicated

From the 140-cell follow-up and the decoder-completion experiment on Hao: **loss weighting
changes identification and the marker information a trained readout can access differently
from marker reconstruction by the model's original decoder.** In the tied ReLU model on Hao,
weighting raised identification AP (0.47 to 0.81), lowered the ridge readout's marker error
(10.59 to 6.01) and raised the original decoder's marker error (13.62 to 16.77).

Not being replicated: H1, H2, any statement about superposition, the rarity contrasts of
Step 2, or the level of any metric.

## Dataset and inclusion

- Human Immune Health Atlas (Gong et al., Nature 2025), CZ CELLxGENE collection
  `77f9d7e9-5675-49c3-abed-ce02f39eef1b`, CC BY 4.0. Two files: CD8 T cells (includes
  gamma-delta and MAIT; 3,141,679,623 bytes) and CD4 T cells (5,627,202,419 bytes). Raw
  integer counts.
- Cells: every cell in those two files (all are labelled T cells by the authors).
- Target: `AIFI_L2 == "gdT"`. Markers: TRGV9, TRDV2, TRDC. Background types: the other
  `AIFI_L2` labels.
- Donors: adults only (age group not "Children"), with at least 100 gamma-delta cells and at
  least 8,000 T cells. These rules use label counts only.
- Donor order: ascending SHA-256 of `"rare-cells-step3|" + donor_id`. The first 64 eligible
  donors are used.

## Donor-separated design

- **Eight blocks of eight donors that share no donor.** In order: block b takes donors 8b to
  8b+7; within a block the first four are fitting donors, the next two validation, the last
  two test. Each donor is used once, in one role. No rotation.
- This departs from development, where four folds rotated the same eight donors. Disjoint
  blocks are independent in donors, which the Hao folds were not.
- Feasibility is checked from counts before any fit: a block needs 140 target cells and
  27,860 other cells in its fitting donors. A block that fails is replaced by the next eight
  eligible donors in the order above.

## Preprocessing, objectives and models (as in development)

- log1p of counts per million, totals over all genes. Genes kept: detected in at least 3
  fitting-donor cells of the block.
- Encoder sample: 28,000 fitting-donor cells with 140 target cells (0.5%); targets drawn in
  proportion to donor, others in proportion to donor and type, with the existing sampler.
- Conditions: uniform loss, and the same cells with the target's loss share set to 5%.
- Exact weighted PCA at width 50. Tied ReLU model started from it: Adam 3e-4, batch 1,024,
  400 epochs, final weights. Mean squared error on log expression.
- **Width rule:** fixed at 50, the development value. No width selection on this cohort.
- **Tuning budget:** none for the encoders. Logistic readout: the existing penalty search.
  Ridge readout: the existing seven penalties. Both selected on validation donors.
- **Seeds:** three draws per block. The draw index sets the cell sample and the ReLU
  minibatch order (encoder seed). Readouts are deterministic; there are no readout seeds.
- **Label budgets:** the encoder uses labels only to draw the sample and set loss weights
  (140 target cells). Readouts use all fitting-donor cells and labels. This is a high-label
  diagnostic of accessible information, as in development.

Declared deviations from development: disjoint blocks instead of rotating folds; three draws
instead of one; no 500-cell classifier hold-out from the fitting pool; background strata use
this cohort's mid-level labels; ridge and logistic readouts only (no MLP); this cohort's gene
list.

## Primary contrast and metric

On test-donor gamma-delta cells, squared error averaged over the three markers, computed
within donor and averaged with equal weight per donor. For each block, averaged over draws,
in the ReLU model:

    D = [decoder error(weighted) - decoder error(uniform)]
      - [ridge error(weighted)   - ridge error(uniform)]

The decoder is the model's own tied decoder. The ridge readout is the joint three-marker fit
of the decoder-completion protocol. D > 0 means weighting helped the trained readout more
than it helped the original decoder. In development D was +7.7.

**Decision rule, fixed now**

- **Replicated:** D > 0 in at least 7 of 8 blocks and the mean of D is positive. (Exact
  one-sided sign test, p = 0.035 for 7 of 8.)
- **Contradicted:** D < 0 in at least 7 of 8 blocks.
- **Unresolved:** anything else.

## Supporting measures and how they are read

Reported for PCA and ReLU with all eight block values, their mean, a 95% t interval over
blocks and the count of blocks with each sign. No correction for multiple measures; they are
descriptive.

1. Identification: AP weighted minus uniform (development: positive in both models).
2. Ridge marker error, weighted minus uniform (development: negative in both).
3. Original-decoder marker error, weighted minus uniform (development: positive for ReLU,
   negative for PCA), with offset and centred parts.
4. D for PCA (development: -3.4, the decoder gained more than the readout).
5. Per marker: ridge within-population correlation and detection AUC; magnitude among
   detected cells reported separately.
6. Own-input removal (Step 1 protocol) on the weighted ReLU code, and identification AP
   with the three markers' contributions removed.
7. Decoder marker error on fitted target cells against test target cells.

Reading rules:

- The verdict refers to the primary contrast only. Each component direction is reported on
  its own. If D is positive because both errors fall and the readout's falls more, then
  "the decoder benefits less than a trained readout" is replicated and "weighting worsens
  the decoder" is not. A mixed result is reported as mixed.
- Not every measure is required to move as in development.
- Intervals are over eight donor-disjoint blocks. They condition on this cohort (one
  institute, healthy adults, 10x 3' v3), its annotation and this fixed pipeline. They are not
  uncertainty over other cohorts or technologies.
- AP is compared only within a block, where the test set is the same for both conditions.
  AP levels are not compared between Hao and this cohort.
- Detection and expression magnitude are separate outcomes. A trained readout has more
  supervised information than the autoencoder and a different objective.
- A replication shows that an empirical pattern reproduces. It does not identify its cause
  and says nothing about superposition.

## What outcomes may not influence

Checkpoints, preprocessing, markers, donors, blocks, widths, penalties' grids, the metric and
the rule above are fixed here. A crashed run is re-run with identical settings and logged.

## Run count and compute cap

- 48 exact PCA fits and 48 ReLU fits (8 blocks x 3 draws x 2 conditions); 96 representations
  evaluated, each with 3 logistic selections and 7 ridge fits.
- Download 8.8 GB to Jarvis. Prepared matrices about 10 GB. Both stay on Jarvis.
- Estimated 2.6 GPU-hours (about 1.3 hours on both GPUs) plus about 30 minutes of CPU
  preparation. Cap: 4 GPU-hours. If the cap is reached, blocks completed in order are
  reported and the verdict is "unresolved" unless the rule can still be evaluated on eight.

## Failure and stopping conditions

- Downloaded file size or checksum differs from the repository record, or the archive fails
  integrity checks: stop.
- Donor, label or count fields missing; counts not integers; a marker absent or duplicated:
  stop.
- Fewer than 40 eligible donors: the cohort is reported as insufficient. Moving to the
  second-ranked cohort needs approval.
- Duplicate cells: any cell in the blocks whose raw count vector over the genes shared with
  Hao (matched by Ensembl ID) is identical to a Hao T cell's: stop. Barcodes are not used
  for this check, because unrelated 10x libraries reuse the same barcode list.
- Exact PCA residual above 1e-8: stop.
- One run of the grid. Nothing is added after outcomes are seen.
