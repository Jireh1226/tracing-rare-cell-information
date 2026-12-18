# Follow-up F: a weighted condition that cannot store individual cells

Written 19 November 2026 before any computation for this follow-up. It implements item 1 of
section 9 in `REVIEW.md`. Exploratory, on the same eight donors.

## Question

Every existing weighted fit has 50 up-weighted cells in a 50-dimensional code, and in the exact
linear optimum those cells take 37 of the 50 dimensions. Does restoring the rare cells' loss
share restore their accessibility through structure shared across cells, or only by storing
the fitted cells?

## Design

- Sample size 28,000 per fold with 140 gamma-delta cells (0.5%). REVIEW.md proposed 30,000 and
  150; the smallest fold has only 28,754 eligible non-target cells, so 28,000 is the largest
  round size every fold supports. This was fixed from cell counts alone.
- Cells come from the study's representation pool for each fold (`split_seed0`), drawn with
  the study's stratification: targets by donor, others by donor and annotated type. Seed 0.
- Conditions: low (uniform loss) and weighted (same cells, target loss share 5%, mean weight 1).
  A 5% reference at this size is not possible: one fold has 964 eligible target cells.
- Stage 1: exact weighted PCA at width 50, with and without output clipping. No training.
- Stage 2, only if stage 1 does not stop: the ReLU model started from that PCA solution, Adam at
  3e-4 for 400 epochs, as in analysis E.

## Measures

1. Dimensions taken by the 140 target cells (sum of their cell leverages; uniform would be 0.25).
2. Marker error and whole-cell error on the fitted target cells, on unseen target cells from
   the same fitting donors, and on validation and test donors.
3. Logistic-readout AP on test donors, same protocol as analysis D.

## Rules, fixed in REVIEW.md before this run

- **Shared structure** if the weighted cells take fewer than 5 of the 50 dimensions and the AP
  gain (weighted minus low) is positive in all four folds.
- **Exemplar storage** otherwise.
- **Stop after stage 1** if the weighted cells still take 5 or more dimensions.

Reading aid, not a rule: memorization shows as fitted-cell error far below unseen-cell error
for cells of the same type and donors (0.11 against 1.45 in the 50-cell design).
