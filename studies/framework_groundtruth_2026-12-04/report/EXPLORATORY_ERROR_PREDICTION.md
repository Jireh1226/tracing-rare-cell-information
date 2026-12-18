# Exploratory: does separation in the code give the identification error?

5 December 2026. **Exploratory.** This analysis was added after every verdict of `SPEC.md`
was known, and it decides no claim. It uses the stored result files only: no model was
fitted and no held-out cell was read again. Script: `checks/explore_error_prediction.py`.
Output: `logs/explore_error_prediction.log`, the source of every number below.

## Why it was done

The instructor asked for a probabilistic framework relating population frequency,
compression and rare-cell error. The tested parts of our framework predict when a weighted
population is memorised and how decoder and readout error separate. Neither gives the
probability that a rare cell is identified wrongly. This analysis tests the simplest link
that would.

## The link, with no free parameter

Suppose target cells and other cells are Gaussian in the code with a common covariance, and
their Mahalanobis separation is D. A linear readout at 50% recall then has a false-positive
rate of Φ(−D). Part A of the framework turns that rate into precision at a prevalence q:

    precision = 0.5 q / (0.5 q + (1 − q) · Φ(−D))

Frequency enters through q, compression through D (which depends on the code and its
dimension), and the error is 1 − precision.

Three quantities are compared for each unit, condition, dimension and model:

- **D of fitted cells**, known from the training sample alone.
- **D of held-out cells**: validation donors in blood, unseen cells of the fitted batches
  in marrow (the only held-out separation stored there), test sections in the kidney data.
- **Implied D**: the separation that the measured false-positive rate corresponds to under
  the Gaussian link, −Φ⁻¹(false-positive rate at 50% recall), averaged over test donors.

Three expectations were written in the script before it was run on all records (one
record had been looked at): (a) held-out D and implied D agree within about 0.3 at natural
frequency; (b) for weighted fits in the unsafe band, fitted D exceeds implied D by more
than at natural frequency; (c) across the conditions of one unit, held-out D and implied D
are ordered alike.

## What came out

**(a) Not met. The Gaussian link overstates precision.** For the conditions without loss
weights, with PCA, held-out D exceeds implied D by 0.94 (Vδ2⁺), 1.37 (MAIT), 2.34 (marrow) and 0.88 (kidney
sections) on average. The two agree within 0.3 in 3%, 14%, 17% and 25% of the records.

| Data, PCA, population at 0.5% of the fitted sample, no weights | d | Held-out D | Implied D | Precision at 0.5% prevalence: predicted | Measured |
|---|---|---|---|---|---|
| Blood, Vδ2⁺ | 5 | 2.04 | 1.31 | 0.149 | 0.032 |
| | 50 | 3.26 | 2.33 | 0.783 | 0.231 |
| | 200 | 3.48 | 2.38 | 0.882 | 0.258 |
| Blood, MAIT | 5 | 2.17 | 1.94 | 0.220 | 0.113 |
| | 50 | 4.57 | 2.99 | 0.995 | 0.626 |
| Marrow, cDC2 | 5 | 1.75 | 1.87 | 0.100 | 0.121 |
| | 10 | 2.43 | 2.16 | 0.297 | 0.169 |
| | 50 | 7.46 | 3.14 | 1.000 | 0.707 |
| Kidney sections | 5 | 1.72 | 1.39 | 0.106 | 0.054 |
| | 50 | 3.79 | 2.09 | 0.923 | 0.143 |

The link is closest where the separation is small (d = 5 and 10). As the code dimension
rises, the Mahalanobis separation keeps growing and the implied separation stops near 2
to 3. False positives at 50% recall are therefore more frequent than Gaussian tails allow.

**(b) Met.** For weighted fits in the unsafe band, fitted D exceeds implied D by 5.08
(Vδ2⁺), 4.54 (MAIT), 7.70 (marrow) and 4.44 (kidney sections) with PCA, against 0.98, 1.35,
2.36 and 0.82 for the unweighted conditions. The separation of the fitted cells stops
describing held-out error when the index calls the fit unsafe, which is what Part C says.

**(c) Mostly met.** The rank correlation between held-out D and implied D across the
conditions of a unit has a mean of 0.92 (Vδ2⁺), 0.72 (MAIT), 0.79 (marrow) and 0.93 (kidney
sections) with PCA, and 0.79, 0.72, 0.79 and 0.77 with the ReLU model. The lowest single
unit is 0.25 with PCA (MAIT) and −0.14 with ReLU (kidney sections).

## What this means for the framework

- Frequency at evaluation is handled exactly by Part A, given the false-positive rate.
- Separation in the code orders conditions by their identification error. It does not give
  the level of that error through the Gaussian link: predicted precision at a prevalence
  of 0.5% was 0.697 against a measured 0.264 for Vδ2⁺ (PCA, unweighted conditions).
- We therefore do not offer a formula for the probability of identification error as a
  function of frequency and dimension. No constant was fitted to make the link agree,
  because that would be choosing a model after seeing the outcome.

## Limits

- Exploratory and after the fact. One record had been seen before the expectations were
  written.
- In blood and marrow the held-out separation and the false-positive rate come from
  different held-out cells (validation donors or unseen cells against test donors). In the
  kidney data both come from the same test sections, and the gap is there as well (0.88).
- Donors with a false-positive rate of zero have no finite implied separation and are left
  out of its mean: 55 of 1,344 donor values for Vδ2⁺, 1 of 1,344 for MAIT, 57 of 576 for
  marrow and none for the kidney sections. The measured precision includes them.
- The readout is logistic, and the link assumes a linear readout of Gaussian classes. Why
  the false positives exceed the Gaussian tail was not examined.
