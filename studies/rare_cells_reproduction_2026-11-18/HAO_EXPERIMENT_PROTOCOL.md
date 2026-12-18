# Testing whether compression hides the published T cell distinctions

The Smart-seq3 reproduction showed worse cluster recovery with PCA than SCA.
Clustering alone cannot tell us whether a representation discarded the signal.
We now test whether classifiers can identify MAIT and gamma-delta cells from
expression and compressed representations on donors excluded from fitting.
This is an exploratory extension, not a replacement test of the original cDC2
hypotheses. Its settings are chosen before inspecting prediction results.

## Data and comparisons

Use the raw RNA counts for GEO GSM5008737, joined by exact cell identifiers to
Hao's published annotations. All 161,764 identifiers match. Restrict to the
73,259 cells annotated CD4 T, CD8 T or other T. The two targets, MAIT and gdT,
were chosen because they are the published SCA examples, not because of their
performance here. Labels come from the published multimodal reference and are
not an independent experimental assay of biological truth.

For each target, compare logistic and one-hidden-layer neural classifiers on
log-normalized gene expression, 20-dimensional PCA, and 50-dimensional PCA.
These widths match the small reproduction and the larger-cohort SCA setting,
respectively. They are controlled representation conditions, not widths chosen
from test accuracy. The first pass establishes whether a supervised readout can
recover distinctions that an unsupervised clustering procedure missed. The
tied-ReLU AE is the next representation to inspect, using the same partitions
and classifier protocol. New acquisition or routing models are out of scope.

## Fitting and validation

Four outer folds hold out donor pairs P1/P2, P3/P4, P5/P6 and P7/P8. The next
pair in this cyclic order supplies validation data; the other four donors
supply fitting data. Every donor is tested once. This is grouped outer
cross-validation with a separate validation pair, not a claim of an exhaustive
nested inner search. Neither preprocessing nor model selection uses test donors.

For each of three seeds (0, 1, 2), reserve 500 classifier-training cells from
the fitting donors: 100 MAIT, 100 gdT and 300 other T cells, sampled proportionally
within donors. Remove them before selecting genes and fitting representations.
Use all remaining fitting cells for the representation. Keep the same reserved
labels across representations. This preserves the previous study's limited-label
readout design; validation uses the existing annotations on its two donors and
is additional labeled information, not part of the 500-label fitting budget.
For each binary classifier, weight its positive and negative training losses
by population frequency divided by their frequency in the reserved sample,
using population frequencies from fitting donors only. This corrects the
deliberate target oversampling when fitting probabilities; normalize weights
to mean one. Apply the same weights to both classifier families.

Normalize each cell by its total raw RNA count, multiply by one million, then
take log1p. Retain genes detected in at least three representation-training
cells. Do not add marker genes using target labels. PCA centers using fitting
cells only. Standardize each readout's features using its classifier-training
cells only; drop features with zero training variance. Record genes and every
selected cell identifier. No whole-reference SCT values enter the fits.

Fit regularized logistic regression with L-BFGS, C in
{0.001, 0.01, 0.1, 1, 10, 100}, tolerance 1e-7 and initially 2,000 iterations.
Fit the neural readout with 64 ReLU hidden units and binary cross entropy,
Adam learning rates {0.0003, 0.001, 0.003} crossed with weight decay {0, 0.001}.
Use full batches of the 500 fitting cells, at most 400 epochs, and validation
log loss to choose the checkpoint, with patience 40 after at least 60 epochs.
Both readout families receive six hyperparameter configurations per target.
Choose each configuration by mean validation-donor log loss, using smaller C
or stronger weight decay to break exact ties. AP is the evaluation endpoint,
while log loss provides a proper probabilistic model-selection criterion.

Before any test predictions, inspect convergence and grid boundaries. A logistic
convergence warning triggers a 10,000-iteration retry; continued failure is
reported and excluded from selection. If a selected C is at a grid boundary,
extend that boundary by one decade, at most twice. For a neural learning-rate
boundary, try one adjacent rate (divide/multiply by three); weight-decay 0 is
already a meaningful boundary. Save every attempt. These validation-only
extensions are diagnostic and may produce unequal final trial counts, which
must be reported. If an optimum remains on an expanded boundary, flag it
rather than claiming that the parameter has been optimized globally.

## Evidence and decision rules

Save per-cell probabilities and compute AP and log loss separately for each
test donor and target. Average donors equally, then seeds. Compare methods on
the same test cells. Report paired donor-bootstrap intervals after averaging
seeds within donors; eight donors limit biological precision. Seeds quantify
sampling and fitting variability, not extra independent donors.

A PCA-minus-expression AP difference below -0.02 with a paired interval below
zero indicates a material accessibility loss for that tested classifier. A
smaller gap, or an interval crossing zero, does not establish equivalence.
If a neural readout closes a linear readout's gap, the signal remains accessible
to that tested nonlinear readout. Even two failed classifiers cannot prove
information has been erased. Report both targets and widths without selecting
the most favorable result.

This pass does not estimate superposition. A relevant AE deficit motivates
tracking gene directions, reconstruction and cross-term interventions in that
same model. If compression remains readily readable, the defensible finding is
a clustering-versus-readout distinction, not a newly manufactured rare-cell loss.

## Connection to the lectures

Lecture 2 distinguishes empirical fitting loss from expected prediction risk
and uses validation to choose regularization and model complexity. Here training
fits the weights, validation selects hyperparameters, and excluded donors estimate
generalization. Lecture 6 explains the interaction between learning rate,
convergence and optimization noise; learning curves, convergence flags and
learning-rate checks therefore accompany the scores. The proposal guideline
requires matched comparisons, repeated seeds, held-out groups and diagnostic
controls. No hyperparameter is selected using an outer test result.

Sources: course Lecture 2 and Lecture 6 PDFs in the local Lectures folder;
[SCA Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10464206/);
[cross-validation and group splits](https://scikit-learn.org/stable/modules/cross_validation.html).
