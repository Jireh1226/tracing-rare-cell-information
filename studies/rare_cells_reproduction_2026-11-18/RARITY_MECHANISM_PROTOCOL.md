# Rarity loss weighting and shared gene directions

The completed Hao comparisons show that label supply and readout capacity
change the apparent loss of gamma-delta information. This extension asks what
the representation itself changes when that population becomes less frequent.
It is exploratory, following inspection of the earlier eight-donor results.
It does not revise the original cDC2 hypotheses or reuse their confirmation claim.

## Comparisons and predictions

Use the same four fitting/validation/test donor partitions, RNA preprocessing
and seed-0 gene lists. Gamma-delta cells are the manipulated population; MAIT
is a second, unmanipulated population whose outcomes are also reported.
For every fold and seeds 0, 1, 2, sample 10,000 AE-fitting cells without
replacement. This provides 500 target cells at 5% and 50 at 0.5%, while fitting
within the smallest eligible donor pool. A count-only check must confirm this
before any fit. Target draws are stratified by donor; other cells by donor and
annotated type. Low-share targets are a subset of high-share targets, and
high-share other cells are a subset of low-share other cells.

Fit three conditions: high (5%, uniform loss), low (0.5%, uniform loss), and
weighted (the exact low cells, target weight 10.473684 before normalizing all
weights to mean one). The last condition restores target total weight to 5%.
It changes the objective without adding target examples. A response to weighting
supports an objective contribution; failure to respond does not prove sample
count alone is responsible, because optimization and correlations also matter.

The primary representation is the tied ReLU AE at width 50, the existing
larger-cohort setting. The new experiment varies rarity, not width. Fit a tied
linear AE without decoder ReLU on all three conditions at seed 0 as an
architecture control. These 12 linear models are a sensitivity, not a
three-seed replication. Use weighted centered PCA as an optimization reference
for each seed-0 linear model, not as evidence that correlated pooling is absent.

We predict that lower target share reduces its marker allocation and that
restoring loss weight partly reverses this change. Report the mean feature
dimensionality and leverage of TRGV9, TRDV2 and TRDC, each gene separately,
and paired low-minus-high and weighted-minus-low differences. Their directions
need not agree: reduced dimensionality can reflect changes in norms or spectrum,
not necessarily increased angular sharing. MAIT's three published markers are
reported alongside, without selecting genes from these results.

## Training and hyperparameter selection

Lecture 2 motivates separating empirical optimization, validation selection
and generalization to excluded donors. Lecture 6 motivates recording learning
rates, optimization curves and finite-budget limitations. The original study's
late checkpoints require a larger declared cap here, rather than assuming its
selected weights were converged.

Initialize paired models with the same weights and minibatch order within
seed. Optimize mean gene MSE with per-cell weights, Adam and batches of 1,024.
Seed 0 tests initial rates 0.0003, 0.001 and 0.003 separately per condition and
architecture, with one adjacent rate if validation selects a boundary. The
other seeds reuse their condition's selected rate. Validation always averages
natural-prevalence donor MSE on the same two validation donors. Test data do
not choose rates, checkpoints, genes or classifiers.

Halve the rate after five training-loss plateau epochs, to a floor of 1e-5.
Check validation every ten epochs. Stop after at least 100 epochs and 60 epochs
without validation improvement. Cap at 400 epochs, extending to 800 if the
best checkpoint occurs in the final 40 epochs. Record cap hits, gradient norms,
all curves and grid boundaries. Preserve selected and final weights. Selecting
rates separately estimates the effect of a validation-selected training
procedure, not an intervention with the optimizer path held identical.

For each representation, train linear and 64-unit neural classifiers with all
fitting-donor labels, held identical across conditions and seeds. Some labeled
cells also fit the unsupervised representation; no validation or test donor
does. This avoids repeating the weak 500-label high-dimensional baseline.
Use the existing six-configuration validation searches and bounded extensions.
Readout preprocessing uses only these fitting cells. Reuse the existing full-
label input-expression scores only as a reference on identical folds and genes.

## Following information in the model

For a column w_j, compute D_j = ||w_j||^4 / ||W^T w_j||^2 and its row-space
leverage from an SVD. Zero columns receive zero. Save every gene, norms, rank,
singular values, marker cosines and training marker correlations. Check D
against direct Gram entries on a small synthetic matrix and verify that
leverages sum to rank. Outside the marker panels, report the association of
training variance loss with changes in D and leverage as descriptive, without
treating thousands of correlated genes as independent experimental replicates.

For each observed test cell, decompose a marker's decoder preactivation into
its own input contribution and contributions from other genes. With weights
and bias fixed, remove each component in turn and recalculate marker MSE.
Save actual per-cell predictions to permit independent arithmetic replay.
These are model-component interventions, not biologically plausible edited
cells. A harmful contribution has lower MSE when removed; a useful contribution
has higher MSE when removed. Neither sign alone distinguishes correlated
pooling from sparse-feature superposition. Report target and other cells
separately, and evaluate the same intervention on the linear-AE control.

Report held-out AP, log loss and marker MSE versus the common high-condition
training-mean predictor. A decline in geometry with useful marker predictions
and cell identification is consistent with retained, less distinct directions.
Poor reconstruction and identification support reduced accessibility under
the tested models, not an information-theoretic claim of erasure. Positive
readout results cannot alone establish superposition, as the PCA control has
already demonstrated.

## Uncertainty audit and completion

Average seed contrasts within each donor before paired donor bootstrapping
(5,000 resamples). Report per-donor and per-seed values; geometry has four
overlapping fitting folds, so its seed t-interval is conditional on this cohort
and is not independent-donor inference. Intervals crossing zero are unresolved;
no additional seeds are triggered merely by an inconvenient sign. A 0.02 AP
change remains the prior practical reference, not a newly chosen success bar.

Before fitting, test nested quotas, exact loss shares, paired initialization,
component algebra, D and leverage. Hash source and protocol. After fitting,
independently verify splits, counts, weight shares, selection minima, saved
model prediction replay, per-donor scores and summary arithmetic. Retain failed
attempts; never overwrite earlier experiment results. Stop this extension after
the specified comparisons, audit, figures and interpretation, regardless of sign.

## Sources used for the design

- Elhage et al., [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html): tied models, importance, dimensionality and correlated-feature alternatives.
- DeMeo and Berger, [SCA](https://pmc.ncbi.nlm.nih.gov/articles/PMC10464206/): the T-cell populations and marker panels; not a claim that these cells must fail supervised identification.
- [Group-aware validation](https://scikit-learn.org/stable/modules/cross_validation.html) and local course Lectures 2 and 6: separate fitting, selection and excluded-donor evaluation.
