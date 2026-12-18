# Following tagged cells through the embedding

The user requested cell-level evidence in addition to classification and gene
geometry. This saved-model analysis adds no representation training and does
not change the running rarity protocol. It is specified before examining its
neighbourhood outcomes, after the previous classification results.

## Why these representations

The tied ReLU AE has the same interpretable encoder/decoder structure as
Elhage et al.: each gene contributes x_j w_j to the embedding, and the decoder
combines gene directions before its ReLU. The matched linear AE changes that
decoder nonlinearity while retaining the parameterization and training procedure.
PCA supplies an optimized linear subspace reference. These comparisons distinguish
architecture, optimization and correlated linear pooling; no one comparison
alone diagnoses biological superposition.

Widths 20 and 50 in this reproduction extension match the small/larger SCA
settings and are controlled comparisons, not an assertion of optimal AE width.
The controlled rarity fits hold width 50 fixed. Compare the existing natural-
prevalence PCA20/PCA50 and AE20/AE50 geometries as a width sensitivity. This is
different from the original cDC2 validation-based width-selection protocol;
the earlier experiment and its decisions remain preserved.

## Cell identities and neighbourhoods

Keep every held-out MAIT and gamma-delta cell's barcode, donor and author label.
For each fold, select a fixed reference of at most 200 cells per annotated
T-cell subtype from fitting donors, proportionally by donor, seed 20261118.
This label-balanced reference is a diagnostic view, not natural population
prevalence or a trained classifier. Save its actual subtype counts. No test
cell enters the reference. Reuse its identities in every representation.

Compute Euclidean neighbours in the original embedding coordinates. Report the
fraction of the closest 15 and 50 reference cells with the query's annotation,
the other cell types represented among those neighbours, and the margin between
distance to its own reference-type centroid and the nearest other-type centroid.
Distances and comparisons across rarity conditions use the same query cells.
Each method has its own metric scale, so compare neighbourhoods and normalized
centroid margins rather than interpreting raw distance magnitudes across models.

Run expression as an input reference, the four existing natural-prevalence
representations at seed 0, and all new ReLU rarity fits. Add the seed-0 linear
and PCA rarity controls. The multi-seed comparisons concern the ReLU models;
the other representations are labeled sensitivities. Report paired donor results
after averaging seeds within donors. This reuses the exploratory cohort.

## Relating cell positions to genes and coordinates

For each target cell, subtract its three fixed marker contributions from z
and recalculate neighbours against the unchanged reference. As a control,
subtract three other genes matched once per fold using training-only log mean,
log variance and detection fraction, excluding all six markers. In expression
space these operations set the corresponding coordinates to zero. The
counterfactual is an algebraic model-input intervention, not a claim that such
edited cells are biologically viable. Report per-cell changes and both controls.

Also save reference-type mean component values after centering on the reference
mean, and the cosine similarities among those type centroids. A linear encoder
does not have sparse on/off neuron activations. Shared component use is therefore
descriptive. Verify that rotating the whole embedding by an orthogonal matrix
preserves distances and centroid similarities while changing coordinate profiles.
Gene-direction diagnostics and decoder interventions provide the complementary
feature-level evidence; a cell label is not itself an input feature.

## Verification and interpretation

Check exact barcode pairing, excluded donors, reference counts, neighbour
indices, distance arithmetic and sample neighbourhoods using an independent
implementation. Preserve all comparisons, including cases where minority
neighbourhoods are already clear. If rarity moves the same cells towards other
types and weighting reverses this, the learned representation responds to the
loss intervention. If neighbourhoods remain stable despite changed gene scores,
the geometry change did not destroy these local distinctions. Neither outcome
by itself identifies superposition rather than correlated pooling.

Sources: [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
for the interpretable model; [SCA](https://pmc.ncbi.nlm.nih.gov/articles/PMC10464206/)
for biological comparisons and settings. The cell-tracking diagnostics above
are our explicit analysis choices, not methods attributed to either paper.
