# Analysis specification before biological hypothesis fits

14 November 2026. H1/H2 models, marker geometry and test predictions have not
been evaluated. Numerical development and validation-only width selection are
separate. The proposal's remaining numerical interpretation choices are made
explicit here so that results cannot choose their own success criteria.

## Contrasts and aggregation

Primary width: for each seed, average A(low)-A(high) equally over the three
folds. H2 uses A(weighted)-A(low) on the same cells. Form a two-sided 95%
Student-t interval over the five paired seed summaries, df=4. The predicted
sign must occupy the whole interval for directional support. The whole
opposite sign contradicts that component; an interval touching zero is
unresolved. The sensitivity width is reported separately. These intervals
describe algorithm/sampling variation conditional on eight donors and the
selected widths, not population-wide biological confidence.

Marker errors and identification AP are averaged equally over test donors,
not over cells or folds. Preserve each donor and each gene result. An additional
seed-level average does not turn donor-overlapping folds into replications.

## Retention, with explicit scale references

At both 5% and 0.5%, measure target-marker MSE on held-out cDC2 cells against
the same fold's training-reference mean-expression predictor. Define retained
expression score as `1 - marker_MSE / mean_predictor_marker_MSE`. Report
Pre-cDC and all-cell errors too, but they do not replace target-cell retention.

Fit the MLP on the fixed 500 training labels (cDC2 vs all others), then score
held-out cDC2 vs Pre-cDC. Its retention contrast is AP minus a matched
shuffled-label AP reference. For each donor use 100 deterministic permutations
of that donor's test labels, preserving its target count. Use the same
permutations across models/conditions and average the null AP. This is a
reference for ranking information, not a training-data leakage test or a
donor-population permutation p-value. Report prevalence and the linear probe.

Minimum measurable retention is a seed interval wholly above zero for both
expression score and AP-minus-shuffle at each frequency. This addresses
whether detectable information survives. It does not establish that the
amount is biologically useful. Report the margins from 5% relative marker-MSE
improvement and 0.02 AP improvement as separate practical-size sensitivities,
not as established biological utility cutoffs. No result may be described as
practically useful solely because it passes the zero-reference criterion.

Thus H1 receives joint statistical support only if its geometry contrast and
all four retention contrasts have the predicted signs. A failed component
cannot be rescued by another readout. Report partial or unresolved evidence
explicitly. H2 concerns allocation geometry, with no required classifier gain.

## Geometry and contribution checks

Compute D in float64. An exactly zero column has D=0. Treat a norm below
1e-6 times the median nonzero gene norm as numerically negligible, report
its value, and do not label it a stable retained direction. Show norm ratios
and off-diagonal contribution power continuously; avoid post-hoc bins labelled
dedicated/shared/dropped.

Remove off-diagonal decoder terms from (i) target markers, (ii) Pre-cDC
markers and (iii) remaining genes, retaining inputs, diagonal terms, bias and
weights. Also replace removed terms with their training-reference mean.
Positive ablated-minus-intact MSE means the removed terms helped. Show signed
effects and intervals scaled by the mean-predictor marker error. Effects whose
intervals cross zero remain unresolved; 1% of reference error is a declared
effect-size sensitivity, not a definition of biological superposition.

Inspect target/reference overlap and input marker correlations together. An
effect restricted to correlated marker genes supports pooling as an alternative.
Neither D decreasing nor a classifier succeeding proves independent-program
superposition. Linear-AE and PCA optimization checks inform this interpretation.

## Readout settings

Fit a feature standardizer on the reserved 500 cells for each representation.
Linear probe: L2 logistic regression with unpenalized intercept, nine C values
log-spaced from 1e-4 to 1e4, L-BFGS, maximum 5,000 iterations, tolerance 1e-6.
MLP: one 256-unit ReLU hidden layer, binary output, Adam, batch 128, 100
complete epochs. Nine configurations cross learning rates 1e-4/1e-3/1e-2 with
weight decay 0/1e-4/1e-2. Select its checkpoint by validation cross-entropy and
its configuration by validation cDC2-versus-Pre-cDC AP. Select logistic C by
the same AP. Exact ties prefer the listed configuration order. Do not tune on
test donors. Record every configuration and convergence warning.

The readout grid carries forward the existing plan. It is a retention
measurement, not a new primary algorithm competition. Input-space readouts and
depth/cycle-stratified summaries diagnose confounding or readout limitations.

## Reporting

Keep unsuccessful fits and optimization failures in the ledger. Test outcomes
must not change widths, markers, thresholds, steps or architectures. The data
were previously inspected for eligibility, so this is a preregistered
within-cohort experiment, not an untouched-dataset claim. Secondary SCA/TopK
work stays within the approved resource caps and cannot rescue primary claims.
