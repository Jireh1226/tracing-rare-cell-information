# Following the saved network: exploratory mechanism audit

Date: 2026-11-15. This specification precedes the new calculations. Earlier
results on this cohort are known, so these are exploratory tests, not a new
confirmatory study. Original H1/H2 and every existing artifact remain unchanged.

## Why this follows the previous results

The duration experiment did not resolve H1/H2. The original decoder uses helpful
cross-gene contributions, while conditional affine readouts retain predictive
signal. These observations do not yet explain how a particular marker's own
input, other genes and the decoder threshold combine. The previous source-group
removal analysis already demonstrates context use; repeating it is insufficient.

Prieto et al., Sections 3.1 and 4 and Appendix C, demonstrate that constructive
context and threshold suppression can coexist in a tied autoencoder. We adapt
their isolation/context analysis to the already trained biological models.
https://arxiv.org/html/2603.09972v1

Kotliar et al., introduction and discussion, distinguish cell-identity from
within-type expression programs. This motivates scoring within cDC2 separately
from other populations; it does not justify calling an observed association a
biological program. https://pmc.ncbi.nlm.nih.gov/articles/PMC6639075/

## Exact interventions

For marker j, let a_j=||w_j||^2, s=a_j*x_j, c=sum_{k!=j} w_j' w_k*x_k,
and b=b_j. The original prediction is h(s+c+b), where h is ReLU for the
nonlinear model and identity for the linear control. The signed context sums
c_positive and c_negative are retained separately and must add to c.

The fixed-bias factorial is:

| Name | Prediction | Question |
|---|---|---|
| Full | h(s+c+b) | What does the saved decoder do? |
| Self only | h(s+b) | What changes when all cross-gene inputs are removed? |
| Context only | h(c+b) | Can the other genes support the output without its own input path? |
| Bias only | h(b) | Reference for the two source interventions |

Also calculate h(s+c), removing bias, and h(s+E_train[c]+b), replacing context
with its training-population mean. Neither is a realistic biological input.
All interventions change the function being evaluated without retraining.

Prediction interaction is Full - Self - Context + Bias. It is identically zero
for an affine decoder; MSE interaction need not be zero for an affine decoder.
Report both, without conflating them. A nonzero ReLU interaction demonstrates
non-additivity of these particular source contributions, not an exclusive
superposition mechanism.

For each linear model also evaluate these functions with a post-hoc ReLU. This
holds the learned linear weights fixed and tests how much of the pattern is
available from clipping a linear solution. It is a diagnostic, not a tuned new
model. Raw-versus-clipped MSE improvement is not evidence of learned filtering:
for nonnegative y and negative preactivation t, clipping reduces error by
t^2-2*t*y >= 0 algebraically.

## Cases and summaries

Use every existing fold, five seeds and the original 20-marker panel per fold,
with CLEC10A and CD1C named in advance. Use original width-8 ReLU and linear
models at epoch 400 for high, low, weighted and zero, plus extended ReLU models
at epoch 1600. This is 180 saved checkpoints, with no new AE fitting or selection.

Evaluate the same held-out rows in each comparison. Keep cDC2, Pre-cDC and all
other cells separate, and report all cells, observed-positive expression and
observed-zero expression within each group. An observed zero is not biological
absence. Keep sparse strata and their counts visible; do not silently select
genes or donors based on outcome or support.

For each donor/gene/group/stratum, save sample count, source magnitudes, bias,
full and intervened MSE, mean-predictor MSE, prediction interaction and MSE
interaction. Save useful variation, mean-bias error, and detection/amplitude
components for Full, Self and Context. References use training-only means;
the cDC2 mean uses the same 100 low-share training cells with equal donor weight
in every condition. Other groups use their training-donor population means.

Explicit gate counts include: self-closed to full-open; self-open to full-closed;
positive context held below the threshold when x_j=0, b<0 and 0<c<=-b;
positive context exceeding that threshold on observed zeros; and context-only
open/full-open on observed positives, plus context-closed/full-open. Since the
direct term is nonnegative, context-open implies full-open algebraically; that
count is descriptive, not evidence of synergy. For the raw linear decoder,
threshold counts describe a hypothetical gate and are flagged as such. No gate crossing does not imply no
threshold suppression. Also save positive/negative context cancellation.

Average markers within donor, then donors equally. Show named genes and panel,
per-donor results and paired seed differences. Five-seed t intervals describe
training variation conditional on these eight donors, not independent biological
replication. Boundary-crossing intervals remain unresolved. Inspect all fixed
cases; do not use a significant subset as the general conclusion.

## Reading rules and next steps

1. Context helps observed-positive predictions if Self MSE - Full MSE is
   positive; harm is negative. Context-only within-cDC2 useful variation tests
   a stronger claim than cell-type separation. Poor raw context-only error may
   be calibration failure, so it cannot establish absent contextual information.
2. Source non-additivity is established by prediction interaction exceeding
   numerical tolerance, with its magnitude and prevalence reported. It alone
   cannot distinguish generic clipping from a learned purpose of filtering.
3. Helpful positive-cell context plus suppressed positive context on observed
   zeros is a concrete coexisting pattern to report. Compare it with linear
   and post-hoc-clipped linear controls; similarity weakens a ReLU-training-
   specific interpretation but does not erase the measured context use.
4. If within-type context information remains ambiguous, the next bounded check
   is training-only scalar calibration of the context term and conditional
   context resampling. Write that specification before calculating it.
5. If weighting changes predictions but term-wise deletions do not explain the
   change, use paired low/weighted functional source swaps, specified first.
6. If geometry interpretation remains a material gap, compare invariant rowspace
   allocation with the already saved condition-matched PCA subspaces. Do not
   rerun H1 under a new metric or replace the original hypothesis.

No universal numerical discovery threshold is invented after observing results.
Exact identities, support, magnitude, paired uncertainty and negative controls
determine the scope of each claim. This audit can explain network computations;
it cannot establish biological causation or a unique learned intention.

## Execution and validation

All writes go into mechanism_v4 under the existing owner-only Jarvis study
folder. CPU only, at most two BLAS threads. No global settings, deletion,
installations or unrelated jobs. Hash specification, code, data and checkpoints
before analysis and verify unchanged inputs afterwards. Preserve partial output
and errors on failure. Test factorial algebra, no-flip suppression, cancellation,
linear interaction, decomposition and empty/small strata before the run. An
independent reviewer checks calculations and inference before synthesis.
