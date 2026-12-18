# Discriminating follow-up: conditional information and affine trade-offs

Written before these analyses run, 15 November 2026 UTC. The original hypotheses,
data, preprocessing, fits and amendment-v2 results remain unchanged. These are
exploratory analyses of already examined donors, not a new confirmation sample.
The scientific goal remains active after this assay if a discriminating question
remains. No positive result is required.

## Question and alternative explanations

The observed marker-reconstruction benefit could reflect a better population
mean, cell-to-cell information, or a target/background error trade-off. Negative
within-cDC2 R-squared does not distinguish these: bias can overwhelm useful
covariance. Three affine loss weights do not exhaust affine decoders. Conversely,
the original decoder is itself a clipped-affine function of its code, so these
tests cannot establish superiority to every clipped-affine decoder.

## Fixed inputs and supervision

Use every width-8, epoch-200 and epoch-400 original and zero-exposure encoder: three folds,
five existing seeds, four exposure conditions and two architectures (240 checkpoint codes).
Use every original 20-gene marker panel. CLEC10A and CD1C are named exploratory
endpoints selected after earlier results; panel summaries accompany them.

For each fold/seed, every decoder receives the same original low-condition
20,000 training rows. The conditional decoder receives its same 100 cDC2 rows.
Training-row membership, overlap with each AE's training set, and hashes are
saved. Test donors and cells are the existing fold's held-out donors. These
readout labels do not turn the zero-exposure AE into a zero-supervision pipeline.
Fit coefficients only on training rows; no tuning or model selection occurs.

## Assay 1: information within the rare population

Fit float64 affine least squares from the eight-dimensional code to the 20
marker values, on the 100 cDC2 rows, weighting represented training donors equally.
Record donor counts. Compare with (i) the identically weighted mean of those same
rows, (ii) the original decoder, and (iii) a separate train-fitted scalar affine
calibration of each original marker prediction. Include nonnegative clipping
of the fitted affine predictions as a named secondary, not optimized clipped loss.

For each test donor/gene report MSE and skill = 1 - MSE / matched-training-mean
MSE. Decompose MSE exactly into squared mean bias + prediction variance + truth
variance - twice covariance. Also report the observed-positive subset separately
(at least five positive cells); do not call observed zeros biological absence.
The all-cDC2 endpoint is primary for this assay. Positive-subset scoring is a
diagnostic, not a new trained hurdle model.

Average genes within donor, donors equally, then form paired seed differences.
Report five-seed t intervals, individual donors and genes. Seeds are algorithm/
sampling replications conditional on eight donors, not independent new cohorts.
The prospective engineering tolerance is 0.05 normalized MSE (5% of the matched
mean-predictor error), not a clinical-importance threshold. Report continuous
effects and intervals regardless of this tolerance. An interval spanning a
boundary is unresolved; it is never evidence of equivalence or absent information.

Readout: conditional affine skill; its low-minus-zero and weighted-minus-low
increments; original-versus-scalar-calibrated and scalar-versus-eight-feature
readouts. Positive conditional skill identifies accessible variation under this
readout budget, not the biological cause. A positive exposure increment supports
an effect of rare examples on that accessibility. Positive skill already at zero
with only original-decoder bias changing favors decoder allocation/calibration.
Failure of this finite-sample affine probe does not establish information loss.

## Assay 2: affine target/background trade-off

On the same codes, let E_T(beta) and E_B(beta) be cDC2 and non-cDC2 MSE of an
affine decoder for one marker. Give each donor equal weight within each group.
Normalize each error by that group's training error of the corresponding
training-group mean (s_T and s_B). For the original decoder's errors e_T,e_B,
solve min_beta max((E_T(beta)-e_T)/s_T, (E_B(beta)-e_B)/s_B).

Each error is a convex quadratic. Maximize the scalar dual over lambda in [0,1];
its inner minimization is weighted least squares. Save primal upper and dual
lower bounds, their gap, rank/conditioning and coefficients. Require gap <=1e-7
in normalized units before interpreting the optimum. Verify the quadratic
objective against errors computed from predictions. Numerical failures are
reported rather than converted to claims.

Two outputs are deliberately separate:

1. Training-fitted minimax coefficients evaluated on held-out donors: a usable
   readout comparison, with no test-label fitting.
2. Evaluation-set oracle coefficients fitted to the already examined test cells:
   an expressivity audit only. A certified lower bound above 0.05 means every
   affine decoder incurs at least that normalized excess in one group on these
   finite cells. A feasible upper bound <=0 exhibits an affine decoder matching
   both errors. Other outcomes remain quantitatively reported. This cannot
   establish performance on new donors or rule out nonlinear alternatives.

Include linear-AE codes as an implementation/control case: their original affine
decoder is feasible, so oracle lower bounds must not be positive beyond tolerance.
Test synthetic affine-feasible and threshold-required examples before data runs.

## Decision after these assays

Conditional recovery plus an affine trade-off points to context-sensitive
thresholding, not necessarily independent biological features in superposition.
Conditional recovery with affine feasibility favors calibration/objective
allocation. Failed conditional recovery warrants a detection/amplitude or
nonlinear-conditional check before declaring information absent. Training-time
geometry remains a separate question: inspect existing trajectories, then record
the contrasts and endpoints for any continuation before launching it. A fixed
checkpoint claim is not a convergence claim.

## Execution and integrity

CPU only in the existing private Jarvis environment, two numerical threads.
New outputs live only in amendment_v3. No original file is overwritten. Hash
this spec and the scripts before running; preserve input hashes and run receipts.
Tests use artificial fixtures. No new dataset, checkpoint download, global
setting, other account or job is involved.
