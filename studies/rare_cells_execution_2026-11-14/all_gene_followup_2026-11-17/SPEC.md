# Gene exposure and representation changes

17 November 2026. This explanatory analysis is specified after the original
marker results, before inspecting nonpanel outcomes for this analysis. It does
not replace H1, alter its decision rule or train any model. Its purpose is to
test whether the two strongly affected markers illustrate a broader relationship
between the rarity intervention and learned geometry.

## Question and scope

Do genes with larger fractional losses of training-distribution variance show
larger decreases in feature dimensionality outside the original marker panels?
The prediction is a negative association. A negative result supports this
conditional ordering; a null or positive result weakens this simple monotone
explanation. Neither result identifies variance as a causal mediator or proves
the presence or absence of biological superposition.

Use the 240 selected-checkpoint high/low ReLU encoders from the completed
40-seed replication: seeds 10000 through 10039, three folds, width eight.
Keep their original checkpoint selection. Use the 15 original high-share
selected-checkpoint ReLU width-eight encoders, seeds zero through four, only
to define a fixed geometry covariate. These historical baseline models are
separate from the 40 fresh seed blocks. No epoch-400 substitution, weighted
condition, additional seed, new readout, tuning or data download is included.

## Training exposure

Within each fold, obtain moments from all cells eligible for AE training in
`partitions.npz['train']`. Exclude reserved classifier, validation and test
cells. Gene selection and preprocessing remain unchanged. Work in the already
processed expression coordinates of the model, not newly scaled expression.

For each donor-by-author-cell-type stratum h, calculate its capacity N_h, gene
mean mu_hj and population variance v_hj (ddof zero). Reproduce the integer
quota allocation in `study_core.py` exactly: high positives allocate 1000
from eligible target capacities, low positives allocate 100 from those high
quotas; low negatives allocate 19900 from eligible nontarget capacities, high
negatives allocate 19000 from those low quotas. Verify every saved fresh
sample against these counts and the original sample hashes.

For condition c, weights w_ch = n_ch / 20000 define

    mu_cj = sum_h w_ch mu_hj
    V_cj = sum_h w_ch [v_hj + (mu_hj - mu_cj)^2]
    E_j = (V_high,j - V_low,j) / V_high,j.

V is the variance of the quota-weighted population mixture. It is not the
expected centered empirical variance of a finite sample. E is fixed across
the 40 seeds within a fold. It describes marginal expression variation, not
realized AE loss or unique biological importance. Retain negative exposures.
Do not substitute another exposure if the result is weak.

Calculate moments in float64. Within-stratum cancellation negatives no larger
than 1e-12 times max(1, second moment) may be set to zero, with counts recorded;
larger negatives or nonfinite moments stop the calculation. Form mixture V
through the nonnegative within/between expression above. Exclude exactly zero
V_high from associations and report excluded IDs and V_low; do not choose a
new near-zero threshold. Require at least three eligible genes and a defined
correlation in every fold/seed; otherwise report a measurement failure without
dropping a fold or changing the statistic.

## Gene universe and geometry

Map genes by stable gene ID. Derive the union of the original 20-marker sets
across folds, expected to contain 25 unique genes. Exclude that entire union
from each fold's association test wherever present. Each fold retains its
own original 2000-feature space; do not intersect or combine gene lists across
folds. Record sizes and the exposure range of nonpanel and panel genes.

For each saved W compute D_j, leverage p_j, and r_j = D_j/p_j using the existing
SVD rank tolerance max(W.shape) times machine epsilon times largest singular
value. Set D=p=r=0 for a zero direction, recording zero/cross-zero counts.
Verify D against the direct Gram formula and D=p*r. For each high/low pair,

    delta D = D_low - D_high
    delta p = p_low - p_high
    allocation term = (r_low+r_high)/2 * delta p
    spectral term = (p_low+p_high)/2 * (r_low-r_high).

Verify both terms sum to delta D for every gene. Record direction norms,
rank and singular values. Sum(p)=rank(W) over all 2000 genes, whereas sum(D)
is not assumed conserved. Record total-D change and total-leverage change;
these totals do not establish co-expression, functional retention or causality.
Component attribution across zero leverage depends on the r=0 convention and
must not receive a separate mechanistic interpretation.

## Primary statistic and fixed sensitivity

For each fold and seed, compute Spearman correlation of E with delta D on
eligible nonpanel genes, using average ranks for ties. Average the three fold
correlations equally to obtain one number per seed. Report its mean and a
two-sided 95% Student-t interval across 40 seeds (39 degrees of freedom).
The negative prediction is supported only if this interval is wholly negative;
a wholly positive interval contradicts it; an interval touching zero is
unresolved. This is one exploratory primary statistic, conditional on this
cohort, feature sets and historical study decisions.

Genes are correlated coordinates, not independent replicates. Do not report
gene-wise correlation p-values or treat 120 fold-seeds as independent. Display
the three fold summaries and each seed statistic. An average does not imply
consistency across folds or generalization beyond the existing eight donors.

Report raw correlations with delta leverage, delta spectral factor and the
two exact accounting terms as descriptive diagnostics. Their correlations
need not sum to the primary correlation. For interpretation of allocation,
use delta leverage as well as the allocation contribution.

Run one fixed partial-rank sensitivity for delta D and delta leverage. Regress
the ranks of E and the ranks of the outcome separately on the same design:
intercept, rank(V_high), rank(mu_high), and rank(B). B is the gene's mean
high-share geometry in the five original selected models: D for delta D,
leverage for delta leverage. Correlate the two residual vectors. Use a fixed
least-squares rcond of 1e-12, record design rank, and stop that sensitivity
with an explicit undefined result if either residual norm is below 1e-12
times its original centered-rank norm. Never drop particular outcomes or
covariates. Summarize the three folds then 40 seeds as above, conditional on
the fixed historical covariate; its estimation uncertainty is not included.
This is a descriptive scale/geometry check, not causal adjustment, and cannot
rescue a failed primary or establish equivalence.

## Interpretation and output

A negative primary with negative leverage association and a concordant
adjusted relationship is consistent with exposure-linked allocation beyond
the marker panel. It does not distinguish direct marginal-variance effects
from covariance or expression-module changes. A D relationship without a
leverage relationship concerns geometry without established reallocation.
An adjustment-sensitive result retains the scale/baseline alternative. Limited
nonpanel exposure range limits extrapolation to the two named markers.

If the primary is unresolved or positive, weaken the broad monotone exposure
explanation. Do not conclude that no genes respond, that rare information is
absent, or that H1 has been resolved. Preserve the existing panel result and
use it only as a numerical identity check. No new significance-selected gene
groups, nonlinear fits, outcome-selected bins or hypothesis revisions follow.

Save training exposure and stratum tables; per-gene geometry levels/changes;
fold and seed associations; fixed sensitivity results; panel reconstruction;
all-gene total summaries; and provenance receipts. Produce a figure showing
nonpanel exposure against seed-mean delta D and delta leverage by fold, plus
the aggregate association intervals. Do not use gene-wise uncertainty bars.

## Verification, scope and stopping

Record specification, code and input hashes before calculation. Check selected
weights against prior receipts, training-input/sample hashes against LOCK.json,
and unchanged hashes after. Refuse an existing START receipt. Use one bounded
CPU thread in the user's isolated existing Jarvis environment, GPU disabled.
No imports or calls to training routines and no original output mutations.

Before outcomes, test exact nested quotas on small examples, mixture moments
against direct weighted data, zero-variance exclusion, known positive/negative
rank associations, partial-rank behavior, zero/rank-deficient and anisotropic
geometry, and gene-level decomposition. An independent implementation must
verify the summary from saved rows and independently reconstruct TRAIN moments,
quota membership, stable gene IDs and direct geometry. Reproduce original H1
seed contrasts from the original marker panels. Keep any failed attempt.

Stop after these fixed tables, checks, figure and interpretation, whichever
direction the result takes. No further training or automatic analysis grid.

## Source connection

Elhage et al., Toy Models of Superposition, sections Feature Dimensionality,
Non-Uniform Superposition and Correlated Features, motivate the distinction
between individual feature exposure, aggregate geometry and correlated pooling:
https://transformer-circuits.pub/2022/toy_model/index.html . Their dimensionality
sum is an efficient-packing observation, not a universal conservation law.
The published leverage-score comment and our existing exact D=p*r accounting
justify reporting both quantities. These sources do not predict the sign of
the biological association specified here.
