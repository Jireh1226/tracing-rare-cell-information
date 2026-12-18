# Original H1/H2 precision replication

15 November 2026. Written before any fresh-seed representation fit.

## Question and scope

Estimate the original marker-panel contrasts more precisely. H1 predicts
`A(low)-A(high)<0`, with expression retention and identification retention at
both shares. H2 predicts `A(weighted)-A(low)>0`. The original five-seed means
were +0.0000534 and -0.0003366. Their intervals crossed zero. Later mechanism
experiments changed interventions and do not increase the original seed count.

This replication changes only the number and identities of paired random seeds.
It estimates algorithm/sampling variation conditional on the same eight donors,
fixed marker panels, preprocessing, reserved classifier cells and selected width.
It is not independent biological replication. No proposal hypothesis is replaced.

## Fixed size and resource choice

Run exactly 40 fresh paired seeds, integers 10000 through 10039, at each fold's
already-selected primary width eight. Three folds and three conditions give
360 ReLU AE fits. Refit the original nine-configuration linear and MLP readout
families for high and low: 240 representation/readout families. No new input
reference, sensitivity-width, linear-AE, PCA or mechanism grid is required to
replicate these defined primary tests.

The original paired SDs are 0.0005261 and 0.0005395. With 40 seeds, the larger
plug-in SD predicts a nominal 95% interval half-width of 0.000173. Five seeds
estimate variance poorly. Taking the maximum of one-sided 97.5% sigma upper
bounds for the two endpoints gives a conservative simultaneous planning guard
of 0.0015504 and a nominal half-width of 0.000496. The planning resolution is
0.0005, about one tenth of the original A level (~0.005). This is a resource-
limited measurement resolution, not a biological smallest effect of interest,
and does not guarantee the achieved interval width or a resolved sign.

Forty is the smallest multiple of ten meeting that guarded nominal resolution.
A 0.00025 resolution would require about 151 seeds under the same guard. We
choose the coarser resolution for this course study. The full original CPU
fitter took about 250 seconds for the timed primary fit; 360 fits on four
one-thread workers project about six hours, with GPU readouts interleaved.
Report actual runtime and precision. Do not extend the count based on an
observed mean, interval, p-value or desired conclusion.

## Preserved pipeline and hardware

Use the unmodified original `study_core.py`, `train_ae.py` and `readouts.py`.
Generate new paired samples with `paired_draws(..., seed+1000*fold)` and original
20,000-cell size; reuse the exact low rows for weighted. Sample manifests and
all inputs are hashed before fitting. High has 1,000 cDC2 cells and low 100.
Weights restore five percent target mass and have mean one. Reserved 500
classifier rows, validation rows and test rows cannot enter any AE sample.

Use the original initialization and minibatch RNG rules, Adam, learning rate
0.001, batch 512, 400 epochs and minimum unweighted validation MSE selection
over epochs 0 through 400, with earliest exact ties. Retain all histories and
original checkpoint schedule. Do not substitute epoch 400 for selected weights.

The prespecified original-seed GPU bridge failed its validation-MSE tolerance
(relative difference 4.64e-5 versus 1e-5), despite matching epoch 386 and panel
A within 1.34e-6. Therefore fresh representation fitting uses the original CPU
device with four one-thread workers. GPU1 runs only the original readout code,
as before. The parent uses one bounded CPU thread for readout preprocessing and
logistic selection, giving at most five numerical CPU threads in total.
This preserves the declared bridge rule; its threshold is not
relaxed after seeing results. Other users' jobs/settings are untouched.

## Analysis and interpretation

Wait for all 360 AE fits and 240 readout families before held-out scoring or
fresh contrast analysis. Progress inspection is restricted to completion,
finite losses, exceptions, timing and GPU/CPU resource use. Selection uses only
training/validation data. Failures remain recorded; retry only verified
technical interruptions with identical inputs, preserving the failed attempt.
Do not drop a seed because its outcome is unusual.

For each seed, average geometry equally across three folds, then use the
original two-sided 95% t-interval across 40 paired seed contrasts. A wholly
predicted sign supports that directional component; a wholly opposite sign
contradicts it; crossing zero remains unresolved. Also show 97.5% intervals for
the two geometry endpoints as a familywise sensitivity, without replacing the
original rule. Report achieved widths and a grid of effect sizes excluded by
the intervals. No post-hoc equivalence margin.

For H1, repeat all four original retention checks: donor-equal expression
score against the fixed training mean, and MLP AP minus the same 100
deterministic within-donor test-label permutations, at both high and low.
Use the unchanged standardizer, nine configurations per family, checkpoint
selection and validation-AP selection. Full H1 support requires its geometry
direction AND all four retention intervals above zero. H2 has no classifier
gain requirement. Preserve per-donor and per-marker values.

Primary inference uses the 40 fresh seeds only. Original five appear separately;
a prespecified pooled 45-seed summary is secondary, not independent confirmation.
The per-marker contribution, fold cancellation, covariance accounting and
selected-epoch summaries are descriptive explanations, not new primary tests.
Marker occurrences retain their original equal-fold/equal-panel weights.

If a sign remains unresolved, report the remaining compatible effect range
and achieved resolution. This is not evidence of equivalence or absence of
biology. No finite run count guarantees a sign decision at a true zero effect.
Do not restart a significance-driven extension. Any further work must identify
a different material uncertainty and justify its information value in advance.

## Research basis

- Lakens (2022), *Sample Size Justification*, sections Planning for Precision
  and Know Your Measure: planning around interval accuracy and acknowledging
  uncertain pilot variance. https://doi.org/10.1525/collabra.33267
- NCSS PASS, Chapter 680, technical definition of a pilot-SD upper confidence
  bound: https://www.ncss.com/wp-content/themes/ncss/pdf/Procedures/PASS/UCL_of_the_Standard_Deviation_from_a_Pilot_Study.pdf
- Simmons, Nelson and Simonsohn (2011), *False-Positive Psychology*, sample-size
  flexibility analysis: fix collection size before outcome inspection.
  https://doi.org/10.1177/0956797611417632

These sources justify the planning and reporting procedure, not the scientific
hypotheses or a particular biological importance threshold.
