# Rare cell study validity amendment

Date: 14 November 2026, America/Chicago. The original protocol, models and results remain unchanged. This amendment follows inspection of the original results and Claude's review. Its biological analyses are exploratory robustness checks on the same eight donors, not a new independent confirmation.

## Questions

The original question concerns information retained in shared representations. Three tests are needed before interpreting the panel-average null: does averaging hide different responses across genes; does the geometry contrast depend on checkpoint selection or unrelated column norms; and does retention depend on the rare cells included in AE training?

## Existing artifact analysis

Report every original marker, not only CLEC10A and CD1C. For each fold and seed, measure detection and the fraction of expressing cells that are cDC2 in the high and low training pools. Keep this exposure measure continuous. As an explicitly exploratory summary, define a target-dominated subset using a mean high-pool expressing-cell fraction of at least 0.5 within each fold, without consulting model outcomes. Show both the original panel and this subset; an empty subset is an outcome, not a reason to change its threshold.

At selected checkpoints and common epochs 200 and 400, report original D, column norm, row-space leverage, D restricted to marker columns, and the fraction of D's denominator due to non-marker columns. These quantities answer different questions and do not replace the original endpoint. Use all saved epochs to describe training drift. Leverage is diag(W' (WW')^+ W); D is bounded above by leverage, and their all-gene sums are bounded by rank(W). There is no d/G lower bound on individual or panel-mean D. Test these identities and counterexamples numerically.

Recompute H1 and H2 for both ReLU and linear models. Geometry averages equally over folds within each seed. Reconstruction skill uses the original training-mean baseline and averages equally over the eight test donors within each seed. Report paired 95% t-intervals across five seeds, conditional on these donors, plus the individual fold/donor values. All gene-specific intervals are exploratory, with no selective significance claims. Percent changes must name their denominator; absolute differences are the main report.

## Zero target training control

For every original fold and seed, retain the low pool's 19,900 non-cDC2 cells and replace its 100 cDC2 cells with 100 previously unused non-cDC2 training cells. Allocate replacements by donor and cell type in proportion to available eligible cells. Keep 20,000 unique training rows, 400 epochs, batch size 512, 16,000 optimizer steps, initialization seed, optimizer, preprocessing, marker panel, validation donors and 500 classifier labels unchanged. Exclude probe, validation and test rows. Save all sample IDs and hashes before fitting.

Fit ReLU at widths 8 and 128 and linear at width 8, across three folds and five paired seeds: 45 additional fits. Use the original CPU fitter with four one-thread workers. The primary comparisons are low minus zero in per-gene reconstruction skill at epoch 400, with the original selected-checkpoint rule as a sensitivity. Compare ReLU against linear at width 8. The full panel, every marker and the training-defined subset are all reported. Recompute all comparison arms with the same evaluation function. Classifier AP at selected checkpoints is descriptive and uses the same validation tuning budget and 500 labels.

This removes cDC2 examples only from AE fitting. Gene selection and classifier supervision still use training cDC2 examples. It is not a zero-exposure pipeline. A low-minus-zero benefit supports a contribution from rare AE examples under this protocol; a small or uncertain difference limits that attribution, without denying that information is present. No equivalence claim is made from an interval crossing zero.

## Synthetic mechanism tests

First test measurements against explicit geometries: orthogonal retained features, a three-direction 120-degree code in two dimensions for mutually exclusive features with a ReLU decoder, correlated duplicate features pooled linearly, and a zero column for a neglected feature. Report D, leverage, reconstruction, and the effect of removing decoder cross-contributions. Correlated pooling and nonlinear superposition can produce overlapping scalar diagnostics; the controls must expose that ambiguity.

Then extend the original generator with low, high and loss-restored conditions, linear and ReLU decoders, and independent versus correlated inputs. Use original sample sizes, amplitude distribution, five seeds, 400 epochs and widths 8/32. In the correlated condition, features 1 and 2 share the target's activation and amplitude; other features remain independent. Per-example weights restore the target-active rows to 5% total weight. The primary record is a complete condition table at epochs 200/400 and validation-selected checkpoints. A frequency change is a manipulation, not a guaranteed positive geometry result. No condition is tuned to manufacture the expected pattern.

## Next experiments and stopping decisions

Do not expand the biological seed grid until the controls above establish a measurable, interpretable contrast. Additional seeds on the same donors only assess optimization and sampling variability. If a systematic training or measurement defect appears, document the repair and its objective before fitting. A fixed epoch alone does not establish convergence. New training objectives, gene panels, or donor cohorts require a separate dated amendment; they cannot silently replace the original tests.

The study can finish with a qualified mechanism or an identification limit, but only after these validity tests, an executable rerun path and artifact audits are complete. No SCA or TopK retuning is planned to rescue the main hypotheses.

## Research guidance used

The [Kempner reproducibility guidance](https://handbook.eng.kempnerinstitute.harvard.edu/s2_swe_for_research/reproducible_research.html) motivates pinned environments, source/configuration hashes and an automated rerun path. The [Harvard CS2680 research evidence guidance](https://cs2680.seas.harvard.edu/project#evaluation) motivates keeping failed configurations, testing a boundary and isolating the proposed cause; its course rubric is not our course rubric. [Elhage et al.](https://transformer-circuits.pub/2022/toy_model/index.html) motivate known-feature geometry controls and the nonlinear comparison. [Prieto et al.](https://proceedings.iclr.cc/paper_files/paper/2026/hash/85cae4ea32697bbdc2a48e7ca0d15988-Abstract-Conference.html) motivate a correlated-input control; their result does not establish that our biological gene overlap is superposition.

All writes and jobs remain inside the user's isolated rare-cell project. Original source files and fitted artifacts are not overwritten. The amendment records source hashes, sample manifests, per-run configuration, failures and summaries. It does not depend on historical process IDs.
