# Fixed embedding decoder completion

19 November 2026. Exploratory follow-up authorized after the fifteen-paper review.
This specification is written before fitting its readouts. Original hypotheses,
encoders and evaluation partitions remain unchanged.

## Question and scope

For the exact 140-cell follow-up, does marker expression remain predictable from
the saved code when the tied decoder reconstructs it poorly? Compare the original
decoder, ridge regression and a two-hidden-layer MLP on identical saved embeddings.
Also summarize the already recorded epochs 0, 100, 200 and 400, without choosing
a checkpoint from test outcomes. No representation model is retrained.

## Fixed design

- Four existing donor folds, two encoders (exact PCA and its trained tied ReLU
  successor), two conditions (uniform and weighted): 16 saved representations.
- Markers remain TRGV9, TRDV2 and TRDC. No marker selection on new outcomes.
- Readouts fit all existing fitting-donor cells. This is a high-label diagnostic
  of accessible information, not a claim about a 500-label deployment budget.
  The same cells are used across conditions. Validation/test donors are excluded
  from all fitting and standardization. Audit disjoint donors and cell IDs.
- All readouts predict three measured log-expression values. Standardize code
  and response using fitting data only. Fit with equal cell weights, preserving
  identical downstream objectives across encoder conditions.
- Ridge penalties: 0, 1e-4, 1e-3, 1e-2, 0.1, 1, 10 applied to mean standardized
  squared loss. Select one penalty by validation target-cell marker MSE, with
  equal weight per donor. Use the pseudoinverse for the unregularized arm.
- MLP: 50 to 128 to 128 to 3, ReLU hidden layers, Adam 0.001, weight decay 1e-6,
  batches 1024, maximum 150 epochs, patience 15. Three paired seeds 0/1/2, same
  initialization and minibatch sequence across conditions. Select epochs using
  validation target-cell marker MSE, equally weighted across donors. No clipping
  of readout predictions; the original ReLU decoder retains its own activation.
- Save selection traces, validation scores, weights, test predictions and IDs.
  Test targets are scored only after selection. Report boundary selections and
  optimization duration; do not silently expand grids after test results.

## Outcomes and interpretation

Primary descriptive contrast: held-out target-cell marker MSE of each trained
readout minus the original decoder, separately by encoder and weighting. Report
all four fold values and their equal-weight mean. Average MLP seeds within folds;
neither seeds nor overlapping training folds are independent biological studies.

Also report per-marker MSE, within-target Pearson correlation and an exact MSE
decomposition into squared mean error and centered residual error, computed
within donor then averaged. A fitting-donor target mean predictor is a reference.

If alternative readouts improve while the tied decoder deteriorates, its error
does not establish loss of marker information. If the alternative readouts also
deteriorate, this supports a limitation for these readouts, not impossibility of
recovery. Improved cell identification alone cannot settle expression retention.
These outcomes do not establish a unique cause for decoder failure or superposition.

## Verification and boundaries

Hash source matrices, splits and all 16 model files before and after. Independently
recompute reported metrics from saved predictions, including MSE decomposition;
replay original-decoder target errors against the review JSON. Save a pre-run
protocol/source hash and validate selections against validation traces. Use only
the existing private Jarvis environment and a new isolated project subdirectory.
No global changes, deletions, unrelated jobs or new datasets.
