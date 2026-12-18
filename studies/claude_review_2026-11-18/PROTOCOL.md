# Review reanalysis protocol

Written 18 November 2026, 15:30 CST, before any computation in this folder.
I had already read the existing summaries, so every rule below is specified
after the earlier results and before my own. All of it is exploratory work on
the same eight Hao donors.

## Scope and safety

- Local folder: `/work/rare-cell-project/claude_review_2026-11-18/`
- Jarvis folder: `/work/rare-cell-study/claude_review_20261118/`
- Existing study files are opened read-only. Nothing outside these two folders
  is written, and Python runs with `PYTHONDONTWRITEBYTECODE=1` so that imports
  leave no cache files in the study folders.
- Interpreter: the study's root environment, unchanged. No installs.
- Resources: 4 CPU threads, GPU 0 only, after checking it is idle. No other
  job is stopped or touched.
- Input hashes are recorded before and after.

## Questions, contrasts and decision rules

Markers: TRGV9, TRDV2, TRDC for gamma-delta T cells (gdT). Width 50.
Conditions: high (5% gdT), low (0.5%), weighted (same low cells, 5% loss share).
G is the number of input genes in a fold, about 20,000.

### A. Is the 0.5% result neglect, and is it the optimum or a stopping artifact?

Computed: marker leverage (share of the 50-dimensional row space on that gene)
in (1) the exact weighted PCA optimum of each saved training sample, (2) the
saved linear and ReLU models, (3) the untrained initialization. The uniform
share is 50/G. Also a width scan of the exact PCA optimum, k = 5 to 500.

- **Neglect at the optimum** if the exact PCA-50 marker leverage in the low
  condition is at or below 2 x 50/G for TRDC in at least 3 of 4 folds.
- **Stopping artifact** if PCA-50 gives TRDC more than 2 x 50/G in the low
  condition while the saved linear model gives it less than half of that.
- The ReLU model shows **more-than-linear retention** only if its low-condition
  TRDC leverage exceeds the exact PCA value by a factor of 2 in at least 3 of 4
  folds for all three seeds.

### B. Do other genes harm marker reconstruction in the weighted model through
memorization or through interference?

Computed: marker MSE with all terms, with only the marker's own input, and with
the own input removed, on four groups of gdT cells: (i) the 50 fitted cells,
(ii) unseen cells from the same fitting donors, (iii) validation donors,
(iv) test donors. "Other-gene benefit" is own-only MSE minus full MSE.

- **Memorization** if the benefit is positive on (i) and negative on (ii) in at
  least 3 of 4 folds after averaging seeds.
- **Interference** if the benefit is zero or negative on (i) as well.
- **Donor shift** if it is positive on (i) and (ii) and negative on (iii), (iv).

### C. Is marker-specific variation separately retained?

Computed for each model and marker, on test-donor cells, within donor:
1. Linear channel capacity: the best linear recovery of the marker from the
   code if the marker varied independently of the other genes,
   R2 = q / (1 + q), q = v w' S^-1 w, where S is the covariance of the code
   built from the other genes, v the marker variance and w its direction.
2. The model's own decoder applied to cells whose marker value is permuted
   within donor (the channel assay of the original study, here for Hao).
3. Factual recovery from the code with and without the marker's own input,
   using ridge readouts fitted on fitting donors only.

The same statistics are first run on synthetic controls with known truth
(independent sparse features in superposition, dedicated features, correlated
pooling, neglect, memorization). Thresholds are taken from those controls and
fixed before the biological numbers are opened:

- a statistic counts as discriminating only if it separates superposition from
  pooling and from neglect in every control seed;
- a biological marker is called **separately retained** only if its values fall
  on the superposition side of every discriminating statistic in at least 3 of
  4 folds, and **pooled** if they fall on the pooling side likewise. Anything
  else is reported as mixed.

### D. Do the classifier results survive corrected readouts and matched training?

Computed: (1) my own logistic readouts on the saved selected models, which must
reproduce the reported AP within 0.01 before anything else is used;
(2) the same logistic readout on the matched-step checkpoints, epoch 800;
(3) an MLP readout trained with minibatches to a validation plateau;
(4) the same readouts on the untrained initialization and on exact PCA.

- The neural-classifier claim is **an optimization artifact** if the corrected
  MLP is at least as good as logistic regression in the weighted condition
  (mean AP difference >= -0.01) while the reported one was 0.075 lower.
- Uncertainty is reported at fold level (4 units). A contrast is called
  resolved only if all four fold means share a sign.

### E. Are the saved ReLU models at a stationary point for the marker columns?

Computed: full-batch gradient norm of the training objective per gene column,
markers against all genes; then a continuation of the seed-0 low and high ReLU
models at a constant learning rate, tracking marker norm and validation loss.
Validation donors only; test donors are not used here.

- **Not converged for the markers** if marker norm changes by more than 25%
  during continuation while validation MSE does not get worse.

## What is not done

No new architectures, widths or seeds for the main grid. No change to the
existing hypotheses, files or results. Test donors are used only where the
existing analysis already used them, and that reuse is flagged in the report.
