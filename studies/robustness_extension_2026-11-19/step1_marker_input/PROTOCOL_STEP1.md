# Step 1 protocol: removing each marker's direct input from the saved codes

Written 19 November 2026, 20:50 CST, before any fit in this step. Separately labelled
follow-up. The original H1/H2 decisions are unchanged. Exploratory: all eight Hao donors
have served as test donors in earlier analyses, and folds share training donors.

## Question

In the decoder-completion experiment, trained readouts predicted marker expression from the
16 saved codes. Does that prediction depend mainly on the marker's own input value passing
through the code, or do other genes' contributions to the code support it?

Competing explanations and what separates them:

- **Direct-input dependence.** The code carries a copy of the marker's own measured value
  (z contains w_j x_j), and the readout reads that copy back. Then prediction should fall
  sharply once that term is removed.
- **Support from other genes.** The other genes' contributions to the code predict the
  marker. Then prediction should largely survive removal.

Neither outcome identifies a biological program or establishes superposition.

## Fixed inputs

- The 16 saved representations of the 140-cell follow-up: 4 donor folds x {exact PCA, tied
  ReLU model trained from it} x {uniform, weighted}. Files
  `claude_review_20261118/out/pca_large/fold{f}_{cond}.npz` and
  `out/models_large/fold{f}_relu_{cond}.npz`. No encoder is retrained.
- Cells, donors, splits, markers (TRGV9, TRDV2, TRDC) and the expression matrix are those of
  `decoder_completion_2026-11-19/run_completion.py`: all-gene log1p CPM, fitting donors for
  fitting, validation donors for selection, test donors scored once.

## Intervention

The encoder in both model families is linear with no bias and no centering:
`z = x W^T` (see `f_weighted_large.py`, forward pass `(a @ w.T) @ w + b`, and
`run_completion.py`, `z = x[v] @ w.T`). For marker j with encoder column w_j and input x_j:

    z_without_j = z - x_j w_j

x_j is the expression value that entered the encoder (the same log1p CPM column that is the
prediction target). This is a fixed-code contribution intervention. Gene expression is not
renormalized after removal, and the result is not naturally occurring data.

Checks before fitting, each asserted in code:

1. The recomputed z equals the codes saved by the decoder-completion run.
2. The recomputed original-decoder marker MSE equals the saved value.
3. z_without_j equals the code obtained by passing the cells through the encoder with gene
   j's input set to zero (actual sparse matrix product, all cells of all three splits).
4. The intact ridge fit reproduces the saved ridge result (same penalty, same test MSE).

For exact PCA the usual code is centred, (x - mu) W^T. It differs from x W^T by a constant
vector, and the centred removal differs from the removal above by the constant mu_j w_j.
Standardization is refitted on fitting data in every arm, so the refitted readouts are
identical under either convention.

## Fits

For each of the 16 representations and each of the 3 markers:

- **Removed arm (48 fits).** Remove the marker's contribution in the fitting, validation and
  test splits. Refit standardization of the code and of the response on fitting data only.
  Refit ridge from scratch with the existing penalties (0 by pseudoinverse, 1e-4, 1e-3, 1e-2,
  0.1, 1, 10). Select the penalty by validation target-cell MSE for that marker with equal
  weight per donor (the existing criterion applied to the single response).
- **Matched intact comparator (48 fits).** The same single-response fit and the same
  selection rule on the intact code. The saved joint three-marker ridge result is also
  reproduced (16 fits) as a check; it selects one penalty for three markers, so the
  per-marker intact fit is the matched comparator.
- **Secondary arm, declared now (48 fits).** Remove all three markers' contributions at once
  and predict each marker. TRGV9, TRDV2 and TRDC are co-expressed in the same cells. This arm
  separates prediction that survives through the two sibling markers' own inputs from
  prediction supported by non-marker genes. If single-marker removal leaves prediction intact
  and all-marker removal does not, the surviving information is sibling-marker pass-through.

Each fit evaluates 7 penalties. Nothing else is tuned. No MLP readouts in this step.
Nothing is subtracted from an already fitted readout.

## Reported for every arm, marker and representation

On test-donor gamma-delta cells, computed within donor and then averaged with equal weight
per donor; every donor and every fold shown:

- marker MSE with its exact decomposition into squared offset and centred error;
- within-donor correlation between predicted and measured expression;
- detection AUC (prediction as a score for expression > 0), separately from magnitude;
- MSE and correlation among cells with a detected marker;
- the constant fitting-donor target-mean reference;
- intact minus removed differences per donor and per fold.

## Interpretation rules, fixed now

- Earlier statements of "correlation near 0.2 without the own input against above 0.5 with
  it" are expectations from one earlier analysis. They are not decision thresholds here.
- A large decrease after removal supports direct-input dependence for that marker and code.
- Surviving prediction supports information carried by other genes' contributions. It does
  not identify a biological program and does not establish superposition.
- Detection and magnitude are reported separately. Identification, measured-expression
  prediction, biological variation and superposition are different outcomes.
- The eight test donors each appear once. Two donors share each encoder and folds share
  fitting donors, so the donor values are not independent replicates. No interval is
  reported; the count of donors with the same sign is descriptive.
- Ridge readouts use all fitting-donor cells and labels. They have more supervised
  information than the autoencoder and a different objective.

## Stopping

One run. No added arms, penalties or markers after results are seen.
