# Is there superposition in the marrow model? Rule fixed before the test

Written 15 December 2026, before any of the tests below were run on marrow data.

## What counts as superposition

A network has it when it stores more features than it has neurons, as overlapping directions, and separates them with a nonlinearity (Elhage et al., 2022; Prieto et al., 2026). The marrow model has eight neurons. The features are the 20 gene programs already used in `neuron_sharing_review_2026-12-15` (independent components of 20,000 training-donor cells per fold). Programs that mark different cell types count as separate features, because they do not occur together (Engels et al., 2025).

The score is the total R2 over the 20 programs, read from the model's own output on held-out donors. The programs are uncorrelated in the test cells, so any linear readout of eight numbers totals at most 8.

## Why the earlier evidence was not enough

On real cells the model already scores 14. Two synthetic look-alikes also pass that count: cells made from five underlying factors with a floor at zero, and cells along a single trajectory. A second idea, switching on one program at a time, was also fooled by the five-factor case. Neither is used to decide.

## The deciding test

Shuffle each program's scores across cells, separately for each program. Programs then switch on independently, and each cell keeps its own remaining variation. Variances and covariances stay the same.

On synthetic cells with known answers this gave the right result every time (30 networks):

| Case | Should be | Score on shuffled cells |
|---|---|---:|
| 20 independent sparse programs | yes | 14.2 |
| 20 cell types, one per cell | yes | 12.2 |
| 8 independent sparse programs | no | 7.9 |
| 20 dense programs, same variance | no | 7.8 |
| 5 dense factors with a floor | no | 7.1 |
| one trajectory | no | 6.4 |

## Rule

The answer is **yes** only if all four hold. If any fails, the answer is **no**.

1. **Saved models.** The study's own networks, with no retraining, score above 10 on shuffled cells on average in each of the three folds, and above 8 in every single fit. Ten is the midpoint between the limit of 8 and the lower of the two "yes" cases.
2. **Independent programs.** The same network trained on shuffled cells (3 folds, 5 seeds) scores above 8 on held-out shuffled cells in every fit.
3. **Sparsity is the reason.** Trained on cells with the same covariance but dense (Gaussian) program scores, it scores 8 or less on average in each fold. In theory no decoder can beat 8 here.
4. **PCA does not do it.** PCA's output, floored at zero the same way, stays below 10 on the shuffled cells in each fold.

## Second question: does superposition cause the loss of rare cells?

Change one thing in the study's network, its output from ReLU to linear, so it cannot use superposition. Train it the same way on the same cells (3 folds, 5 seeds, 3 conditions) and score the same classifier against all marrow cells.

- If average precision still falls with rarity in every fold, by at least half as much as in the ReLU network, the answer is **no**, superposition is not the cause.
- Otherwise the answer is **yes**.

## Third question: does superposition protect the rare program?

Compare how much of the dendritic program each network's own output loses when cDC2 cells become rare. The answer is **yes** if the ReLU network loses less than the linear one in every fold and in at least 14 of the 15 fold and seed pairs. Otherwise **no**.

## Also recorded, not used to decide

Intermediate densities between sparse and dense at the same covariance, shuffled cells floored at zero, and the newer model with a ReLU in its hidden layer.
