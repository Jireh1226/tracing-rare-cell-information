# Predictions written before evaluating seeds 10005 to 10039

Written 15 December 2026, 20:55, after looking at seeds 10000 to 10004 only.

**What is tested.** The original eight-dimensional marrow encoders (h = Wx, ReLU decoder, selected checkpoints). These checkpoints already exist. Nothing is trained.

**Features.** The 20 gene programs from independent component analysis on 20,000 training-donor cells per fold (`server/evaluate_7_programs.py`, K = 20). The dendritic program is the one whose highest-scoring cell type is cDC2. Programs are uncorrelated in the 6,000 test cells, so any linear readout of eight numbers can total at most 8.

**Unit of analysis.** Average the three folds within a seed, then use 35 paired seeds and 95% t-intervals. The eight donors are the same as before, so this tests new samples and new starting weights, not new people.

Conditions: 5% of cells; 0.5% of cells; 0.5% of cells at 5% of the loss.

1. Total recovery over the 20 programs by the model's own ReLU output is above 8 in every fit.
2. Best linear readout of the dendritic program falls with rarity and rises with weighting.
3. The model's own ReLU output for the dendritic program falls by less than the linear readout does, and rises with weighting.
4. The gap between the two (output minus linear) rises with rarity and falls with weighting.
5. The typical (rms) cosine between the dendritic direction and the other 19 program directions rises with rarity and falls with weighting.
6. Mean recovery of the other 19 programs changes by less than 0.01.

Prediction 4 fails if its interval includes zero for either contrast. If it fails, the claim that rarity makes the dendritic program depend more on the ReLU decoder is dropped.

**Not predicted, reported as exploratory.** Average precision for cDC2 against all marrow cells, with the same logistic regression applied to the model's ReLU output instead of its eight activations.
