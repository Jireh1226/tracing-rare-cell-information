# Stage 4 tables: spots marked as lymphoid structures in kidney-cancer sections

Filled by `report/fill_results_stage4.py` from `stage4/REPORT.json`. Descriptive, with no verdict (SPEC section 7).
Predictions and the three comparison rules were hashed before any fit (`FREEZE.txt` part 4, `stage4/ADDENDUM.md`).
The label is the set of spots marked TLS in the annotation files deposited by the authors. A fold value is the
mean over its three draws.

Conditions: F fits the sections at their natural share of marked spots (2.4% to 2.9%). A fits 80 marked spots in
16,000 (0.5%). AW is the A sample with the marked spots at a 5% loss share.

## Run acceptance

- Units evaluated: 12 of 12. All run checks pass: True. Frozen files unchanged: True.
- Reference fits on all genes: 4 of 4, with frozen files: True.
- GPU-hours for the fits: 0.84. Largest PCA residual: 8.7e-15.

## Identification on held-out sections (no prediction attached)

Retained when reference AP minus code AP is at most 0.05 in all four folds, obscured when above it in all four,
otherwise mixed.

| Condition | Model | d | Word | AP from the code | AP from all genes | Reference minus code by fold |
|---|---|---|---|---|---|---|
| F, natural share | PCA | 5 | obscured | 0.251 | 0.421 | 0.233, 0.220, 0.060, 0.164 |
| F, natural share | PCA | 10 | mixed | 0.400 | 0.421 | 0.054, 0.099, -0.005, -0.066 |
| F, natural share | PCA | 50 | retained | 0.461 | 0.421 | -0.031, 0.005, -0.030, -0.105 |
| F, natural share | ReLU | 5 | mixed | 0.282 | 0.421 | 0.214, 0.146, 0.034, 0.160 |
| F, natural share | ReLU | 50 | retained | 0.455 | 0.421 | -0.030, 0.000, -0.010, -0.097 |
| A, 0.5% | PCA | 5 | obscured | 0.239 | 0.421 | 0.255, 0.229, 0.065, 0.179 |
| A, 0.5% | PCA | 10 | mixed | 0.356 | 0.421 | 0.101, 0.180, 0.009, -0.032 |
| A, 0.5% | PCA | 50 | retained | 0.472 | 0.421 | -0.027, 0.001, -0.073, -0.107 |
| A, 0.5% | ReLU | 5 | mixed | 0.264 | 0.421 | 0.248, 0.157, 0.040, 0.181 |
| A, 0.5% | ReLU | 50 | retained | 0.470 | 0.421 | -0.032, -0.007, -0.055, -0.103 |
| AW, 0.5% of spots at a 5% loss share | PCA | 5 | obscured | 0.265 | 0.421 | 0.213, 0.210, 0.053, 0.145 |
| AW, 0.5% of spots at a 5% loss share | PCA | 10 | mixed | 0.429 | 0.421 | 0.026, 0.061, -0.059, -0.060 |
| AW, 0.5% of spots at a 5% loss share | PCA | 50 | mixed | 0.437 | 0.421 | -0.012, 0.050, -0.017, -0.089 |
| AW, 0.5% of spots at a 5% loss share | ReLU | 5 | mixed | 0.301 | 0.421 | 0.188, 0.139, 0.028, 0.126 |
| AW, 0.5% of spots at a 5% loss share | ReLU | 50 | mixed | 0.396 | 0.421 | 0.004, 0.065, 0.111, -0.083 |

## R1: retention at 0.5% against the natural share (Part B)

Ratio of the separation on test sections, A code over F code. Consistent when the measured ratio is within 0.15 of
the predicted ratio in at least three of four folds. The prediction is derived for the linear code (PCA).

| Model | d | Call | Measured ratio by fold | Predicted ratio by fold | Folds within 0.15 | Test separation F, A, AW |
|---|---|---|---|---|---|---|
| PCA | 5 | consistent with the prediction | 0.97, 0.99, 1.00, 0.98 | 0.96, 0.96, 0.97, 0.97 | 4 of 4 | 1.75, 1.72, 1.78 |
| PCA | 10 | consistent with the prediction | 0.88, 0.87, 0.95, 0.92 | 0.76, 0.85, 0.88, 0.88 | 4 of 4 | 2.52, 2.29, 2.82 |
| PCA | 50 | consistent with the prediction | 0.96, 0.95, 0.99, 0.98 | 0.93, 0.89, 0.81, 0.86 | 3 of 4 | 3.92, 3.79, 3.60 |
| ReLU | 5 | consistent with the prediction | 0.95, 0.97, 1.00, 0.95 | 0.96, 0.96, 0.97, 0.97 | 4 of 4 | 1.90, 1.85, 1.96 |
| ReLU | 50 | consistent with the prediction | 0.97, 0.95, 0.99, 0.98 | 0.93, 0.89, 0.81, 0.86 | 3 of 4 | 3.94, 3.83, 3.54 |

## R2: border spots against interior spots (Part B)

Recall when the top-scoring spots of each test section are called, as many as the section has marked spots.
Consistent when border recall is below interior recall in at least three of four folds.

| Condition | Model | d | Call | Interior recall by fold | Border recall by fold | Folds with border below interior |
|---|---|---|---|---|---|---|
| F, natural share | PCA | 5 | consistent with the prediction | 0.25, 0.51, 0.58, 0.27 | 0.38, 0.27, 0.25, 0.20 | 3 of 4 |
| F, natural share | PCA | 10 | consistent with the prediction | 0.32, 0.62, 0.69, 0.52 | 0.38, 0.31, 0.30, 0.37 | 3 of 4 |
| F, natural share | PCA | 50 | consistent with the prediction | 0.53, 0.74, 0.74, 0.56 | 0.42, 0.41, 0.30, 0.42 | 4 of 4 |
| F, natural share | ReLU | 5 | consistent with the prediction | 0.26, 0.61, 0.60, 0.27 | 0.37, 0.34, 0.26, 0.20 | 3 of 4 |
| F, natural share | ReLU | 50 | consistent with the prediction | 0.52, 0.73, 0.73, 0.54 | 0.43, 0.42, 0.29, 0.43 | 4 of 4 |
| A, 0.5% | PCA | 5 | consistent with the prediction | 0.25, 0.50, 0.58, 0.24 | 0.35, 0.26, 0.25, 0.19 | 3 of 4 |
| A, 0.5% | PCA | 10 | consistent with the prediction | 0.27, 0.54, 0.68, 0.48 | 0.34, 0.27, 0.29, 0.35 | 3 of 4 |
| A, 0.5% | PCA | 50 | consistent with the prediction | 0.53, 0.74, 0.77, 0.55 | 0.43, 0.40, 0.34, 0.42 | 4 of 4 |
| A, 0.5% | ReLU | 5 | consistent with the prediction | 0.26, 0.59, 0.58, 0.23 | 0.34, 0.34, 0.25, 0.19 | 3 of 4 |
| A, 0.5% | ReLU | 50 | consistent with the prediction | 0.52, 0.74, 0.75, 0.56 | 0.43, 0.41, 0.33, 0.43 | 4 of 4 |
| AW, 0.5% of spots at a 5% loss share | PCA | 5 | consistent with the prediction | 0.26, 0.52, 0.59, 0.30 | 0.39, 0.27, 0.26, 0.22 | 3 of 4 |
| AW, 0.5% of spots at a 5% loss share | PCA | 10 | consistent with the prediction | 0.36, 0.64, 0.73, 0.51 | 0.40, 0.34, 0.33, 0.36 | 3 of 4 |
| AW, 0.5% of spots at a 5% loss share | PCA | 50 | consistent with the prediction | 0.43, 0.70, 0.70, 0.54 | 0.44, 0.37, 0.33, 0.41 | 3 of 4 |
| AW, 0.5% of spots at a 5% loss share | ReLU | 5 | consistent with the prediction | 0.27, 0.61, 0.61, 0.31 | 0.39, 0.35, 0.26, 0.23 | 3 of 4 |
| AW, 0.5% of spots at a 5% loss share | ReLU | 50 | consistent with the prediction | 0.44, 0.62, 0.59, 0.53 | 0.41, 0.32, 0.27, 0.40 | 4 of 4 |

## R3: memorisation of the weighted fit (Part C)

Relative G is G of AW divided by G of A. Consistent when the fold mean lies on the side of 1.25 that the band
predicts in at least three of four folds. A fold whose band is "between" is not scored.

| Model | d | Call | Index | Band by fold | Relative G by fold | Folds on the predicted side |
|---|---|---|---|---|---|---|
| PCA | 5 | consistent with the prediction | 0.12 | safe, safe, safe, safe | 1.04, 1.04, 1.05, 1.04 | 4 of 4 |
| PCA | 10 | not scored: the band of 4 folds is between or differs between draws | 0.53 | between, between, between, between | 1.24, 1.23, 1.26, 1.21 | not scored |
| PCA | 50 | consistent with the prediction | 2.27 | unsafe, unsafe, unsafe, unsafe | 1.52, 1.68, 1.82, 1.58 | 4 of 4 |
| ReLU | 5 | consistent with the prediction | 0.12 | safe, safe, safe, safe | 1.03, 1.03, 1.02, 1.03 | 4 of 4 |
| ReLU | 50 | consistent with the prediction | 2.27 | unsafe, unsafe, unsafe, unsafe | 1.81, 1.86, 1.95, 1.91 | 4 of 4 |

## Structures in test sections

Share of the spots of each connected structure that are called, PCA at d = 50, mean over draws.

| Section | Structure | Spots | Fold | All genes | F | A | AW |
|---|---|---|---|---|---|---|---|
| ffpe_c_36 | 0 | 228 | 1 | 0.68 | 0.71 | 0.70 | 0.68 |
| ffpe_c_3 | 1 | 160 | 0 | 0.06 | 0.31 | 0.30 | 0.18 |
| ffpe_c_51 | 0 | 152 | 2 | 0.70 | 0.75 | 0.77 | 0.68 |
| ffpe_c_20 | 0 | 101 | 1 | 0.54 | 0.50 | 0.52 | 0.46 |
| ffpe_c_4 | 1 | 95 | 3 | 0.37 | 0.49 | 0.49 | 0.46 |
| ffpe_c_4 | 0 | 61 | 3 | 0.62 | 0.51 | 0.52 | 0.54 |
| ffpe_c_7 | 0 | 59 | 2 | 0.58 | 0.60 | 0.58 | 0.60 |
| ffpe_c_3 | 2 | 57 | 0 | 0.75 | 0.73 | 0.73 | 0.72 |
| ffpe_c_34 | 0 | 56 | 0 | 0.50 | 0.51 | 0.52 | 0.51 |
| ffpe_c_51 | 1 | 54 | 2 | 0.17 | 0.14 | 0.24 | 0.30 |
| ffpe_c_2 | 2 | 48 | 3 | 0.00 | 0.00 | 0.00 | 0.00 |
| ffpe_c_4 | 2 | 43 | 3 | 0.63 | 0.67 | 0.63 | 0.61 |
| ffpe_c_3 | 0 | 40 | 0 | 0.85 | 0.69 | 0.69 | 0.78 |
| ffpe_c_2 | 0 | 40 | 3 | 0.30 | 0.70 | 0.69 | 0.64 |
| ffpe_c_7 | 2 | 35 | 2 | 0.34 | 0.37 | 0.43 | 0.39 |
| ffpe_c_7 | 1 | 34 | 2 | 0.09 | 0.14 | 0.19 | 0.11 |
| ffpe_c_34 | 1 | 32 | 0 | 0.69 | 0.73 | 0.73 | 0.72 |
| ffpe_c_2 | 1 | 28 | 3 | 0.61 | 0.60 | 0.58 | 0.63 |
| ffpe_c_36 | 1 | 27 | 1 | 0.33 | 0.44 | 0.41 | 0.36 |
| ffpe_c_45 | 0 | 21 | 0 | 0.33 | 0.30 | 0.32 | 0.33 |
| ffpe_c_39 | 0 | 16 | 1 | 0.12 | 0.21 | 0.17 | 0.12 |
| ffpe_c_2 | 3 | 15 | 3 | 0.13 | 0.47 | 0.49 | 0.38 |
| ffpe_c_20 | 1 | 1 | 1 | 0.00 | 0.00 | 0.00 | 0.00 |
