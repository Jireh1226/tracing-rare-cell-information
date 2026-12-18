# Stage 3 tables: cDC2 in bone marrow, defined by surface protein

Filled by `report/fill_results_stage3.py` from `stage3/VERDICTS.json` and `logs/verdicts_stage3.log`.
Predictions, gate, samples and rules were hashed before any marrow fit (`FREEZE.txt` part 3, `stage3/ADDENDUM.md`).
A site value is the mean over its three draws. Supported: as predicted in all four sites. Contradicted: the
opposite in all four. Otherwise unresolved.

## Run acceptance

- Units evaluated: 12 of 12. All run checks pass: True. Frozen files unchanged: True.
- Reference fits on all genes: 4 of 4, with frozen files: True.
- GPU-hours for the fits: 1.29 (cap 5). Largest PCA residual: 1.7e-14.

## M1: the frozen bands classify the weighted marrow conditions

Share of scored weighted conditions on the side of relative G = 1.25 that the band predicts. A site is as
predicted when its mean is at least 90%, and the opposite when it is under 50%. PCA gives the verdict of the claim.

| Model | Verdict | Site means (site1 to site4) | Units at 90% or more | Safe band correct | Unsafe band correct | Not scored |
|---|---|---|---|---|---|---|
| PCA | unresolved | 88%, 75%, 88%, 88% | 0 of 12 | 72 of 72 | 9 of 24 | 0 |
| ReLU | unresolved | 100%, 75%, 83%, 92% | 5 of 12 | 70 of 72 | 14 of 24 | 0 |

Every unit has at least 50 unseen gated cells: True.

## Conditions: prediction and measurement (means over 12 units)

N natural frequency (0.5%), W 5% loss share, S largest safe loss share at that dimension. Relative G is G of the
condition divided by G of N in the same unit, dimension and model. Marker error is on gated cells of the test site.

**PCA**

| Condition | d | Loss share | Index | Band (units) | Relative G | AP | Decoder error | Readout error |
|---|---|---|---|---|---|---|---|---|
| N | 5 | 0.50% | 0.01 | safe 12 | 1.00 | 0.143 | 29.03 | 29.02 |
| N | 10 | 0.50% | 0.03 | safe 12 | 1.00 | 0.181 | 26.40 | 26.35 |
| N | 50 | 0.50% | 0.14 | safe 12 | 1.00 | 0.671 | 10.02 | 9.42 |
| N | 200 | 0.50% | 0.17 | safe 12 | 1.00 | 0.657 | 9.11 | 8.51 |
| W | 5 | 5.00% | 0.10 | safe 12 | 1.01 | 0.198 | 21.57 | 28.57 |
| W | 10 | 5.00% | 0.26 | safe 12 | 1.12 | 0.583 | 8.97 | 17.24 |
| W | 50 | 5.00% | 1.41 | unsafe 12 | 1.20 | 0.685 | 5.58 | 7.72 |
| W | 200 | 5.00% | 1.69 | unsafe 12 | 1.32 | 0.666 | 5.57 | 6.96 |
| S | 5 | 20.85% | 0.40 | safe 12 | 1.08 | 0.458 | 8.13 | 23.38 |
| S | 10 | 7.93% | 0.40 | safe 12 | 1.17 | 0.655 | 6.44 | 13.03 |
| S | 50 | 1.42% | 0.40 | safe 12 | 1.13 | 0.681 | 6.76 | 7.90 |
| S | 200 | 1.19% | 0.40 | safe 12 | 1.13 | 0.668 | 6.84 | 7.65 |

**ReLU**

| Condition | d | Loss share | Index | Band (units) | Relative G | AP | Decoder error | Readout error |
|---|---|---|---|---|---|---|---|---|
| N | 5 | 0.50% | 0.01 | safe 12 | 1.00 | 0.156 | 27.44 | 28.67 |
| N | 10 | 0.50% | 0.03 | safe 12 | 1.00 | 0.378 | 14.14 | 25.71 |
| N | 50 | 0.50% | 0.14 | safe 12 | 1.00 | 0.669 | 5.33 | 9.75 |
| N | 200 | 0.50% | 0.17 | safe 12 | 1.00 | 0.644 | 5.64 | 8.95 |
| W | 5 | 5.00% | 0.10 | safe 12 | 1.01 | 0.367 | 10.72 | 27.30 |
| W | 10 | 5.00% | 0.26 | safe 12 | 1.08 | 0.570 | 6.53 | 21.15 |
| W | 50 | 5.00% | 1.41 | unsafe 12 | 1.28 | 0.668 | 15.66 | 7.28 |
| W | 200 | 5.00% | 1.69 | unsafe 12 | 1.30 | 0.676 | 48.54 | 5.06 |
| S | 5 | 20.85% | 0.40 | safe 12 | 1.06 | 0.494 | 7.67 | 25.11 |
| S | 10 | 7.93% | 0.40 | safe 12 | 1.12 | 0.625 | 6.51 | 18.91 |
| S | 50 | 1.42% | 0.40 | safe 12 | 1.13 | 0.690 | 5.20 | 8.61 |
| S | 200 | 1.19% | 0.40 | safe 12 | 1.19 | 0.651 | 6.56 | 8.15 |

## M2: identification at natural frequency against all genes

A site is obscured at d when reference AP minus code AP is above 0.05.

| Model | d | Verdict | AP from the code | AP from all genes | Reference minus code by site | Sites obscured |
|---|---|---|---|---|---|---|
| PCA | 5 | obscured | 0.143 | 0.681 | 0.632, 0.640, 0.295, 0.586 | 4 of 4 |
| PCA | 10 | obscured | 0.181 | 0.681 | 0.608, 0.522, 0.296, 0.574 | 4 of 4 |
| PCA | 50 | unresolved | 0.671 | 0.681 | 0.006, -0.037, 0.064, 0.006 | 1 of 4 |
| PCA | 200 | unresolved | 0.657 | 0.681 | 0.006, -0.013, 0.066, 0.039 | 1 of 4 |
| ReLU | 5 | obscured | 0.156 | 0.681 | 0.623, 0.639, 0.305, 0.533 | 4 of 4 |
| ReLU | 10 | obscured | 0.378 | 0.681 | 0.254, 0.435, 0.171, 0.352 | 4 of 4 |
| ReLU | 50 | unresolved | 0.669 | 0.681 | 0.006, -0.043, 0.062, 0.025 | 1 of 4 |
| ReLU | 200 | unresolved | 0.644 | 0.681 | 0.000, -0.002, 0.068, 0.082 | 2 of 4 |

## M3: D at d = 50, the 5% fit against the natural-frequency fit

D is the change in decoder error minus the change in readout error. The ReLU model is the primary line.

| Model | Verdict | D by site | Units with D above 0 | Decoder error N, W | Readout error N, W |
|---|---|---|---|---|---|
| ReLU | supported | 26.06, 1.38, 4.93, 18.83 | 12 of 12 | 5.33, 15.66 | 9.75, 7.28 |
| PCA | contradicted | -2.24, -2.60, -3.85, -2.25 | 0 of 12 | 10.02, 5.58 | 9.42, 7.72 |

## Form of the guidance (SPEC section 7)

F2, F3, F4 and D2 are supported in blood, with F3 and F4 sensitive to the validation-donor check (K6), and M1 is unresolved in marrow. By the table of SPEC section 7 the report states the rules as calibrated on one data set. The row reads "calibrated on one data set and untested elsewhere". Marrow was run, so its result is given beside the rules: with PCA, conditions called safe were below the gap threshold in 72 of 72 cases and conditions called unsafe were above it in 9 of 24.
