# Stage 2 results: protein-defined blood T cells

Filled on 5 December 2026 by `report/fill_results.py` from `stage2/VERDICTS.json` and `logs/verdicts_stage2.log`,
both written by `scripts/verdicts.py` (hash in `FREEZE.txt` part 2). The table layout is the one fixed in
`report/RESULTS_SKELETON.md` before any result was read.

## Run acceptance (SPEC section 9)

| Check | Result |
|---|---|
| Units fitted and evaluated | 24 of 24 |
| Every unit fitted after the freeze, with the frozen files, and evaluated with them | yes |
| Every frozen file unchanged after the runs | yes |
| Index of every condition equals the frozen prediction | yes |
| Code-path check (conditions A and AW, fold 0, published labels) | passed, largest relative difference 0 |
| Largest exact-PCA residual over all units | 3.1e-14 (limit 1e-8) |
| All-gene reference fits | 8 of 8, with the frozen files: yes |
| GPU ownership checked before launch, one fit per GPU | both GPUs idle at launch (`logs/gpu_before_launch.txt`) |
| Crashed runs | none |
| GPU-hours | 13.2 for the fits, plus about 1.4 before launch (cap 20) |

## G1. Loss share and identification

AP at a 5% loss share minus AP at 0.5%, same 140 cells, d = 50.

| Population | Model | Predicted | Units as predicted (of 12) | Mean difference | Fold means | Verdict | Gating genes removed (K2) | Boundary cells dropped (K3) |
|---|---|---|---|---|---|---|---|---|
| Vδ2⁺ | PCA | positive | 12 | +0.284 | 0.178; 0.383; 0.169; 0.406 | supported | supported, 12 of 12 (+0.280) | supported, 12 of 12 (+0.286) |
| Vδ2⁺ | ReLU | positive | 12 | +0.069 | 0.050; 0.059; 0.048; 0.117 | supported | unresolved, 10 of 12 (2 opposite) (+0.047) | supported, 12 of 12 (+0.069) |
| MAIT | ReLU | zero or negative | 12 | -0.029 | -0.058; -0.004; -0.031; -0.022 | supported | supported, 11 of 12 (1 opposite) (-0.024) | supported, 12 of 12 (-0.034) |
| MAIT | PCA | zero or negative | 1 | +0.015 | 0.027; 0.004; 0.006; 0.023 | contradicted | contradicted, 1 of 12 (11 opposite) (+0.019) | contradicted, 2 of 12 (10 opposite) (+0.013) |

## G2. Compression at natural frequency (0.5%, no weights)

Reference: the same logistic readout on all 21,522 genes. Each cell: AP of the code, then the verdict at that dimension.

| Population | Model | AP, all genes | d = 5 | d = 10 | d = 25 | d = 50 | d = 100 | d = 200 |
|---|---|---|---|---|---|---|---|---|
| Vδ2⁺ | PCA | 0.844 | 0.126, obscured | 0.194, obscured | 0.390, obscured | 0.438, obscured | 0.446, obscured | 0.461, obscured |
| Vδ2⁺ | ReLU | 0.844 | 0.119, obscured | 0.198, obscured | 0.572, obscured | 0.652, obscured | 0.672, obscured | 0.674, obscured |
| MAIT | PCA | 0.850 | 0.409, obscured | 0.739, obscured | 0.816, unresolved | 0.838, retained | 0.839, retained | 0.834, retained |
| MAIT | ReLU | 0.850 | 0.395, obscured | 0.700, obscured | 0.839, unresolved | 0.857, retained | 0.854, retained | 0.849, retained |

Precision at 50% recall for the 50-dimensional code at natural frequency (framework Part A), and the checks.

| Population | Model | Precision at a prevalence of 0.5% | At 5% | K2 verdict at d = 50 | K3: dimensions whose verdict changes |
|---|---|---|---|---|---|
| Vδ2⁺ | PCA | 0.231 | 0.712 | obscured (AP 0.432 against 0.833) | none |
| Vδ2⁺ | ReLU | 0.566 | 0.902 | obscured (AP 0.642 against 0.833) | d = 200: unresolved |
| MAIT | PCA | 0.626 | 0.941 | unresolved (AP 0.830 against 0.845) | none |
| MAIT | ReLU | 0.669 | 0.951 | retained (AP 0.849 against 0.845) | none |

## Framework: frozen predictions and the measured gap

Index m from training cells before fitting (mean over 12 units). Safe when m ≤ 0.4, unsafe when m ≥ 0.9. Relative G is G of
the condition divided by G of the natural-frequency condition A of the same unit. Memorised when it is above 1.25.

| Condition | Target cells | Loss share | d | Index, Vδ2⁺ | Index, MAIT | Band (Vδ2⁺ / MAIT) | Relative G: Vδ2⁺ PCA | Vδ2⁺ ReLU | MAIT PCA | MAIT ReLU |
|---|---|---|---|---|---|---|---|---|---|---|
| W1 | 140 | 1% | 50 | 0.21 | 0.20 | safe / safe | 1.13 | 1.10 | 1.09 | 1.09 |
| W2 | 140 | 2% | 50 | 0.41 | 0.40 | between / safe | 1.41 | 1.45 | 1.24 | 1.32 |
| AW | 140 | 5% | 50 | 1.03 | 1.00 | unsafe / unsafe | 1.52 | 1.83 | 1.33 | 1.68 |
| W10 | 140 | 10% | 50 | 2.06 | 2.00 | unsafe / unsafe | 1.49 | 1.98 | 1.33 | 1.93 |
| W20 | 140 | 20% | 50 | 4.12 | 4.00 | unsafe / unsafe | 1.38 | 1.99 | 1.30 | 1.88 |
| N50W | 50 | 5% | 50 | 2.85 | 2.77 | unsafe / unsafe | 2.45 | 2.23 | 1.91 | 2.06 |
| N280W | 280 | 5% | 50 | 0.52 | 0.50 | between / between | 1.24 | 1.32 | 1.15 | 1.23 |
| N500W | 500 | 5% | 50 | 0.29 | 0.28 | safe / safe | 1.10 | 1.10 | 1.06 | 1.06 |
| CW | 50 | 5% (of 10,000 cells) | 50 | 2.09 | 2.02 | unsafe / unsafe | 2.33 | 2.52 | 1.83 | 2.48 |
| AW | 140 | 5% | 5 | 0.29 | 0.28 | safe / safe | 1.07 | 1.04 | 1.15 | 1.10 |
| AW | 140 | 5% | 10 | 0.48 | 0.47 | between / between | 1.31 | 1.22 | 1.28 | 1.23 |
| AW | 140 | 5% | 25 | 0.88 | 0.86 | between / between | 1.47 | 1.57 | 1.29 | 1.41 |
| AW | 140 | 5% | 100 | 1.08 | 1.05 | unsafe / unsafe | 1.56 | 1.66 | 1.37 | 1.63 |
| AW | 140 | 5% | 200 | 1.15 | 1.11 | unsafe / unsafe | 1.65 | 1.62 | 1.47 | 1.60 |
| N500W | 500 | 5% | 5 | 0.08 | 0.08 | safe / safe | 1.02 | 1.01 | 1.04 | 1.02 |
| N500W | 500 | 5% | 10 | 0.13 | 0.13 | safe / safe | 1.05 | 1.00 | 1.07 | 1.05 |
| N500W | 500 | 5% | 25 | 0.25 | 0.24 | safe / safe | 1.08 | 1.04 | 1.06 | 1.05 |
| N500W | 500 | 5% | 100 | 0.30 | 0.29 | safe / safe | 1.10 | 1.13 | 1.07 | 1.10 |
| N500W | 500 | 5% | 200 | 0.32 | 0.31 | safe / safe | 1.10 | 1.18 | 1.07 | 1.16 |

The band shown is the band of the mean index. Conditions are scored unit by unit in F4.

## Verdicts F1 to F4

| Claim | Predicted in a unit | Vδ2⁺ PCA | MAIT PCA | Claim (PCA in both) | Vδ2⁺ ReLU | MAIT ReLU | Claim on the ReLU line |
|---|---|---|---|---|---|---|---|
| F1 | rank correlation of loss share with relative G at least 0.8 | unresolved, 4 of 12 | unresolved, 7 of 12 | **unresolved** | supported, 12 of 12 | supported, 12 of 12 | supported |
| F2 | rank correlation of cell count with relative G at most −0.8 | supported, 12 of 12 | supported, 12 of 12 | **supported** | supported, 12 of 12 | supported, 12 of 12 | supported |
| F3 | relative G at d = 5 and d = 10 each below d = 50 | supported, 12 of 12 | supported, 12 of 12 | **supported** | supported, 12 of 12 | supported, 12 of 12 | supported |
| F4 | at least 90% of scored weighted conditions correct, at least 80% in each band | supported, 97% (safe 96 of 100, unsafe 85 of 87) | supported, 100% (safe 102 of 102, unsafe 84 of 84) | **supported** | supported, 98% (safe 96 of 100, unsafe 87 of 87) | supported, 96% (safe 94 of 102, unsafe 84 of 84) | supported |

Fold means behind the verdicts (four folds; F3 gives relative G at d = 5, 10, 50).

| Claim | Vδ2⁺ PCA | MAIT PCA | Vδ2⁺ ReLU | MAIT ReLU |
|---|---|---|---|---|
| F1 | 0.79; 0.83; 0.60; 0.60 | 0.73; 0.77; 0.83; 0.83 | 0.96; 0.96; 0.98; 1.00 | 0.94; 0.96; 0.94; 0.94 |
| F2 | -1.00; -1.00; -1.00; -1.00 | -1.00; -1.00; -1.00; -1.00 | -1.00; -1.00; -1.00; -1.00 | -1.00; -1.00; -1.00; -1.00 |
| F3 | 1.05, 1.34, 1.52; 1.07, 1.39, 1.47; 1.07, 1.29, 1.49; 1.08, 1.23, 1.58 | 1.07, 1.28, 1.35; 1.14, 1.25, 1.29; 1.18, 1.26, 1.28; 1.21, 1.33, 1.40 | 1.05, 1.25, 1.95; 1.07, 1.29, 1.83; 1.00, 1.21, 1.60; 1.02, 1.12, 1.94 | 1.04, 1.24, 1.72; 1.10, 1.23, 1.62; 1.13, 1.23, 1.60; 1.13, 1.24, 1.76 |

The same verdicts with the gap measured against validation donors (K6), and F4 on the 400-epoch ReLU checkpoint (K4).

| Claim | Vδ2⁺ PCA | MAIT PCA | Claim (PCA in both) | Vδ2⁺ ReLU | MAIT ReLU | Claim on the ReLU line |
|---|---|---|---|---|---|---|
| F1, K6 | unresolved, 6 of 12 | unresolved, 5 of 12 | **unresolved** | supported, 12 of 12 | supported, 12 of 12 | supported |
| F2, K6 | supported, 12 of 12 | supported, 12 of 12 | **supported** | supported, 12 of 12 | supported, 12 of 12 | supported |
| F3, K6 | unresolved, 6 of 12 | unresolved, 10 of 12 | **unresolved** | supported, 12 of 12 | supported, 12 of 12 | supported |
| F4, K6 | unresolved, 79% (safe 61 of 100, unsafe 87 of 87) | supported, 96% (safe 97 of 102, unsafe 82 of 84) | **unresolved** | unresolved, 86% (safe 74 of 100, unsafe 87 of 87) | supported, 97% (safe 96 of 102, unsafe 84 of 84) | unresolved |
| F4, K4 | not applicable | not applicable | | supported, 98% (safe 96 of 100, unsafe 87 of 87) | supported, 96% (safe 94 of 102, unsafe 84 of 84) | |

## K1. Random-cell control (descriptive)

140 random background cells at a 5% loss share, PCA, d = 50.

| Units | Dimensions taken by the random cells | By the 140 target cells under the same weighting | Expected without memorisation | Separation of the random cells: fitted | A second random set, unseen | AP of the real population under this weighting | At natural frequency |
|---|---|---|---|---|---|---|---|
| Vδ2⁺ | 24.3 | 25.4 | 2.5 | 2.46 | 0.17 | 0.340 | 0.438 |
| MAIT | 24.5 | 25.0 | 2.5 | 2.40 | 0.10 | 0.789 | 0.838 |

## Encoder against decoder

Marker error on test-donor target cells (squared error in log1p counts per million, mean of three markers, equal weight per donor).

| Population | Model | Condition | AP | Relative G | Decoder error | Readout error | Decoder excess |
|---|---|---|---|---|---|---|---|
| Vδ2⁺ | ReLU | 140 cells at 0.5% (A) | 0.652 | 1.00 | 10.09 | 10.96 | -0.87 |
| Vδ2⁺ | ReLU | 140 cells at 5% (AW) | 0.721 | 1.83 | 16.88 | 8.67 | +8.21 |
| Vδ2⁺ | ReLU | 140 cells at 10% (W10) | 0.775 | 1.98 | 24.28 | 8.40 | +15.88 |
| Vδ2⁺ | ReLU | 500 cells at 5% (N500W) | 0.823 | 1.10 | 6.05 | 8.29 | -2.24 |
| Vδ2⁺ | PCA | 140 cells at 0.5% (A) | 0.438 | 1.00 | 16.11 | 13.35 | +2.76 |
| Vδ2⁺ | PCA | 140 cells at 5% (AW) | 0.721 | 1.52 | 9.32 | 9.99 | -0.67 |
| Vδ2⁺ | PCA | 140 cells at 10% (W10) | 0.709 | 1.49 | 8.50 | 10.49 | -1.99 |
| Vδ2⁺ | PCA | 500 cells at 5% (N500W) | 0.788 | 1.10 | 7.39 | 8.81 | -1.42 |
| MAIT | ReLU | 140 cells at 0.5% (A) | 0.857 | 1.00 | 4.41 | 5.11 | -0.70 |
| MAIT | ReLU | 140 cells at 5% (AW) | 0.828 | 1.68 | 8.12 | 4.54 | +3.58 |
| MAIT | ReLU | 140 cells at 10% (W10) | 0.789 | 1.93 | 8.85 | 4.61 | +4.24 |
| MAIT | ReLU | 500 cells at 5% (N500W) | 0.877 | 1.06 | 4.25 | 4.82 | -0.57 |
| MAIT | PCA | 140 cells at 0.5% (A) | 0.838 | 1.00 | 6.37 | 5.33 | +1.04 |
| MAIT | PCA | 140 cells at 5% (AW) | 0.853 | 1.33 | 5.08 | 5.01 | +0.07 |
| MAIT | PCA | 140 cells at 10% (W10) | 0.834 | 1.33 | 4.93 | 5.03 | -0.10 |
| MAIT | PCA | 500 cells at 5% (N500W) | 0.868 | 1.06 | 4.80 | 4.90 | -0.10 |

| Claim | Predicted in a unit | Vδ2⁺ ReLU (primary) | MAIT ReLU (primary) | Vδ2⁺ PCA | MAIT PCA | Ridge clipped at zero (K5), ReLU |
|---|---|---|---|---|---|---|
| D1 | D positive for 5% against 0.5% | supported, 10 of 12 (2 opposite), mean D +9.08 | supported, 12 of 12, mean D +4.28 | contradicted, 0 of 12 (12 opposite), mean D -3.43 | contradicted, 0 of 12 (12 opposite), mean D -0.97 | supported, 10 of 12 (2 opposite); supported, 12 of 12 |
| D2 | decoder error with 500 cells at 5% below 140 cells at 5% and below 140 cells at 0.5% (values in that order) | supported, 12 of 12; decoder error 6.05, 16.88, 10.09 | supported, 11 of 12; decoder error 4.25, 8.12, 4.41 | supported, 12 of 12; decoder error 7.39, 9.32, 16.11 | supported, 12 of 12; decoder error 4.80, 5.08, 6.37 | not applicable |

