# Settling what the report leaves open: rules fixed before the tests

Written 15 December 2026, before any test below was run. The report (`final_report_2026-12-05_flow_revised/main.tex`, version of 23:40) leaves nine statements open. Numbers 1 and 2, on superposition, were settled in `superposition_test_2026-12-15`. This file covers the other seven. Each gets a yes or a no.

These tests are exploratory. They follow results already seen, named under "Known". The original H1 and H2 decisions do not change. Intervals are 95% t-intervals over seeds and do not cover new donors.

## 3. Why did only the five-seed study support H1 and H2?

**Report:** "Only the five-seed protocol supported H1 and H2. ... Initialization, validation donors and stopping rules also differed."
**Known:** both studies' results, and that the five-seed study found its own result weaker from the other starting weights. The two studies also chose input genes differently, which the report does not mention: only 12 or 13 of the five-seed study's 20 markers are among the forty-seed study's 2,000 genes.
**Test:** every combination of five settings, 12 seeds each, on the same marrow data.
- starting weights: Xavier with the mean as bias, or Normal(0, 1/g) with zero bias
- stopping: epoch 150, or lowest validation error within 400 epochs
- training and validation donors: the five-seed study's or the forty-seed study's
- input genes: most variable, or highest dispersion for their expression level
- markers scored: against all other cells, or against precursors (those present in the input)

**Rule.** Change in A is given as a percentage of A at 5%. A setting's effect is the average difference in that change when only that setting is switched.
- *Do H1 and H2 hold regardless of settings?* Yes only if all 32 combinations change in the predicted direction with an interval excluding zero. Otherwise no.
- *Which setting decides?* The one with the largest effect, if its interval excludes zero. If none does, no single setting decides.
- *Does the five-seed result repeat?* Yes if its own settings, with 12 new seeds, give both predicted changes with intervals excluding zero.
- *Do genes specific to cDC2 behave as predicted?* These are input genes at least 0.5 higher in cDC2 than in both CD14 monocytes and cDC1 (the five-seed study's definition). Yes if H1 and H2 hold for them in all 16 combinations of the other four settings.

## 4. Do cDC2 cells and precursors share neurons more when cDC2 cells are rare?

**Report:** "neuron sharing was inconsistent."
**Known:** five seeds: 0.244, 0.265, 0.247; up in 9 of 15 pairs, down in 8 of 15.
**Test:** the same model, training and score, with 200 new seeds (20000 to 20199), each with new cells and new starting weights.
**Rule.** Rarity raises sharing: yes if the mean change is above zero, its interval excludes zero, and all three folds agree. Weighting lowers it: the same, below zero. Otherwise no.

## 5. Does the blood encoder memorize the rare cells it was trained on?

**Report:** "suggesting memorization."
**Known:** 35.6% of the profile kept for fitted cells, under 2% for other cells.
**Test:** follow the same cell across the three draws. Compare how much of its profile the weighted encoder keeps when the cell was in training and when it was not.
**Rule.** Yes if being in training adds at least 10 points on average in every fold and adds something for at least 95% of cells. Otherwise no.

## 6. Can a neural-network classifier benefit from weighting in blood?

**Report:** "The MLP did not improve."
**Known:** MLP AP 0.785, 0.529, 0.528; logistic 0.642, 0.335, 0.603.
**Test:** keep the encoders. Refit the 64-unit classifier over a much wider range of learning rates and penalties, with and without a direct linear path, averaging three starts. Choose settings on the validation donors by log loss.
**Rule.** Yes if weighting then raises test AP by at least 0.05 on average and in at least 7 of 8 donors. Otherwise no.
**Also recorded:** the best setting chosen on the test donors themselves, as an upper limit, and the same classifier trained without the 50 cells the encoder was fitted on.

## 7. Why did 1,328 blood cells rank higher while their margins shrank?

**Report:** "The margin uses all dimensions, while logistic regression can emphasize a few features."
**Known:** the count.
**Test:** the margin (b − a)/(b + a) equals (b² − a²)/(a + b)². The top is the cell's position along the line between the two centers. The bottom is its distance from both, over all dimensions. Divide both by the squared distance between the centers and split each cell's change exactly between them.
**Rule.** Yes, the explanation holds, if the bottom part accounts for more than half of these cells' total loss of margin in every fold. Otherwise no.

## 8. Do more examples still help at the same false-positive rate?

**Report:** more examples "reduced misses but raised false-positive rates."
**Known:** misses 159–177 and 101–111; AP 0.721 and 0.823.
**Test:** saved predictions only. Set the cutoffs so that both models flag the same number of false positives among the same test cells, first at the 140-cell model's number, then at the 500-cell model's.
**Rule.** Yes if 500 cells miss fewer in all three draws under both matchings, and in at least 7 of 8 donors. Otherwise no.

## 9. Programs calibrated on training donors, and a new cohort

**Report:** "We would calibrate programs on training donors alone and test recovery and error control in a new cohort."

**9a. Training donors only.** Scores, decorrelation and linear readouts all come from training donors; test donors are only scored. 35 seeds.
**Rule.** Yes, the program results hold, if (1) linear recovery of the dendritic program falls with rarity in at least 33 of 35 seeds, (2) the decoder recovers more of it than the linear readout in all three conditions, and this advantage grows with rarity with an interval above zero, and (3) at least 10 of 20 programs are recovered only after decoding in every fold.

**9b. New cohort.** Marrow cells from nine other donors (GSE194122, 90,261 cells, 1,702 cDC2), already on the server from Stage 3. Same network, width and number of updates, 20 seeds. Four folds, each testing two donors, with two others for validation and the rest for training. It has fewer cDC2 cells, so training sets hold 10,000 cells: 500 or 50 cDC2. Everything is chosen on training donors. No model has been trained at this width on these labels.
**Rule.** Yes, the marrow results repeat, if all four hold, each with an interval excluding zero and the same sign in at least 3 of 4 folds: logistic AP against all marrow falls with rarity; it rises with weighting; linear recovery of the dendritic program falls with rarity; the decoder recovers more of that program than the linear readout in all three conditions.

**9c. Error control.** The cutoff allows at most 1% false positives on the validation donors. **Rule.** Yes, the limit carries over, if the average rate over the new cohort's eight test donors is at most 1% in all three conditions. Otherwise no.

**9d. Superposition in the new cohort.** The shuffled-cells test. **Rule.** Yes if the networks total more than 8 on shuffled cells on average in every fold. Otherwise no.
