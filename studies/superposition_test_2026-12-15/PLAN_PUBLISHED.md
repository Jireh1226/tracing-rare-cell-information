# Superposition, tested only with published methods

Written 16 December 2026, before any gene-level count or effective-feature count below was computed. This replaces `PLAN.md` as the basis for the answer. The shuffled-cells test in `PLAN.md` was put together for this project and has no published precedent as a test for superposition, so it no longer decides anything. Its results stay on record.

**What was already known.** The program counts (about 14 of 20 in total R2 from the network's own output, at most 8 for any linear readout), the shuffled-cells results, and that a flexible decoder gets 15.7 of 20 from the network's activations and 13.7 from PCA scores on real cells. The definitions and the cutoff below are the papers' own.

## Test 1. Prieto et al., ICLR 2026

"From Data Statistics to Feature Geometry: How Correlations Shape Superposition" (https://arxiv.org/abs/2603.09972). Their network is the marrow network: tied weights, a linear encoder, a ReLU output with a bias, squared error (their Section 2.2 and `text_bows/train_autoencoder.py`). Their inputs are word counts from real text, with every word a known feature. Ours are genes.

- **Recovery (their Eq. 1):** R2 = 1 - mean squared error / variance, for each feature, on held-out samples (here, cells from held-out donors).
- **Cutoff:** 0.5, the one they use in Section 4.
- **Definition 1, superposition:** features recovered by some decoder whose directions are not all orthogonal. More than eight recovered genes cannot be orthogonal in eight dimensions.
- **Definition 2, linear superposition:** a linear decoder is enough. As in their Appendix A, the linear decoder is trained from scratch on the frozen activations of the training cells.
- **Definition 3, nonlinear superposition:** some decoder reaches the cutoff and no linear decoder does. To cover "no linear decoder", a gene also has to fail with the best linear decoder fitted on the test cells themselves.
- **Single-feature recovery (their Fig. 5 and `validation_vs_singleword_r2.py`):** the same R2 when one gene is switched on alone. High recovery in real cells with low recovery alone means the gene is rebuilt from correlated genes ("constructive interference").

**Networks:** all 360 saved marrow networks (40 seeds, 3 folds, 3 conditions). For comparison, the same network with a linear output (their linear baseline) and PCA.

**Answers.**
- *Superposition:* yes if more than eight genes are recovered in every network. Otherwise no.
- *Nonlinear superposition:* yes if some genes meet Definition 3 in every network, and the number averages above zero in every fold and condition with its 95% interval above zero. Otherwise no.
- The same definitions are applied to the 20 gene programs, since the authors state that they "apply to any features".

## Test 2. Bereska et al., Transactions on Machine Learning Research, December 2025

"Superposition as Lossy Compression: Measure with Sparse Autoencoders and Connect to Adversarial Vulnerability" (https://arxiv.org/abs/2512.13568), a journal paper.

- **Sparse autoencoder (their Eqs. 3 to 5, Appendix B.6):** tied weights, ReLU, no decoder bias, squared error + 0.1 x L1, dictionary 4 times the layer width (32), Adam at 0.001, batches of 128, up to 800 epochs with early stopping (patience 50), 10,000 test-set samples, three starts.
- **Effective features (their Eqs. 6 and 7):** each feature's share of total activation, then F = exp(entropy).
- **Superposition (their Eq. 8):** F / N, with N = 8 neurons. "Superposition occurs when this count exceeds the layer's actual dimension."
- **Their advice:** compare networks "analyzed under identical configurations". So the linear-output network and PCA get the same treatment.

First, their own validation is repeated to check the code: toy networks with 20 features and 5 neurons, where they report a correlation of 0.94 between this measure and the one read from the weights.

The paper does not say whether activations are centered or scaled. Both are run: as they are, and centered with a mean squared norm of one.

**Answer.** Yes if F / N is above 1 in every fold. If the two ways of scaling disagree, this test does not decide and the answer rests on Test 1.

## A measure that is not used

The weight-based count of Elhage et al. (2022), squared weight norm divided by the number of neurons, was computed first. It gives about 20 for the saved networks, but also about 9 for networks trained on dense programs, where superposition of programs is impossible. Bereska et al. warn that it "lacks scale invariance". It cannot decide the question here.
