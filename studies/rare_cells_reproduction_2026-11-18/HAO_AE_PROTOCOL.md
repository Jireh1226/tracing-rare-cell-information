# Autoencoder follow up on the T cell dataset

This follows the expression/PCA experiment using exactly its donor partitions,
gene filters and reserved classifier cells. It asks whether our tied ReLU
autoencoder preserves the same distinctions as the input expression, and
whether a linear or nonlinear readout can identify them. The original cDC2
hypotheses remain unchanged. This extension examines a published example of
subtle populations before adding any rarity or loss-weight intervention.

The model is x_hat = ReLU((x W^T) W + b), with widths 20 and 50 matching the
PCA conditions. Minimize mean squared reconstruction error over fitting cells
and genes. Initialize W independently with variance 1/G and b at zero. The
bottleneck supplies the model's capacity restriction; no additional sparsity
penalty or label-informed marker selection is introduced.

For each fold and width, use seed 0 to select Adam's initial learning rate
from {0.0003, 0.001, 0.003} by validation-donor mean MSE. Batch size is 1,024,
weight decay is zero, and minibatch order is paired across learning rates.
Halve the rate when training MSE plateaus for five epochs (relative tolerance
0.0001), down to 0.00001. Evaluate validation MSE every five epochs. Select
the lowest-validation-MSE checkpoint, stopping after 30 epochs without an
improvement, after a minimum of 40 epochs. Initial cap is 200 epochs.

If the selected checkpoint is in the final 20 epochs at the 200-epoch cap,
continue that candidate to at most 400 epochs, starting with half its current
learning rate. If the best initial rate is at a boundary, test one adjacent
rate (divide/multiply by three). Log all attempts and remaining boundaries.
The two other seeds reuse the chosen initial rate but select their own
checkpoints using the same validation rule. This reduces repeated tuning
without treating seed 0 as an independent performance estimate.

The ten-epoch fitting-only compute check took 1.47 seconds of training after
data loading on RTX 6000 Ada. The planned base search has 24 seed-0 candidates
(4 folds x 2 widths x 3 rates) and 16 selected-rate refits. Boundary and
convergence extensions are declared above; actual cost will be reported.
This is a measured estimate, not a promise that all fits converge quickly.

Use the existing six-configuration logistic and neural readout searches,
including their validation-only boundary extensions. Save checkpoints,
learning curves, train/validation reconstruction losses, selected settings,
gene-direction norms, and held-out probabilities. Test-donor reconstruction
and classification are computed only after selection. The main comparison
is AE minus expression AP on the same donor and seed. Also report AE minus
same-width PCA, and MSE relative to the training-mean predictor. These
comparisons measure accessibility and reconstruction, not superposition.

Apply the same -0.02 AP effect-size rule and paired donor intervals as the
first pass. If a deficit occurs, distinguish gene selection, reconstruction
optimization and readout limitations before attributing it to loss of rare
information. If it does not occur, retain that outcome rather than adjusting
the population or parameters until a deficit appears. Geometry and controlled
rarity interventions require a subsequent explicit mechanism specification.
