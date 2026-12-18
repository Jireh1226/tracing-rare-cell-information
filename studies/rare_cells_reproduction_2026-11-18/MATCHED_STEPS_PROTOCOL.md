# Separating loss weighting from checkpoint selection

The running experiment's development curves show that reweighted fits often
select earlier checkpoints than uniform fits. Before interpreting their
geometry contrasts, add a matched-optimization sensitivity. This responds to
validation behavior, without selecting on the new test contrasts.

Use exactly the saved 0.5% samples and weights, genes and seed-specific paired
initialization in each of four folds and three seeds. Compare uniform and
reweighted loss with the same initial learning rate, taken from that fold's
high-condition seed-0 validation selection. Use Adam, batch 1,024, identical
minibatch orders, and halve the rate at epochs 200 and 400 in both arms.
There is no adaptive scheduler or early stopping in this control. Save epochs
100, 400 and 800 without selecting among them using test results.

The primary sensitivity is weighted-minus-low at epoch 800. Earlier checkpoints
describe the trajectory. Compute the same all-gene geometry and held-out marker
reconstruction/component-removal measurements. No extra classifier search is
needed for this optimizer control. If the geometry difference persists under
matched steps, it cannot be explained solely by different stopping times or
learning-rate schedules. If it does not, describe the validation-selected
effect as dependent on the training procedure. This remains an exploratory
control, not proof of biological superposition.

Hash sources before fitting. Independently verify that each pair shares
samples, initial weights, permutations and learning-rate history; recompute
saved marker scores and geometry. Preserve the earlier results and every
checkpoint. Both signs and nulls are reported. Stop after these 24 fits and
their audit; no further optimization grid follows from an inconvenient result.
