# Separating optimization and readout limitations

The full-label linear check found a gamma-delta accessibility gap: input AP
0.864, PCA50 0.588, and AE50 0.732. These are exploratory donor-held-out
results. They do not establish that the AE erased information, since a
nonlinear classifier could use the embedding differently.

Two specific controls complete this stage. First, the development-only
initialization screen crossed its predefined threshold. Fit a PCA-initialized
AE at each width and fold using seed 0, the initial learning rate already
selected for the corresponding random-initialization AE, and the same batch,
learning-rate schedule and stopping rules. Include epoch zero as an eligible
validation checkpoint. This changes initialization, not architecture or loss.
Use the same original fitting cells and genes. Retain the random fits.

Second, fit the existing 64-unit neural readout with all fitting-donor labels,
on input expression, refined PCA20/50, original AE20/50, and the two
PCA-initialized AE embeddings. Use the existing six-configuration neural
validation search and its one learning-rate boundary extension, with uniform
weights because labels are not oversampled. Full-batch fitting now averages
over all fitting cells. The representation and readout still exclude every
validation/test donor. Save the best validation checkpoint and all curves.
Also fit full-label linear readouts on the two new AE embeddings using the
already validated GPU logistic solver and the same C search.

This is a seed-0 sensitivity on the same eight donors. Compare each neural
embedding readout with the neural input-expression readout, and also show
the linear comparisons. Report paired donor intervals and all targets/widths.
The 500-label and all-label conditions are not independent replications.

If nonlinear readouts close the linear gap, the tested embedding retains
information that its linear readout did not use as effectively. If improving
initialization closes the gap, optimization contributed to the original
deficit. If neither does, there is an accessibility deficit across these
tested readouts and initializations; it still is not an information-theoretic
proof of erasure. If lower reconstruction error coexists with worse cell
identification, reconstruction and the biological endpoint are misaligned.
None of these outcomes alone establishes superposition or replaces original H1.
