# Secondary accessibility checks

14 November 2026. Written before any secondary biological readout results.
These comparisons follow the existing optional SCA/TopK design and cannot change
the H1/H2 interpretation or select a replacement primary model.

Run on the 60 uniformly trained ReLU representations: three folds, five seeds,
two selected widths and two frequencies. Do not add a re-encoding grid to the
linear baseline or the weighted condition. Input-space classifiers and saved
checkpoint trajectories are separate, already planned diagnostics.

For each fixed representation, standardize coordinates using its exact 20,000
representation-training cells. Fit an encoder to 256 ReLU features and a linear
decoder back to the standardized input. The sparse arm retains at most k active
features, with k in {d/8, d/4, d/2}. The dense arm removes only this restriction.
Initialize the decoder with independent Normal(0, variance 1/d) entries and
the encoder with its transpose, then train the two matrices independently.
Biases start at zero. Use Adam, learning rate .001, batch 512, 100 epochs, no
weight decay, no feature resampling or decoder normalization. Choose the earliest
minimum-validation-reconstruction checkpoint. These numerical choices implement
the existing 100-epoch secondary plan; they are not selected from test AP.

The random dense and random TopK arms use the same seeded, fixed initial encoder
matrix as their learned counterparts. Log training-pool dead features at every
epoch, selected validation loss, gradient norm and runtime. No rescue run is
substituted if features die. Learned weights and selectors are saved.

Fit separate L2-logistic readouts on the same reserved 500 labels; each arm gets
nine validation configurations. Learned sparse and random TopK cross the three
k values with C={.01,1,100}; learned dense and random dense use the original nine
log-spaced C values. Standardization for the logistic readout uses only the 500
labels' feature rows. Select by validation cDC2-versus-Pre-cDC AP, with first
listed configuration breaking exact ties. Use L-BFGS, tolerance 1e-6, 5,000
iterations; a cap hit is repeated once at 20,000 before any held-out outcomes.
Preserve both attempts. Persistent nonconvergence is a failed configuration.

Hold all test outcomes until the full secondary selection stage is done. Report
each arm's donor AP and paired differences from the original linear readout.
Learned-sparse versus dense and random TopK comparisons are required for any
claim specific to learned sparsity. Do not treat an MLP as an information ceiling.

Budget: measure all four re-encoding arms on one fold-0/seed-0/low-frequency
representation at each selected width before looking at test AP. Include their
readout fitting time. Bound the 60-representation total by 1.5 times the larger
measured time times 60. Cap this secondary work at eight hours of single-GPU
wall time. If the estimate exceeds the cap, omit the entire matched grid rather
than keep only a favorable arm. CPU SCA is subject to its independent four-hour
gate in SCA_IMPLEMENTATION_NOTE.md. No timing decision depends on classification
outcomes. Main fits keep priority and use the GPU sequentially.

The SCA implementation uses the paper equations rather than the released code.
If its CPU gate passes, it uses these same two uniform conditions and selected
widths with a validation-selected MLP on the same labels, then fixed held-out
linear projection. This is a whole-procedure comparison, not an objective-only
ablation. Its classifier cost counts toward the eight-hour secondary allowance.
If the combined projection exceeds eight hours but the re-encoding grid alone
fits, retain all four matched re-encoding arms and postpone all SCA readout
comparisons. This priority is set before secondary readout timing or results.
The tested readout routine also fits a linear SCA reference; it is descriptive,
does not replace the specified MLP, and its runtime is included in the gate.
