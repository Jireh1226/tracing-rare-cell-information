# Research specification: final phase of "Tracing Rare-Cell Information Under Compression"

Draft 1, 4 December 2026. Jireh Katebe and Tyler Nguyen, CS 6362.

**Status: accepted by Jireh Katebe on 4 December 2026 (section 13). Tyler Nguyen's
agreement is still to be recorded.** Its SHA-256 at acceptance and the date are in `FREEZE.txt`. After that, a change is made only as a dated entry in section 14 that
says what changed, why, and which outcomes had been seen at that time.

This file is the page of record for the final phase. Reasoning and derivations are in
`DESIGN.md`, literature and data sets in `SOURCES.md`, pilot checks in
`pilot/PILOT_RESULTS.md`. Where those files differ from this one, this one holds.

## 1. Why this phase exists

The instructor's feedback on the midway report made two requests.

1. Go beyond detecting that compression loses rare cells, which is well studied. Develop a
   probabilistic framework that relates population frequency, compression and rare-cell
   error. It should give guidance on the embedding dimension or the loss weights, and it
   should keep information lost from the representation separate from information that is
   retained but poorly reconstructed by the decoder.
2. Use stronger biological ground truth: populations identified by protein measurements,
   pathology annotation or another validated assay, with spatial data as a possible source
   of anatomical context.

The three questions of this phase:

- **Q1, prediction.** Do a population's loss share, its number of distinct training cells
  and the code dimension predict when a compressed code stops describing unseen cells of
  that population?
- **Q2, guidance.** Does that prediction give a usable rule for the loss weight and the
  code dimension?
- **Q3, ground truth.** Do the findings hold for populations defined by an assay that is
  independent of the RNA the model sees?

The decisions already reported stay as they are: H1 unresolved, H2 contradicted, H3
supported on 64 new donors. Nothing already run is changed or re-run to alter them.

**Stage of the research.** Exploration ended with the pilot. This phase is confirmatory for
the claims in section 7 and descriptive for everything else. A result found outside
section 7 is reported as exploratory and is labelled that way.

## 2. What "done" means

The phase is complete when all of these exist:

1. `FREEZE.txt` with the contents listed in section 5, completed before any new fit is
   evaluated.
2. A verdict (supported, contradicted or unresolved) for every claim in section 7 whose
   stage was run, printed by `verdicts.py` from the result files.
3. The sensitivity checks of section 8 for every supported or contradicted claim.
4. `LOG.md` with one entry per run, including failed and abandoned runs.
5. One review of the results against this file (section 11, rule 4).
6. The final report, with each claim worded as in section 7 for the verdict it received.

Stages 1 and 2 are the minimum complete answer to both requests. Stages 3 and 4 follow the
cut rules in section 10.

## 3. Fixed terms

| Term | Definition used everywhere in this phase |
|---|---|
| Target population | The cells selected by the independent assay (section 6). All other cells are background. |
| Unit | One donor fold and one sample draw. There are 4 folds and 3 draws, so 12 units per population. |
| Loss share, π | The target cells' share of the total reconstruction-loss weight in the training sample. Without weights it equals the population share. |
| Share of one target cell, s | π divided by the number of distinct target cells in the training sample, n₁. |
| Code dimension, d | Number of values the encoder keeps per cell. |
| Spread of the target, τ² | Mean squared distance of the training target cells from their own mean, over all genes. |
| Discarded eigenvalue, λ_{d+1} | The (d+1)-th eigenvalue of the unweighted covariance of the same training sample. |
| **Memorisation index, m** | m = s · τ² / λ_{d+1}. It compares the variance one weighted cell adds with the first direction the code discards. |
| Separation | Mahalanobis distance between the mean code of target cells and of other cells, with the pooled covariance of the two groups. Squared separation is reduced by d · (1/n_target + 1/n_other) to remove the small-sample bias found in the pilot, with a floor of zero. |
| Fitted cells | Cells in the training sample of the model being evaluated. |
| Unseen cells | Cells of the same fitting donors that are in no training sample of that unit. |
| **Gap ratio, G** | Separation of fitted cells divided by separation of unseen cells, both bias-corrected. G near 1 means the code describes unseen cells as it describes fitted ones. |
| Memorised | G above 1.25. |
| Identification | Average precision (AP) of the existing logistic readout of the code on test donors, penalty chosen on validation donors, averaged with equal weight per test donor. AP is compared only within a fold. |
| Readout error | Squared error of the existing ridge readout (joint three-marker fit, penalty chosen on validation donors) on test-donor target cells, averaged over the three markers within donor, equal weight per donor. |
| Decoder error | The same quantity for the model's own tied decoder. |
| Decoder excess | Decoder error minus readout error for the same code. |
| D | [decoder error(weighted) − decoder error(uniform)] − [readout error(weighted) − readout error(uniform)], as in the Step 3 protocol. |

Identification, readout error, decoder error and superposition are separate outcomes and
are never merged into one score.

Why the input has no separate error term: the marker genes are part of the input, so a
predictor that sees the full input has zero error. The readout error is therefore the
information lost by the representation, as accessible to a ridge readout. The decoder
excess is the information that is retained and poorly reconstructed.

## 4. The framework under test

| Part | Statement | Status |
|---|---|---|
| A. Frequency at evaluation | At prevalence q and recall R, precision = qR / (qR + (1 − q) · FPR(R)). | Exact. Used to report precision at fixed prevalences. Not tested. |
| B. Frequency in training | The weighted covariance is the within-group covariance plus π(1 − π) times the outer product of the mean difference. A linear code keeps its d leading directions, and the separation they retain has a closed form. | Exact for a fitted linear code (checked numerically to 2 × 10⁻¹⁵). As a prediction from natural-frequency statistics it failed once in the pilot. Descriptive in this phase. |
| C. Few distinct cells | A weighted cell is treated as noise while m is small. As m approaches 1 the code spends dimensions on individual cells, and fitted cells stop resembling unseen cells. | Our derivation from standard high-dimensional results. **Tested by F1 to F4.** |
| D. Encoder against decoder | Decoder error = readout error + decoder excess. | Measured split. **Tested by D1 and D2.** |

Two rules follow from Part C for a tolerated index m_safe:

    largest safe loss share:         π_safe = m_safe · n₁ · λ_{d+1} / τ²
    distinct cells needed for π:     n₁ ≥ π · τ² / (m_safe · λ_{d+1})

Provisional bands from the pilot: **safe** when m ≤ 0.4, **unsafe** when m ≥ 0.9. Between
the two the pilot gives no basis for a call, so those conditions are reported and not
scored. Basis: on the saved fits, G was about 1.0 to 1.1 at m of 0.11 to 0.43 and 1.9 to
3.4 at m of 1.06 to 2.15. In synthetic Gaussian data the fitted-to-unseen difference was
13% at m = 0.32 and 25% at m = 0.63, with no sharp threshold.

The gap has a second source: the mean difference is estimated from few cells. In the
pilot, the unweighted condition with 140 cells at a 5% share (B) had G of about 1.09,
which bounds this source at that count. The 1.25 threshold sits above it.

What is claimed as new: a synthesis of known results with one derived index, applied and
tested. A search of about fifteen queries found no prior rule of this kind. It was not a
systematic review.

## 5. Stages

| Stage | Content | Cost | Needs approval |
|---|---|---|---|
| 1. Freeze | Calibration on the 288 saved fits and on synthetic data. No new fit. | CPU, 1 day | No |
| 2. Protein-defined blood T cells | Main experiment (section 6). | About 15 GPU-hours, cap 20 | **Yes** |
| 3. Bone marrow, cDC2 by CD1c protein | Second tissue and cohort (Luecken et al. 2021, GSE194122). | 587 MB download, about 3 GPU-hours, cap 5 | **Yes** |
| 4. Kidney cancer sections, pathology-annotated structures | Spatial add-on (Meylan et al. 2022, GSE175540). | 0.35 GB download, under 1 GPU-hour | **Yes** |

### Stage 1: what it may and may not do

It may, once, and using only the saved published-label fits and synthetic data:

- set the final values of the two band edges and of the 1.25 threshold;
- revise the index formula one time, if the saved fits at d = 5, 10, 25 and 50 (available
  from the saved components) show that its dependence on dimension is wrong;
- try at most two further forms of the Part B prediction. A form is kept only if its
  median absolute relative error is at most 15% and its rank correlation with measured
  unseen-cell separation within a unit is at least 0.8. A kept form is reported in Stage 2
  with those two numbers and no verdict.

It may not look at any fit made with protein labels, and it ends after one working day.
Nothing in sections 3, 4 or 7 changes after the freeze.

`FREEZE.txt` is completed before the Stage 2 grid is launched and holds:

- the SHA-256 of this file, of the grid script, of `verdicts.py` and of the three input
  data files;
- the gate threshold of each donor and the identifiers of the gated cells;
- the cell identifiers of every training sample;
- the index and band of every condition in every unit, which are the predictions;
- the final band edges and gap threshold, and the index formula if it was revised;
- the timing check (fits only, nothing held out is evaluated).

## 6. Stage 2 design, fixed here

**Data.** The Hao 2021 blood T cells already on Jarvis: 73,259 cells, 8 donors, 21,522
genes, log1p of counts per million. The same four donor folds, sampler, readouts and
metrics as Step 2.

**Labels, from protein only.** Per donor, the threshold is the minimum of a kernel density
estimate (bandwidth 0.15) inside a fixed window of the centred log-ratio antibody value.

| Population | Rule | Cells |
|---|---|---|
| Vδ2⁺ gamma-delta T cells | Vδ2 antibody above its density minimum, window 0.5 to 2.75 | 1,619 |
| MAIT cells | Vα7.2 antibody above its density minimum (window −0.75 to 1.25) and CD161 above the density minimum among Vα7.2⁺ cells (window −0.5 to 1.5) | 2,712 |

The rule was chosen on protein histograms before any fit. Thresholds use no RNA and no
outcome. Published labels are used only to stratify the background sample, as before.

**Samples per unit.** Nested target cells 50 ⊂ 140 ⊂ 280 ⊂ 500, drawn by donor. Background
drawn by donor and type. Every fold has at least 557 target cells in the pool, so at least
57 unseen target cells remain.

**Conditions per unit.**

| Group | Conditions | Index m at d = 50 (pilot values, published labels) |
|---|---|---|
| Earlier six | A (140 of 28,000), AW (A at 5% loss share), B (140 of 2,800), C (50 of 10,000), CW (C at 5%), E (500 of 10,000) | 0.11, 1.06, 0.43, 0.22, 2.15, 0.22 |
| Weight series | 140 cells in 28,000 at loss share 0.5, 1, 2, 5, 10, 20% | 0.11, 0.21, 0.42, 1.06, 2.1, 4.2 |
| Count series | 5% loss share in 28,000 cells with 50, 140, 280, 500 target cells | 3.0, 1.06, 0.53, 0.30 |
| Dimension series | d = 5, 10, 25, 50, 100, 200 for three samples: 140 cells at 0.5%, 140 at 5%, 500 at 5% | 140 at 5%: 0.30, 0.50, 0.92, 1.06, 1.12, 1.19. 500 at 5%: 0.08 to 0.33. 140 at 0.5%: 0.03 to 0.12 |
| Control | 140 randomly chosen background cells at 5% loss share, d = 50 | about 1 |

The index and band of every condition are recomputed per unit from the protein-labelled
training sample and written to `FREEZE.txt` before fitting. The values above only show
where the conditions are expected to fall.

**Models.** Exact weighted PCA, and the tied ReLU autoencoder started from it (Adam,
rate 3 × 10⁻⁴, batch 1,024, 11.2 million cell presentations; the 400-epoch checkpoint as
sensitivity where the sample size differs from 28,000). No search over architecture or
training settings.

**Markers.** As before: TRGV9, TRDV2, TRDC for Vδ2⁺ cells; SLC4A10, TRAV1-2, LTK for MAIT.

**Uncompressed reference.** The same logistic readout on all genes, trained on the same
cells and labels, once per unit and population. If it cannot be fitted with the existing
readout within one hour of work, the 200-dimensional natural-frequency PCA code is the
reference and the report says so.

**Size.** Per unit: 14 PCA decompositions and 29 ReLU fits, plus 3 fits with the gating
genes removed. 24 units: about 770 ReLU fits, about 15 GPU-hours at the 70 seconds per
condition measured at d = 50. Fits at d = 100 and 200 will be slower and are timed before
launch. If the timing check predicts more than 20 GPU-hours, the ReLU fits at d = 200 are
dropped (PCA still covers d = 200) and this is entered in section 14 before launch. One
run of the grid.

## 7. Acceptance: the claims and their decision rules

**General rule.** A claim names what "as predicted in a unit" means. Then:

- **Supported:** as predicted in at least 10 of the 12 units, and the mean over draws of
  the same quantity meets the same condition in all four folds.
- **Contradicted:** the opposite in at least 10 of the 12 units.
- **Unresolved:** anything else.

This is a decision rule fixed in advance. No p-value is attached to it, because folds
share donors and draws share cells. Verdicts are given per population and per model.
All three verdicts are acceptable results. A claim's wording in the report follows its
verdict.

For F1 to F4, the claim as a whole is supported when PCA is supported in both
populations, contradicted when PCA is contradicted in either, and unresolved otherwise.
The ReLU model gets its own line with the same rules: it answers whether the linear
analysis describes the nonlinear model. For D1 and D2 the ReLU model is the primary line
and PCA is reported beside it.

### Ground truth (Q3)

| ID | Claim | As predicted in a unit | What the outcomes separate |
|---|---|---|---|
| G1 | The loss-share effect on identification holds under protein labels. | (a) Vδ2⁺: AP at a 5% loss share minus AP at 0.5%, same 140 cells, is positive. (b) MAIT, ReLU model: the same difference is zero or negative. | A property of the population against a property of the published label, which mixed Vδ2⁺ and Vδ2⁻ cells and was made partly from RNA. |
| G2 | Compression obscures a protein-verified population at natural frequency. | For each d, at 0.5% with no weights: AP of the reference minus AP of the d-dimensional code is above 0.05. "Obscured at d" if so in at least 10 of 12 units and all four fold means; "retained at d" if the difference is at most 0.05 in at least 10 of 12; otherwise unresolved at d. | Loss caused by the code dimension against loss already present in the full input. The sample, labels and readout are the same on both sides. The 0.05 margin exceeds the largest draw-to-draw spread seen in Step 2 (0.043). |

The Vδ2⁺ population is narrower than the published gamma-delta label and may be easier to
identify. A retained Vδ2⁺ population at d = 50 is a possible outcome and is reported as
such.

### Framework (Q1)

| ID | Claim | As predicted in a unit | What the outcomes separate |
|---|---|---|---|
| F1 | The gap grows with loss share at a fixed number of cells. | Weight series: rank correlation between loss share and G is at least 0.8. | Memorisation driven by weights against a gap unrelated to weights. |
| F2 | The gap shrinks with the number of distinct cells at a fixed loss share. | Count series: rank correlation between count and G is at most −0.8. | Memorisation of individual cells against an effect of the loss share itself, which predicts the same gap at every count. |
| F3 | The gap depends on the code dimension as the index says. | 140 cells at 5%: G at d = 5 and G at d = 10 are each below G at d = 50. | The index against the share of one cell alone, which predicts the same gap at every dimension. |
| F4 | The frozen bands tell memorised from non-memorised weighted conditions. | Scored over weighted conditions in the safe or unsafe band, the 12 units of a population pooled. Correct means safe with G ≤ 1.25 or unsafe with G > 1.25. **Supported:** at least 90% correct overall and at least 80% in each band. **Contradicted:** under 50% in either band. Otherwise unresolved. | A usable tolerance against an index that orders conditions and cannot place a threshold. |

### Encoder against decoder (Q1)

| ID | Claim | As predicted in a unit | What the outcomes separate |
|---|---|---|---|
| D1 | Weighting helps a trained readout more than it helps the model's own decoder (H3) under protein labels. | D is positive for 140 cells at 5% against 0.5%. | Information retained and poorly reconstructed against a decoder and readout that move together. |
| D2 | Distinct cells improve the decoder and weight on few cells does not. | Decoder error with 500 cells at 5% is below decoder error with 140 cells at 5%, and below decoder error with 140 cells at 0.5%. | Decoder error set by loss share alone (500 equals 140 at 5%); any weighting harms the tied decoder (500 at 5% no better than 0.5%); distinct cells are what help (as predicted). |

### Guidance (Q2)

No extra experiment. The form of the guidance in the report is set by the verdicts:

| Verdicts | What the report states |
|---|---|
| F2, F3, F4 and D2 supported, and M1 supported in marrow | The two rules of section 4 as guidance tested in two tissues. |
| The same in blood, marrow not run or unresolved | The rules as calibrated on one data set and untested elsewhere. |
| F3 not supported | The rules at d = 50 only. Dimension guidance comes from the measured dimension series (G2), with no formula. |
| F2 or F4 contradicted | No rule. The measured curves are reported and the index is reported as failed. |

The guidance is a trade-off and is written as one: a loss share above π_safe can still
raise identification by a supervised readout, while the model's own decoder and the
geometry of the fitted cells stop describing unseen cells.

### Wording fixed in advance

x, y and n stand for the measured values.

| ID | If supported | If contradicted |
|---|---|---|
| G1 | With populations defined by surface protein alone, a 5% loss share raised identification of Vδ2⁺ cells on held-out donors in n of 12 units (mean x) and did not raise identification of MAIT cells. | With protein-defined labels the loss-share effect on Vδ2⁺ identification was absent (n of 12). The earlier effect depended on the published gamma-delta label. |
| G2 | At 0.5% of training cells, protein-defined [population] was identified with AP x from all genes and y from a d-dimensional code. It was obscured up to d = a and retained from d = b. | Protein-defined [population] was retained at every tested dimension. Compression to these dimensions did not obscure it. |
| F1 | The fitted-to-unseen gap rose with loss share in n of 12 units. | The gap did not follow loss share (n of 12). |
| F2 | At a 5% loss share the gap fell as distinct cells rose from 50 to 500 (n of 12), so the loss is tied to individual cells. | The gap was the same at every cell count (n of 12), which points to the loss share itself. |
| F3 | The same weighted sample was memorised at d = 50 and far less at d = 5 and 10 (n of 12), as the index predicts. | The gap did not depend on dimension as predicted (n of 12). The index reduces to the share of one cell. |
| F4 | Bands fixed in advance classified x% of weighted conditions correctly (y% safe, z% unsafe). | The bands failed (x% safe, y% unsafe). The index orders conditions and gives no tolerance. |
| D1 | With protein labels, weighting lowered readout error more than decoder error in n of 12 units (mean D = x). | Decoder and readout error moved together under weighting (n of 12). H3 did not extend to protein-defined labels. |
| D2 | At the same loss share, 500 distinct cells gave decoder error x against y for 140 cells and z at natural frequency (n of 12). | Decoder error at 5% did not depend on the number of distinct cells (n of 12). |

If unresolved: "The data do not settle [claim]: n of 12 units went in the predicted
direction, with fold means [four values]."

### Stage 3 claims (marrow), if run

Four sites, one held out at a time, three draws each. A site counts as predicted when its
mean over draws does. **Supported:** all four sites. **Contradicted:** the opposite in all
four. Otherwise unresolved.

| ID | Claim | As predicted for a site |
|---|---|---|
| M1 | The frozen bands transfer to a new tissue and cohort. | With the index computed from the marrow training batches only, at least 90% of scored weighted conditions are classified correctly. |
| M2 | Compression obscures CD1c-defined cDC2 at natural frequency. | The G2 rule at d = 5, 10, 50 and 200. |
| M3 | D1 in marrow. | D is positive for the 5% against the natural-frequency fit. |

Conditions: natural frequency, loss share at π_safe, and 5%, at d = 5, 10, 50 and 200.
Markers, fixed now before the data are opened: CD1C, FCER1A, CLEC10A. A one-page addendum
with the gate, the cell counts and the index of every condition is hashed before any
marrow fit. The addendum cannot change a claim or a rule in this file. A site with fewer
than 50 unseen target cells makes M1 unresolved for that site.

### Stage 4 (spatial), if run

Descriptive, with no verdict. Before any fit, an addendum states the framework's
prediction for retention at 0.5% and at natural frequency, and the comparison of interior
against border spots. Results are reported whatever they show, with the words "consistent
with the prediction" or "not consistent with it". The original paper's annotation method
has to be read before the annotation is described in the report.

## 8. Checks that try to break each result

Each supported or contradicted verdict is recomputed under the checks that apply to it. A
verdict that changes is reported in the same sentence as "sensitive to [check]".

| Check | Applies to | What it rules out |
|---|---|---|
| K1. Random-cell control: 140 random background cells at 5% | F1 to F4 | That the dimensions taken under weighting need a real population. Expected: the random cells take a similar number of dimensions, and their AP on test donors is at chance. |
| K2. Gating genes (TRDV2, TRAV1-2, KLRB1) removed from the input | G1, G2 | That the code only passes through the transcript of the gating protein. Judged on identification. |
| K3. Cells within 0.25 of a gate threshold dropped from evaluation | G1, G2 | That the result depends on cells near the gate. |
| K4. 400-epoch ReLU checkpoint | Conditions B, C, CW, E | That a ReLU result depends on the training-exposure rule. |
| K5. Ridge readout clipped at zero | D1, D2 | That the decoder's output threshold explains the difference from a linear readout. |
| K6. G computed against validation donors | F1 to F4 | That the gap is specific to the unseen cells chosen. |

## 9. When a run counts

A run enters the results only if all of these hold. `verdicts.py` checks them.

1. `FREEZE.txt` predates the run and every hashed file is unchanged after it.
2. Code-path check: conditions A and AW of draw 0 with published labels, run through the
   new script, reproduce the Step 2 values to six digits.
3. Training, validation and test donors share no donor and no cell.
4. Exact PCA residual below 10⁻⁸.
5. GPU ownership was checked before launch and one job ran per GPU.
6. A crashed run is re-run with identical settings and both are logged.

Guards against the four common failures in machine-assisted research (Luo et al. 2025):

| Failure | Guard here |
|---|---|
| Choosing the data set after seeing results | Data sets and the reasons for them were recorded in `SOURCES.md` before any fit. |
| Leakage | Splits by donor, site or patient. Gates use protein only. Test donors are read once, by the frozen evaluation. |
| Metric misuse | AP compared only within a fold. Three outcomes kept separate. Precision also given at fixed prevalences of 0.5% and 5% through Part A. |
| Selection after the fact | Rules, bands and `verdicts.py` are hashed before fitting. Test outcomes select nothing: no checkpoint, marker, preprocessing or setting. |

## 10. Stop rule, cut rules and schedule

**Stop rule.** After the stages in section 5, no experiment is added unless a claim in
section 7 cannot receive any of its three verdicts, for example because a run could not be
completed. An unresolved verdict is a result and does not justify a new experiment.
Nothing is added because an interval crosses zero.

**Cut rules.** The due date is not yet known to this file (section 13).

1. The last three days before the due date are for writing. No fit starts in them.
2. If fewer than four days remain before that window when the spec is accepted, Stage 2
   drops the ReLU fits at dimensions other than 50 (PCA covers every dimension from one
   decomposition). That is about 8 GPU-hours.
3. Stage 3 starts only if four days remain before the writing window once Stage 2 has its
   verdicts.
4. Stage 4 starts only if two further days remain after Stage 3. It is the first to go.

**Schedule in working days from acceptance.**

| Day | Work |
|---|---|
| 1 | Stage 1. `FREEZE.txt`. `verdicts.py` written and tested on the saved fits. Report skeleton with empty tables. |
| 2 | Stage 2 script, code-path check, timing check, launch. |
| 3 | Verdicts and tables. Sensitivity checks. |
| 4 | Review round. Results section drafted. |
| 5 to 7 | Stage 3 if the cut rules allow. |
| 8 to 9 | Stage 4 if the cut rules allow. |

## 11. Working rules for both authors and both AI tools

Each rule answers a failure seen in this project or documented in the sources of
section 15.

1. **One page first.** Every session of either tool starts by reading this file, then
   `LOG.md` and `TODO.md`. A request that conflicts with this file is flagged before any
   work is done. After a tool's context has been summarised it reads the three files again
   before proposing anything, because agents return to approaches that already failed
   (Zimmer et al. 2026).
2. **One implementation of record.** The pipeline on Jarvis under
   `framework_groundtruth_2026-12-04/`, built on the Step 2 scripts. The other tool
   reviews it against this file. A second implementation is written only as a declared
   check of one named number. Two independent implementations of H1 and H2 with no shared
   specification are why that difference is still open.
3. **A log, and nothing outside it.** `LOG.md` gets one entry per run: date, command,
   script hash, output path, one line of result. Failed and abandoned runs are entered. A
   number that is not in a result file named in the log does not go in the report (Zimmer
   et al. 2026). `TODO.md` holds the next open item.
4. **Bounded review.** A review is run in a fresh session against sections 3, 7 and 9, with
   this request: "List only (1) a number that does not match its source file, (2) a claim
   stronger than its verdict, (3) a rule in section 9 that was not met. Give the file and
   line for each. If there is none, say none." Two rounds at most per deliverable. A finding
   is acted on only if it changes a number, a verdict or a sentence from section 7. A
   reviewer asked to find problems always finds some (Anthropic, Best practices for Claude
   Code).
5. **Ask for evidence.** A claim from a tool is checked by asking for the command and its
   output, or the file and line. "Are you sure?" is avoided, because that question made
   models abandon correct answers (Sharma et al. 2023). Questions are asked without the
   expected answer in them.
6. **Each result with its best attempt to break it.** Section 8 is run before a result is
   written up. Two agents given opposite goals reached opposite defensible conclusions
   from the same data (Fa and Culjak 2026).
7. **One variable per experiment,** and every test names the explanations its outcomes
   separate (Platt 1964). Section 7 does this for each claim.
8. **Formulas and citations are verified before use.** A formula is checked numerically. A
   source marked "Not read" in `SOURCES.md` is read before it is cited.
9. **Time is measured.** Progress is judged against the schedule in section 10. Developers
   in a controlled trial believed AI help made them faster while it made them slower
   (Becker et al. 2025).
10. **The report is written alongside.** The skeleton with empty tables exists on day 1, and
    the two authors read `LOG.md` together at the end of each stage (Nanda 2025; Schulman
    2020).

Carried over unchanged: new dated folders only; original results are never modified; no
other user's job is disturbed; all code is ours and only standard libraries are used; a
major download, a new long GPU grid, restricted data or a change of scope needs approval
first.

## 12. What will not be claimed

- Nothing about superposition. It stays neither established nor ruled out.
- No new theory. The framework combines known results with one derived index.
- No significance. Counts over folds and draws are counts.
- No comparison of AP levels between folds, populations or data sets.
- No general statement about rare populations from two blood populations and one marrow
  population.
- Protein labels are independent of the RNA the model sees. They agree with the published
  labels partly by construction, because those labels used protein too.
- The guidance covers tied linear and ReLU autoencoders with squared error on log
  expression at the tested dimensions. It says nothing about count-based losses or
  variational models.
- Spatial spots are mixtures of cells, so no cell-level claim is made from them.

## 13. Decisions needed from the authors

| # | Decision | Answer |
|---|---|---|
| 1 | Accept this specification, including the rules of section 7? | Yes. Jireh, 4 December 2026: "yeah looks good go for it". |
| 2 | Stage 2: up to 20 GPU-hours on Jarvis? | Yes, same message. |
| 3 | Stage 3: download 587 MB and use up to 5 GPU-hours, subject to the cut rules? | Covered by the same message. Confirmed again before the download, because the cut rules need the due date. |
| 4 | Stage 4: download 0.35 GB, subject to the cut rules? | As for decision 3. |
| 5 | Due date of the final report? | Jireh, 5 December 2026: there is a class presentation on Monday 7 December 2026 and the report is due "some time later". No date was given. |
| 6 | Does Tyler agree to rule 2 of section 11 (one implementation of record)? | Jireh, 5 December 2026: "tyler will not care he will do what he will do and we will compare". His agreement is not needed (amendment 13). |

Nothing is fitted or downloaded until decisions 1 and 2 are answered.

## 14. Amendments

### 5 December 2026, entered before the freeze was completed

Outcomes seen when these entries were written: the saved published-label fits of Step 2
(Stage 1 calibration, `stage1/CALIBRATION.json`), the code-path check on published labels,
and training-side quantities of the protein-labelled samples (gate counts, eigenvalues,
τ², fit timings). No fit made with protein labels existed, and no held-out cell had been
scored under protein labels.

| # | Where | Change | Why |
|---|---|---|---|
| 1 | Section 3, Separation | The pooled covariance is a_t · S_target + (1 − a_t) · S_other, with a_t = (n₁ − 1) / (n − 2) taken from the training sample of the condition (n₁ target cells among n). The same a_t is used for fitted, unseen and validation cells. Corrected squared separation = raw squared separation × (v − d − 1) / v − d · (1/n_target + 1/n_other), floor zero, where v = 1 / (a_t² / (n_target − 1) + (1 − a_t)² / (n_other − 1)) is the degrees of freedom of the pooled covariance. | Pooling by the sizes of each comparison set made the measure depend on how many cells of each group that set held. In MAIT fold 3 of the saved fits the unseen set had 1,582 target and 538 other cells, and G at natural frequency came out at 0.82 at d = 50. The factor (v − d − 1) / v removes the bias of the inverse covariance, which the earlier correction left in. |
| 2 | Section 3, Gap ratio and Memorised; claims F1 to F4; check K6 | G of a condition is divided by G of condition A (140 cells at natural frequency, uniform loss) of the same unit, dimension and model. This relative G is the quantity in F1 to F4, and "memorised" means relative G above 1.25. K6 uses the same ratio with validation donors in place of unseen cells. The 400-epoch ReLU checkpoint is divided by the ReLU fit of condition A. | With fixed pooling weights, G at natural frequency and d = 50 on the saved fits was 1.01 to 1.05 in seven of the eight fold-by-population cells and 1.17 in MAIT fold 3. Against validation donors it ranged from 0.67 to 1.26. The unseen cells are the cells the stratified sampler left over, so their composition differs from the fitted sample by fold. Relative G removes that fold effect: for MAIT at a 5% share and d = 50 it was 1.32, 1.28, 1.29 and 1.36 in the four folds. Under protein labels fold 3 has 464 (MAIT) and 1,696 (Vδ2⁺) unseen background cells, so the same effect is expected there. |
| 3 | Section 7, general rule | "The opposite" is defined per claim. G1(a): the difference is zero or negative. G1(b): the difference is positive. F1: the rank correlation is zero or negative. F2: the rank correlation is zero or positive. F3: G at d = 5 and G at d = 10 are each at or above G at d = 50. D1: D is zero or negative. D2: decoder error with 500 cells at 5% is at or above both other values. A unit that is neither as predicted nor the opposite counts toward neither. The fold-mean condition is applied to the mean over draws of the unit quantity (for F1 and F2, the mean of the three rank correlations). | The general rule named "the opposite" without defining it for claims whose prediction is a threshold on a correlation or a pair of inequalities. |
| 4 | Section 7, G1 | The two parts get separate verdicts. Part (a) is given for each model. Part (b) is the ReLU model's verdict, with PCA reported beside it. The sentence fixed for G1 is used in full only if (a) is supported for both models and (b) for the ReLU model. Otherwise each part is worded by its own verdict. | The table did not say how the two parts combine. |
| 5 | Section 8, K1 | The expected outcome is restated. The 140 random cells have no counterpart on test donors, so their AP cannot be measured. K1 reports three things: the code dimensions taken by the random cells beside those taken by the 140 target cells under the same weighting; the separation of the random cells from other cells beside that of a second random set of 140 unseen cells; and the AP of the real target population under the control weighting. K1 is descriptive and changes no verdict. | The measurement named in section 8 does not exist. |
| 6 | Section 8, K5 | K5 applies to D1 only. | D2 compares decoder errors and uses no readout. |
| 7 | Section 6, Uncompressed reference | One fit per population and fold, and a second without the three gating genes for K2. The readout function is the existing one, unchanged, on all 21,522 genes. | The existing readout is fitted on every training-donor cell of the fold, so it does not depend on the sample draw. The timing check ran it on all genes in about 10 seconds per penalty value, so the fallback to the 200-dimensional code is not used. |
| 8 | Sections 2 and 5, the freeze | `FREEZE.txt` is completed before the Stage 2 grid is launched, as section 5 says. The eigenvalues and τ² of every training sample were computed before the freeze, because the frozen predictions need them. That pass read training cells only and used about 1.3 GPU-hours, which count toward the cap of 20. | Sections 2 and 5 named two different moments for the freeze. |
| 9 | Section 6, Samples | The background sets are nested: 27,950 ⊃ 27,860 ⊃ 27,720 ⊃ 27,500 ⊃ 9,950 ⊃ 9,500 ⊃ 2,660, drawn by donor and published type. Unseen cells are training-donor cells in none of these sets: 146 to 1,566 target cells and 464 to 14,183 background cells per fold, of which at most 20,000 are used. | Detail the section left open. The fold with the fewest target cells has 646, more than the 557 stated. |
| 10 | Section 9, rule 5 | Evaluation and the reference fits run on CPU with no GPU visible, beside the fits. One fitting job runs per GPU. | GPU-hours then count fits only. |

**Stage 1 outcome.** Stage 1 used its one permitted setting of values and changed none:
safe when m ≤ 0.4, unsafe when m ≥ 0.9, memorised when relative G is above 1.25, AP margin
0.05. The index formula is unchanged. No further form of the Part B prediction was tried.
No new synthetic run was made, so the synthetic values in section 4 are the pilot's.

Basis, on the saved published-label fits with the estimator of entries 1 and 2 (PCA at
d = 5, 10, 25 and 50 from the saved components, the saved ReLU model at d = 50, every
condition except A):

| Index m | PCA fits with relative G above 1.25 | ReLU fits with relative G above 1.25 |
|---|---|---|
| up to 0.4 | 0 of 285 | 0 of 54 |
| 0.4 to 0.5 | 10 of 42 | 1 of 18 |
| 0.5 to 0.9 | 35 of 48 | no fit in this range |
| 0.9 to 1.05 | 20 of 21 | 12 of 12 |
| above 1.05 | 84 of 84 | 36 of 36 |

These fits also set the bands, so the table is the calibration and is no test of F4.

Two cautions recorded before the grid:

1. For MAIT at a 5% share and d = 50 (index 0.92 to 1.07), relative G of the PCA code was
   1.24 to 1.36 and above 1.25 in 11 of 12 units. The unsafe band has a thin margin for a
   population that is already well separated at natural frequency.
2. The dimension pattern of F3 held on the saved fits in 12 of 12 units for gamma-delta
   cells and 11 of 12 for MAIT. For MAIT the mean relative G was 1.14, 1.27, 1.30 and 1.31
   at d = 5, 10, 25 and 50, so the difference between d = 10 and d = 50 is small. With
   validation donors (K6) the pattern held in 12 of 12 and 9 of 12.

### 5 December 2026, entered after every stage had finished

Outcomes seen when these entries were written: all of them (the verdicts of Stages 2 and
3 and the report of Stage 4). The entries change no claim, rule, band, threshold or
verdict. Every fit and evaluation checked this file against its frozen hash (91ca9769a120),
so the entries were held back until nothing was running. From this point the hash of this
file differs from the one in `stage2/FREEZE_HASHES.json`, and a verdict script that is run
again lists `SPEC.md` as changed.

| # | Where | Entry | Why |
|---|---|---|---|
| 11 | Section 13, decisions 5 and 6 | Answered by Jireh on 5 December 2026 (see the table). | Recorded when the file could next be edited. |
| 12 | Section 10, cut rules | Cut rule 2 was not applied. No due date was known when the grid was launched, and the full design ran within the approved hours (13.2 GPU-hours for the fits and about 1.4 before the launch, cap 20). Cut rules 3 and 4 are taken as met on the authors' statement that the report is due after the presentation of 7 December 2026. Stages 3 and 4 were prepared and frozen while Stage 2 ran, before any Stage 2 verdict number had been read, and each started by itself once the stage before it had passed its run checks (LOG entries 11 to 24). | The cut rules depend on a due date that this file never received. |
| 13 | Section 11, rule 2 | The pipeline on Jarvis under `framework_groundtruth_2026-12-04/` stays the implementation of record for the claims of this file. Tyler works independently, and the two sets of results are compared. A difference between them is reported as a difference. Neither implementation is preferred because it ran longer or used more seeds. | Decision 6. |
| 14 | Sections 5 and 7, Stage 3 | The marrow file holds 90,261 cells in 12 batches, where `DESIGN.md` and `SOURCES.md` gave 66,175 cells in 9 batches (`stage3/ADDENDUM.md` attributes that figure to this file; it is in those two files). All 12 batches were used. The gate, the cell counts, the conditions and the points the claims left open are in `stage3/ADDENDUM.md`, hashed before any marrow fit (`FREEZE.txt` part 3). | The earlier figure is the part released for training in the original competition. |
| 15 | Section 7, Stage 4 | The dimensions (PCA at 5, 10 and 50, ReLU at 5 and 50), the conditions and the three rules for the two phrases are in `stage4/ADDENDUM.md`, hashed before any Stage 4 fit (`FREEZE.txt` part 4). The download was 214 MB: the 11 annotated FFPE sections. The annotation method of the original paper has not been read, because every source refused automated access. Until an author reads it, the report describes the label only as "spots marked TLS in the annotation files deposited by the authors". | Section 7 requires the method to be read before the annotation is described. |
| 16 | Section 7, Guidance | M1 is unresolved, so the row "marrow not run or unresolved" applies and the rules are stated as calibrated on one data set. That row adds "and untested elsewhere". Marrow was run, so the report gives the marrow result beside the rules in place of those words: with PCA, conditions called safe were below the gap threshold in 72 of 72 cases, and conditions called unsafe were above it in 9 of 24. Proposed by the assistant on 5 December 2026. The authors decide the final wording. | "Untested elsewhere" would leave out a result that was obtained. |

## 15. Sources for the working rules

Status marks as in `SOURCES.md`.

| Source | Used for | Status |
|---|---|---|
| Anthropic, Best practices for Claude Code, code.claude.com/docs/en/best-practices (web page, read 4 December 2026) | Rules 1, 4, 5: a check the tool can run, review against a specification in a fresh session, a limit on correction rounds | Read |
| Zimmer, Pelleriti, Roux and Pokutta 2026, The Agentic Researcher, arXiv:2603.15914 | Rules 1, 3, 7, 8: explicit and falsifiable rules, one variable per experiment, the report as the record, numerical verification | Read |
| Fa and Culjak 2026, Sound Agentic Science Requires Adversarial Experiments, arXiv:2604.22080 | Rule 6 and section 8 | Read |
| Luo, Kasirzadeh and Shah 2025, arXiv:2509.08713 | The four guards in section 9 | Read |
| Sharma et al. 2023, Towards Understanding Sycophancy in Language Models, arXiv:2310.13548 | Rule 5 | Read |
| Becker et al. 2025, METR, arXiv:2507.09089 | Rule 9 | Read |
| Nanda 2025, research-process essays ("Explore, Understand, Distill"; "Key Mindsets") | Stage of research in section 1; rule 10 | Read |
| Schulman 2020, An Opinionated Guide to ML Research | Rule 10 | Read |
| Google, Deep Learning Tuning Playbook | Narrow goal for each round of experiments (section 10) | Read |
| Nosek et al. 2018, The preregistration revolution, PNAS 115:2600 | Freezing rules before confirmatory data (sections 5 to 7) | Record confirmed, text not re-read |
| Platt 1964, Strong inference, Science 146:347 | Rule 7 and the last column of the claim tables | Record confirmed, content from memory |
| Smith et al. 2024, Ten simple rules for using large language models in science, PLOS Comput Biol 20:e1011767 | General background | Skimmed |
