# Reproducing the study

The [notebook](../Tracing_Rare_Cell_Information.ipynb) is the reading order. The [paper](../paper/final_Nguyen_Katebe.pdf) defines the questions and the final decision rules. Start with the [quick setup](../README.md) and keep the working directory at the repository root.

## What each command does

| Command | Input | Output |
|---|---|---|
| `python reproduce.py --check` | [Checksums](../SHA256SUMS) | Verifies all archived study and paper files using the standard library |
| `python reproduce.py` | Fold records, summaries and archived measurements | Tables 2 and 3, Figure 1, paired intervals and a structured audit under `build/` |
| `python tools/run_notebook.py` | A fresh Python kernel and the same records | An executed notebook under `build/` |
| `python tools/run_analyses.py geometry` | Saved cell, direction and intervention measurements | Original analyses under `build/analyses/` |
| `python tools/run_analyses.py all` | [52 original scripts](analysis_scripts.txt) and their input records | Per-script output grouped by study. This takes longer than the main replay |
| `python reproduce.py --paper` | Replay inputs plus the archived LaTeX, figure and bibliography | Rebuilt PDF and `build/paper_check.json` |
| `python tools/make_reader.py` | Saved root notebook and Pandoc 3 | Regenerates the offline `START_HERE.html` view |

The analysis runner also accepts `programs`, `sensitivity` and `superposition`. Append `--list` to see the exact scripts. The extended checks explore additional comparisons. Some include exploratory settings or early analyses, so use the paper’s definitions when comparing results.

## Trace a result to its source

### 2.1 · Training and sampling

The [marrow study](../studies/rare_cells_execution_2026-11-14/) contains the [sample preparation](../studies/rare_cells_execution_2026-11-14/scripts/prepare_data.py), [paired draws and loss](../studies/rare_cells_execution_2026-11-14/scripts/study_core.py), [Adam training loop](../studies/rare_cells_execution_2026-11-14/scripts/train_ae.py) and [40-seed protocol](../studies/rare_cells_execution_2026-11-14/primary_resolution_2026-11-15/SPEC.md). The main model has eight linear activations with ReLU at the output. The [hidden-ReLU fits](../studies/neuron_sharing_2026-12-15/tests/fit.py) address a separate question about individual neurons.

The donor splits, genes and targets are defined in the corresponding study. The terms `high`, `low` and `weighted` in the primary marrow records refer to 1,000, 100 and the same 100 target cells among 20,000 training cells. Target weights sum to 5%, 0.5% and 5% of all weights. Classifier labels and test donors stay fixed across these comparisons. Table 1 in the paper distinguishes the other cohorts, dimensions and checkpoint choices.

### 2.2 and 3.1 · What changed in latent space?

The [direction records](../studies/sharing_mechanism_2026-12-16/results/c_directions.json) contain one entry per model, cohort, fold, seed and condition. The notebook filters to the study model, then pairs conditions by seed and fold. [An independent centering calculation](../studies/sharing_mechanism_2026-12-16/analysis/13_center.py) supplies a second check. Shared length comes from projecting in input space before encoding. Distinct length is the distance to the monocyte axis after encoding. The entire encoded projection along the axis also contains part of the input residual. The validator checks that decomposition.

There are 120 pairs in the primary marrow cohort and 80 in GSE194122. They reuse donors across seeds. The CD14 comparison was motivated by the observed false positives and is exploratory.

### 3.2 · Markers, programs and superposition

| Comparison | Evidence in this repository |
|---|---|
| H1 and H2 | [360 fits](../studies/rare_cells_execution_2026-11-14/primary_resolution_2026-11-15/analysis/RESULTS.json) and a [separate seed table](../studies/blood_trace/generated/geometry_by_seed.csv). `marker_summary()` in [reproduce.py](../reproduce.py) averages the three folds within each seed, then forms paired differences. |
| Five-seed comparison | [Tyler’s reported numbers](../studies/five_seed_summary.json) from the team draft and the [protocol sensitivity study](../studies/open_questions_2026-12-15/server/3_protocols.py). The five-seed estimates can be reconstructed from the reported baseline and changes. Individual five-seed fits were unavailable. |
| Gene programs | [35-seed predictions](../studies/neuron_sharing_review_2026-12-15/PREDICTIONS_35_seeds.md), [program replication](../studies/neuron_sharing_review_2026-12-15/analysis/program_replication.py) and [training-only calibration](../studies/open_questions_2026-12-15/server/9a_training_only.py). Program recovery uses squared correlation. |
| Nonlinear recovery | [Per-gene criteria](../studies/superposition_test_2026-12-15/analysis/published_definitions.py) and [alternative decoder control](../studies/superposition_test_2026-12-15/analysis/any_decoder.py). The gene criterion uses test-set R² with a threshold of 0.5 and overlapping directions. |
| Neuron sharing | [Hidden-unit experiment](../studies/neuron_sharing_2026-12-15/tests/design.md), [expanded seed analysis](../studies/open_questions_2026-12-15/server/4_sharing.py) and [bias control](../studies/sharing_mechanism_2026-12-16/server/b_error_swap.py). The sharing score depends on reconstructed marker errors. |

### 2.3 and 3.3 · Identification

The [marrow replay](../studies/blood_trace/marrow_replay.py) produced [per-donor counts](../studies/blood_trace/generated/marrow_replay.json). The validator recomputes mean donor AP and aggregates misses over the held-out donors in each seed. The CSV preserves fractional mean counts. The manuscript rounds them to whole cells.

[Blood tracing](../studies/blood_trace/) follows γδ T cells in 50 dimensions. [Figure 1 code](../studies/blood_trace/analyze_marker_directions.py) uses the paired profile-retention records and receptor-direction controls. Earlier [counterexample checks](../studies/counterexample_checks_2026-12-13/) and the [unit audit](../studies/unit_audit_2026-12-15/) explain why a single neuron or a singular weight matrix cannot settle the question.

For protein-defined Vδ2⁺ cells, [fold and draw files](../studies/feedback_completion_2026-12-05/results/units/) and the [all-gene reference](../studies/feedback_completion_2026-12-05/results/references/) contain validation thresholds and test counts. In `blood_units()` we check the 1% validation constraint and pool the four test folds within a draw. AP averages the eight donors. Table 3 gives ranges over draws. The retrospective matched test-budget comparison in the text is a separate diagnostic.

### 2.4 and 3.4 · Marker recovery

The [untied fits](../studies/feedback_completion_2026-12-05/scripts/train_untied.py) learn a separate decoder matrix while training the encoder. [Matched evaluation](../studies/feedback_completion_2026-12-05/scripts/evaluate.py) compares reconstructions and a separate ridge readout. The 500-target marker error entries are the two rounded values in the [stage 2 verdict log](../studies/framework_groundtruth_2026-12-04/logs/verdicts_stage2.log). They cannot be reconstructed from the threshold records alone.

For H3, [the eight block contrasts](../studies/robustness_extension_2026-11-19/step3_cohort/SUMMARY.json) are the units of comparison. The [original summary](../studies/robustness_extension_2026-11-19/scripts/s3_summarize.py) used the tabulated critical value 2.365. The replay checks that interval and uses the full-precision Student critical value in `paired_effects.csv`. Both yield 9.80 to 20.08. H3 requires a positive mean and at least seven positive blocks.

### Additional work and historical records

The [framework protocol](../studies/framework_groundtruth_2026-12-04/SPEC.md) covers the loss-share and dimension sweeps plus the biological controls. [Blood](RESULTS_STAGE2_TABLES.md), [marrow](RESULTS_STAGE3_TABLES.md) and [spatial](RESULTS_STAGE4_TABLES.md) tables retain the broader experiments. The [feedback protocol](../studies/feedback_completion_2026-12-05/PROTOCOL.txt) describes the final threshold and architecture comparisons. Earlier [representation](../studies/rare_cells_representation_mechanism_2026-11-20/) and [training dynamics](../studies/rare_cells_training_dynamics_2026-11-20/) code remains available for inspection.

## Train the model

Use a separate Python 3.11 environment for model training. The lightweight notebook environment uses newer numerical libraries. On Intel Macs the training requirements select PyTorch 2.2.2. Other platforms select 2.6.0, the version used on the Linux compute host. Training outputs go to new folders to preserve previous runs.

```sh
python3.11 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -r requirements-training.txt
python tools/train_marrow.py --demo --out work/demo
python tools/check_training.py
python tools/check_selection.py
```

The demo trains the original tied model on simulated sparse inputs for five epochs per condition. The second command tests the prepared-data path with synthetic training, probe, validation and test cells. It checks the training, cutoff, logistic readout, neighbor counts and test metrics. The third checks preprocessing isolation on 20 synthetic panels. These checks exercise the code and do not estimate cohort effects.

The original tests can also run in this environment. On the Intel machine used for packaging, vectorized math occasionally changed a dispersion statistic by about 1e-14. A strict bitwise-equality test then failed. The training matrix and selected feature order matched across all 20 synthetic checks. The following CPU settings made all 15 original tests pass on that machine. Omit the first line on non-x86 processors.

```sh
export NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512_SKX,AVX2,FMA3"
S=studies/rare_cells_execution_2026-11-14/scripts
python -m pytest -q "$S/test_preprocessing.py" "$S/test_study_core.py" "$S/test_readouts.py"
```

### Primary marrow data

Obtain the [BoneMarrowMap asset used in the study](https://datasets.cellxgene.cziscience.com/2cf4ad28-177f-4326-ab49-c4cb012c295d.h5ad) under the data provider's terms. The [archived receipt](../studies/rare_cells_execution_2026-11-14/raw_cache.json) records its identifier, size and hashes. This step needs the 2.83 GB source file, additional working storage and sufficient memory for sparse normalization. Use a local Linux or macOS filesystem.

```sh
python tools/prepare_marrow.py /path/to/BoneMarrowMap.h5ad --out work/marrow
python tools/train_marrow.py --data work/marrow --fold 0 --seed 10000 --out work/one-seed
```

The loader reads the raw count matrix, selects the 96,791 HCA marrow cells and checks the count archive, splits and panels. It calls the study's preprocessing code with a local working directory. If the count file hash differs, compare the exact dataset release and compression environment before interpreting the result. A single seed and fold gives three fits. The `results.jsonl` file includes marker distinctness and per-donor logistic results. Use `--epochs 1` for a short installation check. For the complete 360-fit **primary tied model grid**, use a fresh directory and allow substantial CPU time.

```sh
python tools/train_marrow.py --data work/marrow --all --out work/primary-grid
```

This driver covers the primary tied marrow model, its marker statistic, neighbors and logistic readout. The original MLP, PCA, gene-program interventions, hidden-ReLU experiment and blood studies have their own jobs and dependencies. The full data preparation and cohort retraining were not repeated when packaging.

## Public atlas records

The public Human Immune Health Atlas files use sequential study labels, assigned by block and donor order from the original sampling plan. We excluded the donor-level demographic and clinical table, including age group and CMV status. The block assignments, counts and paired estimates remain unchanged. The original cohort preparation script describes how to recreate the split from the source dataset.

## Other cohorts and original jobs

The [source inventory](origins.tsv) gives the original relative path, pre-packaging digest and copy status. Local and cluster paths were generalized. The [paper validator](../studies/blood_trace/validate_report.py) now reads bundled data and the small five-seed transcription. SHA256SUMS records the actual distributed bytes. Historical scripts and protocols may name earlier working directories, internal manifests or assets outside the handoff.

For a source-only working copy run `python tools/stage_sources.py work/research`. This copies Python scripts to a new directory and maps original workspace names, including `scripts/`, `reproduction_20261118/` and `claude_review_20261118/`. It writes a path map, compiles the sources and leaves the study archive intact. It does not launch jobs, connect to a host, supply frozen model files or regenerate historical receipts. Inspect archival entry points before use. A few historical scripts perform downloads, job management or server collection when run separately.

| Dataset or job | Starting input and order |
|---|---|
| Hao γδ T cells | [Metadata reader](../studies/rare_cells_reproduction_2026-11-18/audit_hao_metadata.py) for `pbmc_multimodal.h5seurat`, [GSM5008737 RNA downloader](../studies/rare_cells_reproduction_2026-11-18/download_hao.py) and [preparation](../studies/rare_cells_reproduction_2026-11-18/prepare_hao.py). Follow the [autoencoder](../studies/rare_cells_reproduction_2026-11-18/HAO_AE_PROTOCOL.md) and [rarity](../studies/rare_cells_reproduction_2026-11-18/RARITY_MECHANISM_PROTOCOL.md) protocols. |
| Protein-defined blood | [GSM5008738 protein data](../studies/claude_review_2026-11-18/scripts/g_download_adt.py) linked to the Hao cells. Stage 2 in [framework scripts](../studies/framework_groundtruth_2026-12-04/scripts/) applies protein gates, prepares samples, fits and evaluates models. The feedback jobs require those original splits and fit artifacts. |
| GSE194122 | `GSE194122_cite_BMMC_processed.h5ad` under `framework_groundtruth_2026-12-04/stage3/data/`. See [stage 3 preparation](../studies/framework_groundtruth_2026-12-04/scripts/s3_prepare.py) and the [separate nine-donor analysis](../studies/open_questions_2026-12-15/server/9b_cohort.py). |
| Human Immune Health Atlas | [Input definitions](../studies/robustness_extension_2026-11-19/scripts/s3_prepare.py) specify `hiha_cd8_gdT_MAIT.h5ad` and `hiha_cd4.h5ad`. Use the [block protocol](../studies/robustness_extension_2026-11-19/step3_cohort/PROTOCOL_STEP3.md), then `s3_prepare.py`, `s3_replicate.py` and `s3_summarize.py` from that study. |
| Historical spatial comparison | GSE175540. The stage 4 scripts and [reported tables](RESULTS_STAGE4_TABLES.md) retain this additional check. |

The raw inputs and saved weights for those jobs are outside the ZIP. Some scripts require the historical server layout, CUDA, or specific file hashes. For a fresh study, reproduce the split and evaluation rules and record new file hashes. Keep the archived hashes as the record of the original runs.

## Environment records

The replay was checked on CPython 3.13.7 and CPU training on CPython 3.11.14. The [notebook](environments/notebook-macos-intel.txt) and [training](environments/training-macos-intel.txt) snapshots record the full installed package sets on the packaging machine. The [server environment](../studies/robustness_extension_2026-11-19/ENVIRONMENT_pip_freeze.txt) records the research installation. Use the root requirements files for a fresh install. A different TeX distribution may change PDF text extraction or pagination. The archived PDF remains available if that check fails.
