# Tracing Rare-Cell Information Under Compression

**Tyler Nguyen and Jireh Katebe · CS 6362**

Open [START_HERE.html](START_HERE.html) after extracting the ZIP. It contains the executed notebook with tables, a paired plot and expandable Python cells. It works offline in a modern browser. The [editable notebook](Tracing_Rare_Cell_Information.ipynb) follows the [final paper](paper/final_Nguyen_Katebe.pdf) in order.

The study follows the same held-out cells as their population becomes rarer in training. In marrow, the part of the dendritic cell representation that distinguished it from monocytes weakened. The notebook traces that change before asking how well classifiers could still find the cells and how well the decoder could recover their markers.

## Run the notebook

From the extracted folder, use Python 3.13. The first installation needs package access. Analysis uses the bundled records and runs on CPU.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
python -m jupyter lab Tracing_Rare_Cell_Information.ipynb
```

Select **Restart Kernel and Run All Cells**. On Windows, use `py -3.13 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell. For a clean run from the terminal, use `python tools/run_notebook.py`. It starts an empty kernel with the same Python interpreter and saves the executed copy under `build/`.

## Reproduce the paper without Jupyter

```sh
python reproduce.py --check
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

The first command uses only the Python standard library. Run from an unmodified copy with assertions enabled. The analysis checks archived values against the paper and writes the following files under `build/`.

| File | What it contains |
|---|---|
| `table2_marrow.csv` | Cell positions, gene programs, superposition, marker distinctness and identification |
| `table3_blood.csv` | Protein-defined Vδ2⁺ comparisons, including all genes, PCA, tied and untied models |
| `paired_effects.csv` | Changes in marker distinctness, the atlas contrast and additional missed cells with paired intervals |
| `figure1.pdf` | Rebuilt blood profile retention and receptor-direction analysis |
| `validation.json` | Values, denominators, controls and checks behind the manuscript |

The [study guide](docs/REPRODUCTION.md) maps each result to its source, explains which comparisons can be recomputed, and gives the commands for training. To compile the paper too, install TeX Live with `pdflatex`, `bibtex` and Poppler's `pdftotext`, then run `python reproduce.py --paper`. The build checks the five-page body, the reference page and the extracted text against the archived PDF. The LaTeX sources are in [paper/](paper/).

## What travels with the team

The repository includes dated analysis and training code, experiment protocols, archived measurements and the final report. The replay starts from saved results. It can run without cluster access. The separate five-seed comparison uses Tyler’s [reported summary](studies/five_seed_summary.json). The 500-target decoder errors come from the [original stage 2 log](studies/framework_groundtruth_2026-12-04/logs/verdicts_stage2.log).

Raw cohort matrices, original fitted checkpoints, private working documents, credentials and local environments are excluded. Full retraining requires the corresponding data and compute. A [synthetic CPU run](docs/REPRODUCTION.md#train-the-model) is available without the cohort files. Keep the archived inputs unchanged and direct new work to `work/` or a separate branch.
