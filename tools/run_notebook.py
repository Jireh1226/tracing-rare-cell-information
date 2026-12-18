"""Run a clean copy from top to bottom using this interpreter, with no saved cell state."""
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NAME = "Tracing_Rare_Cell_Information.ipynb"


def run():
    nb = nbformat.read(ROOT/NAME, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    with tempfile.TemporaryDirectory() as scratch:
        kernels = Path(scratch)/"kernels"/"python3"
        kernels.mkdir(parents=True)
        (kernels/"kernel.json").write_text(json.dumps({
            "argv":[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name":"Python 3", "language":"python"}))
        os.environ["JUPYTER_PATH"] = scratch + os.pathsep + os.environ.get("JUPYTER_PATH","")
        client = NotebookClient(nb, timeout=600, startup_timeout=180, kernel_name="python3",
                                record_timing=False, resources={"metadata":{"path":str(ROOT)}})
        client.execute()
    n = 0
    for cell in nb.cells:
        if cell.cell_type == "code":
            n += 1
            assert cell.execution_count == n
            assert not any(o.output_type=="error" for o in cell.outputs)
    nbformat.validate(nb)
    (ROOT/"build").mkdir(exist_ok=True)
    nbformat.write(nb, ROOT/"build"/NAME)
    print(f"Ran {n} code cells. Wrote build/{NAME}")


if __name__ == "__main__":
    run()
