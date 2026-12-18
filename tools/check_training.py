"""Use a small synthetic donor fixture to test the prepared-data branch of train_marrow.py."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy import sparse


def main():
    n = 22000
    rng = np.random.default_rng(11)
    label = np.array(["CD14 Mono"]*n)
    label[:1000] = "cDC2"
    label[21000:21100] = "cDC2"
    label[21500::10] = "cDC2"
    donor = ["train"]*21500 + ["val"]*250 + ["test"]*250
    X = rng.exponential(size=(n,32)).astype(np.float32)
    X[label=="cDC2",0] += 2
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root/"data/raw"
        fold = root/"data/processed/fold_0"
        for d in (raw,fold):
            d.mkdir(parents=True)
        pd.DataFrame({"donor_id":donor, "AuthorCellType":label}).to_csv(raw/"hca_observations.csv.gz")
        sparse.save_npz(fold/"expression_log1p.npz",sparse.csr_matrix(X))
        np.savez(fold/"partitions.npz",train=np.arange(21000),probe=np.arange(21000,21500),
                 validation=np.arange(21500,21750),test=np.arange(21750,n))
        (fold/"manifest.json").write_text(json.dumps({"panel_local":{"cDC2":[0,1]}}))
        out = root/"trial"
        subprocess.run([sys.executable,str(Path(__file__).with_name("train_marrow.py")),
                        "--data",str(root),"--epochs","1","--out",str(out)],check=True)
        rows = [json.loads(line) for line in (out/"results.jsonl").read_text().splitlines()]
        assert [r["arm"] for r in rows] == ["high","low","weighted"]
        for row in rows:
            d, = row["test_donors"]
            assert d["donor"]=="test" and d["targets"]==25 and d["negatives"]==225
            assert 0<=row["A"]<=1 and 0<=d["AP"]<=1 and 0<=d["CD14_fraction"]<=1
    print("Passed the synthetic prepared-fold test.")


if __name__=="__main__":
    main()
