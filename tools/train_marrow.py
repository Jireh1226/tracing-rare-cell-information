"""Run the original tied model on a synthetic example or prepared BoneMarrowMap data."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies/rare_cells_execution_2026-11-14"
sys.path.insert(0, str(STUDY/"scripts"))


def evaluate(z, labels, donors, split):
    """Mirror the fixed probe, donor-wise AP and validation cutoff in marrow_replay.py."""
    import numpy as np
    from scipy.spatial import cKDTree
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler
    y = labels == "cDC2"
    probe, val, test = (split[k] for k in ("probe", "validation", "test"))
    scaled = StandardScaler().fit(z[probe]).transform(z)
    fit = LogisticRegression(C=1., solver="lbfgs", max_iter=4000, tol=1e-7).fit(scaled[probe], y[probe])
    assert fit.n_iter_.max() < 4000
    scores = fit.decision_function(scaled)
    neg = scores[val][~y[val]]
    k = len(neg)//100
    cut = -np.partition(-neg, k)[k]
    assert (neg > cut).sum() <= k
    by_donor = []
    for donor in np.unique(donors[test]):
        idx = test[donors[test] == donor]
        target = y[idx]
        pred = scores[idx] > cut
        q = z[idx]
        ids = np.flatnonzero(target)
        nn = cKDTree(q).query(q[ids], k=16)[1]
        other = nn != ids[:, None]
        nn = nn[other & (np.cumsum(other, axis=1) <= 15)].reshape(len(ids),15)
        by_donor.append(dict(donor=str(donor), targets=int(target.sum()),
                             missed=int((target & ~pred).sum()), fp=int((~target & pred).sum()),
                             negatives=int((~target).sum()), AP=float(average_precision_score(target, scores[idx])),
                             CD14_fraction=float((labels[idx][nn]=="CD14 Mono").mean())))
    return {"cutoff":float(cut), "test_donors":by_donor}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--demo",action="store_true")
    m.add_argument("--data",type=Path,help="Folder produced by prepare_marrow.py")
    p.add_argument("--out",type=Path,required=True,help="New output folder")
    p.add_argument("--fold",type=int,choices=range(3),default=0)
    p.add_argument("--seed",type=int,default=10000)
    p.add_argument("--epochs",type=int)
    p.add_argument("--all",action="store_true",help="All 360 fits on prepared data")
    args = p.parse_args()
    if args.demo and args.all:
        p.error("--all requires prepared data")
    if args.epochs is not None and args.epochs < 1:
        p.error("epochs must be positive")
    import numpy as np
    import torch
    from study_core import paired_draws, restored_weights, dimensionality, synthetic_data
    from train_ae import fit_ae
    torch.set_num_threads(1)
    epochs = args.epochs or (5 if args.demo else 400)
    if args.data:
        import pandas as pd
        from scipy import sparse
        obs = pd.read_csv(args.data/"data/raw/hca_observations.csv.gz", index_col=0, low_memory=False)
        labels, donors = obs.AuthorCellType.to_numpy(), obs.donor_id.to_numpy()
    args.out.mkdir(parents=True, exist_ok=False)
    for f in range(3) if args.all else [args.fold]:
        if args.data:
            base = args.data/f"data/processed/fold_{f}"
            split = dict(np.load(base/"partitions.npz"))
            x = sparse.load_npz(base/"expression_log1p.npz")
            markers = json.loads((base/"manifest.json").read_text())["panel_local"]["cDC2"]
            validation = x[split["validation"]].toarray()
        for seed in range(10000,10040) if args.all else [args.seed]:
            if args.demo:
                data = synthetic_data(seed)
                validation, markers = data["validation"], [0]
                target = data["low"][:,0] > 0
            else:
                rows = paired_draws(split["train"], donors, labels, 20000, seed+1000*f)
                target = labels[rows["low"]] == "cDC2"
                assert not np.intersect1d(np.union1d(*rows.values()), split["probe"]).size
            weights = restored_weights(target)
            assert np.isclose(weights.mean(), 1.) and np.isclose(weights[target].sum()/weights.sum(), .05)
            for arm in ("high","low","weighted"):
                sample = "high" if arm=="high" else "low"
                train = data[sample] if args.demo else x[rows[sample]].toarray()
                folder = args.out/f"f{f}_s{seed}_{arm}"
                fit_ae(train, validation, 8, seed, True, folder, device="cpu", epochs=epochs,
                       weights=weights if arm=="weighted" else None,
                       metadata={"demo":args.demo,"fold":f,"condition":arm})
                with np.load(folder/"selected.npz") as best:
                    W, b = best["W"], best["b"]
                result = dict(arm=arm, seed=seed, fold=f, synthetic=args.demo,
                              A=float(dimensionality(W)[0][markers].mean()))
                if args.demo:
                    test = data["test"]
                    pred = np.maximum((test @ W.T) @ W + b, 0)
                    result["test_mse"] = float(np.mean((pred-test)**2))
                else:
                    result.update(evaluate(x @ W.T, labels, donors, split))
                with (args.out/"results.jsonl").open("a") as out:
                    out.write(json.dumps(result,allow_nan=False)+"\n")
                print(result,flush=True)


if __name__ == "__main__":
    main()
