"""Compute-only timing on random tensors; no biological data or hypothesis test.

Widths and epochs below are timing scenarios, not scientific design choices.
Uses an existing PyTorch installation without modifying that environment.
"""

import argparse
import json
import math
import platform
import resource
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    records = []
    for threads in (1, 4):
        torch.set_num_threads(threads)
        for width in (32, 128):
            torch.manual_seed(20261114)
            x = torch.rand(512, 2000)
            w = torch.nn.Parameter(torch.randn(width, 2000) / math.sqrt(2000))
            b = torch.nn.Parameter(torch.zeros(2000))
            optimizer = torch.optim.Adam([w, b], lr=0.001)

            def step():
                optimizer.zero_grad(set_to_none=True)
                z = x @ w.T
                prediction = torch.relu(z @ w + b)
                loss = (prediction - x).square().mean()
                loss.backward()
                optimizer.step()
                return loss

            for _ in range(5):
                step()
            times = []
            for _ in range(3):
                start = time.perf_counter()
                for _ in range(20):
                    loss = step()
                times.append((time.perf_counter() - start) / 20)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite timing calculation")
            seconds = statistics.median(times)
            records.append({
                "threads": threads,
                "width_timing_scenario": width,
                "genes": 2000,
                "batch": 512,
                "parameters": w.numel() + b.numel(),
                "seconds_per_step_median": seconds,
                "seconds_per_step_rounds": times,
                "seconds_per_20000_cell_epoch_compute_only": seconds * math.ceil(20000 / 512),
                "minutes_per_100_epochs_compute_only": seconds * math.ceil(20000 / 512) * 100 / 60,
            })
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "purpose": "Hardware throughput only; no biological model, dataset, or scientific result",
        "utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "max_rss_MiB": rss / (1024 ** 2 if platform.system() == "Darwin" else 1024),
        "caveats": [
            "Repeated random batch; excludes data loading, shuffling, validation, checkpoint I/O and diagnostics",
            "100 epochs is an illustrative multiplier, not a selected stopping rule",
            "Widths 32 and 128 are timing scenarios, not selected experimental widths",
            "Short-run timing does not measure sustained thermal throttling or convergence",
        ],
        "records": records,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
