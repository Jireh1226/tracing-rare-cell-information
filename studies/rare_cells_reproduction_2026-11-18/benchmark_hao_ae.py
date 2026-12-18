"""Ten training epochs on fitting donors only to measure AE run cost."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import json
import time
import numpy as np
from scipy import sparse
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'output/hao'

class TiedAE(nn.Module):
    def __init__(self, genes, width):
        super().__init__()
        self.W = nn.Parameter(torch.randn(width, genes) / genes**.5)
        self.b = nn.Parameter(torch.zeros(genes))
    def forward(self, x):
        return torch.relu((x @ self.W.T) @ self.W + self.b)

def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = np.load(DATA/'metadata.npz')
    split = np.load(DATA/'readouts_fold0/split_seed0.npz')
    lookup = {c:i for i,c in enumerate(meta['cell_id'])}
    rows = np.array([lookup[c] for c in split['representation_cells']])
    genes = np.flatnonzero(np.isin(meta['gene_id'], split['genes']))
    x = sparse.load_npz(DATA/'log_tcells.npz')[rows][:, genes].toarray()
    x = torch.from_numpy(x).cuda()
    m = TiedAE(len(genes), 20).cuda()
    opt = torch.optim.Adam(m.parameters(), lr=.001)
    torch.cuda.synchronize()
    start = time.monotonic()
    curve = []
    for epoch in range(10):
        perm = torch.randperm(len(x), device='cuda')
        total = 0.
        for idx in perm.split(1024):
            opt.zero_grad(set_to_none=True)
            loss = ((m(x[idx])-x[idx])**2).mean()
            loss.backward(); opt.step()
            total += loss.item()*len(idx)
        torch.cuda.synchronize()
        curve.append({'epoch':epoch+1, 'train_mse':total/len(x),
                      'elapsed_seconds':time.monotonic()-start})
        print(curve[-1], flush=True)
    report = {'scope':'Compute benchmark; fitting cells only; no validation or test outcomes',
              'shape': list(x.shape), 'width':20, 'epochs':10, 'curve':curve,
              'seconds_per_epoch':(time.monotonic()-start)/10,
              'maximum_gpu_bytes':torch.cuda.max_memory_allocated(),
              'gpu':torch.cuda.get_device_name(0)}
    (DATA/'AE_COMPUTE_BENCHMARK.json').write_text(json.dumps(report, indent=2)+'\n')

if __name__ == '__main__':
    main()
