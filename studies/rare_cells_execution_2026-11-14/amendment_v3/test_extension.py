"""Artificial exact-prefix and state-capture test, with no biological outcomes."""
import json
from pathlib import Path
import numpy as np
from scipy import sparse
import torch
from extend_training import fit
from train_ae import fit_ae


def test_extension_exact_prefix(tmp_path):
    # A subprocess avoids setting global Torch thread options twice.
    import subprocess,sys
    script=Path(__file__).resolve()
    subprocess.run([sys.executable,str(script),str(tmp_path)],check=True)


def fixture(root):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    rng=np.random.default_rng(9);x=rng.uniform(size=(40,6)).astype(np.float32)
    folder=root/'data/processed/fold_0';folder.mkdir(parents=True)
    sparse.save_npz(folder/'expression_log1p.npz',sparse.csr_matrix(x))
    np.savez(folder/'partitions.npz',validation=np.arange(24,40))
    np.savez(folder/'samples_seed_0.npz',low=np.arange(24))
    original=root/'original'
    fit_ae(x[:24],x[24:],8,0,True,original,epochs=400,device='cpu')
    # The continuation is a fresh child, just as the real worker is.
    import subprocess,sys
    subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root),'extend'],check=True)
    new=root/'amendment_v3/temporal/f0_s0_low'
    assert json.loads((new/'PREFIX_VERIFIED.json').read_text())['exact']
    assert json.loads((new/'result.json').read_text())['epochs']==1600
    state=torch.load(new/'training_state_1600.pt',weights_only=False)
    assert state['epoch']==1600 and state['optimizer']['state']
    assert (new/'checkpoint_0800.npz').exists() and (new/'checkpoint_1200.npz').exists()


if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    if len(sys.argv)>2:fit(root,dict(fold=0,seed=0,condition='low',run='original'))
    else:fixture(root)
