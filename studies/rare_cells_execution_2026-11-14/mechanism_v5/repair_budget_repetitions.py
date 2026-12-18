"""Repair auxiliary repetition aggregation without changing fitted scores/primary summaries."""
import argparse
from pathlib import Path
import sys
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from summarize_readouts import panels
from common import guard,save,digest,now


def run(root):
    folder=HERE/'readout_budget';out=folder/'summary'
    target=out/'repetition_seed_metrics_v2.csv'
    assert not target.exists(),'Preserve repair attempt'
    old=out/'repetition_seed_metrics.csv'
    protected=[folder/'scores.csv',out/'seed_metrics.csv',out/'levels.csv',out/'contrasts.csv',old]
    hashes={str(p.relative_to(root)):digest(p) for p in protected}
    keys=['seed','encoder','condition','epoch','cohort','distribution','corner','rep']
    metrics=['variation_skill','centered_r2']
    chunks=[];raw_hashes={}
    for path in sorted((folder/'parts').glob('*.csv.gz')):
        a=pd.read_csv(path,usecols=keys+['donor','gene']+metrics)
        chunks.append(a[a.distribution=='randomized'])
        raw_hashes[str(path.relative_to(root))]=digest(path)
    raw=pd.concat(chunks,ignore_index=True)
    assert not raw.duplicated(keys+['donor','gene']).any()
    # Donors must be pooled before averaging, not unweighted fold means.
    fixed=panels(raw,keys,metrics,'donor')
    assert not fixed.duplicated(keys+['gene']).any()
    assert (fixed.groupby([k for k in keys if k!='rep']+['gene']).rep.nunique()==10).all()
    fixed.to_csv(target,index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'REPETITION_REPAIR.json',dict(utc=now(),status='complete',primary_results_changed=False,
        problem='Original auxiliary repetition file concatenated fold means with fold removed; seed keys duplicated.',
        correction='Aggregate all raw per-donor repetitions together, with equal donor weights.',
        authoritative_file=target.name,old_file_preserved=old.name,raw_rows=len(raw),repaired_rows=len(fixed),
        protected_hashes=hashes,raw_input_hashes=raw_hashes,script_sha256=digest(__file__),
        output_sha256=digest(target)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(guard(p.parse_args().root))
