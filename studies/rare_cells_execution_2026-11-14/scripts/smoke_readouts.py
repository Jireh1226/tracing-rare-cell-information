"""Small artificial-data execution check, including a test-label firewall."""
import json
from pathlib import Path
import numpy as np
from build_raw_cache import ROOT,save_json
from readouts import fit_readouts


def main():
    assert Path.cwd().resolve()==ROOT
    rng = np.random.default_rng(551)
    x = rng.normal(size=(160,8)).astype(np.float32)
    y = (x[:,0]+.5*x[:,1]>0)
    train,val = np.arange(60),np.arange(60,110)
    related = np.ones(160,dtype=bool)
    out = ROOT/'results/readout_smoke_v1'
    a = fit_readouts(x,y,train,val,related,551,out/'original')
    changed = y.copy()
    changed[110:] = ~changed[110:]
    b = fit_readouts(x,changed,train,val,related,551,out/'changed_test_labels')
    maximum = {key:float(np.max(np.abs(a[key]-b[key]))) for key in a}
    assert max(maximum.values())<=1e-6
    summary = {'scope':'artificial data only, not scientific results','test_label_change_max_score_difference':maximum,
               'test_label_firewall':'passed','nine_configurations_each_family_each_repeat':True}
    save_json(out/'SUMMARY.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
