import matplotlib.pyplot as plt
import pandas as pd
from plot_temporal import render


def test_fixed_layout_has_all_endpoints(tmp_path):
    geometry=[];gc=[];cc=[]
    for epoch in [400,800,1200,1600]:
        for c in ['zero','low','high','weighted']:
            for seed in range(5):
                geometry.append(dict(epoch=epoch,condition=c,seed=seed,gene='PANEL',D=.004+seed*.00002))
    for epoch in [400,800,1600]:
        for contrast in ['low minus high','weighted minus low']:
            gc.append(dict(epoch=epoch,contrast=contrast,gene='PANEL',mean=0.,low=-.0002,high=.0002))
        for gene in ['PANEL','CLEC10A','CD1C']:
            for contrast in ['low minus zero','weighted minus low']:
                cc.append(dict(epoch=epoch,contrast=contrast,gene=gene,decoder='conditional_affine',
                    subset='all_target',metric='variation_skill',mean=.01,low=-.002,high=.022))
    fig,axes=render(pd.DataFrame(geometry),dict(geometry_contrasts=gc,conditional_contrasts=cc),
                    'LAYOUT TEST ONLY: constructed numbers, not study results')
    assert axes.shape==(2,3) and len(axes[0,0].containers)==4
    for ax in axes.flat:
        for container in ax.containers:
            assert len(container.lines[0].get_xdata()) in [3,4]
    fig.savefig(tmp_path/'layout_test.png',dpi=100)
    assert (tmp_path/'layout_test.png').stat().st_size>1000
    plt.close(fig)
