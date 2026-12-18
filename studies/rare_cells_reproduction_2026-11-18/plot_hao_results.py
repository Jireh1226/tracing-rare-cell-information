"""Plot the paired seed-0 label-supply sensitivity from audited predictions."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'

def main():
    assert json.loads((DATA/'LABEL_SUPPLY_AUDIT.json').read_text())['status']=='passed'
    reps=['expression','PCA20','PCA50','AE20','AE50']
    values={}
    for fold in range(4):
        for budget,dirs in [('500',[f'readouts_fold{fold}',f'pca_refined_fold{fold}',f'ae_fold{fold}']),
                            ('all',[f'full_labels_fold{fold}'])]:
            for directory in dirs:
                for row in json.loads((DATA/directory/'RESULTS.json').read_text()):
                    if row['seed']!=0 or row['family']!='logistic':continue
                    if directory.startswith('readouts') and row['representation']!='expression':continue
                    for d,v in row['test'].items():
                        values[budget,row['representation'],row['target'],d]=v['AP']
    donors=[f'P{i}' for i in range(1,9)]
    rng=np.random.default_rng(20261118);boot=rng.integers(0,8,size=(5000,8))
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,target,title in zip(axes,['MAIT','gdT'],['MAIT cells','Gamma-delta T cells']):
        for budget,offset,color,label in [('500',-.12,'#4477AA','500 training labels'),
                                          ('all',.12,'#CC6677','All training-donor labels')]:
            matrix=np.array([[values[budget,r,target,d] for d in donors] for r in reps])
            means=matrix.mean(1)
            intervals=np.quantile(matrix[:,boot].mean(2),[.025,.975],axis=1)
            ax.errorbar(np.arange(5)+offset,means,yerr=np.vstack([means-intervals[0],intervals[1]-means]),
                        fmt='o',capsize=3,color=color,label=label)
        ax.set_title(title);ax.set_xticks(range(5),['Input','PCA 20','PCA 50','AE 20','AE 50'])
        ax.set_ylim(0,1.02);ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Held-out donor average precision')
    axes[1].legend(loc='lower left',frameon=False,fontsize=9)
    fig.suptitle('Readout label supply and compression',fontsize=13)
    fig.text(.5,.01,'Linear readouts; matched seed-0 representations; 8 test donors. Bars: donor-bootstrap 95% intervals.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.95])
    fig.savefig(DATA/'label_supply_and_compression.png',dpi=180)
    fig.savefig(DATA/'label_supply_and_compression.pdf')
    plt.close(fig)

    if not (DATA/'FINAL_CONTROL_SUMMARY.json').exists():
        return
    assert json.loads((DATA/'FINAL_CONTROL_AUDIT.json').read_text())['status']=='passed'
    rows=json.loads((DATA/'FINAL_CONTROL_SUMMARY.json').read_text())['means']
    selected=['expression','PCA50','AE50','warmAE50']
    fig,ax=plt.subplots(figsize=(9,4.5))
    for family,offset,color,label in [('logistic',-.10,'#4477AA','Linear classifier'),
                                     ('MLP',.10,'#CC6677','Neural classifier')]:
        matrix=np.array([[next(row for row in rows if row['representation']==rep
                        and row['family']==family and row['target']=='gdT'
                        and row['metric']=='AP')['by_donor'][d] for d in donors]
                        for rep in selected])
        means=matrix.mean(1)
        intervals=np.quantile(matrix[:,boot].mean(2),[.025,.975],axis=1)
        ax.errorbar(np.arange(4)+offset,means,
                    yerr=np.vstack([means-intervals[0],intervals[1]-means]),
                    fmt='o',capsize=3,color=color,label=label)
    ax.set_xticks(range(4),['Input expression','PCA 50','Original AE 50','PCA-initialized AE 50'])
    ax.set_ylabel('Gamma-delta average precision')
    ax.set_ylim(.4,1.0);ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,loc='lower left')
    ax.set_title('Identification depends on the readout and initialization')
    fig.text(.5,.015,'All fitting-donor labels; seed 0; 8 test donors. Bars: donor-bootstrap 95% intervals.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.055,1,1])
    fig.savefig(DATA/'gamma_delta_readout_controls.png',dpi=180)
    fig.savefig(DATA/'gamma_delta_readout_controls.pdf')
    plt.close(fig)

if __name__=='__main__':main()
