from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Marrow: are the gene directions (columns of W) the ones PCA would give, and do genes that share a direction vary together?
import json, numpy as np
R=json.load(open(ROOT/'results/jarvis_eval5.json')); A=['high','low','weighted']
print(len(R),'fits | conditions in order: 1,000 cDC2 at 5%, 100 at 0.5%, the same 100 at 5% of the loss')
def line(t,f,Q,d=3):
    m=[np.mean([f(r) for r in Q if r['arm']==a and f(r) is not None]) for a in A]; v=[f(r) for r in Q if f(r) is not None]
    print(f'{t:74s}',' '.join(f'{x:.{d}f}' for x in m),f'| range over fits {min(v):.{d}f} to {max(v):.{d}f}')
for model in ['hidden','original']:
    Q=[r for r in R if r['model']==model]; print('=====',{'hidden':'new model, h=ReLU(Wx)','original':'original model, h=Wx'}[model])
    line('share of the network space that is the top-8 PCA space',lambda r:r['same_space_pca'],Q); line('   same, PCA without centring',lambda r:r['same_space_pca_uncentred'],Q); line('   inside the span of the top-8 PCA directions and the mean profile',lambda r:r['inside_pca_plus_mean'],Q); line('variance captured by the network space, relative to PCA (best possible = 1)',lambda r:r['variance_vs_pca'],Q); line('share of all variance that the top-8 PCA captures',lambda r:r['pca_share_of_variance'],Q)
    for s,n in [('recovered','genes recovered at R2>=0.5'),('markers','the 40 markers')]:
        print('  --',n); line('number of genes',lambda r:r[s]['genes'],Q,1)
        for k,t in [('cos_vs_pca','cosines between genes: network versus PCA, correlation over pairs'),('cos_vs_corr','cosine versus how strongly the two genes vary together, correlation over pairs'),('pca_vs_corr','   same for PCA'),('rms_cos','typical (rms) cosine'),('strong_pairs','pairs with cosine above 0.7'),('strong_mean_corr','   their mean expression correlation'),('strong_share_positive','   share positively correlated'),('strong_share_above_01','   share with correlation above 0.1'),('all_mean_corr','mean expression correlation, all pairs'),('all_share_above_01','   share with correlation above 0.1, all pairs'),('opposite_pairs','pairs with cosine below -0.5'),('opposite_mean_corr','   their mean expression correlation'),('unrelated_pairs','pairs with |correlation| below 0.02'),('unrelated_rms_cos','   their typical (rms) cosine'),('unrelated_share_strong','   share with |cosine| above 0.7')]: line(t,lambda r:r[s][k],Q)
