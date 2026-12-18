from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Marrow: (1) does the program count depend on the cutoff; (2) what rarity does to the dendritic program and to its direction in the eight-neuron space.
import json, itertools, numpy as np
R=json.load(open(ROOT/'results/jarvis_eval7.json')); A=['high','low','weighted']; K=20; iu=np.triu_indices(K,1)
I={r['fold']:r['info'] for r in R if r['model']=='programs' and r['K']==K}
def flip(d):
    d=np.asarray(d,float); sg=np.array(list(itertools.product([1,-1],repeat=len(d)))); return float((np.abs(sg@d/len(d))>=abs(d.mean())-1e-12).mean())
def show(t,m,fn,d=2):
    G={(r['arm'],r['fold'],r['seed']):fn(r) for r in R if r['model']==m}; ks=sorted({k[1:] for k in G}); M=np.array([[G[(a,)+k] for a in A] for k in ks],float); r=M[:,1]-M[:,0]; w=M[:,2]-M[:,1]
    print(f'   {t:62s}',' '.join(f'{x:.{d}f}' for x in M.mean(0)),f'| rarity {r.mean():+.{d+1}f} up {(r>1e-9).sum()}/15 p={flip(r):.4f} | weighting {w.mean():+.{d+1}f} down {(w<-1e-9).sum()}/15 p={flip(w):.4f}')
dc={f:[k for k in range(K) if I[f][k]['top'][0][0]=='cDC2'][0] for f in I}
mono={f:[k for k in range(K) if 'Mono' in I[f][k]['top'][0][0] or 'ProMono' in I[f][k]['top'][0][0]] for f in I}
print('programs at least this well recovered, of 20 (all 45 fits): network output / best linear readout / PCA / PCA floored at zero')
for c in [.3,.4,.5,.6,.7,.8]: print(f'   cutoff {c:.1f}:',' | '.join(f"{n} {np.mean([(np.array(r['20'][q])>=c).sum() for r in R if r['model']==m]):4.1f}" for n,m,q in [('new model','hidden','own'),('its linear readout','hidden','linear'),('original model','original','own'),('its linear readout','original','linear'),('PCA','pca','own'),('PCA floored','pca','floored')]))
print('lowest total recovered in any of the 45 fits: new',round(min(sum(r['20']['own']) for r in R if r['model']=='hidden'),2),'original',round(min(sum(r['20']['own']) for r in R if r['model']=='original'),2),'| a linear readout cannot exceed 8')
print('share of cells with a program above 2 SD: median',np.round(np.median([i['share_on'] for f in I for i in I[f]]),3),'range',np.round([min(i['share_on'] for f in I for i in I[f]),max(i['share_on'] for f in I for i in I[f])],3))
for f in I: print('fold',f,'dendritic program: top types',I[f][dc[f]]['top'],'| monocyte programs',[I[f][k]['top'][0][:2] for k in mono[f]])
def C(r): M=np.zeros((K,K)); M[iu]=r['20']['cos']; return M+M.T
for m,n in [('hidden','new model'),('original','original model'),('pca','PCA')]:
    print(n); show('dendritic program recovered by the output',m,lambda r:r['20']['own'][dc[r['fold']]]); show('dendritic program recovered by the best linear readout',m,lambda r:r['20']['linear'][dc[r['fold']]]); show('all other programs recovered by the output, mean',m,lambda r:np.mean(np.delete(r['20']['own'],dc[r['fold']])))
    if m!='pca':
        show('   output minus linear readout, dendritic program',m,lambda r:r['20']['own'][dc[r['fold']]]-r['20']['linear'][dc[r['fold']]])
        show('rank of the dendritic program among 20 (1 = best recovered)',m,lambda r:1+(np.array(r['20']['own'])>r['20']['own'][dc[r['fold']]]).sum(),1)
        show('cosine of its direction with the closest other program',m,lambda r:np.max(C(r)[dc[r['fold']]])); show('   same, absolute value',m,lambda r:np.max(np.abs(C(r)[dc[r['fold']]]))); show('typical (rms) cosine with the other 19 programs',m,lambda r:np.sqrt((C(r)[dc[r['fold']]]**2).sum()/19)); show('mean cosine with the monocyte programs',m,lambda r:np.mean(C(r)[dc[r['fold']],mono[r['fold']]]))
        show('over all programs: cosine with the closest other program, mean',m,lambda r:np.mean(np.max(np.abs(C(r)),0))); show('median angle between two program directions (degrees)',m,lambda r:np.median(np.degrees(np.arccos(np.clip(np.abs(r['20']['cos']),0,1)))),1)
