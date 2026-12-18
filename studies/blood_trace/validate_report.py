"""Check the five-page manuscript and selected results against the archived analyses."""
from pathlib import Path
import csv, hashlib, json, re, subprocess, io
from statistics import mean, stdev
from math import sqrt
from analyze_marker_directions import analyze
from marrow_programs import analyze_programs

BASE = Path(__file__).resolve().parent
FIVE = json.loads((BASE.parent/"five_seed_summary.json").read_text())
PAPER = BASE.parents[1]/"paper"
SOURCES = ("main.tex", "references.bib", "neurips_2026.sty", "environ.sty",
           "trimspaces.sty", "figures/marker_directions.pdf")
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

FOLLOWUP_HASHES = {
    'sharing_mechanism_2026-12-16/results/b_error_swap.json': '36a405a2adab592ac75a3a51ea7db190ae12e8afa076b62906cb8fd47f782a15',
    'sharing_mechanism_2026-12-16/results/c_directions.json': '5de0a6e9c6d9c7885248244b41a5e15adcf02c8919205241ea3ef67c1fd023e2',
    'sharing_mechanism_2026-12-16/results/g_center.json': '412c591bf499da0811d34e7a31a48f1e1aa666885f8b2468aadff44de8011510',
    'open_questions_2026-12-15/results/protocols.json': '2f8e465afe5f350e35456888876809fe21c51978d67c0a1aa750cac60312fbc3',
    'open_questions_2026-12-15/results/sharing.json': 'fbd966c78621ed6e75ec3a6193adf495b9eba922e91d374121343049feab64cf',
    'open_questions_2026-12-15/results/training_only.json': '1433a6434e846d71de9e1e2867639f666e9b9779fe928d1ab98e037069ba78d8',
    'open_questions_2026-12-15/results/blood.json': 'db45d33ef3eecf3fea8e6585140f5cad99389d012131ffffc02e9761644c83d6',
    'open_questions_2026-12-15/results/margin_reason.json': '1b46389b8e09de761bbd9a944d1c34d461da479907367fd8371d69d95842a02e',
    'open_questions_2026-12-15/results/margin_reason_2.json': '25b76bf91718b1b3b41831c2694333eb3bfcad9262acdfa430dcc10ae4c9d165',
    'open_questions_2026-12-15/results/report_classifier.json': 'b08300f52d41736177edffa09e7331d506115f4b465f5d154d125f3d86e856b4',
    'open_questions_2026-12-15/results/classifier.json': 'ac5af31273ef674af977abdbb1c225ae92db331823a6239284dea4de59ba63ed',
    'open_questions_2026-12-15/results/cohort.json': '2d41f9809044d6d7d24db03484231d97932f2b5be844dc7398df1b88d854d1f4',
    'superposition_test_2026-12-15/results/published_definitions.json': 'd005a2554cfc4dd5f8ef6ab5c1f922e15ffa44b320839391e69d910bced715b8',
    'superposition_test_2026-12-15/results/any_decoder.json': 'bfdeaea45ab41c58a370aad1d32f3efb8ac1560ffdd9c82ceeab1c122613a0ea',
    'superposition_test_2026-12-15/results/marrow.json': 'd6fa79e5465536eadd76318f206648b6b3e32f1b6bd650af9322949d3d0eb72a',
    'rare_cells_execution_2026-11-14/analysis_v1/RESULTS.json': '76b198a24be756e61e91874d02d08b9c7e0cd0bffde325bee7f8a6d89aef3abc',
}

def validate_followups(tex):
    """Recompute the follow-up contrasts from saved summaries. No model fitting."""
    from itertools import product
    import numpy as np
    from scipy.stats import t
    q = BASE.parent / 'open_questions_2026-12-15' / 'results'
    s = BASE.parent / 'superposition_test_2026-12-15' / 'results'
    checked = {}
    def read(folder, name):
        src = folder/name
        key = str(src.relative_to(BASE.parent))
        checked[key] = digest(src)
        assert checked[key] == FOLLOWUP_HASHES[key], key
        return json.loads(src.read_text())
    arms = ('high','low','weighted')
    def section(a,b):
        return ' '.join(tex.split(a,1)[1].split(b,1)[0].split())
    methods = section(r'\section{Methodology}',r'\section{Results}')
    setup = section(r'\label{tab:setup}',r'\end{table}')
    representation = section(r'\section{Results}',r'\subsection{Rare-cell identification in marrow and blood}')
    identification = section(r'\subsection{Rare-cell identification in marrow and blood}',r'\subsection{Marker recovery by the decoder and ridge regression}')
    abstract = section(r'\begin{abstract}',r'\end{abstract}')
    def has(where,*strings):
        for v in strings:
            assert v in where, v
    def indexed(rows,fields):
        result = {tuple(r[k] for k in fields):r for r in rows}
        assert len(result)==len(rows)
        return result
    def interval(v):
        m = np.mean(v)
        radius = t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/sqrt(len(v))
        return [float(x) for x in (m,m-radius,m+radius)]
    def rounded(v,k=3):
        return [round(float(x),k) for x in v]
    report = {'source_sha256':checked}
    # This R^2 uses squared errors, unlike the program correlations in Table 2.
    genes = [r for r in read(s,'published_definitions.json') if r['model']=='study']
    key=('fold','seed','arm')
    assert set(indexed(genes,key))==set(product(range(3),range(10000,10040),arms))
    counts = [r['genes_nonlinear'] for r in genes]
    assert all(8 < r['genes_recovered'] and r['weakest_overlap']>0 and
               0 < r['genes_nonlinear']<=r['genes_own'] for r in genes)
    summary = [round(mean(counts)),min(counts),max(counts)]
    assert summary==[94,68,122]
    nonlinear = section(r'\textbf{Nonlinear superposition.}', r'\textbf{Shared neurons.}')
    has(nonlinear, 'genes that needed nonlinear decoding', 'recovered genes with overlapping directions',
        r'\citep{prieto2026}', r'R^2\geq0.5', 'ReLU decoder', r'R^2<0.5',
        'best linear fit on test cells', 'common nonlinear probe', 'two 128-unit layers, five seeds')
    has(abstract,'94 genes','nonlinear superposition')
    has(representation,'94 of 2,000 genes','no linear decoder','nonlinear superposition',
        'directions also overlapped with those of other genes','no clear rise with rarity')
    report['nonlinear_genes'] = [mean(counts),min(counts),max(counts)]
    flexible=read(s,'any_decoder.json')
    probe=[]
    for name in ('study','linear_output','pca'):
        rows=[r for r in flexible if r['model']==name]
        assert len(indexed(rows,key))==45
        probe.append(round(mean(r['genes_nonlinear_any'] for r in rows)))
    assert probe==[118,55,55]
    has(representation,'118','55','PCA')
    report['probe_genes']=probe
    # Compare matched checkpoints only. The 40-seed models had different stopping.
    paired = read(s,'marrow.json')
    ap=[]
    for model in ('original','linear_output'):
        rows=[r for r in paired if r['model']==model and 'ap_activations' in r]
        m=indexed(rows,key)
        assert set(m)==set(product(range(3),range(10000,10005),arms))
        if model=='original':
            assert all(r['checkpoint']=='checkpoint_0100.npz' for r in rows)
        ap.append(np.array([[np.concatenate([m[f,k,a]['ap_activations'] for f in range(3)])
                             for a in arms] for k in range(10000,10005)]).mean(0))
    assert all(v.shape==(3,8) for v in ap)
    assert np.all(ap[0][1]-ap[0][0] > ap[1][1]-ap[1][0])
    assert [rounded(v.mean(1)[:2]) for v in ap]==[[.735,.602],[.777,.318]]
    has(methods,'100 epochs','five seeds')
    has(identification,'At 100 epochs', 'AP fell more with linear output than with ReLU', 'all eight donors')
    report['matched_logistic_ap'] = [v.mean(1).tolist() for v in ap]
    # A different archived run supports only the MLP qualification.
    earlier=read(BASE.parent/'rare_cells_execution_2026-11-14'/'analysis_v1','RESULTS.json')['records']
    def mlp_change(model):
        x={(r['seed'],r['condition'],n):v['identification']['mlp']['all_cell_AP']
           for r in earlier if r['width']==8 and r['model']==model for n,v in r['donors'].items()}
        assert len(x)==5*8*3
        return mean(x[i,'low',n]-v for (i,a,n),v in x.items() if a=='high')
    report['earlier_mlp_changes']=[mlp_change(k) for k in ('relu','linear')]
    assert rounded(report['earlier_mlp_changes'])==[-.058,-.047]
    # One comparison per setting, paired across folds and seeds. Both percentages
    # use the mean of A at 5% as denominator, including the weighting contrast.
    inp = read(q,'protocols.json')['fits']
    lookup = indexed(inp,('donors','genes','start','fold','seed','arm'))
    options = [('five','forty'),('variance','dispersion'),('xavier','normal'),
               ('fixed','best'),('others','precursors')]
    assert len(lookup)==8*3*12*3
    grid={}
    for cfg in product(*options):
        split,features,init,stop,panel=cfg
        x=np.array([[mean(lookup[split,features,init,f,k,a][stop+'_'+panel]['A']
                     for f in range(3)) for a in arms] for k in range(10000,10012)])
        grid[cfg]=np.diff(x,axis=1)*100/x[:,0].mean()
    baseline=tuple(v[1] for v in options)
    contrasts={i:values.mean(0).tolist() for cfg,values in grid.items()
               if sum(a!=b for a,b in zip(cfg,baseline))==1
               for i in range(5) if cfg[i]!=baseline[i]}
    assert len(grid)==32 and len(contrasts)==5
    assert [i for i,(r,w) in contrasts.items() if r<0<w]==[1]
    assert rounded(contrasts[1],1)==[-4.8,6.3]
    has(methods,'most variable genes','dispersion','32 combinations','12 seeds each')
    has(representation, 'five settings varied separately over 12 seeds', 'most variable genes reproduced both predicted shifts',
        r'$A$ fell 8.6\% with rarity (H1) and largely recovered with weighting (H2)',
        'The decline reflected weaker marker influence while overlap fell slightly',
        'the cDC2 program overlapped slightly more',
        'Across 40 seeds, $A$ barely changed with rarity and fell with weighting')
    # Five-seed component changes are documented in the team draft and the claim map.
    assert FIVE['log_strength_change']==-.167 and FIVE['log_overlap_change']==-.021
    report['single_setting_A_changes_pct'] = contrasts
    # Equation 3 separates the two inputs to the original dimensionality score.
    has(methods, r'S_j=\|w_j\|^2', r'I_j=\sum_{k\ne j}\frac{(w_j^\top w_k)^2}{S_j}',
        r'D_j=\frac{S_j}{S_j+I_j}', r'A=\frac{1}{20}\sum_{j\in M}D_j',
        r'D_j=0\ \text{if }S_j=0', 'log changes', 'training donors only',
        'with and without refitting logistic regression')
    # Independent algebra check on synthetic vectors, including a zero marker.
    W = np.random.default_rng(6362).normal(size=(8,2000))
    W[:,0] = 0
    w = W[:,:20]
    strength = (w*w).sum(0)
    old_d = np.divide(strength**2, ((w.T@W)**2).sum(1),
                      out=np.zeros(20), where=strength>0)
    unit = np.divide(w, np.sqrt(strength), out=np.zeros_like(w), where=strength>0)
    projections = unit.T @ W
    np.fill_diagonal(projections, 0)
    overlap = (projections**2).sum(1)
    split_d = np.divide(strength, strength+overlap, out=np.zeros(20), where=strength>0)
    np.testing.assert_allclose(old_d, split_d, rtol=1e-12, atol=1e-14)
    report['synthetic_marker_equivalence_max_error'] = float(np.max(abs(old_d-split_d)))
    # Average within donors of a fold, then within a seed. The interval covers seeds.
    shared=indexed(read(q,'sharing.json'),key)
    assert set(shared)==set(product(range(3),range(20000,20200),arms))
    x=np.array([[mean(mean(shared[f,k,a]['sharing']) for f in range(3)) for a in arms]
                for k in range(20000,20200)])
    rise,fall=map(interval,np.diff(x,axis=1).T)
    assert rounded(x.mean(0))==[.249,.267,.263]
    assert rounded(rise)==[.018,.008,.028] and fall[1]<0<fall[2]
    has(setup,'200 seeds, epoch 100','20 seeds, best by 800','500 or 50 / 10,000')
    has(representation,'neuron sharing 200',
        'Neuron sharing & '+' & '.join(f'{v:.3f}' for v in x.mean(0)))
    report['sharing']={'means':x.mean(0).tolist(),'rarity':rise,'weighting':fall}
    # Calibration on training donors only, with the prespecified program index per fold.
    training=read(q,'training_only.json')
    prog=indexed([r for r in training if 'arm' in r],key)
    dc=(16,12,2)
    for metric,want in [('linear',[.384,.315,.397]),('decoder',[.789,.764,.790])]:
        x=np.array([[mean(prog[f,k,a][metric][dc[f]] for f in range(3)) for a in arms]
                    for k in range(10005,10040)])
        assert rounded(x.mean(0))==want
        if metric=='linear':
            assert np.all(x[:,0]>x[:,1]) and np.all(x[:,1]<x[:,2])
        report['training_only_'+metric]=x.mean(0).tolist()
    has(representation,'all 35 seeds')
    # Four equally sized test pairs. Compute a rate per donor before averaging.
    cohort=read(q,'cohort.json')
    design=[r for r in cohort if r['model']=='setup']
    assert len(design)==4 and len({n for r in design for n in r['test']})==8
    for r in design:
        assert [len(r[k]) for k in ('training','validation','test')]==[5,2,2]
        assert len(set(r['training']+r['test']+r['validation']))==9
    net=indexed([r for r in cohort if r['model']=='network'],key)
    assert len(net)==4*20*3
    assert all(r['validation_false_positives']*100<=r['validation_others'] for r in net.values())
    def donors(qry):
        return np.array([[[qry(d) for f in range(4) for d in net[f,k,a]['donors']]
                          for a in arms] for k in range(30000,30020)]).mean(0)
    a=donors(lambda d:d['ap'])
    fp=donors(lambda d:100*d['false_positives']/d['others'])
    assert a.shape==(3,8) and np.all((a[1]<a[0]) & (a[1]<a[2]))
    assert rounded(a.mean(1))==[.906,.789,.901] and rounded(fp.mean(1),1)==[1.4,1.5,1.5]
    has(methods,'GSE194122',r'\citep{luecken2021}')
    has(identification,'Weighting largely restored logistic AP in both marrow cohorts')
    report['second_cohort']={'AP':a.mean(1).tolist(),'FPR_percent':fp.mean(1).tolist()}
    # Select solely by validation loss. Each donor is tested in one fold.
    limits = indexed(read(q,'report_classifier.json'),key)
    mlps = indexed(read(q,'classifier.json'),key)
    assert len(limits)==36 and limits.keys()==mlps.keys()
    assert sum(r['stopped_by_limit'] for r in limits.values())==24
    assert all(r['epochs']==400 for r in limits.values() if r['stopped_by_limit'])
    scores={}
    for row in mlps.values():
        assert not row['without_fitted'] and len(row['settings'])==48
        chosen=min(row['settings'],key=lambda c:c['validation_loss'])
        for donor,ap in zip(row['donors'],chosen['test']):
            scores.setdefault(donor,{}).setdefault(row['arm'],[]).append(ap)
    tuned=np.array([[mean(g[a]) for a in arms] for g in scores.values()])
    assert tuned.shape==(8,3) and sum(tuned[:,1]<tuned[:,2])==7
    assert rounded(tuned.mean(0))==[.790,.564,.669]
    has(methods,'48 settings','80 epochs in batches of 1,024')
    has(identification,'Mean MLP AP improved only after retuning', 'seven of eight donors')
    report['tuned_mlp_ap']=tuned.mean(0).tolist()
    blood=read(q,'blood.json')
    paired=[]
    for r in blood['memorization']:
        mask=np.array(r['inside'],bool)
        if np.all(mask): continue
        assert np.any(mask)
        keep=np.array(r['weighted'])
        paired.append([keep[mask].mean(),keep[~mask].mean()])
    xy=np.array(paired)
    assert xy.shape==(577,2) and np.all(xy[:,0]>xy[:,1])
    assert rounded(100*xy.mean(0),1)==[35.6,1.6]
    has(identification,'577',r'35.6\%',r'1.6\%','the same cells retained')
    report['same_cells_retained']=xy.mean(0).tolist()
    # Distinguish average shifts along the line of centers from individual scores.
    def subgroup(rows):
        delta=lambda k:np.array([mean(r['weighted'][k])-mean(r['low'][k]) for r in rows])
        return (delta('rank')>1e-12)&(delta('margin')< -1e-12)
    mask=subgroup(blood['margins'])
    assert len(mask)==3649 and mask.sum()==1328
    def metric(a,k):
        return np.array([r[a][k] for r in blood['margins']])[mask]
    pos=((metric('weighted','top')-metric('low','top'))*
         (1/metric('weighted','bottom')+1/metric('low','bottom'))/2).mean(1)
    assert round(float(pos.sum()),1)==-63.4 and round(float((pos>0).mean()),2)==.06
    order=read(q,'margin_reason.json')
    assert np.array_equal(subgroup(order),mask)
    assert [r['fold'] for r in order]==sorted(r['fold'] for r in order)
    axis=indexed(read(q,'margin_reason_2.json'),key)
    def z(a):
        return np.concatenate([np.mean([axis[f,k,a]['standardized'] for k in range(3)],0)
                               for f in range(4)])[mask]
    share=float((z('weighted')>z('low')).mean())
    assert round(100*share,1)==95.3
    # The smaller-margin subgroup remains in the audit, outside the five-page narrative.
    report['directional_share']=share
    # An equal test-set allowance is retrospective, unlike the validation cutoffs.
    budgets=[r for r in blood['examples'] if r['donor'] is None]
    assert len(indexed(budgets,('fold','draw')))==12
    missed=[]
    for draw in range(3):
        rows=[r for r in budgets if r['draw']==draw]
        assert sum(r['cells'] for r in rows)==1619
        assert sum(r['others']//100 for r in rows)==715
        missed.append([sum(r['missed_at_rate']['0.01'][n] for r in rows) for n in ('140','500')])
    assert [round(float(x)) for x in np.mean(missed,0)]==[140,83]
    has(methods,'rounding down')
    has(identification,r'1\% test budget','140 to 83 of 1,619')
    report['missed_by_draw_at_one_percent']=missed
    # Check two different questions. Encoder geometry concerns mean cell profiles.
    # The gene count concerns nonlinearly recoverable individual genes.
    mechanism=BASE.parent/'sharing_mechanism_2026-12-16'/'results'
    raw=read(mechanism,'c_directions.json')
    centers=read(mechanism,'g_center.json')
    geometry={}
    for cohort,mono,nfolds,first,nseeds,want_d,want_s,decline,ndown in [
        ('HCA','CD14 Mono',3,10000,40,[8.04,7.45,7.96],[8.69,8.70,8.69],7.3,120),
        ('GSE194122','CD14+ Mono',4,30000,20,[10.22,8.94,10.11],[8.53,8.53,8.52],12.5,79)]:
        seeds=range(first,first+nseeds)
        def pick(rows):
            return [r for r in rows if r['cohort']==cohort and r['model']=='study']
        records=indexed(pick(raw),key)
        ctr=indexed(pick(centers),('fold','seed'))
        assert set(records)==set(product(range(nfolds),seeds,arms))
        assert set(ctr)==set(product(range(nfolds),seeds))
        def metric(name):
            return np.array([[[records[f,k,a]['test'][mono][name] for a in arms]
                              for f in range(nfolds)] for k in seeds])
        distinct,common=metric('distinct'),metric('shared')
        # Shared expression projected before encoding excludes the portion of the
        # input residual that maps onto the monocyte axis after encoding.
        parallel=common+metric('leak')
        assert np.allclose(parallel,metric('length')*metric('cosine'))
        assert np.allclose(np.hypot(distinct,parallel),metric('length'))
        for name,values,expected in [('shared',common,want_s),('distinct',distinct,want_d)]:
            check=np.array([[[ctr[f,k]['v'][a]['test|'+mono][name] for a in arms]
                            for f in range(nfolds)] for k in seeds])
            assert np.allclose(values,check,atol=1e-6)
            assert rounded(values.mean((0,1)),2)==expected
        means=distinct.mean((0,1))
        drop=100*(1-means[1]/means[0])
        assert round(float(drop),1)==decline
        assert (distinct[:,:,1]<distinct[:,:,0]).sum()==ndown
        assert (distinct[:,:,2]>distinct[:,:,1]).all()
        shared_ci=interval((common[:,:,1]-common[:,:,0]).mean(1))
        assert shared_ci[1]<0<shared_ci[2]
        geometry[cohort]=dict(pairs=nfolds*nseeds,declines=ndown,
            mean_distinct=means.tolist(),percent_drop=float(drop),
            mean_shared=common.mean((0,1)).tolist(),shared_change_95ci=shared_ci,
            mean_parallel=parallel.mean((0,1)).tolist())
    positions = section(r'\textbf{Cell positions.}', r'\textbf{Profile retention.}')
    has(positions, 'less distinct in latent space', '15 nearest neighbors by Euclidean distance within test donors',
        r'most false positives at 0.5\% under uniform loss were CD14 monocytes',
        'whether shared signal grew or distinct signal weakened',
        "centered mean profiles on each fold's test mean", r"projected cDC2 onto the monocyte axis \citep{bolukbasi2016}",
        "After encoding, we measured the projection's length", "cDC2 profile's distance from that axis")
    for row, name in [('Shared signal length','mean_shared'), ('Distinct signal length','mean_distinct')]:
        has(representation,row+' & '+' & '.join(f'{v:.2f}' for v in geometry['HCA'][name]))
    has(representation,'120 paired fits',r'7.3\%','GSE194122','79 of 80 pairs',r'12.5\%')
    report['cell_type_geometry']=geometry
    by_fit=indexed(genes,key)
    per_seed=np.array([[mean(by_fit[f,k,a]['genes_nonlinear'] for f in range(3))
                        for a in arms] for k in range(10000,10040)])
    change=interval(per_seed[:,1]-per_seed[:,0])
    assert rounded(per_seed.mean(0),1)==[93.8,95.0,93.3]
    assert rounded(change[1:],1)==[-0.3,2.7]
    has(representation,'Genes in superposition & '+' & '.join(f'{v:.1f}' for v in per_seed.mean(0)),
        '[-0.3,2.7]')
    report['nonlinear_count_by_condition']=dict(means=per_seed.mean(0).tolist(),rarity_95ci=change)
    # Earlier hidden-ReLU fits. Per donor, the high-frequency network keeps its
    # activations and receives bias shifts to match the low-frequency mean outputs.
    swap=read(mechanism,'b_error_swap.json')
    assert len(indexed(swap,('seed','fold','donor')))==40
    def overlap(row,condition,suffix):
        pair=row['pairs'][condition]
        damage=np.maximum([pair[g+suffix] for g in ('cDC2','Pre-cDC')],0)
        assert damage.shape==(2,8) and np.all(damage.sum(1)>0)
        return np.min(damage/damage.sum(1,keepdims=True),axis=0).sum()
    def shift(r):
        return (overlap(r,'high_effects_low_error','_bias')
                -overlap(r,'high_effects_high_error',''))
    bias=np.array([[mean(shift(r) for r in swap if r['seed']==k and r['fold']==f)
                    for f in range(3)] for k in range(10000,10005)])
    assert rounded(interval(bias.mean(1)))==[.028,.004,.052]
    has(methods,'output biases','five earlier seeds')
    # Table 2 carries the scores. The paired effects and intervals remain in the audit.
    assert rise[0]>0 and bias.mean()>0
    has(representation,'The sharing score rose with rarity', 'Changing only decoder biases',
        'raised it with neuron activity fixed', 'the increase alone could not establish greater sharing')
    conclusion=section(r'\section{Conclusion}',r'\begingroup')
    # The hypotheses describe rare cells. The marrow cohorts test cDC2
    # separation and identification, while blood supplies the recovery comparison.
    background=section(r'\section{Background}',r'\section{Methodology}')
    h12=section(r'\textbf{H1 (rarity).}', 'To test both predictions,')
    assert 'cDC2' not in h12
    has(h12, r'reducing a population’s share of training cells from 5\% to 0.5\%',
        'lowers marker distinctness while preserving marker reconstruction and cell identification',
        r'At 0.5\% frequency, giving rare cells 5\% of the loss increases marker distinctness')
    has(background,'To test both predictions, we followed type 2 conventional dendritic cells (cDC2) in bone marrow',
        r'ridge regression recovered blood \gd{} T-cell markers from the same activations',
        r'\textbf{H3 (marker recovery).} Upweighting rare cells benefits ridge regression more than the tied decoder')
    has(methods,'We checked cDC2 separation and identification in a second marrow cohort (GSE194122)',
        r'To compare the markers used for identification with those recovered by the decoder, we chose \gd{} T cells')
    has(conclusion,'the encoder retained what they shared with monocytes but lost part of what set them apart',
        'We found nonlinear superposition but no clear increase with rarity',
        'Marker reconstruction and separation from precursors remained strong',
        'the classifier missed more cDC2 cells across marrow',
        'recommend testing against all other cell types',
        'giving no support for H1', 'contradicting H2', 'Only the five-seed study supported both',
        'All eight atlas blocks supported H3', 'Even when weighting lowered $A$, it improved identification',
        'In both marrow cohorts, reweighting a tenth as many cDC2 cells brought AP within 0.005',
        'This suggests reweighting labeled cells before collecting more',
        r'In blood, weighting cut misses but raised decoder error, while adding \vd{} cells reduced both',
        r'\textbf{Future work.} With additional resources, we would increase the number of rare cells '
        'using either existing or new donors while holding the loss share fixed.',
        'Comparing identification on unseen donors would help determine whether greater donor diversity improves generalization.')
    # Compare the mean AP in the high-frequency and reweighted arms. This is
    # descriptive, not an equivalence test. The tenfold change applies to targets.
    has(setup, '1,000 or 100 / 20,000', '500 or 50 / 10,000')
    has(methods, r'For H2 we raised $\pi$ to 5\% for those same cells')
    assert all(fewer > more for fewer,more in missed)
    assert 'Neuron sharing rose' not in conclusion
    report['decoder_bias_control_5_seeds']=interval(bias.mean(1))
    # Check the two H1 retention rules against the correct populations and studies.
    classifier_method=section(r'\subsection{Evaluating rare-cell identification}',r'\subsection{Investigating decoder recovery}')
    recovery_method=section(r'\subsection{Investigating decoder recovery}',r'\section{Results}')
    recovery=section(r'\subsection{Marker recovery by the decoder and ridge regression}',r'\section{Changes')
    has(classifier_method,'shuffled-label AP (40 seeds)',r'(\mathrm{AP}-p_0)/(1-p_0)>0.5','(five seeds)')
    has(recovery_method,r'over 25\% in the five-seed study','any positive margin in the 40-seed study')
    has(methods,r'In both studies, paired 95\% $t$-intervals for $\Delta A$ across seeds',
        'had to exclude zero in the predicted direction','Distinctness $A$ ranges from 0 to 1',
        'RNA-based labels','partly RNA-derived', 'logistic AP across marrow on genes')
    has(abstract,r'weakened by 7.3\%','1,023 of 2,580 instead of 682',
        'giving rare cells more weight reduced missed detections but increased marker reconstruction error',
        'distributed that same weight across more rare cells, missed detections fell further and reconstruction error decreased')
    has(identification,'despite little change in $A$ over 40 seeds', 'retrospectively matched',
        'Missed of 1,619',r'test false-positive rates exceeded the 1\% validation limit')
    updates=section(r'\section{Changes since the midway report}',r'\section{Conclusion}')
    has(updates,'separate five-seed study', 'instructor feedback','nonlinear recovery to distinguish superposition from overlap',
        'protein labels', 'untied the decoder', 'Gaussian model',r'0.5\% prevalence and half recall',
        r'overestimated \vd{} precision from 50 PCA scores (0.78 vs.\ 0.23)')
    # Use the natural-frequency, unweighted PCA row. Entries are fitted, validation and observed precision.
    log=BASE.parent/'framework_groundtruth_2026-12-04/logs/explore_error_prediction.log'
    assert digest(log)=='50b44b77a663d3649af7f7b7016a0f5daf6059bc5e6333d9378fd9aae931116f'
    block=log.read_text().split('== blood Vd2 |')[1].split('\n pca\n')[1].split('\n relu\n')[0]
    values=next(line for line in block.splitlines() if line.strip().startswith('d=50 ')).split('|')[-1]
    fitted,pred,obs=map(float,values.split(','))
    assert (round(pred,2),round(obs,2))==(.78,.23)
    report['exploratory_precision']={'validation_prediction':pred,'observed':obs,'sha256':digest(log)}
    # Same 2,000 input columns, probe labels and validation rule as for z.
    baseline=BASE.parent/'neuron_sharing_review_2026-12-15/results/jarvis_eval2.json'
    assert digest(baseline)=='8d4c56e69ac56239e7fc1f2e43bbf14724d5c79de28042bb5b2930dd2a5a15ff'
    expr=json.loads(baseline.read_text())['expr']
    assert sorted(f['fold'] for f in expr)==[0,1,2]
    obs=[d for f in expr for d in f['donors']]
    assert len(obs)==len(set(d['donor'] for d in obs))==8
    assert sum(d['n'] for d in obs)==2580 and sum(d['nneg'] for d in obs)==94211
    ap=mean(d['ap'] for d in obs)
    misses=sum(d['miss'] for d in obs)
    fpr=100*sum(d['fp'] for d in obs)/94211
    assert (round(ap,3),misses,round(fpr,1))==(.658,486,2.2)
    has(identification,fr'With 2,000 input genes, the same classifier missed {misses} cells at a {fpr:.1f}\% test false-positive rate (AP {ap:.3f})')
    report['input_gene_baseline']=dict(ap=ap,misses=misses,fpr_percent=fpr,sha256=digest(baseline))
    has(identification,'H1’s identification criterion in each study')
    assert all('H2' not in part and 'marker MSE' not in part for part in (classifier_method,identification))
    has(recovery,r'cDC2 marker error stayed at least 80\% below baseline, meeting H1’s reconstruction criterion',
        r'Weighting 140 \vd{} cells raised tied decoder error but lowered ridge error on the same activations',
        'With untied weights, both mean errors fell', 'ridge gained more in all 12 paired fits',
        'All eight atlas blocks favored ridge')
    units=BASE/'generated/architecture_by_unit.csv'
    assert digest(units)=='e12febce105222f41d3b7302b1f41d4a9b6335b875b85fccec55a2b2c8e68cb5'
    vd=indexed([row for row in csv.DictReader(units.read_text().splitlines()) if row['pop']=='Vd2'],('fold','draw'))
    assert set(vd)==set(product('0123','012'))
    gains=[float(row['T_untied']) for row in vd.values()]
    assert min(gains)>0 and round(mean(gains),2)==2.87
    report['untied_Vd2']=dict(n=len(gains),min_T=min(gains),mean_T=mean(gains),sha256=digest(units))
    source=BASE.parent/'rare_cells_execution_2026-11-14'/'primary_resolution_2026-11-15'/'analysis'/'RESULTS.json'
    assert digest(source)=='424035c083b5677681dcaf4e01ae09439b24b4097d9c7b85a1e77d60c9847cd0'
    data=json.loads(source.read_text())
    runs=indexed(data['records'], ('seed','fold','condition'))
    assert len(runs)==360
    refs=data['fresh_primary']
    assert refs['H1']['lower']<0<refs['H1']['upper'] and refs['H2']['upper']<0
    retention={}
    for condition in ('high','low'):
        scores=[]
        for seed in range(10000,10040):
            donors=[(name,r) for fold in range(3) for name,r in runs[seed,fold,condition]['donors'].items()]
            assert len(donors)==len(set(name for name,_ in donors))==8
            errors=[r['errors']['target'] for _,r in donors]
            mlps=[r['identification']['mlp'] for _,r in donors]
            scores.append([mean(1-e['marker_mse']/e['mean_predictor_mse'] for e in errors),
                           mean(m['AP']-m['shuffle_mean_AP'] for m in mlps)])
        for key_col,values in zip(('expression','identification'),np.array(scores).T):
            label=condition+'_'+key_col
            retention[label]=interval(values)
            assert retention[label][1]>0
            np.testing.assert_allclose(retention[label],[refs[label][k] for k in ('mean','lower','upper')])
    assert round(100*retention['low_expression'][0])==80
    report['H1_retention_40_seeds']={'sha256':digest(source),'mean_and_95ci':retention}
    # The manuscript reports the minimum of the four study-by-frequency means.
    assert min(retention[a+'_expression'][0] for a in ('high','low')) >= .80
    # Five-seed figures are reported summaries, not independent model replays.
    report['H1_retention_five_seeds']={'source':FIVE['source'],'reported_marker_gain':FIVE['marker_gain'],
                                      'reported_AP_skill':FIVE['AP_skill']}
    assert min(report['H1_retention_five_seeds']['reported_marker_gain']) >= .80
    assert checked.keys()==FOLLOWUP_HASHES.keys()
    return report


def validate_pdf(folder):
    log = (folder/"main.log").read_text()
    assert not re.search("Overfull|undefined|LaTeX Error|multiply defined", log)
    text = subprocess.check_output(["pdftotext", "-layout", str(folder/"main.pdf"), "-"]).decode()
    pages = [p for p in text.split("\f") if p.strip()]
    # References are outside the five-page body. Count them independently.
    assert len(pages) == 6 and pages[5].strip().startswith("References")
    assert all(not page.strip().startswith("References") for page in pages[:5])
    for key in ["Abstract","Tyler Nguyen","Jireh Katebe","Background","Methodology","Results","Changes since the midway report","Conclusion","OpenAI Codex","Anthropic Claude","Recorded prompts"]:
        assert key in " ".join(" ".join(pages[:5]).split()), key
    nref = (folder/"main.bbl").read_text().count(r"\bibitem")
    aux = (folder/"main.aux").read_text()
    cited = {key.strip() for group in re.findall(r"\\citation\{([^}]+)\}", aux)
             for key in group.split(",")}
    built = set(re.findall(r"\\bibcite\{([^}]+)\}", aux))
    assert cited and cited == built and nref == len(cited)
    assert not re.search(r"Warning--|error message", (folder/"main.blg").read_text())
    numbers = [int(i) for i in re.findall(r"(?m)^\s*\[(\d+)\]\s+", "\n".join(pages[5:]))]
    assert numbers == list(range(1, nref+1)), numbers
    assert not re.search(r"\?\?|JIREH:|TODO|remains unresolved",text)
    assert (folder/"main.pdf").stat().st_mtime >= max((folder/f).stat().st_mtime for f in ("main.tex","references.bib"))
    result = dict(main_pages=5, within_page_limit=True, references_pages=len(pages)-5, appendix_pages=0,
                  cited_references=nref, official_style_unchanged=True, pdf_sha256=digest(folder/"main.pdf"),
                  source_sha256={k:digest(folder/k) for k in SOURCES})
    assert all(k in pages[3] for k in ['Table 2','0.326','0.761','0.433'])
    assert 'Gene programs.' in ' '.join(pages[2].split())
    assert 'Conclusion' in pages[4]
    assert 'H3' in pages[0] and 'H3' in pages[2] and 'H3' in pages[4]
    assert 'Shared neurons' in ' '.join(pages[2].split()) and 'Neuron sharing' in ' '.join(pages[3].split())
    assert 'H1 (rarity)' in pages[0] and 'H2 (weighting)' in pages[0]
    assert 'Profile retained after weighting' in ' '.join(text.split())
    return result


def validate():
    """Recompute the reported comparisons without requiring TeX or original donor files."""
    if not __debug__:
        raise RuntimeError('Use a normal interpreter so the numerical checks run.')
    result = {}
    tex = (PAPER/"main.tex").read_text()
    assert r"\usepackage[preprint]{neurips_2026}" in tex and r"\appendix" not in tex
    assert digest(PAPER/"neurips_2026.sty")=="c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a"
    def read_bytes(name):
        return (BASE/name).read_bytes()
    def data(path):
        return json.loads(read_bytes(path))
    def rows(name):
        return list(csv.DictReader(io.StringIO(read_bytes("generated/"+name+".csv").decode())))
    def require(*values):
        for value in values:
            assert " ".join(str(value).split()) in " ".join(tex.split()), value

    analysis = analyze(BASE)
    stored = json.loads((BASE/'generated/marker_direction_comparison.json').read_text())
    def compare(obs, expected):
        # BLAS and hardware can differ in the last bits.
        if isinstance(expected,dict):
            assert obs.keys()==expected.keys()
            for key in obs:
                compare(obs[key],expected[key])
        elif isinstance(expected,list):
            assert len(obs)==len(expected)
            for x,y in zip(obs,expected):
                compare(x,y)
        elif isinstance(expected,float):
            import math
            assert math.isclose(obs,expected,rel_tol=1e-9,abs_tol=1e-10), (obs,expected)
        else:
            assert obs==expected
    compare(json.loads(json.dumps(analysis)),stored)
    for name, sha in analysis['source_sha256'].items():
        assert hashlib.sha256(read_bytes(name)).hexdigest() == sha, name
    result.update(scope="Paired unit, marker, model and example checks against archived output. No claims of independent raw-data reproduction.",
                  matched_architecture_seed=0, relu_fits=36, donor_count=8,
                  comparison_sha256=digest(BASE/'generated/marker_direction_comparison.json'),
                  figure_sha256=digest(PAPER/'figures/marker_directions.pdf'))
    assert 'marker_directions.pdf' in tex
    for label in ('eq:distinctness','tab:setup','tab:programs','tab:blood','fig:units'):
        require(r'\label{'+label+'}')
    assert tex.count(r'\begin{equation}') == 3
    # Table 2, its follow-up contrasts and the classification controls.
    study = analyze_programs()
    result['gene_programs'] = study
    summary = study['means']
    table = tex.split(r'\label{tab:programs}')[1].split(r'\end{table}')[0]
    for variable, label in [('overlap','Overlap with cDC2'),('linear','Linear $r^2$, cDC2'),
                            ('decoder','Decoder $r^2$, cDC2')]:
        places = 3
        values = ' & '.join(f'{x:.{places}f}' for x in summary[variable])
        assert label+' & '+values+r'\\' in table, (variable,values)
    assert [round(v,3) for v in summary['others']]==[.700,.700,.698]
    # Secondary program amplitudes are now recorded only in the audit.
    assert [round(float(x),3) for x in summary['cdc2']]==[.409,.319,.420]
    assert {f'{x:.2f}' for x in summary['cd14']}=={'0.08'}
    assert round(study['observed_cd14'],3)==.013
    assert study['seed_counts']==dict(programs=35,activations=40,decoded=40,pca=5)
    assert {round(x) for x in summary['decoded_count']}=={17}
    assert round(mean(summary['linear_count']),1)==3.5
    assert {round(x) for x in summary['only']}=={14}
    require('Gene programs use 35 seeds','first five seeds of 40','root mean square', '6,000 observed test profiles',
            'training donors', 'one transform estimated from', 'nonlinear probe')
    # Recheck how the two evaluations used the mixing and score matrices.
    # Pin the precise source used for this methods audit with the outputs.
    review=BASE.parent/'neuron_sharing_review_2026-12-15'/'server'
    scripts={'evaluate_8_replication.py':'8ae8aaedfe301aa24c380bfd3e5b9c7107f17c9791b4ff51ae4e4667ea25458b',
             'evaluate_9_shared_direction.py':'c5a3bee09a1e6ef71257a3c45b3f2f62f37b96bcf758c26c547491acd3cedcdd'}
    for name,expected in scripts.items():
        path=review/name
        assert digest(path)==expected
        code=path.read_text()
        assert all(t in code for t in ['Q=(XA-m)@U','Q=Q-Q.mean(0)','F=Q@G','B=U@G','W@A'])
        assert ('relu(H@W+b)@B' in code or '(Y@B)' in code)
    result['program_script_hashes']=scripts
    shift,lo,hi=study['advantage_change_mean_and_95ci'][0]
    # Additional table diagnostics remain checked from the source records.
    assert [round(x,3) for x in (shift,lo,hi)]==[.041,.033,.049]
    assert [round(v,1) for v in summary['only']]==[13.8,13.7,13.8]
    require(r'r^2\geq0.5')
    require('AP decline extended to PCA and decoded expression')
    for c,want in [('ap_output_40',[.749,.672,.735]),('ap_pca_5',[.797,.591,.795])]:
        assert [round(v,3) for v in study[c]]==want
    assert 'nonlinear superposition' in ' '.join(tex.split(r'\end{abstract}')[0].split())
    assert 'nonlinear superposition' in ' '.join(tex.split(r'\section{Conclusion}')[1].split())
    assert 'no evidence specific to' not in ' '.join(tex.split())
    # Cell-level comparisons use each test cell once after averaging three seeds.
    rank_file=data('generated/rank_results.json')
    assert rank_file['script_sha256']==hashlib.sha256(read_bytes('pair_rank.py')).hexdigest()
    paired={}
    for src,dst in [('high','low'),('low','weighted')]:
        rd=[d for d in rank_file['rows'] if d['src']==src and d['dst']==dst]
        assert len(rd)==len(set(d['donor'] for d in rd))==8
        assert all(0<=d['both_fell']<=d['fewer_outranked'] and
                   0<=d['rank_smaller_margin']<=d['more_outranked'] and
                   d['both_fell']+d['rank_smaller_margin']<=d['smaller_margin']<=d['n']
                   for d in rd)
        tally={k:sum(d[k] for d in rd) for k in ('n','smaller_margin','both_fell','more_outranked','rank_smaller_margin')}
        assert tally['n']==3649
        paired[src+'_'+dst]=tally
    a,b=paired.values()
    require(*(f'{x:,}' for x in (a['n'],a['smaller_margin'],a['both_fell'])))
    assert (b['more_outranked'], b['rank_smaller_margin'])==(2557,1328)
    assert a['smaller_margin']==3037 and a['both_fell']==3008
    result['blood_position_and_rank']=paired
    latent=analysis['latent']
    assert latent['max_rotation_error'] < 1e-9
    assert latent['rarity']['down']==12 and latent['weighting']['up']==7
    # Individual axes can rotate. Keep their results as diagnostics and verify
    # the basis-invariant retained fractions that now appear in Figure 1A.
    retained=analysis['retention']
    assert [round(100*retained[a]['kept'],1) for a in ('high','low','weighted')]==[1.8,1.8,35.6]
    assert all(retained[a][k]<.02 for a in retained for k in ('omitted','test'))
    require(r'35.6\%',r'1.6\%')
    for k,expected in [('kept',35.6),('omitted',1.6),('test',1.3)]:
        assert round(100*retained['weighted'][k],1)==expected
    result['profile_retention']=retained
    require(r'T=\Delta_{\rm tied}-\Delta_{\rm ridge}>0', r'\mathrm{ReLU}(W^\top h_i+b)')
    require('19,975--21,522','20,210--20,603')

    markers=analysis['ablation']
    # Figure 1B displays these comparisons. Preserve the exact values in the audit.
    gains={k:round(markers[k]['weighting']['mean'],3) for k in
           ('intact','marker_inputs','control_inputs','refit_intact','refit_marker_inputs')}
    assert list(gains.values())==[.268,.009,.267,.273,.032]
    assert markers['marker_inputs']['gain_reduction']['up']==8
    assert [round(markers[k]['means'][2],3) for k in ('marker_inputs','marker_span','random_span')]==[.318,.112,.577]
    result['blood_logistic_weighting_gains']=gains
    require('Removing three receptor inputs erased nearly all the gain even after refitting',
            'removing matched genes had little effect')
    donors=data("generated/controls_summary.json")["donors"]
    models=analysis['models']
    # Fisher and the blood architecture comparisons are archived sensitivity checks.
    assert [round(models[m]['high']['fisher_ap'],3) for m in ('relu','linear','pca')]==[.635,.501,.502]
    assert [round(models[m]['weighted']['panel_mse'],2) for m in ('relu','pca')]==[18.53,12.39]
    assert [round(v,3) for v in markers['intact']['means']]==[.642,.335,.603]
    assert [round(v,3) for v in donors['relu']['MLP']['means']]==[.785,.529,.528]
    result['blood_AP_before_retuning']={k:donors['relu'][k]['means'] for k in ('MLP','logistic')}
    for index,arm in enumerate(analysis['arm_order']):
        assert abs(donors['relu']['logistic']['means'][index]-markers['intact']['means'][index])<1e-4
    assert all(models[m]['high']['relu_advantage']['up']==8 for m in ('linear','pca'))
    assert models['pca']['weighted']['relu_advantage']['up']==3
    assert all(models[m]['weighted']['relu_panel_mse_change']['up']==4 for m in ('linear','pca'))
    for k,expected in [('sparse_independent',[25,3]),('dense_low_rank',[39,39])]:
        trial=analysis['toy'][k]
        assert [trial['inputs_recovered_r2_above_half_'+m] for m in ('relu','pca')]==expected
        assert trial['max_abs_cosine_mean']>.85
    gained=data('generated/paired_results.json')['rows']
    rates=[]
    for seed in range(3):
        cases=[g for r in gained if r['seed']==seed for g in r['groups']
               if g['end']=='weighted' and g['category']=='gained' and g['family']=='logistic']
        assert len(cases)==4
        rates.append(100*sum(x['after']['zero_measured'] for x in cases)/sum(x['measured'] for x in cases))
    # Keep the exact range behind the prose summary of newly identified cells.
    assert (round(min(rates)),round(max(rates)))==(94,99)
    # TRDC output and offset diagnostics remain in the audit, outside the manuscript.
    counter=data('checks/counter_results.json')['folds']
    weighted=[fit['trdc'] for f in counter for fit in f['fits']
              if fit['condition']=='weighted' and fit['arch']=='relu']
    assert len(weighted)==12
    offsets=[r['constant_offset'] for r in weighted]
    biases=[r['bias'] for r in weighted]
    assert max(offsets)<-11 and max(map(abs,biases))<0.16
    assert all(r['constant_sum_other_genes']<-11 for r in weighted)
    assert all(a<b for a,b in zip(markers['marker_span']['means'],markers['intact']['means']))
    require('Removing the span of three receptor genes lowered AP')
    result['trdc_weighted']=dict(fits=len(weighted),zero_pct_by_seed=rates,
                                 offset=[min(offsets),max(offsets)],bias=[min(biases),max(biases)])
    # Profile comparisons are reported in Figure 1. The single example stays in the archive.
    compared=data("checks/matched_results.json")["rows"]
    assert len(compared)==20
    for arch,kept,omitted in (("relu",35.6,1.6),("pca",87.0,5.8)):
        groups=[r["arms"]["weighted"]["groups"] for r in compared if r["arch"]==arch]
        for k,value in [("kept",kept),("omitted",omitted)]:
            assert round(100*mean(g[k]["profile"] for g in groups),1)==value
    for arm in ('low','weighted'):
        g=[r["arms"][arm]["groups"] for r in compared if r["arch"]=="relu"]
        assert len(g)==12 and 1.2 < mean(x['test']['profile']*100 for x in g) < 1.5
        assert round(mean(x["kept"]["profile"]*100 for x in g),1)==(1.8 if arm=="low" else 35.6)
    def case(name):
        return {r["condition"]:r for r in data("generated/"+name+"_results.json")["rows"] if r["setting"]=="frequency" and r["fold"]==0 and r["seed"]==1}
    matched=case("case")
    for c,value in (("high",1.71),("low",0.34),("weighted",0)):
        assert round(max(matched[c]["pre"],0),2)==value
        assert [v["detected"] for v in matched[c]["classification"].values()]==[c!="low"]*2
        assert round(case("activation")[c]["example"]["measured"],2)==7.19
    geo=rows("geometry_by_seed")
    assert len(geo)==40
    # The program analysis uses the last 35 of the original 40 seeds.
    # Check that A remains nearly unchanged on this same subset.
    assert {int(r['seed']) for r in geo}==set(range(10000,10040))
    subset=[r for r in geo if int(r['seed'])>=10005]
    assert len(subset)==study['seed_counts']['programs']==35
    means_A=[mean(float(r['A_'+arm]) for r in subset) for arm in ('high','low','weighted')]
    assert [round(x,4) for x in means_A]==[.0048,.0049,.0045]
    assert summary['overlap'][1]>summary['overlap'][0]
    result['program_subset_marker_distinctness']=means_A
    assert round(10000*mean(float(row["A_high"]) for row in geo),2)==48.37
    for lhs,rhs,want in (("low","high",[.79,-.41,1.99]), ("weighted","low",[-4.27,-5.69,-2.85])):
        change=[10000*(float(x["A_"+lhs])-float(x["A_"+rhs])) for x in geo]
        m=mean(change)
        radius=2.02269092*stdev(change)/sqrt(len(change))
        assert [round(v,2) for v in (m,m-radius,m+radius)]==want
        require(f'[{m-radius:.1f},{m+radius:.1f}]')
    require('Distinctness $A$, 40 seeds & '+' & '.join(
        f"{mean(float(r['A_'+arm]) for r in geo):.4f}" for arm in ('high','low','weighted')))
    assert [round(mean(float(r[x]) for r in geo),3) for x in ('MLP_AP_high','MLP_AP_low')]==[.982,.981]
    # For each fitted coordinate, the CSV contains the smallest normalized
    # MSE increase across both marker panels and all test donors in that fold.
    sharing = BASE / "generated/marrow_shared_coordinates.csv"
    with sharing.open(newline="") as fp:
        coords = list(csv.DictReader(fp))
    assert len(coords) == 360
    counts = {(int(r['seed']), int(r['fold']), r['arm']):
              sum(float(r[f'min_relative_mse_change_{j}']) > .01 for j in range(1, 9))
              for r in coords}
    seeds = [int(r['seed']) for r in geo]
    assert len(set(seeds)) == 40 and len(counts) == 360
    means = {arm: [mean(counts[seed, fold, arm] for fold in range(3)) for seed in seeds]
             for arm in ('high','low','weighted')}
    shown = [f'{mean(v):.2f}' for v in means.values()]
    assert shown == ['3.83', '3.78', '3.61']
    delta = [b-a for a,b in zip(means['high'], means['low'])]
    radius = 2.02269092*stdev(delta)/sqrt(len(delta))
    lo,hi = mean(delta)-radius,mean(delta)+radius
    # Retain the earlier coordinate check in the audit only. These linear
    # coordinates differ from the ReLU bottleneck ablation in section 3.1.
    assert [round(x,2) for x in [mean(delta),lo,hi]]==[-.05,-.31,.21]
    # Replayed scores from the original forty-seed study. The primary MLP
    # had no weighted archive. Refit the same fixed logistic probe per arm.
    from decimal import Decimal, ROUND_HALF_UP
    replay_file=BASE/'generated/marrow_replay.json'
    replay=json.loads(replay_file.read_text())
    rl={(v['fold'],v['seed'],v['arm']):v for v in replay['rows']}
    assert len(rl)==len(replay['rows'])==360 and len({r['checkpoint'] for r in rl.values()})==360
    def recs(seed,a,kind):
        fits=[rl[f,seed,a] for f in range(3)]
        if kind=='mlp':fits=[x['mlp'] for x in fits]
        assert all(z['vn']>0 and z['vfp']*100<=z['vn'] for z in fits)
        obs=[d for z in fits for d in z['test']]
        assert len(obs)==8 and sum(d['n'] for d in obs)==2580 and sum(d['neg'] for d in obs)==94211
        return obs
    def calc(arm,k,kind='lr',op=mean):
        return [op(d[k] for d in recs(seed,arm,kind)) for seed in seeds]
    arms=('high','low','weighted')
    # Link each AP to its own comparison population, preserving the MLP checks.
    ap_breakdown={}
    for kind in ['lr','mlp']:
        for field,label in [('ap','AP across marrow'),('ap_pre',r'AP vs.\ precursors')]:
            values=[mean(calc(a,field,kind)) for a in (arms if kind=='lr' else arms[:2])]
            ap_breakdown[kind+'_'+field]=values
            if kind=='lr':
                require(label+' & '+' & '.join(f'{v:.3f}' for v in values))
            else:
                assert [round(v,3) for v in values]=={'ap':[.866,.820],'ap_pre':[.982,.981]}[field]
    result['marrow_AP_by_comparison']=ap_breakdown
    h,l,w=[calc(a,'ap') for a in arms]
    assert all(v<u and v<z for u,v,z in zip(h,l,w))
    assert max(abs(mean(vals)-ap) for vals,ap in zip((h,l,w),study['ap_activations_40'])) < 2e-6
    changes=[v-u for u,v in zip(h,l)]
    avg=mean(changes)
    rad=2.02269092*stdev(changes)/sqrt(40)
    assert [round(v,3) for v in [avg,avg-rad,avg+rad]]==[-.145,-.157,-.132]
    result['marrow_AP_delta_and_95ci']=[avg,avg-rad,avg+rad]
    # Sum the held-out donors once per seed before taking paired differences.
    # The t interval is over 40 initializations, not independent donor cohorts.
    hi,lo=[calc(a,'miss',op=sum) for a in arms[:2]]
    extra=[b-a for a,b in zip(hi,lo,strict=True)]
    assert len(extra)==40
    delta=mean(extra)
    half=2.02269092*stdev(extra)/sqrt(len(extra))
    require(f'{delta:.0f} more cDC2 cells', f'across seeds {delta-half:.0f}--{delta+half:.0f}')
    result['marrow_extra_misses_and_95ci_over_seeds']=[delta,delta-half,delta+half]
    rates=[]
    for arm in arms:
        nn=100*mean(calc(arm,'nn_cd14'))
        own=100*mean(calc(arm,'nn_target'))
        assert round(own,1)=={'high':77.6,'low':75.8,'weighted':77.3}[arm]
        fp=mean(calc(arm,'fp',op=sum))
        fn=mean(calc(arm,'miss',op=sum))
        fpr=100*fp/94211
        rounded=Decimal(str(fn)).quantize(Decimal('1'),rounding=ROUND_HALF_UP)
        require(f'{nn:.1f}'+r'\%',f'{rounded:,.0f}')
        rates.append(dict(condition=arm,fn=fn,fp=fp,fpr_percent=fpr,CD14_neighbors_percent=nn,cDC2_neighbors_percent=own))
    for label,field in [('Test false-positive rate','fpr_percent'),('CD14 neighbors','CD14_neighbors_percent')]:
        require(label+' & '+' & '.join(f'{r[field]:.1f}'+r'\%' for r in rates))
    require('Missed of 2,580 & '+' & '.join(format(Decimal(str(r['fn'])).quantize(
        Decimal('1'),rounding=ROUND_HALF_UP),',.0f') for r in rates))
    cd14=sum(calc('low','cd14',op=sum))/sum(calc('low','fp',op=sum))
    assert cd14 > 0.5 and round(100*cd14, 1) == 64.8
    # The CD14 fraction describes only the low-frequency arm.
    result.update(marrow_replay_sha256=digest(replay_file),marrow_logistic_rates=rates,
                  marrow_logistic_AP=[mean(v) for v in (h,l,w)],marrow_CD14_share_of_low_fp=cd14)
    # New exploratory ablation, normalized separately for each panel and donor.
    hidden=BASE/'generated/marrow_neuron_effects.json'
    effects=json.loads(hidden.read_text())
    assert len(effects)==120 and len({r['fit'] for r in effects})==45
    def similarity(r):
        def shares(v):
            x=[max(0,d) for d in v]
            assert len(x)==8 and sum(x)>0
            return [a/sum(x) for a in x]
        return sum(map(min,shares(r['target']),shares(r['precursor'])))
    groups={(f,s,a):[r for r in effects if (r['fold'],r['seed'],r['arm'])==(f,s,a)]
            for f in range(3) for s in range(10000,10005) for a in arms}
    assert all(len(v)==[3,2,3][k[0]] and len({r['donor'] for r in v})==len(v) for k,v in groups.items())
    fits={key:mean(map(similarity,v)) for key,v in groups.items()}
    diffs=[[fits[f,s,a]-fits[f,s,b] for f in range(3) for s in range(10000,10005)]
           for a,b in [('low','high'),('weighted','low')]]
    signs=[sum(x>0 for x in diffs[0]),sum(x<0 for x in diffs[1])]
    assert signs==[9,8]
    neuron_means=[mean(similarity(r) for r in effects if r['arm']==arm) for arm in arms]
    # Still verify the original 45 fits even though the text now uses 1,800.
    assert [round(x,3) for x in neuron_means]==[.244,.265,.247]
    result['neuron_means']=neuron_means
    result['followups']=validate_followups(tex)
    for avg_ap in (result['marrow_AP_by_comparison']['lr_ap'],result['followups']['second_cohort']['AP']):
        high_ap,low_ap,weighted_ap=avg_ap
        assert low_ap<weighted_ap<high_ap and high_ap-weighted_ap<.005

    result.update(neuron_arms=45,neuron_sha256=digest(hidden),neuron_signs=signs)
    result.update(marrow_exploratory_fits=len(coords),marrow_sharing_cutoff=.01,
                  marrow_shared_counts=shown,marrow_sharing_sha256=digest(sharing))
    # Derived from the reported five-seed baseline and paired changes, in units of 1e-4.
    require(r'8.6\%',r'Paired 95\% intervals for $\Delta A$ ($10^{-4}$)')
    # Tyler's intervals are reported summaries. Check the actual Table 3 cells.
    cells=FIVE['table3']
    assert cells[0].startswith('Five-seed') and cells[1:] == ['206.0','-17.6 [-28.7, -6.5]','12.0 [2.2, 21.7]']
    require(*(c[c.index('['):].replace(' ','') for c in cells[2:]))
    result['five_seed_table3']=cells
    require("Distinctness $A$, 5 seeds & "+" & ".join(f"{x/1e4:.4f}" for x in [206,206-17.6,206-17.6+12]))
    atlas=data("generated/validation_results.json")["atlas_primary"]
    assert len(atlas['by_block'])==8 and min(atlas['by_block'])>0
    require(f"{mean(atlas['by_block']):.2f}",*(f"{x:.2f}" for x in atlas["t_interval_95"]))
    for name, expected in [("decoder_rows",["10.09","16.88","10.96","8.67"]),
                           ("architecture_detail",["11.96","9.99","12.47","7.62"])]:
        source=read_bytes("generated/"+name+".tex").decode()
        for v in expected:
            assert v in source
            require(v)
    rates=rows("threshold_counts_by_draw")
    checked=0
    for pop in ("Vd2","MAIT"):
        for rep in ("all_genes","relu","pca"):
            u=[r for r in rates if r["pop"]==pop and r["representation"]==rep and r["validation_FPR_budget"]=="0.01" and ((r["condition"]=="A" and r["d"]=="50") or r["condition"]=="all_genes")]
            assert len(u)==(1 if rep=="all_genes" else 3)
            fn=[int(r["FN"]) for r in u]
            fp=[100*int(r["FP"])/int(r["negatives"]) for r in u]
            assert all(int(r["TP"])+int(r["FN"])==int(r["positives"]) for r in u)
            count=f"{min(fn)}--{max(fn)}" if len(fn)>1 else str(fn[0])
            rate=f"{min(fp):.1f}--{max(fp):.1f}" if len(fp)>1 else f"{fp[0]:.1f}"
            if pop == 'Vd2':
                require(count)
            if pop == 'Vd2':
                require(rate+r"\%")
            checked+=len(u)
    for condition,rep in [('A','relu'),('A','untied'),('AW','relu'),('AW','untied'),('N500W','relu')]:
        u=[r for r in rates if r['pop']=='Vd2' and r['condition']==condition and
           r['representation']==rep and r['d']=='50' and r['validation_FPR_budget']=='0.01']
        assert len(u)==3
        require(f"{mean(float(r['AP_donor_mean']) for r in u):.3f}")
        if condition in ('AW','N500W') and rep=='relu':
            fn=[int(r["FN"]) for r in u]
            fp=[100*int(r["FP"])/int(r["negatives"]) for r in u]
            require(f"{min(fn)}--{max(fn)}", f"{min(fp):.1f}--{max(fp):.1f}"+r"\%")
            result['weighted_'+condition] = dict(misses=[min(fn),max(fn)],test_fpr=[min(fp),max(fp)])
    # Check entire Table 3 rows, including the PCA baseline, untied models,
    # and distinct-example comparison. The raw-expression baseline is shared.
    vd_table=tex.split(r'\label{tab:blood}')[1].split(r'\end{table}')[0]
    checked_rows=[]
    for name,rep,condition,target,loss,decoder,ridge in [
            ('All genes','all_genes','all_genes','--','--','--','--'),
            ('PCA','pca','A','140',r'0.5\%','--','--'),
            ('Tied','relu','A','140',r'0.5\%','10.09','10.96'),
            ('Tied','relu','AW','140',r'5\%','16.88','8.67'),
            ('Tied','relu','N500W','500',r'5\%','6.05','8.29'),
            ('Untied','untied','A','140',r'0.5\%','11.96','12.47'),
            ('Untied','untied','AW','140',r'5\%','9.99','7.62')]:
        observed=[r for r in rates if r['pop']=='Vd2' and r['condition']==condition and
                  r['representation']==rep and r['validation_FPR_budget']=='0.01'
                  and (r['d']=='50' or rep=='all_genes')]
        assert len(observed)==(1 if rep=='all_genes' else 3)
        assert all(int(r['TP'])+int(r['FN'])==1619 for r in observed)
        ap=f"{mean(float(r['AP_donor_mean']) for r in observed):.3f}"
        miss=[int(r['FN']) for r in observed]
        fp=[100*int(r['FP'])/int(r['negatives']) for r in observed]
        m=str(min(miss)) if len(miss)==1 else f'{min(miss)}--{max(miss)}'
        f=(f'{min(fp):.1f}' if len(fp)==1 else f'{min(fp):.1f}--{max(fp):.1f}')+r'\%'
        if decoder!='--':
            evidence='architecture_detail' if rep=='untied' else 'decoder_rows'
            assert ' & '+decoder+' & '+ridge in read_bytes('generated/'+evidence+'.tex').decode()
        row=[name,target,loss,ap,m,f,decoder,ridge]
        assert ' & '.join(row)+r'\\' in vd_table, row
        checked_rows.append(row)
    result['blood_table_rows']=checked_rows
    result['atlas_primary']=atlas
    result['distinctness_by_study']={'40 seeds':[mean(float(x['A_'+arm]) for x in geo) for arm in arms],
                                    '5 seeds (reported)':[x/1e4 for x in (206.,206.-17.6,206.-17.6+12.)]}
    result.update(threshold_summary_rows=checked,paired_cell_arms=3,matched_model_triplets=len(compared),
                  marrow_paired_seeds=40,study_source="Archived encoders, replayed MLP and new logistic readouts. The 45 hidden-ReLU fits are historical checks. The new result uses 200 seeds in followups.",
                  five_seed_source="Team draft and supplied study summaries. Per-fit arrays not independently replayed.")
    return result
