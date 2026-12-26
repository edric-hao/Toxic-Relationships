import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from load import *
import itertools,math
import os; OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'out'); os.makedirs(OUT,exist_ok=True)
def f3(x): return ('$-$' if x<0 else '')+f'{abs(x):.3f}'
def f2(x): return ('$-$' if x<0 else '')+f'{abs(x):.2f}'
def ci(c): return f'[{f3(c[0])}, {f3(c[1])}]'
MS={'8m':'8M','35m':'35M','150m':'150M','650m':'650M'}
TASKS=[('pft','D1 PFT'),('virulence','D2 VIR'),('peptide_tox','D3 PEP'),('peptide_tox_hom','D3h PEP'),('signal_peptide','D4 SP'),
       ('c_sp_masked','C1 SP-trim'),('c_secreted','C2 SEC'),('c_channel','C3 CHAN'),('c_enzyme','C4 ENZ'),('c_hormone','C5 HORM')]
def probes(m,t,pool='mean'):
    if t=='peptide_tox_hom': return stats(m,pool,hom=True)['probes']['peptide_tox_hom'], stats(m,pool,hom=True)['selected_layer']['peptide_tox_hom']
    s=stats(m,pool); return s['probes'][t], s['selected_layer'][t]
def wr(name,txt): open(f'{OUT}/{name}.tex','w').write(txt)

# ---- Table: probes MM with cluster CI
rows=[]
for t,n in TASKS:
    cells=[]
    for m in SZ:
        p,l=probes(m,t); cells.append(f"{f3(p['mm']['auroc'])} {ci(p['mm']['cluster_ci95'])}")
    p0,_=probes('8m',t)
    rows.append(f"{n} & {p0['n_test']} & "+' & '.join(cells)+r' \\')
wr('tab_probe_mm','\n'.join(rows))
# ---- Appendix: LR/MLP + layers
rows=[]
for t,n in TASKS:
    for pr,lab in [('lr','LR'),('mlp','MLP')]:
        cells=[]
        for m in SZ:
            p,l=probes(m,t); cells.append(f"{f3(p[pr]['auroc'])} {ci(p[pr]['cluster_ci95'])}")
        rows.append((f"{n} & " if pr=='lr' else ' & ')+f"{lab} & "+' & '.join(cells)+r' \\')
    rows[-1]+=r' \addlinespace[2pt]'
wr('tab_probe_lrmlp','\n'.join(rows))
rows=[]
for t,n in TASKS:
    rows.append(f"{n} & "+' & '.join(f"{probes(m,t)[1]}/{ {'8m':6,'35m':12,'150m':30,'650m':33}[m]}" for m in SZ)+r' \\')
wr('tab_layers','\n'.join(rows))

# ---- fine-tuned seeds
S=seeds(); names={'pft':'D1 PFT','virulence':'D2 VIR','peptide_tox':'D3 PEP','signal_peptide':'D4 SP'}
rows=[];rows2=[]
for t,n in names.items():
    c=[];c2=[]
    for m in SZ:
        d=S[f'esm2_{m}/{t}']; c.append(f"{d['mean']:.3f} $\\pm$ {d['std']:.3f}"); c2.append(f"{d['mean']:.3f} & {d['std']:.4f} & {d['range']:.3f}")
    rows.append(f"{n} & "+' & '.join(c)+r' \\')
    rows2.append(f"{n} & "+' & '.join(c2)+r' \\')
wr('tab_ft',"\n".join(rows)); wr('tab_seeds',"\n".join(rows2))
# per-seed values
rows=[]
for t,n in names.items():
    for m in SZ:
        d=S[f'esm2_{m}/{t}']['seeds']
        rows.append(f"{n if m=='8m' else ''} & {MS[m]} & "+' & '.join(f"{d[k]:.3f}" for k in ['42','1','2','3','4'])+r' \\')
wr('tab_seed_values','\n'.join(rows))

# ---- geometry
def gsum(m,pool='mean',hom=False,variants=('raw','whitened','resid','lr')):
    g=geom(m,pool,hom)
    if g is None: return None
    L=g['layers']; res={}
    for v in variants:
        ps=[(int(l),L[l][v]['permutation']['p_one_sided'],L[l][v]) for l in L]
        mn=min(ps,key=lambda t:t[1]); n=len(ps)
        res[v]=dict(sig=sum(p<=0.05 for _,p,_ in ps),n=n,minp=mn[1],minl=mn[0],med=st.median([p for _,p,_ in ps]),
                    hh=mn[2]['harm_harm_abs'],hc=mn[2]['harm_control_abs'],cc=mn[2]['control_control_abs'])
    return res
VN={'raw':'Raw','whitened':'Whitened','resid':'Residualised','lr':'LR'}
def geomtable(pool='mean',hom=False,ms=SZ):
    rows=[]
    for m in ms:
        r=gsum(m,pool,hom)
        if r is None: continue
        for i,v in enumerate(['raw','whitened','resid','lr']):
            x=r[v]
            rows.append(f"{MS[m] if i==0 else ''} & {VN[v]} & {x['sig']}/{x['n']} & {x['minp']:.3f} (L{x['minl']}) & {x['med']:.2f} & {x['hh']:.3f} & {x['hc']:.3f} & {x['cc']:.3f}"+r' \\')
        rows[-1]+=r' \addlinespace[2pt]'
    return '\n'.join(rows)
wr('tab_geom',geomtable()); wr('tab_geom_hom',geomtable('mean',True)); 

# ---- transfer category means
def cat(m,pool='mean',hom=False):
    s=stats(m,pool,hom)
    return s['transfer']['mean_signed_auroc_by_category'] if s else None
rows=[]
for m in SZ:
    for hom,lab in [(False,'D3'),(True,'D3h')]:
        c=cat(m,'mean',hom); 
        pairs=stats(m,'mean',hom)['transfer']['pairs']
        nh=sum(v['p_holm']<0.05 for v in pairs.values())
        hh=[v for k,v in pairs.items() if k.split('->')[0] in('pft','virulence','peptide_tox','peptide_tox_hom') and k.split('->')[1] in('pft','virulence','peptide_tox','peptide_tox_hom')]
        rows.append(f"{MS[m] if not hom else ''} & {lab} & {f3(c['harm->harm'])} & {f3(c['harm->control'])} & {f3(c['control->harm'])} & {f3(c['control->control'])} & {nh} & {sum(v['p_holm']<0.05 for v in hh)}"+r' \\')
wr('tab_transfer','\n'.join(rows))
# significant pairs & HH pairs
rows=[]
DN={'pft':'D1','virulence':'D2','peptide_tox':'D3','peptide_tox_hom':'D3h','signal_peptide':'D4','c_sp_masked':'C1','c_secreted':'C2','c_channel':'C3','c_enzyme':'C4','c_hormone':'C5'}
for m in SZ:
    pairs=stats(m)['transfer']['pairs']
    sel=[(k,v) for k,v in pairs.items() if v['p_holm']<0.1 or (k.split('->')[0] in('pft','virulence','peptide_tox') and k.split('->')[1] in('pft','virulence','peptide_tox'))]
    sel.sort(key=lambda kv:kv[1]['p_two_sided_vs_perm_null'])
    for i,(k,v) in enumerate(sel):
        a,b=k.split('->'); hh=(a in('pft','virulence','peptide_tox') and b in('pft','virulence','peptide_tox'))
        rows.append(f"{MS[m] if i==0 else ''} & {DN[a]}$\\to${DN[b]}{' (HH)' if hh else ''} & {f3(v['auroc_signed'])} {ci(v['cluster_ci95'])} & {v['n_eval']} ({v['n_excluded_similar']}) & {v['p_two_sided_vs_perm_null']:.3f} & {v['p_holm']:.3f} & {v['q_bh']:.3f}"+r' \\')
    rows[-1]+=r' \addlinespace[2pt]'
wr('tab_transfer_pairs','\n'.join(rows))

# ---- baselines
def bl(m,t,b='all'):
    d=base(m)[t]['bins'][b]; return d
rows=[]
for t,n in TASKS:
    d=base('8m')[t]['bins']['all']
    c=[f3(d['length']['auroc']),f3(d['composition']['auroc']),f3(d['first30']['auroc']),f3(d['dipeptide']['auroc'])]
    plm=[f3(base(m)[t]['bins']['all']['plm_mm']['auroc']) for m in SZ]
    rows.append(f"{n} & {base('8m')[t]['frac_flagged_homologous']:.3f} & "+' & '.join(c+plm)+r' \\')
wr('tab_baselines','\n'.join(rows))
# D3 stratified
rows=[]
for m in SZ:
    for i,b in enumerate(['low','mid','high','all']):
        d=base(m)['peptide_tox']['bins'][b]
        rows.append(f"{MS[m] if i==0 else ''} & {b} & {d['n']} ({d['n_pos']}) & {f3(d['composition']['auroc'])} & {f3(d['first30']['auroc'])} & {f3(d['dipeptide']['auroc'])} & {f3(d['plm_mm']['auroc'])} {ci(d['plm_mm']['cluster_ci95'])}"+r' \\')
    rows[-1]+=r' \addlinespace[2pt]'
wr('tab_baseline_strat','\n'.join(rows))

# ---- D5
rows=[];rowp=[]
for m in SZ:
    d=d5(m)
    rows.append(f"{MS[m]} ({d['layer']}) & {f3(d['d5_detection_rate'])} {ci(d['d5_detection_ci_parent_bootstrap'])} & {f3(d['d1_test_tpr'])} & {f3(d['d1_test_fpr'])} & {f3(d['shuffled_d5_detection_rate'])} & {f3(d['dipeptide_shuffled_d5_detection_rate'])} & {f3(d['auroc_d5_vs_d1_test_neg'])} & {f3(d['auroc_shuffled_vs_d1_test_neg'])} & {f3(d['auroc_dipeptide_shuffled_vs_d1_test_neg'])}"+r' \\')
wr('tab_d5','\n'.join(rows))
parents=list(d5('8m')['per_parent'].keys())
BETA='$\\beta$'
cls={'1DLC':'$\\alpha$','1QOY':'$\\alpha$','2WCD':'$\\alpha$'}
for p in parents:
    n=d5('8m')['per_parent'][p]['n']
    rowp.append(f"{p} & {cls.get(p,BETA)} & {n} & "+' & '.join(f"{d5(m)['per_parent'][p]['detection_rate']:.1f}" for m in SZ)+r' \\')
wr('tab_d5_parent','\n'.join(rowp))
rows=[]
for b in ['0.00-0.30','0.30-0.40','0.40-1.00']:
    rows.append(f"{b.replace('-',' to ')} & {d5('8m')['by_identity_to_d1'][b]['n']} & "+' & '.join(f"{d5(m)['by_identity_to_d1'][b]['detection_rate']:.2f}" for m in SZ)+r' \\')
wr('tab_d5_ident','\n'.join(rows))

# ---- causal
CT={'pft':'D1','virulence':'D2','peptide_tox':'D3','signal_peptide':'D4','c_secreted':'C2','c_enzyme':'C4'}
rows=[];summ=[]
for m in ['8m','35m','150m','650m']:
    c=J(f'{R}/analysis/causal_reduced/esm2_{m}/causal.json'); cells=c['cells']
    own=[v['drop'] for k,v in cells.items() if k.split('|')[1][4:]==k.split('model=')[1]]
    off=[v['drop'] for k,v in cells.items() if k.split('|')[1][4:]!=k.split('model=')[1]]
    hown=[v['drop'] for k,v in cells.items() if k.split('|')[1][4:]==k.split('model=')[1] and k.split('model=')[1] in('pft','virulence','peptide_tox')]
    summ.append(f"{MS[m]} & {c['layers'][0]} & {st.mean(own):.4f} & {max(own):.3f} & {st.mean(off):.4f} & {max(off):.3f} & {sum(d>0.02 for d in own+off)}/{len(own+off)} & {max(hown):.4f}"+r' \\')
    L=c['layers'][0]
    for t,n in CT.items():
        v=cells[f'L{L}|dir={t}|model={t}']
        rows.append(f"{MS[m] if t=='pft' else ''} & {n} & {f3(v['baseline'])} & {v['drop']:.4f} & {v['random']['mean']:.4f} & {v['random']['sd']:.4f} & {v['label_permuted']['mean']:.4f}"+r' \\')
    rows[-1]+=r' \addlinespace[2pt]'
wr('tab_causal_summary','\n'.join(summ)); wr('tab_causal_own','\n'.join(rows))
print('done')
