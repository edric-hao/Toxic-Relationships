#!/usr/bin/env python3
"""
Appendix tables and Figure 1 of the triple test (pretrained, mean pooled, original D3), from the geometry JSON files.

  tab_sens.tex    sensitivity of the triple test to the reference class (rows of the sensitivity table)
  fig_harm_p.png  exact permutation p of the harm triple at every layer for the four estimators
  tab_power.tex   isotropic-equivalent dimension and power of the exact triple test (rows of the power table)

    python make_triple_test_extras.py

Reads ../analysis_code/results/analysis/geometry/esm2_<size>/geometry_mean.json and writes into paper_tables/out.
The statistic of a triple S is the mean |cosine| within S minus the mean |cosine| between S and the six other tasks.
The exact p of the harm triple is the share of the 84 triples with a statistic at least as large (itself included).
"""
import itertools, json, os, statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.join(HERE, '..', 'analysis_code', 'results', 'analysis', 'geometry')
OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
SZ = ['8m', '35m', '150m', '650m']; MS = {'8m': '8M', '35m': '35M', '150m': '150M', '650m': '650M'}
WIDTH = {'8m': 320, '35m': 480, '150m': 640, '650m': 1280}
EST = [('raw', 'Raw'), ('whitened', 'Whitened'), ('resid', 'Residualised'), ('lr', 'LR')]
SHIFTS = [0, 0.5, 1, 1.5, 2, 3, 4]
EPS = 1e-12


def load(m):
    return json.load(open(os.path.join(GEO, f'esm2_{m}', 'geometry_mean.json')))


def stat(C, S):
    n = len(C); rest = [i for i in range(n) if i not in S]
    w = np.mean([abs(C[a][b]) for a, b in itertools.combinations(S, 2)])
    b = np.mean([abs(C[a][j]) for a in S for j in rest])
    return float(w - b)


def all_stats(C):
    return np.array([stat(C, list(S)) for S in itertools.combinations(range(len(C)), 3)])


def p_of(C, S, subset):
    obs = stat(C, S)
    return float(np.mean(np.array([stat(C, list(T)) for T in subset]) >= obs - EPS))


def classes(tasks):
    idx = {t: i for i, t in enumerate(tasks)}
    sp = [idx[t] for t in ('signal_peptide', 'c_sp_masked', 'c_secreted')]
    match = [(idx['pft'], idx['c_channel']), (idx['virulence'], idx['c_enzyme']), (idx['peptide_tox'], idx['c_hormone'])]
    harm = [idx['pft'], idx['virulence'], idx['peptide_tox']]
    H = tuple(sorted(harm))
    allt = list(itertools.combinations(range(len(tasks)), 3))
    has_sp = lambda S: sum(t in sp for t in S) >= 2
    has_match = lambda S: any(a in S and b in S for a, b in match)
    is_h = lambda S: tuple(sorted(S)) == H
    return harm, [
        ('All 84 triples', allt),
        ('Without signal-peptide pairs', [S for S in allt if not has_sp(S) or is_h(S)]),
        ('Without matched harm-control pairs', [S for S in allt if not has_match(S) or is_h(S)]),
        ('Without either', [S for S in allt if (not has_sp(S) and not has_match(S)) or is_h(S)]),
        ('Control-only triples', [S for S in allt if all(t not in harm for t in S) or is_h(S)]),
    ]


def p_table(geo):
    """exact p of the harm triple for every size, estimator and layer"""
    res = {}
    for m in SZ:
        g = geo[m]; idx = {t: i for i, t in enumerate(g['tasks'])}; H = [idx[h] for h in g['harm']]
        allt = list(itertools.combinations(range(len(g['tasks'])), 3))
        for l, e in g['layers'].items():
            for v, _ in EST:
                res[(m, v, int(l))] = p_of(e[v]['cos'], H, allt)
    return res


def main():
    geo = {m: load(m) for m in SZ}
    # sensitivity
    harm, cls = classes(geo['8m']['tasks'])
    rows = []
    for name, subs in cls:
        N = len(subs); rej = 0; minp = 1.0; ncomb = 0
        for m in SZ:
            for l, e in geo[m]['layers'].items():
                for v, _ in EST:
                    p = p_of(e[v]['cos'], harm, subs); ncomb += 1
                    rej += p <= 0.05; minp = min(minp, p)
        exp = ncomb * int(0.05 * N) / N
        rows.append(f'{name} & {N} & {rej} & {exp:.1f} & {minp:.3f} \\\\')
    open(os.path.join(OUT, 'tab_sens.tex'), 'w').write('\n'.join(rows))
    print('\n'.join(rows))
    # figure
    P = p_table(geo)
    colors = {'raw': '#444444', 'whitened': '#1b7837', 'resid': '#b2182b', 'lr': '#2166ac'}
    marks = {'raw': 'o', 'whitened': 's', 'resid': '^', 'lr': 'D'}
    labs = dict(EST); labs['lr'] = 'Logistic regression'
    fig, axs = plt.subplots(2, 2, figsize=(3.4, 3.6), sharey=True)
    for ax, m in zip(axs.ravel(), SZ):
        nl = max(int(k) for k in geo[m]['layers'])
        for v, _ in EST:
            ls = sorted(int(k) for k in geo[m]['layers'])
            ax.plot([l / nl for l in ls], [P[(m, v, l)] for l in ls], marker=marks[v], ms=3, lw=1, color=colors[v], label=labs[v])
        ax.axhline(0.05, color='#666666', ls='--', lw=1); ax.set_yscale('log'); ax.set_ylim(0.0085, 1.5)
        ax.set_yticks([1, 0.2, 0.05, 0.012]); ax.set_yticklabels(['1', '0.2', '0.05', '0.012']); ax.minorticks_off()
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0.0', '0.5', '1.0']); ax.tick_params(labelsize=7)
        ax.set_title(MS[m], loc='left', fontsize=9)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for ax in axs[1]: ax.set_xlabel('Relative depth', fontsize=8)
    for ax in axs[:, 0]: ax.set_ylabel('Exact $p$', fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(OUT, 'fig_harm_p.png'), dpi=400); plt.close(fig)
    # power
    prow = []
    for m in SZ:
        for v, vn in EST:
            deff = []; pw = {s: [] for s in SHIFTS}
            for l, e in geo[m]['layers'].items():
                C = e[v]['cos']; n = len(C)
                deff.append(1 / st.mean(C[i][j] ** 2 for i in range(n) for j in range(i + 1, n)))
                vals = all_stats(C); sd = vals.std(); N = len(vals)
                for s in SHIFTS:
                    rej = 0
                    for i in range(N):
                        sh = vals[i] + s * sd
                        p = float(np.mean(np.concatenate([[sh], np.delete(vals, i)]) >= sh - EPS))
                        rej += p <= 4 / 84 + EPS
                    pw[s].append(rej / N)
            prow.append(f'{MS[m]} & {vn} & {WIDTH[m]} & {min(deff):.0f} & {st.median(deff):.0f} & {max(deff):.0f} & '
                        + ' & '.join(f'{np.mean(pw[s]):.2f}' for s in SHIFTS) + ' \\\\')
    open(os.path.join(OUT, 'tab_power.tex'), 'w').write('\n'.join(prow))
    print('\n'.join(prow))


if __name__ == '__main__':
    main()
