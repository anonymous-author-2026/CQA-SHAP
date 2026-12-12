#!/usr/bin/env python3
"""
Share of query-answer pairs whose most important atom has a 95% confidence
interval entirely above zero, per dataset, model and number of iterations K
(the CI-shares table of the supplementary material).

For a pair and a K, the most important atom is the argmax of the Shapley values
averaged over the first K iterations (means rounded to 6 decimals, ties to the
lowest atom index, as in analysis.py). Its interval is
    mean +/- t_{K-1, 0.975} * s / sqrt(K)
with s the sample standard deviation of its K Shapley values (confidence.py,
Merrick and Taly 2020). The share counts the pairs whose lower limit is above
zero, pooled over all query types of a model and dataset.

Usage:
    python ci_shares.py random_replacement [--k 3 5 7 10] [--out table_ci_shares.csv] [--tex table_ci_shares.tex]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

NAME = {'cqd': 'CQD', 'betae': 'BetaE', 'query2box': 'Query2Box', 'gqe': 'GQE'}
DATASET = {'FB': 'FB15k-237+H', 'NELL': 'NELL995+H'}


def above_zero(path, k_values):
    df = pd.read_csv(path)
    n_atoms = len([c for c in df.columns if re.fullmatch(r'shapley\d+', c)])
    out = {}
    for K in k_values:
        d = df[df['iteration'] < K]
        if d['iteration'].nunique() < K:
            continue
        g = d.groupby(['query', 'target'])[[f'shapley{i}' for i in range(n_atoms)]]
        means, stds = g.mean().round(6).to_numpy(), g.std(ddof=1).to_numpy()
        best = means.argmax(axis=1)
        rows = np.arange(len(means))
        lower = means[rows, best] - stats.t.ppf(0.975, K - 1) * stds[rows, best] / np.sqrt(K)
        out[K] = (int((lower > 0).sum()), len(means))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='e.g. random_replacement')
    ap.add_argument('--k', type=int, nargs='+', default=[3, 5, 7, 10])
    ap.add_argument('--models', nargs='+', default=['cqd', 'betae', 'query2box', 'gqe'])
    ap.add_argument('--out', default='table_ci_shares.csv')
    ap.add_argument('--tex', default=None)
    args = ap.parse_args()

    counts = {}
    for f in sorted(glob.glob(os.path.join(args.folder, 'evaluation_*.csv'))):
        m = re.fullmatch(r'evaluation_(FB|NELL)_2_(\w+?)_(\w+?)_random\.csv', os.path.basename(f))
        if not m or m.group(2) not in args.models:
            continue
        for K, (hits, total) in above_zero(f, args.k).items():
            h, t = counts.get((m.group(1), m.group(2), K), (0, 0))
            counts[(m.group(1), m.group(2), K)] = (h + hits, t + total)
        print(f'{os.path.basename(f):48s} done', file=sys.stderr)

    T = pd.DataFrame([dict(dataset=ds, model=model, K=K, pairs=t, share=100 * h / t)
                      for (ds, model, K), (h, t) in sorted(counts.items())])
    T.to_csv(args.out, index=False)
    W = T.pivot_table(index=['dataset', 'model'], columns='K', values='share')
    print(W.round(1).to_string())
    if args.tex:
        ks = sorted(W.columns)
        L = [r'\begin{table}[H]',
             r'\caption{Share of query-answer pairs (\%) for which the $95\%$ confidence interval of the highest-ranked atom '
             r'lies entirely above zero, per model, dataset, and number of iterations $K$, over all query types.}',
             r'\label{tab:supp-ci}', r'\centering',
             r'\begin{tabular*}{\textwidth}{@{}ll@{\extracolsep{\fill}}' + 'r' * len(ks) + '@{}}', r'\toprule',
             r'\textbf{Dataset} & \textbf{Model} & ' + ' & '.join(f'$K{{=}}{k}$' for k in ks) + r' \\', r'\midrule']
        for j, ds in enumerate(['FB', 'NELL']):
            if j:
                L.append(r'\midrule')
            for i, model in enumerate(args.models):
                if (ds, model) not in W.index:
                    continue
                L.append((DATASET[ds] if i == 0 else '') + f' & {NAME.get(model, model)} & '
                         + ' & '.join(f'{W.loc[(ds, model), k]:.1f}' for k in ks) + r' \\')
        L += [r'\bottomrule', r'\end{tabular*}', r'\end{table}']
        open(args.tex, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
