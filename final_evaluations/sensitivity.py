#!/usr/bin/env python3
"""
Sensitivity of the results to the number of iterations K.

Reads the result files written by eval.py (final_evaluations/random_replacement/,
10 iterations per query-answer pair) and, for every K, evaluates EVERY subset of
K of the stored iterations, so the reported value at K is the exact mean over
all C(n, K) subsets rather than the result of the first K iterations.

For one subset, the most important atom of a pair is the argmax of the Shapley
values averaged over that subset (Eq. averageshapley; means rounded to 6
decimals, ties to the lowest atom index, as in analysis.py), and
    DeltaMRR_necc = MRR(rank_necc of that atom) - MRR(rank_full)
    DeltaMRR_suff = MRR(rank_suff of that atom) - MRR(rank_empty)
with the ranks averaged over the same subset and the aggregation of analysis.py
(per query the mean over its targets of 1 / mean rank, then the mean over
queries), in percent.

The disagreement rate of a subset is the share of pairs whose most important
atom differs from the one selected with all n iterations (the reference).

Outputs (written next to this script, read by make_latex_table.ipynb):
    sensitivity_deltamrr_both.csv      dataset, K, model, query_type, metric, mean, std, n_subsets
    sensitivity_disagreement_both.csv  dataset, K, model, query_type, mean_disagreement, std_disagreement, n_subsets
    sensitivity_margin_cases_both.csv  dataset, model, type, query, target, ref_margin, disagree_prob_k5
                                       (ref_margin: difference between the two largest reference Shapley
                                       values; disagree_prob_k5: share of the size-5 subsets that select
                                       another atom than the reference)

Usage:
    python sensitivity.py random_replacement
    python sensitivity.py random_replacement --models cqd betae query2box gqe --k 1 2 3 4 5 6 7 8 9 10
"""
import argparse
import glob
import itertools
import os
import re
import sys

import numpy as np
import pandas as pd

GROUP = ['query', 'target']


def load_arrays(path):
    df = pd.read_csv(path)
    n_atoms = len([c for c in df.columns if re.fullmatch(r'shapley\d+', c)])
    iters = sorted(df['iteration'].unique())
    df = df.sort_values(GROUP + ['iteration'])
    cases = df[GROUP].drop_duplicates().reset_index(drop=True)
    n = len(cases)

    def wide(col):
        return (df.pivot_table(index=GROUP, columns='iteration', values=col)
                  .reindex(pd.MultiIndex.from_frame(cases))[iters].to_numpy())

    S = np.stack([wide(f'shapley{i}') for i in range(n_atoms)], axis=1)         # (n, atoms, iters)
    N = np.stack([wide(f'rank_necc_atom{i}') for i in range(n_atoms)], axis=1)
    F = np.stack([wide(f'rank_suff_atom{i}') for i in range(n_atoms)], axis=1)
    E = wide('rank_empty')                                                      # (n, iters)
    full = wide('rank_full').mean(axis=1)                                       # constant over iterations
    qidx = pd.factorize(cases['query'])[0]
    return S, N, F, E, full, qidx, len(iters)


def mrr(ranks, qidx, n_queries):
    rr = 1.0 / ranks
    per_query = np.bincount(qidx, weights=rr, minlength=n_queries) / np.bincount(qidx, minlength=n_queries)
    return per_query.mean()


def sweep(path, k_values):
    S, N, F, E, full, qidx, n_iters = load_arrays(path)
    n, n_atoms = S.shape[0], S.shape[1]
    nq = qidx.max() + 1
    rows = np.arange(n)
    mrr_full = mrr(full, qidx, nq)

    def select(cols):
        means = np.round(S[:, :, cols].mean(axis=2), 6)
        return means, means.argmax(axis=1)

    ref_means, ref_best = select(list(range(n_iters)))
    srt = np.sort(ref_means, axis=1)
    ref_margin = srt[:, -1] - srt[:, -2] if n_atoms > 1 else np.full(n, np.nan)

    delta_rows, dis_rows, disagree_k5 = [], [], None
    for K in k_values:
        if K > n_iters:
            continue
        necc_vals, suff_vals, rates = [], [], []
        acc = np.zeros(n)
        for cols in itertools.combinations(range(n_iters), K):
            cols = list(cols)
            _, best = select(cols)
            necc = N[rows, best][:, cols].mean(axis=1)
            suff = F[rows, best][:, cols].mean(axis=1)
            empty = E[:, cols].mean(axis=1)
            necc_vals.append((mrr(necc, qidx, nq) - mrr_full) * 100)
            suff_vals.append((mrr(suff, qidx, nq) - mrr(empty, qidx, nq)) * 100)
            disagree = best != ref_best
            rates.append(disagree.mean())
            if K == 5:
                acc += disagree
        n_sub = len(rates)
        for metric, vals in (('Necessity', necc_vals), ('Sufficiency', suff_vals)):
            delta_rows.append(dict(K=K, metric=metric, mean=float(np.mean(vals)), std=float(np.std(vals)), n_subsets=n_sub))
        dis_rows.append(dict(K=K, mean_disagreement=float(np.mean(rates)), std_disagreement=float(np.std(rates)), n_subsets=n_sub))
        if K == 5:
            disagree_k5 = acc / n_sub

    cases = pd.DataFrame({'ref_margin': ref_margin,
                          'disagree_prob_k5': disagree_k5 if disagree_k5 is not None else np.nan})
    return pd.DataFrame(delta_rows), pd.DataFrame(dis_rows), cases, S.shape


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='e.g. random_replacement')
    ap.add_argument('--k', type=int, nargs='+', default=list(range(1, 11)))
    ap.add_argument('--models', nargs='+', default=['cqd', 'betae', 'query2box', 'gqe'])
    ap.add_argument('--out_prefix', default='sensitivity')
    args = ap.parse_args()

    deltas, dis, cases = [], [], []
    for f in sorted(glob.glob(os.path.join(args.folder, 'evaluation_*.csv'))):
        m = re.fullmatch(r'evaluation_(FB|NELL)_2_(\w+?)_(\w+?)_(random|cosine)\.csv', os.path.basename(f))
        if not m or m.group(2) not in args.models:
            continue
        ds, model, qtype = m.group(1), m.group(2), m.group(3)
        d, g, c, shape = sweep(f, args.k)
        for t in (d, g):
            t.insert(0, 'query_type', qtype); t.insert(0, 'model', model); t.insert(0, 'dataset', ds)
            t.insert(1, 'K', t.pop('K'))
        df = pd.read_csv(f, usecols=GROUP).drop_duplicates().sort_values(GROUP).reset_index(drop=True)
        c.insert(0, 'target', df['target']); c.insert(0, 'query', df['query'])
        c.insert(0, 'type', qtype); c.insert(0, 'model', model); c.insert(0, 'dataset', ds)
        deltas.append(d); dis.append(g); cases.append(c)
        print(f'{os.path.basename(f):48s} {shape[0]:6d} pairs, {shape[2]} iterations  done', file=sys.stderr)

    pd.concat(deltas, ignore_index=True).to_csv(f'{args.out_prefix}_deltamrr_both.csv', index=False)
    pd.concat(dis, ignore_index=True).to_csv(f'{args.out_prefix}_disagreement_both.csv', index=False)
    pd.concat(cases, ignore_index=True).to_csv(f'{args.out_prefix}_margin_cases_both.csv', index=False)


if __name__ == '__main__':
    main()
