"""
Score the LLM baseline variants (prompt contexts query / none / rank / top / full) on the stored
substitutions and compare them with Last, CQA-SHAP and the upper bounds.

Reads llm_baseline/results/llm_{ds}_{model}_{type}[_{context}].csv for every context that
exists and final_evaluations/random_replacement/*.csv, writes a long-format table and prints
summaries. The 'query' and 'answer' prompts are model-independent, so one model's file is used for all.

Run from the repository root (xcqa environment):
    python llm_baseline/compare_contexts.py [--k 5] [--types 2i ip] [--out llm_baseline/results/compare_contexts.csv]
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'final_evaluations'))
import analysis  # noqa: E402

CONTEXTS = ['query', 'answer', 'rank', 'top', 'around']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--types', nargs='+', default=None, help='raw query types to include (default: all with results)')
    ap.add_argument('--models', nargs='+', default=['cqd', 'betae', 'query2box', 'gqe'])
    ap.add_argument('--out', default='llm_baseline/results/compare_contexts.csv')
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob('final_evaluations/random_replacement/evaluation_*_random.csv')):
        ds, _, model, qt = os.path.basename(f)[len('evaluation_'):-len('_random.csv')].split('_')
        if model not in args.models or (args.types and qt not in args.types):
            continue
        llm = {('llm' if c == 'around' else f'llm_{c}'): analysis.load_llm(ds, model, qt, c) for c in CONTEXTS}
        llm = {m: d for m, d in llm.items() if d is not None}
        if not llm:
            continue
        df = pd.read_csv(f)
        ev = analysis.evaluate(df, args.k, ['last', 'shapley', 'loo', 'koi'] + list(llm), llm)
        ev.insert(0, 'type', analysis.TYPE_NAME.get(qt, qt)); ev.insert(0, 'model', model); ev.insert(0, 'dataset', ds)
        rows.append(ev)
        print(f'{ds} {model} {qt}: contexts {sorted(llm)}', file=sys.stderr)
    if not rows:
        raise SystemExit('no LLM result files found')
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(args.out, index=False)

    order = ['last'] + [m for m in ['llm_query', 'llm_answer', 'llm_rank', 'llm_top', 'llm'] if m in set(T.method)] + ['shapley']
    pd.set_option('display.width', 250)
    for metric, bound in [('DeltaMRR_necc', 'loo'), ('DeltaMRR_suff', 'koi')]:
        print(f'\n=== {metric} (mean over the query types with results: {sorted(T.type.unique())})')
        P = T.pivot_table(index=['dataset', 'model'], columns='method', values=metric)[order + [bound]]
        print(P.round(2).rename(columns={'shapley': 'ours', bound: 'upper bound'}).to_string())
        print('\n    by type (mean over models and datasets):')
        print(T.pivot_table(index='type', columns='method', values=metric)[order + [bound]].round(2)
              .rename(columns={'shapley': 'ours', bound: 'upper bound'}).to_string())
    # share of pairs where each LLM variant picks the same atom as CQA-SHAP is not stored; show atom shares instead
    print('\n=== share of pairs per selected atom (%), mean over models and datasets')
    cols = [c for c in T.columns if c.startswith('share_atom')]
    print(T[T.method.isin(order)].pivot_table(index=['type', 'method'], values=cols).round(1).to_string())
    print(f'\nwritten {args.out}')


if __name__ == '__main__':
    main()
