"""
Analysis of the raw evaluation files in final_evaluations/.

The raw CSVs hold one row per (type, query, target, iteration) with the rank of
the target entity for every coalition of the query atoms:
    rank_empty            all atoms corrupted
    rank_full             original query
    rank_suff_atom{i}     only atom i original      (singleton coalitions)
    rank_necc_atom{i}     only atom i corrupted     (all-but-one coalitions)
and the per-iteration Shapley values shapley{i}.

Nothing about K or about which atom is "most important" is stored. Both are
decided here, so every table and analysis states its K in exactly one place.

Importable API
--------------
    select_atoms(df, K, method)   -> per-(type, query, target) frame
    delta_mrr(sel)                -> (DeltaMRR_necc, DeltaMRR_suff) in %
    evaluate(df, K, methods)      -> DataFrame, one row per method
    build_table(folder, K, ...)   -> DataFrame over all files in folder

Methods
-------
    shapley   argmax of the Shapley values averaged over the first K iterations
              (Eq. averageshapley); ties -> lowest atom index
    atom{i}   always atom i
    first     one atom drawn uniformly among the first-level atoms, per case.
              Reported exactly as its expectation: the mean over the candidate
              atoms of the atom{i} score (the metric is linear in the per-case
              reciprocal ranks, so this needs no random draws and no seed).
    last      same, among the last-level atoms
    random    same, among all atoms
    loo       leave-one-out: atom whose corruption alone gives the largest mean
              rank over the K iterations (= the per-case optimum of the
              necessity metric under the same draws)
    koi       keep-one-in: atom which alone gives the smallest mean rank
              (= the per-case optimum of the sufficiency metric)
    worst_nec atom whose corruption alone gives the SMALLEST mean rank: the
              per-case worst choice for necessity (lower bound of the metric)
    worst_suf atom which alone gives the LARGEST mean rank: the per-case worst
              choice for sufficiency (lower bound of the metric)
    llm       atom chosen by the LLM baseline (llm_baseline/run_llm.py); the
              per-case a_star is read from llm_baseline/results/ and scored on
              the same substitutions. Invalid LLM answers (a_star = -1) are
              scored as the expectation over all atoms, like `random`.
              `llm` uses the 'around' prompt; `llm_query`, `llm_answer`, `llm_rank`, `llm_top`
              use the reduced prompt variants (--context of run_llm.py).

Aggregation
-----------
    per case:   mean rank over the K iterations
    per query:  MRR_q = mean over its targets of 1 / mean rank
    per type:   mean of MRR_q over queries
    DeltaMRR_necc = MRR(rank_necc of a*) - MRR(rank_full)
    DeltaMRR_suff = MRR(rank_suff of a*) - MRR(rank_empty)

CLI
---
    python analysis.py random_replacement --k 5 [--methods shapley,first,last,random,llm,loo,koi] [--out table.csv]

"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils import get_first, get_last  # noqa: E402

GROUP = ['type', 'query', 'target']
TYPE_NAME = {'up': '2u1p', 'ip': '2i1p', 'pi': '1p2i'}
ALL_METHODS = ['shapley', 'first', 'last', 'random', 'loo', 'koi']


def num_atoms(df: pd.DataFrame) -> int:
    return len([c for c in df.columns if re.fullmatch(r'rank_necc_atom\d+', c)])


def _per_case_means(df: pd.DataFrame, K: int) -> pd.DataFrame:
    """Mean over the first K iterations of every rank_* and shapley* column, one row per case."""
    if K > df['iteration'].nunique():
        raise ValueError(f'K={K} but the file only has {df["iteration"].nunique()} iterations')
    d = df[df['iteration'] < K]
    cols = [c for c in d.columns if c.startswith('rank_') or re.fullmatch(r'shapley\d+', c)]
    return d.groupby(GROUP, sort=True)[cols].mean().reset_index()


def candidate_atoms(query_type: str, n: int, method: str) -> list:
    return {'first': get_first(query_type), 'last': get_last(query_type), 'random': list(range(n))}[method]


def select_atoms(df: pd.DataFrame, K: int, method: str, external: pd.DataFrame = None) -> pd.DataFrame:
    """
    One row per (type, query, target) with columns
        a_star, rank_full, rank_empty, rank_necc, rank_suff
    where rank_necc / rank_suff are the mean ranks over the first K iterations
    for corrupting / keeping only the selected atom.

    external: frame with columns query, target, a_star giving the choice of an
    external method (e.g. the LLM baseline) for method == 'external'.
    """
    M = _per_case_means(df, K)
    n = num_atoms(df)
    necc = M[[f'rank_necc_atom{i}' for i in range(n)]].to_numpy()
    suff = M[[f'rank_suff_atom{i}' for i in range(n)]].to_numpy()
    if method == 'external':
        ext = external.drop_duplicates(['query', 'target']).set_index(['query', 'target'])['a_star']
        a = ext.reindex(pd.MultiIndex.from_frame(M[['query', 'target']])).to_numpy()
        if np.isnan(a).any():
            raise ValueError(f'external choice missing for {int(np.isnan(a).sum())} cases')
        a = a.astype(int)
        if (a < 0).any() or (a >= n).any():
            raise ValueError('external a_star out of range; drop or replace invalid answers before calling')
    elif method == 'shapley':
        shap = M[[f'shapley{i}' for i in range(n)]].to_numpy()
        a = np.round(shap, 6).argmax(axis=1)          # rounding: avoid float tie flips
    elif method == 'loo':
        a = necc.argmax(axis=1)
    elif method == 'koi':
        a = suff.argmin(axis=1)
    elif method == 'worst_nec':
        a = necc.argmin(axis=1)
    elif method == 'worst_suf':
        a = suff.argmax(axis=1)
    elif re.fullmatch(r'atom\d+', method):
        a = np.full(len(M), int(method[4:]))
    else:
        raise ValueError(f'unknown method {method} (first/last/random are handled by evaluate())')
    rows = np.arange(len(M))
    out = M[GROUP + ['rank_full', 'rank_empty']].copy()
    out['a_star'] = a
    out['rank_necc'] = necc[rows, a]
    out['rank_suff'] = suff[rows, a]
    return out


def mrr(sel: pd.DataFrame, col: str) -> float:
    rr = pd.Series(1.0 / sel[col].to_numpy(), index=pd.MultiIndex.from_frame(sel[['type', 'query']]))
    return rr.groupby(level=[0, 1]).mean().mean()


def delta_mrr(sel: pd.DataFrame) -> tuple[float, float]:
    """(DeltaMRR_necc, DeltaMRR_suff) in percent."""
    return (100 * (mrr(sel, 'rank_necc') - mrr(sel, 'rank_full')),
            100 * (mrr(sel, 'rank_suff') - mrr(sel, 'rank_empty')))


def evaluate(df: pd.DataFrame, K: int, methods=ALL_METHODS, llm=None) -> pd.DataFrame:
    """llm: per-case choices of the LLM baseline (columns query, target, a_star) for method 'llm', or a
    dict {method: frame} when several llm_* variants are evaluated."""
    n = num_atoms(df)
    types = df['type'].unique()
    assert len(types) == 1, 'one query type per file expected'
    fixed = {}   # cache of (DeltaMRR_necc, DeltaMRR_suff) with atom i always selected

    def fixed_scores(i):
        if i not in fixed:
            fixed[i] = delta_mrr(select_atoms(df, K, f'atom{i}'))
        return fixed[i]

    rows = []
    for m in methods:
        row = {'method': m}
        if m in ('first', 'last', 'random'):
            pool = candidate_atoms(types[0], n, m)
            scores = np.array([fixed_scores(i) for i in pool])
            row['DeltaMRR_necc'], row['DeltaMRR_suff'] = scores.mean(axis=0)
            row.update({f'share_atom{i}': 100.0 / len(pool) if i in pool else 0.0 for i in range(n)})
        elif m.startswith('llm'):
            L = llm.get(m) if isinstance(llm, dict) else llm
            if L is None:
                raise ValueError(f"method '{m}' needs the LLM choices (llm=...)")
            valid = L[L['a_star'] >= 0]
            invalid = L[L['a_star'] < 0]
            if len(invalid):   # invalid answers: expectation over all atoms, as for 'random'
                print(f'{types[0]}: {len(invalid)} invalid LLM answers scored as random', file=sys.stderr)
                parts = [L.assign(a_star=i) for i in range(n)]
                parts = [p.assign(a_star=np.where(L['a_star'] >= 0, L['a_star'], p['a_star'])) for p in parts]
                scores = np.array([delta_mrr(select_atoms(df, K, 'external', p)) for p in parts])
                row['DeltaMRR_necc'], row['DeltaMRR_suff'] = scores.mean(axis=0)
            else:
                row['DeltaMRR_necc'], row['DeltaMRR_suff'] = delta_mrr(select_atoms(df, K, 'external', valid))
            dist = valid['a_star'].value_counts(normalize=True)
            row.update({f'share_atom{i}': 100 * dist.get(i, 0.0) for i in range(n)})
            row['llm_invalid'] = len(invalid)
        else:
            sel = select_atoms(df, K, m)
            row['DeltaMRR_necc'], row['DeltaMRR_suff'] = delta_mrr(sel)
            dist = sel['a_star'].value_counts(normalize=True)
            row.update({f'share_atom{i}': 100 * dist.get(i, 0.0) for i in range(n)})
        rows.append(row)
    return pd.DataFrame(rows)


LLM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'llm_baseline', 'results')


def load_llm(ds: str, model: str, qtype: str, context: str = 'around', llm_dir: str = LLM_DIR):
    """Per-case choices of the LLM baseline for one evaluation file, or None if the file does not exist."""
    suffix = '' if context == 'around' else f'_{context}'
    path = os.path.join(llm_dir, f'llm_{ds}_{model}_{qtype}{suffix}.csv')
    if not os.path.exists(path) and context in ('answer', 'query'):
        # the 'query' and 'answer' prompts do not depend on the model (same query-answer pairs for
        # every model), so they can be run once per dataset: use any model's file
        cands = sorted(glob.glob(os.path.join(llm_dir, f'llm_{ds}_*_{qtype}_{context}.csv')))
        path = cands[0] if cands else path
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, usecols=['query', 'target', 'a_star'])


def build_table(folder: str, K: int, methods=ALL_METHODS, verbose: bool = True,
                llm_context: str = 'answer', exclude_models=()) -> pd.DataFrame:
    """exclude_models: result files of these models are skipped (e.g. 'cqdfixed', which has
    5 iterations only and therefore cannot be evaluated with K=10)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, 'evaluation_*.csv'))):
        m = re.fullmatch(r'evaluation_(FB|NELL)_2_(\w+?)_(\w+?)_(random|cosine)\.csv', os.path.basename(f))
        if not m or m.group(2) in exclude_models:
            continue
        ds, model, qtype, selection = m.groups()
        df = pd.read_csv(f)
        llm, use = {}, []
        for m in methods:
            if m.startswith('llm'):   # 'llm' -> llm_context; 'llm_query', 'llm_rank' etc. -> that context
                ctx = m[4:] if m != 'llm' else llm_context
                llm[m] = load_llm(ds, model, qtype, ctx)
                if llm[m] is None:
                    print(f'{os.path.basename(f):48s} no LLM file for {m}, skipped', file=sys.stderr)
                    continue
            use.append(m)
        ev = evaluate(df, K, use, llm)
        ev.insert(0, 'type', TYPE_NAME.get(qtype, qtype))
        ev.insert(0, 'model', model)
        ev.insert(0, 'dataset', ds)
        ev.insert(0, 'selection', selection)
        ev.insert(4, 'K', K)
        rows.append(ev)
        if verbose:
            print(f'{os.path.basename(f):48s} done', file=sys.stderr)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='e.g. final_evaluations/random_replacement')
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--methods', default=','.join(ALL_METHODS))
    ap.add_argument('--out', default=None, help='CSV path for the long-format table')
    ap.add_argument('--exclude_models', default='', help='comma-separated models to skip, e.g. cqdfixed')
    args = ap.parse_args()
    T = build_table(args.folder, args.k, args.methods.split(','), exclude_models=[m for m in args.exclude_models.split(',') if m])
    if args.out:
        T.to_csv(args.out, index=False)
    wide = T.pivot_table(index=['selection', 'dataset', 'model', 'type'], columns='method',
                         values=['DeltaMRR_necc', 'DeltaMRR_suff'], sort=False)
    pd.set_option('display.width', 250)
    print(wide.round(2).to_string())


if __name__ == '__main__':
    main()
