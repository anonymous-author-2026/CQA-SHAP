"""Runtimes of the Shapley computation, split into uncached and cached answers.

eval.py times the call shapley.shapley_values(...) for every (query, target, iteration)
and stores it in the column `time` (seconds). The execution cache is keyed by the
coalition only and is reset at the start of every iteration of a query (eval.py,
shapley.reset_execution_cache() inside the iteration loop), so within one (query,
iteration) the first target executes all 2^n corrupted queries and every later target
of the same query is served from the cache. Rows are written in processing order,
so the first row of each (query, iteration) group is the uncached one.

    python runtime_split.py random_replacement --out table_runtime_split.csv --tex table-runtime.tex
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd

MODELS = [("cqd", "CQD"), ("betae", "BetaE"), ("query2box", "Query2Box"), ("gqe", "GQE")]
DATASETS = [("FB", "FB15k-237+H"), ("NELL", "NELL995+H")]
TYPES = ["2p", "3p", "2i", "3i", "2u", "up", "pi", "ip"]
TYPE_NAME = {"up": "2u1p", "pi": "1p2i", "ip": "2i1p"}


def split_times(path):
    df = pd.read_csv(path, usecols=["query", "target", "iteration", "time"])
    g = df.groupby(["query", "iteration"], sort=False)["time"]
    first = g.head(1).index                       # first target of every (query, iteration)
    # sanity: the first target should be the slowest of its group; a handful of cached answers
    # (at most 0.45% of the groups of a file) take longer because of timing noise, which is reported
    slower = (df.loc[first, "time"].values < g.max().values).mean()
    if slower > 0:
        print(f"{os.path.basename(path)}: {100 * slower:.2f}% of the (query, iteration) groups have a cached answer slower than the first")
    return dict(first_answer_ms=1000 * df.loc[first, "time"].mean(),
                cached_answer_ms=1000 * df.drop(first)["time"].mean(),
                all_ms=1000 * df["time"].mean(),
                n_first=len(first), n_cached=len(df) - len(first))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="table_runtime_split.csv")
    ap.add_argument("--tex", default=None)
    a = ap.parse_args()
    rows = []
    for ds, _ in DATASETS:
        for m, _ in MODELS:
            for t in TYPES:
                f = os.path.join(a.folder, f"evaluation_{ds}_2_{m}_{t}_random.csv")
                rows.append(dict(dataset=ds, model=m, type=TYPE_NAME.get(t, t), **split_times(f)))
    T = pd.DataFrame(rows)
    T.to_csv(a.out, index=False)
    print(T.to_string(index=False))
    if a.tex:
        R = {(r.dataset, r.model, r.type): (r.first_answer_ms, r.cached_answer_ms) for r in T.itertuples()}
        types = [TYPE_NAME.get(t, t) for t in TYPES]
        cell = lambda v: f"{v:.1f}"
        L = [r"\begin{table}[H]",
             r"\caption{Average runtime (in milliseconds) for computing the Shapley values of all atoms of a "
             r"query-answer pair in one iteration, per model and query type on each benchmark. \emph{First} is the "
             r"first answer of a query, for which all corrupted queries are executed, and \emph{Cached} the remaining "
             r"answers of the same query, for which the execution results are served from the cache.}",
             r"\label{tab:runtimes}", r"\scriptsize", r"\centering", r"\setlength{\tabcolsep}{3pt}",
             r"\renewcommand{\arraystretch}{0.8}",
             r"\begin{tabular*}{\textwidth}{@{}lll@{\extracolsep{\fill}}rrrrrrrr@{}}", r"\toprule",
             r"\textbf{Dataset} & \textbf{Model} & \textbf{Answer} & " + " & ".join(r"\textbf{%s}" % t for t in types) + r" \\",
             r"\midrule"]
        for ds, dn in DATASETS:
            for mi, (m, mn) in enumerate(MODELS):
                L.append((dn if mi == 0 else "") + f" & {mn} & First & " + " & ".join(cell(R[(ds, m, t)][0]) for t in types) + r" \\")
                L.append(" & & Cached & " + " & ".join(cell(R[(ds, m, t)][1]) for t in types) + r" \\")
                L.append(r"\cmidrule(l){2-11}")
            L.append(r" & \textit{Average} & First & " + " & ".join(cell(np.mean([R[(ds, m, t)][0] for m, _ in MODELS])) for t in types) + r" \\")
            L.append(" & & Cached & " + " & ".join(cell(np.mean([R[(ds, m, t)][1] for m, _ in MODELS])) for t in types) + r" \\")
            L.append(r"\midrule")
        L.append(r"\multicolumn{2}{@{}l}{\textit{Overall Average}} & First & " + " & ".join(cell(np.mean([R[(d, m, t)][0] for d, _ in DATASETS for m, _ in MODELS])) for t in types) + r" \\")
        L.append(" & & Cached & " + " & ".join(cell(np.mean([R[(d, m, t)][1] for d, _ in DATASETS for m, _ in MODELS])) for t in types) + r" \\")
        L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
        open(a.tex, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
