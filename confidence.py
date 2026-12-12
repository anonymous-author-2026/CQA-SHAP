"""Confidence interval of each Shapley value, following Merrick and Taly (2020), Equation 10.

    mean  +/-  factor * standard deviation / sqrt(K)

computed per query-answer pair and atom over the K iterations of a result file.

    python confidence.py RESULT.csv                             # every pair in the file
    python confidence.py RESULT.csv --query 0 --target 13205    # one pair
    python confidence.py RESULT.csv --out confidence.csv        # save instead of print
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

PAIR = ["type", "query", "target"]


def confidence(df, k=5, level=0.95):
    """One row per query-answer pair and atom: mean Shapley value and its confidence interval.

    df    : result file with one row per pair and iteration, and columns shapley0, shapley1, ...
    k     : number of iterations to use (the first k of each pair)
    level : confidence level of the interval
    """
    atoms = [c for c in df.columns if c.startswith("shapley")]
    df = df[df["iteration"] < k]
    values = df.melt(id_vars=PAIR, value_vars=atoms, var_name="atom", value_name="phi").dropna()
    values["atom"] = values["atom"].str.replace("shapley", "").astype(int)

    out = values.groupby(PAIR + ["atom"])["phi"].agg(shapley="mean", std="std", K="count").reset_index()
    factor = stats.t.ppf((1 + level) / 2, out["K"] - 1)       # 2.78 for K = 5; approaches 1.96 for large K
    out["margin"] = factor * out["std"] / np.sqrt(out["K"])    # half-width of the interval
    out["lower"] = out["shapley"] - out["margin"]
    out["upper"] = out["shapley"] + out["margin"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--query", type=int)
    p.add_argument("--target", type=int)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--level", type=float, default=0.95)
    p.add_argument("--out")
    a = p.parse_args()

    df = pd.read_csv(a.file)
    if a.query is not None:
        df = df[df["query"] == a.query]
    if a.target is not None:
        df = df[df["target"] == a.target]
    result = confidence(df, a.k, a.level)
    if a.out:
        result.to_csv(a.out, index=False)
    else:
        print(result.to_string(index=False))
