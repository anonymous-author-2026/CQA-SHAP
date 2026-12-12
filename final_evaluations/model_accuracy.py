"""Model accuracy on the evaluated query-answer pairs, read off the raw CQA-SHAP files.

rank_full is the filtered rank of the target under the original (uncorrupted) query, i.e. the model's own
ranking; it does not depend on the substitution, so iteration 0 is used. MRR and Hits@n are averaged per
query over its targets, then over queries (the CQD / BetaE protocol).

    python model_accuracy.py random_replacement [--models cqd cqdfixed] [--types ip up]
"""
import argparse, glob, os, re
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--models", nargs="*", default=None)
ap.add_argument("--types", nargs="*", default=None); ap.add_argument("--out", default=None); a = ap.parse_args()
rows = []
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), a.folder, "evaluation_*.csv"))):
    m = re.fullmatch(r"evaluation_(FB|NELL)_2_(\w+?)_(\w+?)_(random|cosine)\.csv", os.path.basename(f))
    if not m: continue
    ds, model, qtype, _ = m.groups()
    if (a.models and model not in a.models) or (a.types and qtype not in a.types): continue
    d = pd.read_csv(f); d = d[d.iteration == d.iteration.min()]
    g = d.groupby("query")["rank_full"]
    per_q = pd.DataFrame({"mrr": g.apply(lambda r: np.mean(1 / r)), "h1": g.apply(lambda r: np.mean(r <= 1)),
                          "h3": g.apply(lambda r: np.mean(r <= 3)), "h10": g.apply(lambda r: np.mean(r <= 10))})
    rows.append({"dataset": ds, "type": qtype, "model": model, "queries": len(per_q), "pairs": len(d),
                 "MRR": 100 * per_q.mrr.mean(), "Hits@1": 100 * per_q.h1.mean(), "Hits@3": 100 * per_q.h3.mean(), "Hits@10": 100 * per_q.h10.mean()})
out = pd.DataFrame(rows).sort_values(["dataset", "type", "model"])
print(out.round(2).to_string(index=False))
if a.out: out.to_csv(a.out, index=False)
