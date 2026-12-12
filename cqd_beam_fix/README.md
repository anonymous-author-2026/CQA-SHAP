# CQD's beam search on 2i1p and 2u1p queries

`cqd_beam_fix.ipynb` (run from this folder, with `beam.py` holding CQD's own beam-search methods) traces what CQD computes for one 2i1p and one 2u1p query, reproduces its output exactly, and shows where the first branch of 2i1p and the second branch of 2u1p are dropped, as described in the paper. The CQD authors' later implementation in `models/KGReasoning/cqd` does not have this problem and is available in `eval.py` as `cqdfixed`.
