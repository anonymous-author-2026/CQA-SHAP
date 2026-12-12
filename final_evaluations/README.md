# final_evaluations

`eval.py` writes its result files here, one CSV per dataset, model, and query type, into `random_replacement/` or `cosine_replacement/` depending on `--relation_selection` (see the README of the repository for the commands and the download of the files). The scripts and notebooks below turn these files into the tables and figures of the paper and of the supplementary material. They are run from this folder and write their outputs here.

| File | What it does |
|---|---|
| `analysis.py` | Computes the necessity and sufficiency of CQA-SHAP, of the positional baselines (First, Last, Random), of the LLM baseline, and the lower and upper bounds for a given number of iterations K. |
| `make_latex_table.ipynb` | Produces the main results table, the atom-importance table, the gap to the upper bound, and the sensitivity figure. `K`, `SELECTION`, and `EXCLUDE_MODELS` are set in the first cell. |
| `sensitivity.py` | Measures the sensitivity to K by evaluating every subset of K of the ten iterations. |
| `ci_shares.py` | Computes the share of query-answer pairs whose most important atom has a confidence interval entirely above zero, per dataset, model, and K. |
| `runtime_split.py` | Computes the runtime per model, dataset, and query type, separately for the first answer of a query and for the remaining answers served from the cache. |
| `heldout_bounds.ipynb` | Selection on unseen substitutes: the bound and its atom come from iterations 0 to 4 and the Shapley values from iterations 5 to 9. |
| `model_accuracy.py` | Computes the MRR of the models on the evaluated pairs, used to compare `cqd` and `cqdfixed`. |
| `intro_figure.ipynb` | Draws the example figure of the introduction. |
| `confidence_figure.ipynb` | Draws the confidence-interval figure of the discussion. |
| `colors.py` | Colour palette of the figures and tables. |
| `../confidence.py` | Computes the confidence interval of every Shapley value of a result file. |
