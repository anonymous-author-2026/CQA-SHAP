## Report (`xcqa` environment)

* `python llm_baseline/compare_contexts.py` scores every result file found against Last, CQA-SHAP, and the bounds and prints a summary per model and query type.
* `llm_baseline/make_llm_table.ipynb` writes the two LaTeX tables of the supplementary material to `llm_baseline/results/`: the ablation of the prompt variants (`table_llm_contexts.tex`) and their distance to the upper bound (`table_llm_contexts_gap.tex`). Variants without result files are left out automatically.
* `final_evaluations/make_latex_table.ipynb` produces the main results table and the bound-gap table of the paper with the LLM as one of the baselines; `LLM_CONTEXT` in its first cell selects the prompt variant (default `answer`).
