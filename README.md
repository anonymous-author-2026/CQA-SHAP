# CQA-SHAP

This repository contains the code, the results, and the analysis of the paper **CQA-SHAP: Model-agnostic Explanation for Complex Query Answering over Knowledge Graphs**. Everything needed to run CQA-SHAP and to reproduce the tables and figures of the paper is here.

> ## 📄 Supplementary Material
> ### ➡️ **[supplementary.pdf](https://github.com/anonymous-author-2026/CQA-SHAP/blob/main/supplementary.pdf)**
>
> The supplementary material extends the appendix of the paper. It contains details on the four CQA models, the implementation and its runtimes, the LLM baseline and its prompts, the sensitivity to the number of iterations, the selection on unseen substitutes, the full results with confidence intervals, and the annotated beam search of CQD.

## What is where

| Path | Content |
|---|---|
| `eval.py` | Runs CQA-SHAP for a dataset, model, and query types and writes one result file per query type (Section [Running CQA-SHAP](#running-cqa-shap)). |
| `shapley.py`, `query.py`, `graph.py`, `utils.py` | The method: query representation, corrupted queries, Shapley values, caching. |
| `confidence.py` | Confidence interval of every Shapley value from a result file. |
| `models/` | The CQA models. `models/CQD` is the original CQD code, `models/KGReasoning` the KGReasoning code base (BetaE, Query2Box, GQE, and the CQD authors' re-implementation `cqdfixed`). |
| `relation_similarity/` | Relation similarities for the similarity-based substitution (`--relation_selection cosine`). |
| `final_evaluations/` | Result files of all experiments (see below for the download) and the analysis code that produces every table and figure of the paper and of the supplementary material. Documented in [`final_evaluations/README.md`](final_evaluations/README.md). |
| `llm_baseline/` | The LLM baseline: prompt data, LLM runs, scoring, and the prompt ablation (Section [LLM Baseline](#llm-baseline)). |
| `cqd_beam_fix/` | Analysis of CQD's beam search on 2i1p and 2u1p queries, which the explanations uncovered. Documented in [`cqd_beam_fix/README.md`](cqd_beam_fix/README.md). |
| `data/` | Knowledge graphs and queries (see below for the download). |

## Prerequisites

### Environment Setup

We recommend using a conda environment with python `3.10`. You can use the following commands to set up the environment:

```bash
conda create -n xcqa python=3.10
```

To activate the environment, use:

```bash
conda activate xcqa
```

The list of required packages is provided in the `requirements.txt` file. You can install them using pip:

```bash
pip install -r requirements.txt
```

### Data Preparation

You can download the dataset from Google Drive using [gdown](https://github.com/wkentaro/gdown).

```bash
gdown https://drive.google.com/file/d/1JWjHSG6REn9TQ-dFAkqBjMIQSu9lptSv
```

**Note:** Our original data is based on the [CQD](https://github.com/uclnlp/cqd/) repository. However, we made a few changes to NELL dataset to have the same format as FB15k-237 for a unified data loading process. Furthermore, we enriched FB15k-237 with titles of entities based on [KNN-KG repository](https://github.com/zjunlp/KNN-KG/tree/main/dataset/FB15k-237).


After downloading, run the following command to extract the data (this will create a `data` directory):

```bash
unzip data.zip
```

## Models

Our implementation supports the following well-known CQA models. The first three models are under the same implementation known as KGReasoning. The pre-trained models for the CQD are provided by the original authors, so we use the same checkpoints. For the other three models, there are no publicly available pre-trained models, so we used the exact implementations from their respective repositories and trained them based on their guidelines to make sure the results are similar to the reported ones.

| Model Name | Reference | Description |
|------------|-----------|-------------|
|  BetaE | https://github.com/snap-stanford/KGReasoning | probabilistic (Beta distributions) |
|  Query2Box | https://github.com/snap-stanford/KGReasoning | geometric (boxes) |
|  GQE | https://github.com/snap-stanford/KGReasoning | neural query embeddings |
|  CQD | https://github.com/uclnlp/cqd | neurosymbolic (link predictor and t-norms) |

### CQD Checkpoints

To download the checkpoints for the CQD model, use the following commands:

```bash
cd models/CQD
```

```bash
gdown https://drive.google.com/file/d/1uEu9cm5tefNcYtuC383Uvswkv4bIDT9H
```

```bash
unzip models.zip
```

You should see the checkpoints (`pt` files) in the `models/CQD/models` directory.

### KGReasoning Checkpoints

To download the checkpoints for the BetaE, Query2Box, and GQE models, use the following commands:

```bash
cd models/KGReasoning
```

```bash
gdown https://drive.google.com/file/d/1hj53HoJG1Kw2NjwB7p0SzWAStRj1-eLS
```

```bash
unzip models.zip
```

After extraction, you will see two folders `FB15k-237` and `NELL` inside the `models/KGReasoning/logs` directory, each containing the model checkpoints for the respective datasets. Inside each dataset folder, you will find subfolders for each model (`betae`, `gqe`, `query2box`) containing their respective checkpoints.

### `cqdfixed`: the CQD authors' KGReasoning implementation

`models/KGReasoning/cqd/` is the CQD authors' later implementation of CQD inside KGReasoning. It answers 2i1p and 2u1p queries without the beam-search defect of the original code (see `cqd_beam_fix/`) and is available in `eval.py` as the model `cqdfixed`. It uses the same ComplEx weights as `models/CQD`, re-wrapped once with

```bash
python models/KGReasoning/logs/convert_kbc_checkpoint_to_kgreasoning.py models/CQD/models/<FB15k-237 checkpoint>.pt models/KGReasoning/logs/FB15k-237/cqd
python models/KGReasoning/logs/convert_kbc_checkpoint_to_kgreasoning.py models/CQD/models/<NELL checkpoint>.pt models/KGReasoning/logs/NELL/cqd
```

See `models/KGReasoning/CQD.md`.

## Running CQA-SHAP

`eval.py` computes the Shapley values of every atom of every query-answer pair of the given query types, with the substitutes drawn anew in every iteration, and stores the rank of the answer under every coalition of the atoms. Its arguments:

| Argument | Type | Default | Description |
|---|---|---|---|
| `--dataset` | str | `FB` | Dataset: `FB` (FB15k-237) or `NELL` (NELL995) |
| `--model_name` | str | `all` | Model: `query2box`, `gqe`, `betae`, `cqd`, `cqdfixed`, or `all` (the four models of the paper) |
| `--query_type` | str (one or more) | `2p` | Query type(s): `2p`, `3p`, `2i`, `3i`, `ip`, `pi`, `2u`, `up`, or `all` (`up` = 2u1p, `ip` = 2i1p, `pi` = 1p2i in the paper) |
| `--output_dir` | str | `final_evaluations` | Root output directory; the files go to `<output_dir>/<relation_selection>_replacement/` |
| `--iterations` | int | `5` | Number of substitution iterations per query-answer pair |
| `--benchmark` | int | `2` | Benchmark: `1` for the CQD query sets, `2` for FB15k-237+H and NELL995+H (used in the paper) |
| `--relation_selection` | str | `random` | Substitute strategy: `random` (used in the paper), or `cosine` / `score` (the i-th iteration uses the i-th most similar relation) |
| `--similarity_file` | str | *(auto-detect)* | Precomputed relation-similarity CSV for `cosine` / `score`, auto-detected in `relation_similarity/` |
| `--top_r` | int | `3` | Number of similar relations per source relation in `cosine` / `score` mode (sets the number of iterations) |

Results are saved as

```
final_evaluations/{relation_selection}_replacement/evaluation_{dataset}_{benchmark}_{model}_{query_type}_{relation_selection}.csv
```

with one row per query, answer, and iteration: the substitute relations, the time, the rank of the answer under the original query, under the fully corrupted query, with only one atom corrupted, and with only one atom kept, and the Shapley value of every atom. The experiments of the paper were run with

```bash
python eval.py --dataset FB   --model_name all --query_type all --iterations 10
python eval.py --dataset NELL --model_name all --query_type all --iterations 10
python eval.py --dataset FB   --model_name all --query_type all --relation_selection cosine --top_r 5
python eval.py --dataset NELL --model_name all --query_type all --relation_selection cosine --top_r 5
python eval.py --dataset FB   --model_name cqdfixed --query_type ip up --iterations 5
python eval.py --dataset NELL --model_name cqdfixed --query_type ip up --iterations 5
```

The result files of these runs, and the prompt data and raw outputs of the LLM baseline, are distributed as four archives. Unzip them in the repository root; they recreate the folders listed below.

| Archive | Content | Folder |
|---|---|---|
| [`cqa_shap_results_random.zip`](https://drive.google.com/file/d/1gTRL99RHWwBFfM0c1-O3bYJg6S9aF7yt/view?usp=sharing) | CQA-SHAP results with random substitution, K=10 (the four models) and K=5 (`cqdfixed`), 734 MB (2.3 GB unzipped) | `final_evaluations/random_replacement/` |
| [`cqa_shap_results_cosine.zip`](https://drive.google.com/file/d/1GUBvlcQeoIz3skXrCne1V3gRl__0NrOn/view?usp=sharing) | CQA-SHAP results with similarity-based substitution, K=5, 331 MB (1.1 GB unzipped) | `final_evaluations/cosine_replacement/` |
| [`cqa_shap_llm_prompts.zip`](https://drive.google.com/file/d/1jty_qgaHv-nXyrvNXPOGRMwmoWouS8wD/view?usp=sharing) | Prompt data of the LLM baseline (output of `prepare_prompts.py`), 262 MB (2.0 GB unzipped) | `llm_baseline/prompts/` |
| [`cqa_shap_llm_results.zip`](https://drive.google.com/file/d/1bSl9SyXolOtSQEGWRvecipHYWCHn1vju/view?usp=sharing) | Atom orderings returned by the LLM for every prompt variant (output of `run_llm.py`), 52 MB (513 MB unzipped) | `llm_baseline/results/` |

```bash
unzip cqa_shap_results_random.zip
unzip cqa_shap_results_cosine.zip
unzip cqa_shap_llm_prompts.zip
unzip cqa_shap_llm_results.zip
```

## Analysis and paper tables

Everything in the paper and in the supplementary material is computed from the result files by the scripts and notebooks in `final_evaluations/`, run from that folder. In short:

| Script or notebook | Produces |
|---|---|
| `analysis.py` | Necessity and sufficiency of CQA-SHAP, the positional baselines, the LLM baseline, and the bounds for a given K |
| `make_latex_table.ipynb` | Main results table, atom-importance table, gap to the upper bound, comparison with CQD-SHAP, sensitivity figure |
| `sensitivity.py` | Sensitivity to the number of iterations K |
| `ci_shares.py` | Share of pairs whose most important atom has a confidence interval above zero |
| `heldout_bounds.ipynb` | Selection on unseen substitutes |
| `runtime_split.py` | Runtimes with and without the cache |
| `model_accuracy.py` | MRR of `cqd` and `cqdfixed` on the same pairs |
| `intro_figure.ipynb`, `confidence_figure.ipynb` | The example figures of the paper |

See [`final_evaluations/README.md`](final_evaluations/README.md) for the file format, the commands, and the outputs.

## LLM Baseline

The LLM baseline asks a local large language model (`Qwen/Qwen3.5-27B` through [vLLM](https://github.com/vllm-project/vllm)) to order the atoms of each query by their importance for the target answer; the first atom of its ordering is scored exactly like the atom selected by CQA-SHAP and the positional baselines, on the same stored substitutions. It is run in two stages.

### Stage 1: Collect the prompt data (`xcqa` environment)

`llm_baseline/prepare_prompts.py` runs each CQA model once per query and stores, for every query-answer pair, the readable atoms, the rank of the target, the top-ranked entities, and the entities ranked directly above and below the target. The output is one JSON-lines file per dataset, model, and query type in `llm_baseline/prompts/`. It needs the model checkpoints and the evaluation files in `final_evaluations/random_replacement/`.

```bash
python llm_baseline/prepare_prompts.py --dataset all --model_name all --query_type all
```

### Stage 2: Query the LLM (`vllm` environment)

vLLM needs its own environment, since it pins its own PyTorch build:

```bash
conda create -n vllm python=3.12
conda activate vllm
pip install vllm==0.34.0
```

`llm_baseline/run_llm.py` builds the prompts, queries the LLM with deterministic decoding (temperature 0) and a JSON schema that forces a valid permutation of the atom indices, and writes one CSV per dataset, model, and query type to `llm_baseline/results/`. The `--context` option selects what the prompt contains; each variant extends the previous one:

| `--context` | prompt contains | result file |
|---|---|---|
| `query` | the query only (one prompt per query, the same atom for all its answers) | `llm_{dataset}_all_{type}_query.csv` |
| `answer` | + the target answer (**used in the paper**) | `llm_{dataset}_{model}_{type}_answer.csv` |
| `rank` | + the rank of the target among all entities | `llm_{dataset}_{model}_{type}_rank.csv` |
| `top` | + the ten entities ranked highest by the model | `llm_{dataset}_{model}_{type}_top.csv` |
| `around` | + the ten entities ranked directly above and below the target | `llm_{dataset}_{model}_{type}.csv` |

The `query` and `answer` prompts contain nothing from the CQA model, so they are run once per dataset and query type (model name `all` in the file name) and the scoring uses that file for every model; the other three are run per model.

```bash
python llm_baseline/run_llm.py --dataset all --context answer            # the variant used in the paper
python llm_baseline/run_llm.py --dataset all --context query
python llm_baseline/run_llm.py --dataset all --model_name all --context rank
python llm_baseline/run_llm.py --dataset all --model_name all --context top
python llm_baseline/run_llm.py --dataset all --model_name all --context around
```

`answer` takes about 2.5 hours per dataset and `query` about 25 minutes; the per-model variants take 10 to 17 hours per dataset and model. `--limit N` runs only the first N rows of each file for a quick test. The prompt templates are shown in the supplementary material.