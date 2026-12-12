"""
Stage 2 of the LLM baseline: ask a local LLM (vLLM) to order the atoms of each query by
their importance for the rank of the target answer, using the prompt data written by
prepare_prompts.py.

Output: llm_baseline/results/llm_{FB|NELL}_{model}_{type}[_{context}].csv (no suffix for the
default context "around"; see CONTEXTS below for the five prompt variants) with columns
    dataset, model, type, query, target, rank_full, context, llm_order, a_star, raw
where llm_order is the atom indices from most to least important (e.g. "2>0>1") and
a_star is the first of them. Invalid outputs get a_star = -1 (they are counted and
reported; treat them as a random choice or drop them in the analysis).

Run from the repository root with the vllm environment:
    python llm_baseline/run_llm.py --dataset FB --model_name betae --query_type 2i ip
    python llm_baseline/run_llm.py --dataset all --context rank
    python llm_baseline/run_llm.py --dataset all --context query     # one run per dataset, shared by all models
"""
import argparse
import csv
import glob
import json
import os
import re

SYSTEM = (
    "You are an expert in knowledge graph reasoning. A neural complex query answering "
    "model ranks all entities of a knowledge graph as candidate answers to a logical query. "
    "You are asked to judge which atoms of the query the model's ranking of a given target "
    "entity depends on the most."
)

# What the LLM sees (each level adds to the previous one):
#   query   the query only, without the target answer: one prompt per query, the same
#           atom for all of its answers (model-independent)
#   answer  + the target answer (model-independent)
#   rank    + the rank of the target among all entities
#   top     + the model's top-ranked entities
#   around  + the entities ranked directly above and below the target (default; result files
#           of this variant have no suffix)
CONTEXTS = ['query', 'answer', 'rank', 'top', 'around']
# contexts whose prompt contains nothing from the CQA model: run once per dataset and query type
# (one prompt file of any model), written with model name 'all'; the analysis uses that file for every model
MODEL_INDEPENDENT = ('query', 'answer')

SYSTEM_QUERY = (
    "You are an expert in knowledge graph reasoning. A neural complex query answering "
    "model ranks all entities of a knowledge graph as candidate answers to a logical query. "
    "You are asked to judge which atoms of the query the model's ranking of the answers "
    "depends on the most."
)


def system_prompt(context: str) -> str:
    return SYSTEM_QUERY if context == 'query' else SYSTEM


def build_prompt(row: dict, context: str) -> str:
    atoms = '\n'.join(f'  atom {i}: {a}' for i, a in enumerate(row['atoms']))
    lines = [
        f"Query type: {row['type']} ({row['logic']}). Variables V0, V1 are existentially quantified; "
        f"the answer variable is the last one. The query atoms are:",
        atoms,
        "",
    ]
    level = CONTEXTS.index(context)
    if level >= 1:
        lines.append(f"Target entity: {row['target_name']} (a correct answer to the query).")
    if level >= 2:
        lines.append(f"The model ranks the target at position {row['rank_full']} out of {row['num_entities']} entities.")
    if level >= 3:
        lines.append("The model's top-ranked entities are: " + '; '.join(row['top']) + '.')
    if level >= 4:
        if row['above']:
            lines.append("Entities ranked just above the target: " + '; '.join(row['above']) + '.')
        if row['below']:
            lines.append("Entities ranked just below the target: " + '; '.join(row['below']) + '.')
    n = len(row['atoms'])
    what = "ranking of the answers to the query" if context == 'query' else "rank of the target entity"
    lines += ([] if lines[-1] == "" else [""]) + [
        f"Order the {n} atoms from the one that matters most for the model's {what} to the one that matters least.",
        f"Answer with JSON only: {{\"ranking\": [atom indices from most to least important]}} using each "
        f"index from 0 to {n - 1} exactly once.",
    ]
    return '\n'.join(lines)


def parse_ranking(text: str, n: int):
    try:
        data = json.loads(text)
        order = [int(x) for x in data['ranking']]
    except Exception:
        nums = re.findall(r'\d+', text)
        order = [int(x) for x in nums]
    seen = []
    for x in order:
        if 0 <= x < n and x not in seen:
            seen.append(x)
    return seen if len(seen) == n else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='FB', choices=['FB', 'NELL', 'all'])
    ap.add_argument('--model_name', default='all',
                    help='CQA model name or "all" (every prompt file found; for the model-independent contexts '
                         'query and answer, one file per dataset and query type)')
    ap.add_argument('--query_type', nargs='+', default=['all'], help='query types, default "all"')
    ap.add_argument('--context', default='around', choices=CONTEXTS,
                    help='what the LLM sees: query (the query only, no target), answer (query and target), '
                         'rank (+ rank of the target), top (+ top-ranked entities), around (+ entities around the target)')
    ap.add_argument('--llm', default='Qwen/Qwen3.5-27B')
    ap.add_argument('--thinking', action='store_true', help='enable the model\'s thinking mode (much slower)')
    ap.add_argument('--max_tokens', type=int, default=64)
    ap.add_argument('--limit', type=int, default=None, help='only the first N rows per file (for testing)')
    ap.add_argument('--prompt_dir', default='llm_baseline/prompts')
    ap.add_argument('--output_dir', default='llm_baseline/results')
    ap.add_argument('--show', type=int, default=1, help='print this many example prompts and answers')
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    # one job per (dataset, model, query type); "all" expands to the prompt files found
    ds_pat = '*' if args.dataset == 'all' else args.dataset
    m_pat = '*' if args.model_name == 'all' else args.model_name
    files = sorted(glob.glob(os.path.join(args.prompt_dir, f'prompts_{ds_pat}_{m_pat}_*.jsonl')))
    jobs = []
    for f in files:
        ds, m, qt = re.fullmatch(r'prompts_([^_]+)_([^_]+)_([^_]+)\.jsonl', os.path.basename(f)).groups()
        if args.query_type == ['all'] or qt in args.query_type:
            jobs.append((ds, m, qt, f))
    if args.context in MODEL_INDEPENDENT and args.model_name == 'all':
        # the prompts are the same for every model: keep one prompt file per (dataset, query type)
        first = {}
        for ds, m, qt, f in jobs:
            first.setdefault((ds, qt), (ds, 'all', qt, f))
        jobs = list(first.values())
    if not jobs:
        raise SystemExit(f'no prompt files found in {args.prompt_dir}; run prepare_prompts.py first')

    llm = LLM(args.llm, dtype='bfloat16', max_model_len=4096, max_num_batched_tokens=4096, max_num_seqs=64,
              gpu_memory_utilization=0.92, enable_prefix_caching=True, limit_mm_per_prompt={'image': 0, 'video': 0})
    schema = {'type': 'object', 'properties': {'ranking': {'type': 'array', 'items': {'type': 'integer'}}},
              'required': ['ranking']}
    max_tokens = args.max_tokens if not args.thinking else max(args.max_tokens, 2048)
    params = SamplingParams(temperature=0, max_tokens=max_tokens,
                            structured_outputs=None if args.thinking else StructuredOutputsParams(json=schema))
    os.makedirs(args.output_dir, exist_ok=True)

    for ds, m, qtype, in_path in jobs:
        rows = [json.loads(l) for l in open(in_path)]
        if args.limit:
            rows = rows[:args.limit]
        prompts = [build_prompt(r, args.context) for r in rows]
        # identical prompts (the 'query' context has one per query, not per answer) are asked once
        unique = list(dict.fromkeys(prompts))
        messages = [[{'role': 'system', 'content': system_prompt(args.context)}, {'role': 'user', 'content': p}]
                    for p in unique]
        answers = dict(zip(unique, llm.chat(messages, params, chat_template_kwargs={'enable_thinking': args.thinking})))
        outs = [answers[p] for p in prompts]

        suffix = '' if args.context == 'around' else f'_{args.context}'
        out_path = os.path.join(args.output_dir, f'llm_{ds}_{m}_{qtype}{suffix}.csv')   # m is 'all' for shared runs
        invalid = 0
        with open(out_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['dataset', 'model', 'type', 'query', 'target', 'rank_full', 'context', 'llm_order', 'a_star', 'raw'])
            for r, o in zip(rows, outs):
                text = o.outputs[0].text
                if args.thinking:  # keep only what comes after the reasoning block
                    text = text.split('</think>')[-1]
                order = parse_ranking(text, len(r['atoms']))
                if order is None:
                    invalid += 1
                w.writerow([r['dataset'], m, r['type'], r['query'], r['target'], r['rank_full'], args.context,
                            '>'.join(map(str, order)) if order else '', order[0] if order else -1, text.strip()])
        for p, o in list(zip(prompts, outs))[:args.show]:
            print('-' * 80 + '\n' + p + '\n--> ' + o.outputs[0].text.strip())
        print(f'{ds} {m} {qtype}: {len(rows)} rows ({len(unique)} prompts), {invalid} invalid answers -> {out_path}')


if __name__ == '__main__':
    main()
