"""
Stage 1 of the LLM baseline: run the CQA model once per query and collect, for every
(query, hard answer) pair, what the LLM will see:

    the query atoms (readable), the rank of the target answer under the filtered
    setting, the top-k ranked entities, and k entities ranked just above and just
    below the target.

Writes one JSON line per (query, target) to
    llm_baseline/prompts/prompts_{FB|NELL}_{model}_{type}.jsonl

Query and target indices are the same as in final_evaluations/*.csv (same loader,
same order), so the LLM's choice can later be joined with the stored
rank_necc_atom*/rank_suff_atom* columns without re-running the model.

Run from the repository root with the xcqa environment:
    python llm_baseline/prepare_prompts.py --dataset FB --model_name betae --query_type 2i ip
    python llm_baseline/prepare_prompts.py --dataset all --model_name all --query_type all
"""
import argparse
import json
import os
import re
import sys

import torch
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'models/CQD')
from utils import setup_dataset_and_graphs, load_all_queries, get_query_types  # noqa: E402
from models.KGReasoning.predict import KGR  # noqa: E402
from models.CQD.predict import CQD  # noqa: E402


# ----------------------------------------------------------------------------- names
def entity_name(dataset, entity_id: int) -> str:
    title = dataset.get_title_by_id(entity_id)
    name = dataset.get_node_by_id(entity_id)
    if title and title != name:
        return title
    # NELL: concept_sportsteam_arizona_diamond_backs -> arizona diamond backs (sportsteam)
    m = re.fullmatch(r'concept_([a-z0-9]+)_(.+)', name or '')
    if m:
        return f"{m.group(2).replace('_', ' ')} ({m.group(1)})"
    return name or f'entity {entity_id}'


def relation_name(dataset, relation_id: int) -> str:
    rel = dataset.get_relation_by_id(relation_id) or f'relation {relation_id}'
    # FB15k-237+H: '+/a/b/c' forward, '-/a/b/c' inverse
    if rel.startswith('+/'):
        return rel[1:]
    if rel.startswith('-/'):
        return f'inverse of {rel[1:]}'
    # NELL: concept:teamplaysagainstteam[_reverse]
    rel = rel.replace('concept:', '')
    if rel.endswith('_reverse'):
        return f'inverse of {rel[:-len("_reverse")]}'
    return rel


def atom_text(dataset, atom: dict) -> str:
    head = atom['head'] if isinstance(atom['head'], str) else entity_name(dataset, atom['head'])
    tail = atom['tail'] if isinstance(atom['tail'], str) else entity_name(dataset, atom['tail'])
    return f"{relation_name(dataset, atom['relation'])}({head}, {tail})"


QUERY_LOGIC = {
    '2p': 'chain of two projections', '3p': 'chain of three projections',
    '2i': 'intersection of two branches', '3i': 'intersection of three branches',
    '2u': 'union of two branches',
    'ip': 'intersection of two branches followed by a projection',
    'pi': 'chain of two projections intersected with a third branch',
    'up': 'union of two branches followed by a projection',
}


# ----------------------------------------------------------------------------- main
def load_model(model_name: str, dataset_name: str):
    if model_name == 'cqd':
        if dataset_name == 'FB':
            return CQD(model_path='models/CQD/models/FB15k-237-model-rank-1000-epoch-100-1602508358.pt',
                       data_dir='models/CQD/data/FB15k-237', k=5, t_norm='prod', t_conorm='prod', normalize=False)
        return CQD(model_path='models/CQD/models/NELL-model-rank-1000-epoch-100-1602499096.pt',
                   data_dir='models/CQD/data/NELL', k=5, t_norm='prod', t_conorm='prod', normalize=False)
    return KGR(method=model_name, dataset=dataset_name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='FB', choices=['FB', 'NELL', 'all'])
    ap.add_argument('--model_name', default='betae', choices=['query2box', 'gqe', 'betae', 'cqd', 'cqdfixed', 'all'],
                    help='"all" runs every model (cqdfixed only on ip and up)')
    ap.add_argument('--query_type', nargs='+', default=['2i'], help='query types or "all"')
    ap.add_argument('--top_k', type=int, default=10, help='how many top-ranked entities to store')
    ap.add_argument('--neighbors', type=int, default=10, help='how many entities above/below the target to store')
    ap.add_argument('--limit', type=int, default=None, help='only the first N queries per type (for testing)')
    ap.add_argument('--output_dir', default='llm_baseline/prompts')
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    datasets = ['FB', 'NELL'] if args.dataset == 'all' else [args.dataset]
    models = ['betae', 'query2box', 'gqe', 'cqd', 'cqdfixed'] if args.model_name == 'all' else [args.model_name]
    for ds in datasets:
        for m in models:
            run(ds, m, args)


def run(dataset_name: str, model_name: str, args):
    data_dir = 'data/FB15k-237+H' if dataset_name == 'FB' else 'data/NELL995+H'
    dataset, *_ = setup_dataset_and_graphs(data_dir, logging=False, add_reverse=False)
    query_dataset, query_dataset_hard = load_all_queries(dataset, data_dir, 'test', version=2)

    query_types = args.query_type
    if query_types == ['all']:
        query_types = [t for t in get_query_types(version=2) if t not in ('4p', '4i')]
        if model_name == 'cqdfixed':  # only differs from cqd on ip and up
            query_types = [t for t in query_types if t in ('ip', 'up')]

    model = load_model(model_name, dataset_name)

    for qtype in query_types:
        queries_hard = query_dataset_hard.get_queries(qtype)
        queries_complete = query_dataset.get_queries(qtype)
        if args.limit:
            queries_hard = queries_hard[:args.limit]
        out_path = os.path.join(args.output_dir, f'prompts_{dataset_name}_{model_name}_{qtype}.jsonl')
        n_rows = 0
        with open(out_path, 'w') as out:
            for query_idx, query in enumerate(tqdm(queries_hard, desc=f'{dataset_name} {model_name} {qtype}')):
                ids = model.predict(query)['ids'].cpu()
                all_answers = set(queries_complete[query_idx].get_answer())
                atoms = [atom_text(dataset, query.get_atom(i)) for i in range(query.get_num_atoms())]
                for target in query.get_answer():
                    filtered = torch.tensor(list(all_answers - {target}))
                    ranked = ids[~torch.isin(ids, filtered)]
                    pos = (ranked == target).nonzero(as_tuple=True)[0].item()  # 0-based
                    names = lambda t: [entity_name(dataset, int(e)) for e in t]  # noqa: E731
                    row = {
                        'dataset': dataset_name, 'model': model_name, 'type': qtype,
                        'query': query_idx, 'target': int(target),
                        'logic': QUERY_LOGIC[qtype], 'atoms': atoms,
                        'target_name': entity_name(dataset, int(target)),
                        'rank_full': pos + 1, 'num_entities': int(ranked.numel()),
                        'top': names(ranked[:args.top_k]),
                        'above': names(ranked[max(0, pos - args.neighbors):pos]),
                        'below': names(ranked[pos + 1:pos + 1 + args.neighbors]),
                    }
                    out.write(json.dumps(row) + '\n')
                    n_rows += 1
        print(f'wrote {n_rows} rows to {out_path}')


if __name__ == '__main__':
    main()
