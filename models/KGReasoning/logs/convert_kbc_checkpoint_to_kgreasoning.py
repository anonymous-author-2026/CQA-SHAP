"""Re-wrap a uclnlp/cqd (kbc) ComplEx checkpoint as a KGReasoning / is-cqa-complex CQD checkpoint.

The weights are copied unchanged: both models are nn.ModuleList([Embedding(n_ent, 2*rank), Embedding(n_rel, 2*rank)])
and the kbc data and the BetaE data use the same entity and relation id order (checked for FB15k-237 and NELL995).
Only the container format differs (is-cqa-complex loads checkpoint['model_state_dict'] from <dir>/checkpoint).

    python convert_kbc_checkpoint_to_kgreasoning.py <kbc .pt> <output dir>
"""
import os, sys, torch
src, out = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu")                      # torch < 2.6: full unpickling (the kbc checkpoint stores an N3 object)
sd = {k: v for k, v in ck["model_state_dict"].items() if k.startswith("embeddings.")}
assert set(sd) == {"embeddings.0.weight", "embeddings.1.weight"}, set(sd)
os.makedirs(out, exist_ok=True)
torch.save({"step": 0, "current_learning_rate": 0.0, "warm_up_steps": 0, "model_state_dict": sd, "optimizer_state_dict": {}}, os.path.join(out, "checkpoint"))
print(src, "->", os.path.join(out, "checkpoint"), {k: tuple(v.shape) for k, v in sd.items()})
