"""
CQD's beam steps for 2i1p (ip) and 2u1p (up) queries, written out with CQD's own methods, and
corrected versions of the same steps.

Everything below calls the methods of the kbc ComplEx model that `query_answering_BF` calls:
    model.get_full_embeddigns   embeddings of a (head, relation, tail) part, as preload_env does
    model.get_best_candidates   scores all entities for (lhs, rel) and keeps the top-k
    model.forward_emb           the scorer inside get_best_candidates (all entities as tail)
    model.score_fixed           score of a fixed (lhs, rel, rhs) triple per row
    model.t_norm / model.t_conorm
and torch.topk / torch.sigmoid exactly where the code applies them. `get_best_candidates` returns
candidate *embeddings*; the entity ids are recovered with the same torch.topk on the same scores,
so that the traces can print entity names.

Original steps (verified identical to CQD.predict in the notebook):
    ip: each branch keeps its own top-k; the scores are combined position-wise (different
        entities); the projection starts from the LAST branch's candidates only.
    up: the first branch keeps its top-k; the second branch is scored on those candidates and
        merged, but the merged scores are then overwritten from the cache by the first branch's
        scores when the hop starts (candidate_cache["rhs_1"] still holds the branch-0 values),
        so the second branch has no effect at all.
Fixed steps: score all entities under both branches, combine with the same t-norm / t-conorm,
keep the top-k of the combined score as the intermediate candidates, project from them.
"""
import torch


class BeamSteps:
    def __init__(self, cqd, k: int):
        self.cqd, self.model, self.k = cqd, cqd.kbc.model, k
        self.dev = self.model.embeddings[0].weight.device
        self.N = self.model.embeddings[0].weight.shape[0]
        self.t_norm, self.t_conorm = cqd.t_norm, cqd.t_conorm      # 'prod' in the paper and in CQD's README example

    # ---- CQD's building blocks ----------------------------------------------------------
    def part(self, head, rel):
        """(lhs, rel, rhs) embeddings of one chain part [head, rel, -1], as preload_env builds them."""
        lhs, rel_emb, _ = self.model.get_full_embeddigns(torch.tensor([[int(head), int(rel), -1]], device=self.dev))
        return lhs, rel_emb

    def all_scores(self, lhs, rel):
        """model.forward_emb: score of every entity as the tail of (lhs, rel); rows = len(lhs)."""
        with torch.no_grad():
            return self.model.forward_emb(lhs, rel)

    def best_candidates(self, lhs, rel):
        """model.get_best_candidates(last_step=False): top-k scores and candidate embeddings; the ids
        come from the same torch.topk on the same scores."""
        with torch.no_grad():
            z, emb = self.model.get_best_candidates(rel, lhs, None, self.k, False)
            _, idx = torch.topk(self.all_scores(lhs, rel), self.k, dim=1)
        return z[0], emb[0], idx[0]                                   # one query: drop the batch dimension

    def project(self, cand_emb, rel):
        """the hop's last step: get_best_candidates(last_step=True) scores all entities from every candidate."""
        with torch.no_grad():
            return self.all_scores(cand_emb, rel.expand(len(cand_emb), -1))     # (k, N)

    # ---- 2i1p ----------------------------------------------------------------------------
    def trace_ip(self, a1, r1, a2, r2, r3):
        """What query_answering_BF computes for ["intersect_0_1", "hop_1_2"], with every intermediate."""
        lhs1, rel1 = self.part(a1, r1); lhs2, rel2 = self.part(a2, r2); _, rel3 = self.part(0, r3)
        z1, emb1, c1 = self.best_candidates(lhs1, rel1)               # branch 0: own top-k
        z2, emb2, c2 = self.best_candidates(lhs2, rel2)               # branch 1: own top-k (k identical rows in the code)
        pair = self.model.t_norm(z2.unsqueeze(0), z1.unsqueeze(1), self.t_norm)    # batch_scores[i*k+j] = t_norm(z2[j], z1[i])
        proj = self.project(emb2, rel3)                               # hop from the LAST branch's candidates only
        final = self.model.t_norm(proj.unsqueeze(0), pair.unsqueeze(-1), self.t_norm).reshape(-1, self.N).max(0).values
        return final, dict(z1=z1, c1=c1, z2=z2, c2=c2, pair=pair, proj=proj)

    def original_ip(self, a1, r1, a2, r2, r3):
        return self.trace_ip(a1, r1, a2, r2, r3)[0]

    def fixed_ip(self, a1, r1, a2, r2, r3):
        """A real intersection: both atoms scored on the same entities, t-norm, top-k, projection."""
        lhs1, rel1 = self.part(a1, r1); lhs2, rel2 = self.part(a2, r2); _, rel3 = self.part(0, r3)
        inter = self.model.t_norm(self.all_scores(lhs1, rel1), self.all_scores(lhs2, rel2), self.t_norm)[0]
        zi, ci = torch.topk(inter, self.k)
        proj = self.project(self.model.embeddings[0](ci), rel3)
        return self.model.t_norm(proj, zi.unsqueeze(1), self.t_norm).max(0).values, dict(zi=zi, ci=ci, inter=inter)

    # ---- 2u1p ----------------------------------------------------------------------------
    def trace_up(self, a1, r1, a2, r2, r3):
        """What query_answering_BF computes for a disjunction followed by a hop (TYPE4_3_disj)."""
        lhs1, rel1 = self.part(a1, r1); lhs2, rel2 = self.part(a2, r2); _, rel3 = self.part(0, r3)
        z1, emb1, c1 = self.best_candidates(lhs1, rel1)               # branch 0: top-k; sigmoid because 'disj'
        s1 = torch.sigmoid(z1)
        with torch.no_grad():                                         # branch 1: scored on branch 0's candidates (score_fixed)
            s2 = torch.sigmoid(self.model.score_fixed(rel2.expand(self.k, -1), lhs2.expand(self.k, -1), emb1, self.k))
        merged = self.model.t_conorm(s2, s1, self.t_conorm)           # t-conorm merge ... which the hop never reads:
        # the hop reloads candidate_cache["rhs_1"], written at branch 0 before the merge, so batch_scores = s1 again
        proj = torch.sigmoid(self.project(emb1, rel3))                # hop from branch 0's candidates, sigmoid ('disj')
        final = self.model.t_norm(proj, s1.unsqueeze(1), self.t_norm).max(0).values     # objective switched to t_norm for the hop
        return final, dict(z1=z1, c1=c1, s1=s1, s2=s2, merged=merged, proj=proj)

    def original_up(self, a1, r1, a2, r2, r3):
        return self.trace_up(a1, r1, a2, r2, r3)[0]

    def fixed_up(self, a1, r1, a2, r2, r3):
        """A real union: both branches scored on all entities, sigmoid, t-conorm, top-k, projection."""
        lhs1, rel1 = self.part(a1, r1); lhs2, rel2 = self.part(a2, r2); _, rel3 = self.part(0, r3)
        union = self.model.t_conorm(torch.sigmoid(self.all_scores(lhs1, rel1)), torch.sigmoid(self.all_scores(lhs2, rel2)), self.t_conorm)[0]
        zu, cu = torch.topk(union, self.k)
        proj = torch.sigmoid(self.project(self.model.embeddings[0](cu), rel3))
        return self.model.t_norm(proj, zu.unsqueeze(1), self.t_norm).max(0).values, dict(zu=zu, cu=cu, union=union)

    # ---- the four steps behind one interface --------------------------------------------
    def scores(self, qtype, atoms, step):
        a = atoms
        args = (a[0]["head"], a[0]["relation"], a[1]["head"], a[1]["relation"], a[2]["relation"])
        fn = {("ip", "original"): self.original_ip, ("ip", "fixed"): lambda *x: self.fixed_ip(*x)[0],
              ("up", "original"): self.original_up, ("up", "fixed"): lambda *x: self.fixed_up(*x)[0]}[(qtype, step)]
        return fn(*args)


class BeamModel:
    """A .predict(query) for shapley.Shapley that answers ip / up with one of the steps and
    everything else with CQD itself."""

    def __init__(self, cqd, k, step):
        self.cqd, self.beam, self.step = cqd, BeamSteps(cqd, k), step

    def predict(self, query):
        if query.query_type not in ("ip", "up"):
            return self.cqd.predict(query)
        s = self.beam.scores(query.query_type, query.get_atoms(), self.step)
        order = torch.sort(s, descending=True)
        return {"scores": order.values, "ids": order.indices}


def filtered_rank(scores, target, others):
    s = scores.clone()
    if others:
        s[list(others)] = -float("inf")
    return int((s > s[int(target)]).sum().item()) + 1


def as_dense(pred, N, dev):
    s = torch.full((N,), -float("inf"), device=dev); s[pred["ids"]] = pred["scores"]; return s
