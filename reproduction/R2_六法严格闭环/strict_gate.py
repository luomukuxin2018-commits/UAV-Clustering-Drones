"""Release-time deployment with explicit real and unassigned roles."""
from time import perf_counter

from install_policy import Gate, assert_partition, complete, components, part


def keyed(frame):
    return {h: tuple(g) for g, h in frame}


class StrictGate(Gate):
    def __init__(self, n):
        super().__init__(n, 'strict')
        self.wall_s = 0.0

    def resolve_real(self, check, t, kind, launch, old, new, task, nodes, graph_sha256):
        start = perf_counter()
        old, new = part(old), part(new)
        assert_partition(old, self.n)
        assert_partition(new, self.n)
        old_real, new_real = set(dict(old)), set(dict(new))
        old_full, new_full = complete(old, nodes), complete(new, nodes)
        before_heads = {g: self.incumbent(check, g, h) if g in old_real else h
                        for g, h in old_full}
        proposal_heads = {}
        for g, h in new_full:
            if g in old_real and g in new_real:
                h = before_heads[g]
            elif g in new_real and check.L <= len(g) <= check.U:
                best = check.best_head(g)
                if best is not None:
                    h = best[1]
            proposal_heads[g] = h

        # Equal member sets are fixed only when their roles are equal too.
        common = {g for g in before_heads.keys() & proposal_heads.keys()
                  if (g in old_real) == (g in new_real)}
        left = tuple((g, h) for g, h in before_heads.items() if g not in common)
        right = tuple((g, h) for g, h in proposal_heads.items() if g not in common)
        output = [(g, before_heads[g]) for g in sorted(common & old_real)]
        accepted_real = set(common & new_real)
        decisions = []
        for leader, (previous, proposed) in components(left, right):
            before = tuple((g, h) for g, h in previous if g in old_real)
            candidate = tuple((g, h) for g, h in proposed if g in new_real)
            score_old = self.coverage(check, before)
            score_new = self.coverage(check, candidate)
            invalid = [(g, 'size' if not check.L <= len(g) <= check.U else 'head')
                       for g, h in candidate if not check.head_ok(g, h)]
            accept = score_new >= score_old and not invalid
            output.extend(candidate if accept else before)
            if accept:
                accepted_real.update(g for g, _ in candidate)
            decisions.append(dict(leader=leader, old=before, candidate=candidate,
                                  old_unassigned=[g[0] for g, _ in previous if g not in old_real],
                                  candidate_unassigned=[g[0] for g, _ in proposed if g not in new_real],
                                  score_old=score_old, score_new=score_new, invalid=invalid,
                                  accepted=accept, coverage_decrease=score_new < score_old))

        output = part(output)
        assert_partition(output, self.n)
        assert all(g in old_real or check.head_ok(g, h) for g, h in output)
        accepted = sum(e['accepted'] for e in decisions)
        if not decisions:
            outcome = 'noop'
        elif accepted == len(decisions):
            outcome = 'installed'
        else:
            outcome = 'partial' if accepted else 'rejected'
        event = dict(t=t, kind=kind, launch=launch, task=task, graph_sha256=graph_sha256,
                     old=old, candidate=new, old_unassigned=[g[0] for g, _ in old_full if g not in old_real],
                     candidate_unassigned=[g[0] for g, _ in new_full if g not in new_real],
                     scored_old=part((g, before_heads[g]) for g in old_real),
                     scored_new=part((g, proposal_heads[g]) for g in new_real),
                     output=output, decisions=decisions, outcome=outcome)
        self.events.append(event)
        event['gate_wall_s'] = perf_counter() - start
        self.wall_s += event['gate_wall_s']
        return output, outcome, accepted_real
