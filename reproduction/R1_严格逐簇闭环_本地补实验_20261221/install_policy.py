"""Same transactional install policy for the two experimental controllers."""
from p1_common import R, part, assert_partition
from fairness import components


def complete(frame, nodes):
    occupied = {v for g, h in frame for v in g}
    assert occupied <= set(nodes)
    return part([*frame, *[((v,), v) for v in nodes if v not in occupied]])


class Gate:
    def __init__(self, n, mode):
        self.events = []
        self.n = n
        self.mode = mode

    @staticmethod
    def incumbent(check, g, h):
        if check.head_ok(g, h):
            return h
        best = check.best_head(g) if check.L <= len(g) <= check.U else None
        return best[1] if best else h

    @staticmethod
    def coverage(check, framed):
        return sum(len(g) for g, h in framed if check.head_ok(g, h))

    def resolve(self, check, t, kind, launch, raw_old, raw_new, task, free):
        old = part(raw_old)
        new = part(raw_new)
        assert all(len(g)==1 and g in dict(new) for g in free)
        assert_partition(old, self.n)
        assert_partition(new, self.n)
        assert sorted(v for g,h in old for v in g) == sorted(v for g,h in new for v in g)
        kept_heads = {g:self.incumbent(check,g,h) for g,h in old}
        scored_old = tuple(kept_heads.items())
        scored_new = []
        for g,h in new:
            if g in kept_heads:
                head = kept_heads[g]
            else:
                best = check.best_head(g) if check.L <= len(g) <= check.U else None
                head = best[1] if best else h
            scored_new.append((g,head))
        new_by_group = dict(scored_new)
        common = set(kept_heads) & set(new_by_group)
        left = tuple((g,h) for g,h in scored_old if g not in common)
        right = tuple((g,h) for g,h in scored_new if g not in common)
        output = [(g,kept_heads[g]) for g in sorted(common)]
        decisions = []
        for leader, (before, proposal) in components(left,right):
            s0, s1 = self.coverage(check,before), self.coverage(check,proposal)
            invalid=[(g,'size' if not check.L<=len(g)<=check.U else 'head')
                     for g,h in proposal if g not in free and not check.head_ok(g,h)]
            accept = s1 >= s0 and (self.mode=='net' or not invalid)
            output.extend(proposal if accept else before)
            decisions.append(dict(leader=leader, old=before, candidate=proposal,
                                  score_old=s0,score_new=s1,invalid=invalid,accepted=accept))
        accepted = sum(e['accepted'] for e in decisions)
        rejected = len(decisions)-accepted
        outcome = ('noop' if not decisions else 'rejected' if not accepted else
                   'partial' if rejected else 'installed')
        output = part(output)
        if self.mode!='net':
            assert all(g in kept_heads or g in free or check.head_ok(g,h) for g,h in output)
        assert self.coverage(check,output) >= self.coverage(check,scored_old)
        self.events.append(dict(t=t, kind=kind, launch=launch, task=task, old=raw_old,
            candidate=raw_new,free=sorted(g[0] for g in free), scored_old=scored_old, scored_new=scored_new,
            output=output, decisions=decisions, outcome=outcome))
        return output, outcome

