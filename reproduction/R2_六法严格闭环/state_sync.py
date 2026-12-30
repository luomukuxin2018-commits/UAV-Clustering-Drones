"""Synchronize the Q64 common-start maintenance states after a gate decision."""

from collections import deque
from copy import copy


_HEADS = ('CH', 'ISO-CH')
_VMASC_LISTS = ('state', 'parent', 'hop', 'member', 'next_se', 'born', 'empty_since', 'last_heard')


def _groups(algorithm):
    return {int(h): tuple(sorted(int(v) for v in members)) for members, h in algorithm.clusters()}


def _owners(groups):
    return {v: h for h, members in groups.items() for v in members}


def fork(method, algorithm):
    """Copy mutable maintenance fields while sharing read-only observations."""
    trial = copy(algorithm)
    trial.ev = copy(algorithm.ev)
    if method == 'O1s':
        trial.cl = {h: members.copy() for h, members in algorithm.cl.items()}
        trial.pending = algorithm.pending.copy()
    elif method == 'O2s':
        trial.cl = {cid: {**c, 'members': c['members'].copy()} for cid, c in algorithm.cl.items()}
        trial.off = algorithm.off.copy()
        trial.mmiss, trial.hmiss = algorithm.mmiss.copy(), algorithm.hmiss.copy()
    elif method == 'O3s':
        trial.st = {key: value.copy() for key, value in algorithm.st.items()}
    elif method == 'Vs':
        for name in _VMASC_LISTS:
            setattr(trial, name, getattr(algorithm, name)[:])
        trial.children = [children.copy() for children in algorithm.children]
        trial.try_connect = [attempts.copy() for attempts in algorithm.try_connect]
        trial.adjacent_since = algorithm.adjacent_since.copy()
    else:
        raise ValueError(method)
    # Synchronization replaces whole fields, so this view survives an incumbent
    # head change between launching and resolving the trial.
    trial._r2_origin = copy(algorithm)
    return trial


def _serial(value):
    if isinstance(value, dict):
        return {int(k): _serial(v) for k, v in sorted(value.items())}
    if isinstance(value, set):
        return [int(v) for v in sorted(value)]
    if isinstance(value, str) or value is None:
        return value
    return int(value)


def snapshot(method, algorithm):
    """Independent log view without the raw graph or H-hop observations."""
    if method == 'O1s':
        return {'cl': _serial(algorithm.cl), 'pending': _serial(algorithm.pending)}
    if method == 'O2s':
        clusters = {int(cid): {key: _serial(value) for key, value in cluster.items()}
                    for cid, cluster in algorithm.cl.items()}
        return {'cl': clusters, 'next_id': algorithm.next_id, 'off': _serial(algorithm.off),
                'mmiss': _serial(algorithm.mmiss), 'hmiss': _serial(algorithm.hmiss)}
    if method == 'O3s':
        return {key: _serial(value) for key, value in algorithm.st.items()}
    if method == 'Vs':
        result = {name: [_serial(value) for value in getattr(algorithm, name)] for name in _VMASC_LISTS}
        result['children'] = [_serial(children) for children in algorithm.children]
        result['try_connect'] = [_serial(attempts) for attempts in algorithm.try_connect]
        result['adjacent_since'] = [[int(a), int(b), int(t)] for (a, b), t in sorted(algorithm.adjacent_since.items())]
        result['observed_at'] = int(algorithm.ctx.t)
        return result
    raise ValueError(method)


def _simple(method, live, effective, n):
    owner = _owners(effective)
    off = set(range(n)) - owner.keys()
    if method == 'O1s':
        live.cl = {h: set(g) for h, g in effective.items()}
        live.pending = off
        live.ev = {**live.ev, 'heads': len(effective), 'pending': len(off)}
    else:
        live.st = {'ch': set(effective), 'cm': {v: h for v, h in owner.items() if v != h}, 'off': off}
        live.ev = {**live.ev, 'heads': len(effective), 'off': len(off)}


def _cwca_ids(live, trial, before, proposed, effective):
    old_ids = {c['head']: cid for cid, c in live.cl.items()}
    trial_ids = {c['head']: cid for cid, c in trial.cl.items()}
    old_heads = {g: h for h, g in before.items()}
    trial_heads = {g: h for h, g in proposed.items()}
    ids, used = {}, set()
    next_id = live.next_id
    for h, g in effective.items():
        if g in old_heads:
            cid = old_ids[old_heads[g]]
            ids[h] = cid
            used.add(cid)
    for h in effective:
        if h not in ids and h in old_ids and old_ids[h] not in used:
            cid = old_ids[h]
            ids[h] = cid
            used.add(cid)
    for h, g in effective.items():
        if h not in ids and g in trial_heads and trial_ids[trial_heads[g]] not in used:
            cid = trial_ids[trial_heads[g]]
            ids[h] = cid
            used.add(cid)
            next_id = max(next_id, cid + 1)
    for h in effective:
        if h not in ids:
            ids[h] = next_id
            next_id += 1
    return ids, next_id


def _cwca(live, trial, origin, before, proposed, effective, ctx, launch_ctx):
    # The unaltered native result also includes lifecycle advances where no
    # structural change survived even the native step (e.g. a transient ID).
    if launch_ctx is not None and live.cl is origin.cl and effective == proposed:
        live.cl, live.off, live.next_id = trial.cl, trial.off, trial.next_id
        live.mmiss, live.hmiss = trial.mmiss, trial.hmiss
        return

    ids, next_id = _cwca_ids(live, trial, before, proposed, effective)
    old_ids = {c['head']: cid for cid, c in live.cl.items()}
    trial_ids = {c['head']: cid for cid, c in trial.cl.items()}
    origin_ids = {c['head']: cid for cid, c in origin.cl.items()}
    old_owner = _owners(before)
    members, member_misses, backup_misses = {}, {}, {}
    for h, g in sorted(effective.items(), key=lambda item: ids[item[0]]):
        cid = ids[h]
        old = live.cl.get(cid)
        original = origin.cl.get(origin_ids.get(h))
        native_id = trial_ids.get(h)
        use_trial = launch_ctx is not None and proposed.get(h) == g
        new = {'head': h, 'members': set(g), 'backup': None}
        if use_trial:
            new['backup'] = trial.cl[native_id]['backup']
        elif old is not None and old['backup'] in new['members'] - {h}:
            new['backup'] = old['backup']
        else:
            live.elect_backup(ctx, new, live.ev)
        members[cid] = new

        for v in sorted(new['members'] - {h}):
            if use_trial:
                if v in trial.mmiss:
                    member_misses[v] = trial.mmiss[v]
            elif old_owner.get(v) == h:
                count = live.mmiss.get(v)
                if launch_ctx is not None and original is not None and v in original['members']:
                    count = 0 if launch_ctx.a[h, v] else (count or 0) + 1
                if count is not None:
                    member_misses[v] = count
            else:
                member_misses[v] = 0

        backup = new['backup']
        if backup is None:
            continue
        if use_trial:
            if native_id in trial.hmiss:
                backup_misses[cid] = trial.hmiss[native_id]
        elif old is not None and old['head'] == h and old['backup'] == backup:
            count = live.hmiss.get(cid)
            if launch_ctx is not None and original is not None and original['backup'] == backup:
                count = 0 if launch_ctx.a[h, backup] else (count or 0) + 1
            if count is not None:
                backup_misses[cid] = count

    live.cl, live.next_id = members, next_id
    live.off = set(range(ctx.n)) - _owners(effective).keys()
    live.mmiss, live.hmiss = member_misses, backup_misses


def _tree(head, group, neighbors, limit):
    parent, hop = {head: -1}, {head: 0}
    todo = deque([head])
    while todo:
        v = todo.popleft()
        if hop[v] == limit:
            continue
        for child in sorted(neighbors[v] & group - parent.keys()):
            parent[child] = v
            hop[child] = hop[v] + 1
            todo.append(child)
    return parent, hop


def _reroot(head, members, primary, secondary, ctx):
    """Reuse the old tree where that tree can carry the newly selected head."""
    group = set(members)
    inherited = {v: set() for v in members}
    for v in members:
        p = primary.parent[v]
        if p in group and ctx.a[v, p]:
            inherited[v].add(p)
            inherited[p].add(v)
    parent, hop = _tree(head, group, inherited, primary.H)
    if len(parent) == len(group):
        return parent, hop

    parent, hop = _tree(head, group, ctx.nbset, primary.H)
    assert len(parent) == len(group)
    for v in group - {head}:
        alternatives = {p for p in ctx.nbset[v] & group if hop[p] == hop[v] - 1}
        for p in (primary.parent[v], secondary.parent[v]):
            if p in alternatives:
                parent[v] = p
                break
    return parent, hop


def _vmasc_assign(live, trial, before, proposed, effective, ctx, accepted):
    n = ctx.n
    final_owner, trial_owner = _owners(effective), _owners(proposed)
    source = [live] * n
    state, parent, hop = ['SE'] * n, [-1] * n, [0] * n
    for h, members in effective.items():
        from_trial = proposed.get(h) == members
        if from_trial or before.get(h) == members:
            chosen = trial if from_trial else live
            for v in members:
                source[v], state[v], parent[v], hop[v] = chosen, chosen.state[v], chosen.parent[v], chosen.hop[v]
            continue
        primary, secondary = (trial, live) if members in accepted else (live, trial)
        parents, hops = _reroot(h, members, primary, secondary, ctx)
        for v in members:
            role = _HEADS if v == h else ('CM',)
            chosen = primary if primary.state[v] in role or secondary.state[v] not in role else secondary
            source[v] = chosen
            state[v] = chosen.state[v] if chosen.state[v] in role else role[0]
            parent[v], hop[v] = parents[v], hops[v]

    unassigned = set(range(n)) - final_owner.keys()
    for v in unassigned:
        chosen = trial if v not in trial_owner else live
        source[v], state[v], hop[v] = chosen, chosen.state[v], chosen.hop[v]
    for v in unassigned:
        p = source[v].parent[v]
        if p in unassigned and source[p] is source[v] and state[p] == 'CM':
            parent[v] = p
    return source, state, parent, hop


def _vmasc_adjacency(live, trial, origin, state, launch_ctx):
    if launch_ctx is None:
        return {pair: since for pair, since in live.adjacent_since.items()
                if all(state[v] in _HEADS for v in pair)}
    survived = {v for v, role in enumerate(state) if role in _HEADS and live.state[v] in _HEADS}
    adjacent = {}
    for a in survived:
        for b in launch_ctx.nbset[a] & survived:
            if a >= b or origin.state[a] not in _HEADS or origin.state[b] not in _HEADS:
                continue
            pair = (a, b)
            adjacent[pair] = live.adjacent_since.get(pair, launch_ctx.t)
    for pair, since in trial.adjacent_since.items():
        if all(state[v] in _HEADS and trial.state[v] in _HEADS for v in pair):
            adjacent.setdefault(pair, since)
    return adjacent


def _vmasc(live, trial, origin, before, proposed, effective, ctx, launch_ctx, accepted):
    if launch_ctx is not None and live.state is origin.state and effective == proposed:
        for field in (*_VMASC_LISTS, 'children', 'try_connect', 'adjacent_since', 'ctx', 'metric', 'vib', 'previous_vib'):
            setattr(live, field, getattr(trial, field))
        return

    source, state, parent, hop = _vmasc_assign(live, trial, before, proposed, effective, ctx, accepted)
    children = [set() for _ in range(ctx.n)]
    for v, p in enumerate(parent):
        if p >= 0:
            children[p].add(v)
    born, empty_since, last_heard = [], [], []
    for v, chosen in enumerate(source):
        new_head = state[v] in _HEADS and chosen.state[v] not in _HEADS
        born.append(ctx.t if new_head else chosen.born[v])
        emptied = chosen.children[v] and not children[v]
        empty_since.append(ctx.t if new_head or emptied else chosen.empty_since[v])
        p = parent[v]
        if p == chosen.parent[v]:
            heard = chosen.last_heard[v]
            if chosen is live and p >= 0 and launch_ctx is not None and origin.parent[v] == p and launch_ctx.a[v, p]:
                heard = max(heard, launch_ctx.t)
        elif p >= 0 and p == live.parent[v]:
            heard = live.last_heard[v]
        elif p >= 0:
            heard = ctx.t
        else:
            heard = chosen.last_heard[v]
        last_heard.append(heard)

    live.next_se = [chosen.next_se[v] for v, chosen in enumerate(source)]
    live.try_connect = [chosen.try_connect[v].copy() for v, chosen in enumerate(source)]
    live.adjacent_since = _vmasc_adjacency(live, trial, origin, state, launch_ctx)
    live.state, live.parent, live.hop, live.children = state, parent, hop, children
    live.member = list(map(len, children))
    live.born, live.empty_since, live.last_heard = born, empty_since, last_heard
    if launch_ctx is not None:
        live.ctx, live.metric, live.vib, live.previous_vib = trial.ctx, trial.metric, trial.vib, trial.previous_vib


def synchronize(method, live, candidate, before, effective, ctx, *, launch_ctx, accepted=None):
    """Apply the effective real clusters to the native state. Missing nodes are unassigned."""
    trial = candidate if candidate is not None else live
    origin = getattr(trial, '_r2_origin', live)
    proposed = _groups(trial) if candidate is not None else before
    live.ev = copy(trial.ev)
    if method in ('O1s', 'O3s'):
        _simple(method, live, effective, ctx.n)
    elif method == 'O2s':
        _cwca(live, trial, origin, before, proposed, effective, ctx, launch_ctx)
        live.ev.update(heads=len(live.cl), off=len(live.off))
    elif method == 'Vs':
        _vmasc(live, trial, origin, before, proposed, effective, ctx, launch_ctx, accepted or set())
    else:
        raise ValueError(method)
    return effective


def rehead(method, live, before, effective, ctx):
    """Apply a gate-selected incumbent head without sampling another Hello or VIB."""
    synchronize(method, live, None, before, effective, ctx, launch_ctx=None)
