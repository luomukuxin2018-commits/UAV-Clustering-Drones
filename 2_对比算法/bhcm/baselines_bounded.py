"""Native SMC and DSWCA implementations (Q4 规模跳数基线, 2026-10-23).

依据：
- SMC：Wang, Medidi, "A Distributed Size-bounded Multi-hop Clustering for Mobile Ad Hoc Networks", IEEE GLOBECOM 2006,
  doi:10.1109/glocom.2006.622。
- DSWCA：Wang, Liu, Jian, Shi, Gu, Shi, "A Dynamic Scale UAV Weighted Clustering Algorithm", IEEE ICUS 2021,
  doi:10.1109/ICUS52573.2021.9641153。

本模块只实现原文算法；不使用候选池、不做可行性验证（合法性只由 vendor/validation.validate_partition 事后判定）。
原文未给出的细节在 Q4_规模跳数基线/deviations.md 逐项登记；本文件头只列公式与取值。

================================================================ SMC（Wang 与 Medidi 2006，§III）
节点权重  Weight(x)：原文"可表示能力、度、速度等"，仿真中每个节点随机赋值。本实现 weight_mode='random' 为 U[0,1)（实例种子），
          'degree' 为 (deg(x) + (n - x)/(n + 1)) / (maxdeg + 1)（度，编号小者略大，保证全序）。
相对权重  RelativeWeight(y, x) 表示簇头 y 对节点 x 的吸引力，"随 x 到 y 的跳数线性递减"（原文未给斜率）。
          本实现 RW(y, x) = Weight(y) − β · h(y, x)，h 为 x 经 y 的簇成员到 y 的跳数。CLUSTER 消息只由同簇成员转发（§III-B），
          因此 h(y, x) = 1 + min_{m ∈ C_y, m ~ x} d_{C_y}(y, m)，x ∉ C_y；x ∈ C_y 时 h = d_{C_y}(y, x)。
          本文的跳数约束 H 映射为 CLUSTER 转发的生存期：离簇头 ≥ H 跳的成员不再转发，于是 x 只听到 h ≤ H 的簇头（原文无跳数参数）。
          斜率 β 与阈值 θ、φ、权重模式在开发集 S-NEW 上按"原生合法交付最多、违例簇占比最低"校准（对基线最有利），取值登记在 config。
三种操作（§III-A，簇规模 size 含簇头，上界 U）：
  Join       单节点簇头 x：RW(y, x) > Weight(x) 且 size(y) < U → 加入 y；
  GroupJoin  簇规模 > 1 的簇头 x：RW(y, x) > Weight(x) + θ 且 size(x) + size(y) ≤ U → 整簇并入 y；
  Switch     成员 x（簇头 z）：RW(y, x) > RW(z, x) + φ 且 size(y) < U → 转投 y。
          阈值 θ、φ 原文只说"越小越敏感"；默认 θ = φ = 0.1、β = 1/(H + 1)（权重范围 [0,1]），正式值由校准决定。
同步轮次  每轮：簇头广播 CLUSTER（地址、权重、规模）；收不到自己簇头 CLUSTER（簇内不可达）的成员退回为单节点簇头；
          每个节点至多发出一个请求，按 RW 最大者选目标（RW 相同取编号小者）；本轮自己发出请求的簇头不接受别人的请求；
          请求按簇头请求（Join/GroupJoin）先、成员 Switch 后、同类按请求者编号升序处理，逐个检查规模上限。
          无任何变化的一轮即收敛（原文：10 s 无变化），最多 max_rounds 轮。初始状态：所有节点各自为簇头。

================================================================ DSWCA（Wang 等 2021，§II–III）
四个指标（§II-A）：
  自适应度差   ε_i = |C_i − c̄|，C_i 为度，c̄ 为平均度（式 (1)–(4)），越小越好；
  平均距离     D_i = Σ_{j∈N_i} d_ij / |N_i|（式 (5)），越小越好；无邻居时取全网最大值；
  剩余能量     E_rest（式 (6)(7)），越大越好；本文平台无能量模型，取常数 1；
  速度相似     S²_i = Σ_{j∈N_i} |v_i − v_j|² / |N_i|（式 (8)–(11) 的向量形式），越小越好；静态为 0。
归一化与权重（§II-A-5）：指标按方向做极差归一化到 [0,1]（效益型 (x−min)/(max−min)，成本型 (max−x)/(max−min)），
          权重由熵权法（"objective assignment method"）求得：p_ij = x_ij/Σ_i x_ij，e_j = −Σ p ln p / ln n，w_j ∝ 1 − e_j；
          常数列的 e_j = 1、权重 0。综合权重 W_i = Σ_j w_j x_ij（式 (12)），W 最大者当簇头。
动态规模（§II-B，Algorithm 1）：成员数窗口 [c − Δ, c + Δ]，M_i 为 i 的未分簇邻居数：
  c − Δ ≤ M_i ≤ c + Δ → i 为簇头，吸纳全部 M_i 个邻居（动态规模）；
  M_i > c + Δ        → i 为簇头，吸纳 c 个（最近的 c 个邻居）；
  M_i < c − Δ        → i 不当簇头，加入邻居中成员数 < c + Δ 的簇头（综合权重最大者），没有则暂缓，全部处理完后再试一次，仍无则为孤立节点。
          每轮取未分簇节点中 W 最大者（式 (13) 的 m_best = n/c 不参与决策），直到所有节点为簇头或成员。
          与本文约束的对应：窗口 [c − Δ, c + Δ] = [L − 1, U − 1]（成员数不含簇头，使 |C| ∈ [L, U]），c = (L + U)/2 − 1，取 c 个时用 ⌊c + 0.5⌋。
维护（§III，本模块暂只实现静态构造；动态规则见 dswca_maintain 的说明）：能量低于阈值 H=0.6 换头（无能量模型时不触发）；
          两簇头相邻时合并，权重低者成为成员，其余成员重新分簇；离开簇头一跳范围的成员变为未定节点。
"""
import math
import numpy as np

SMC_THETA = 0.1          # GroupJoin threshold θ (paper: value not given)
SMC_PHI = 0.1            # member switch threshold φ (paper: value not given)
SMC_MAX_ROUNDS = 200
DSWCA_ENERGY_THRESHOLD = 0.6   # paper Fig. 3: H = 0.6 (unused without an energy model)


def neighbor_lists(a):
    a = np.asarray(a, bool)
    return [np.flatnonzero(a[v]).tolist() for v in range(len(a))]


# =============================================================================================== SMC
def smc_weights(adjacency, mode, seed):
    a = np.asarray(adjacency, bool)
    n = len(a)
    if mode == 'random':
        return np.random.default_rng(int(seed)).random(n)
    if mode == 'degree':
        deg = a.sum(1).astype(float)
        ids = (n - np.arange(n)) / (n + 1.)
        return (deg + ids) / (deg.max() + 1.)
    raise ValueError(mode)


def _bfs_inside(nb, members, root):
    """Hop distances from root inside the vertex set `members` (dict node -> hops); unreachable nodes absent."""
    dist = {root: 0}
    front = [root]
    while front:
        nxt = []
        for v in front:
            for w in nb[v]:
                if w in members and w not in dist:
                    dist[w] = dist[v] + 1
                    nxt.append(w)
        front = nxt
    return dist


def smc_round(nb, w, head_of, members, H, U, theta=SMC_THETA, phi=SMC_PHI, beta=None):
    """One synchronous message round of SMC on the current topology (in place). Returns an event dict.

    RW(y, x) = w[y] - beta * h; CLUSTER messages are heard only within H hops (forwarding TTL)."""
    n = len(nb)
    beta = 1. / (H + 1.) if beta is None else float(beta)
    ev = dict(detached=0, join=0, groupjoin=0, switch=0, refused=0)
    # (1) CLUSTER propagation inside clusters; members not reached detach and become singleton heads
    dist_in = {}
    for h in list(members):
        dist_in[h] = _bfs_inside(nb, members[h], h)
    for h in list(members):
        lost = [v for v in members[h] if v not in dist_in[h]]
        for v in lost:
            members[h].discard(v)
            members[v] = {v}
            head_of[v] = v
            dist_in[v] = {v: 0}
            ev['detached'] += 1
        if lost:
            dist_in[h] = _bfs_inside(nb, members[h], h)
    # (2) hop counts seen by outside nodes: h(y, x) = 1 + min over adjacent members m of d_{C_y}(y, m)
    hops = {}                                   # (x, y) -> hops for x outside C_y
    for y, dmap in dist_in.items():
        for m, d in dmap.items():
            if d + 1 > H:
                continue                                   # forwarding TTL: members H hops away do not forward
            for x in nb[m]:
                if head_of[x] != y:
                    key = (x, y)
                    if key not in hops or d + 1 < hops[key]:
                        hops[key] = d + 1

    def rw(y, h):
        return w[y] - beta * h

    size = {h: len(ms) for h, ms in members.items()}
    # (3) requests
    head_requests, member_requests = [], []
    for x in range(n):
        cands = [(rw(y, h), -y, y, h) for (xx, y), h in hops.items() if xx == x and h <= H]
        if not cands:
            continue
        if head_of[x] == x:
            own = w[x]
            if size[x] == 1:
                ok = [c for c in cands if c[0] > own and size[c[2]] < U]
                if ok:
                    r, _, y, h = max(ok)
                    head_requests.append(('join', x, y))
            else:
                ok = [c for c in cands if c[0] > own + theta and size[x] + size[c[2]] <= U]
                if ok:
                    r, _, y, h = max(ok)
                    head_requests.append(('groupjoin', x, y))
        else:
            z = head_of[x]
            own = rw(z, dist_in[z][x])
            ok = [c for c in cands if c[0] > own + phi and size[c[2]] < U]
            if ok:
                r, _, y, h = max(ok)
                member_requests.append(('switch', x, y))
    requesting_heads = {x for _, x, _ in head_requests}
    moved = set()
    # (4) resolution: head requests first, then member switches; requester ID order; sequential size checks
    for kind, x, y in sorted(head_requests, key=lambda t: t[1]):
        if y in requesting_heads or head_of[y] != y:
            ev['refused'] += 1
            continue
        if kind == 'join':
            if size[y] >= U:
                ev['refused'] += 1
                continue
            del members[x]
            members[y].add(x)
            head_of[x] = y
            size[y] += 1
            moved.add(x)
            ev['join'] += 1
        else:
            if size[x] + size[y] > U:
                ev['refused'] += 1
                continue
            group = members.pop(x)
            for v in group:
                head_of[v] = y
                moved.add(v)
            members[y].update(group)
            size[y] += len(group)
            ev['groupjoin'] += 1
    for kind, x, y in sorted(member_requests, key=lambda t: t[1]):
        if x in moved or y in requesting_heads or head_of[y] != y or head_of[x] == y:
            ev['refused'] += 1
            continue
        if size[y] >= U:
            ev['refused'] += 1
            continue
        z = head_of[x]
        members[z].discard(x)
        members[y].add(x)
        head_of[x] = y
        size[y] += 1
        size[z] -= 1
        ev['switch'] += 1
    ev['changes'] = ev['detached'] + ev['join'] + ev['groupjoin'] + ev['switch']
    return ev


def smc_state_to_partition(members):
    return [dict(head=int(h), members=sorted(int(v) for v in ms)) for h, ms in sorted(members.items())]


def smc(adjacency, positions, params):
    """SMC (Wang & Medidi 2006) run from the all-singleton state until no round changes anything.

    params: U, H, seed; optional weight_mode ('random' default, 'degree'), theta, phi, max_rounds.
    Returns {'status','partition','meta','state'}; the partition is a raw output, never validated here.
    """
    a = np.asarray(adjacency, bool)
    n = len(a)
    nb = neighbor_lists(a)
    U, H = int(params['U']), int(params['H'])
    mode = params.get('weight_mode', 'random')
    w = smc_weights(a, mode, params.get('seed', 0))
    theta, phi = float(params.get('theta', SMC_THETA)), float(params.get('phi', SMC_PHI))
    beta = params.get('beta')
    beta = 1. / (H + 1.) if beta is None else float(beta)
    max_rounds = int(params.get('max_rounds', SMC_MAX_ROUNDS))
    head_of = list(range(n))
    members = {v: {v} for v in range(n)}
    rounds, converged, events = 0, False, []
    for rounds in range(1, max_rounds + 1):
        ev = smc_round(nb, w, head_of, members, H, U, theta, phi, beta)
        events.append(ev)
        if ev['changes'] == 0:
            converged = True
            break
    meta = dict(method='SMC', U=U, H=H, weight_mode=mode, theta=theta, phi=phi, beta=beta, rounds=rounds, converged=converged,
                n_clusters=len(members), events_total={k: sum(e[k] for e in events) for k in events[0]} if events else {},
                weights={int(i): float(w[i]) for i in range(n)})
    return dict(status='success', partition=smc_state_to_partition(members), meta=meta,
                state=dict(head_of=head_of, members=members, w=w))


# =============================================================================================== DSWCA
def dswca_indicators(adjacency, positions, velocities=None, energy=None):
    """Raw indicators (n x 4): adaptive degree difference, average neighbour distance, residual energy, speed similarity."""
    a = np.asarray(adjacency, bool)
    n = len(a)
    xy = np.asarray(positions, float)[:, :2]
    deg = a.sum(1).astype(float)
    eps = np.abs(deg - deg.mean())
    dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    D = np.zeros(n)
    for i in range(n):
        nbrs = np.flatnonzero(a[i])
        D[i] = dist[i, nbrs].mean() if len(nbrs) else np.nan
    D = np.where(np.isnan(D), dist.max() if n > 1 else 0., D)
    E = np.ones(n) if energy is None else np.asarray(energy, float)
    vel = np.zeros((n, 2)) if velocities is None else np.asarray(velocities, float)[:, :2]
    S2 = np.zeros(n)
    for i in range(n):
        nbrs = np.flatnonzero(a[i])
        if len(nbrs):
            S2[i] = (((vel[i] - vel[nbrs]) ** 2).sum(1)).mean()
    return dict(eps=eps, D=D, E=E, S2=S2, deg=deg)


DSWCA_DIRECTIONS = ('cost', 'cost', 'benefit', 'cost')   # eps, D, E_rest, S2


def _minmax(x, direction):
    x = np.asarray(x, float)
    lo, hi = x.min(), x.max()
    if hi - lo <= 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo) if direction == 'benefit' else (hi - x) / (hi - lo)


def entropy_weights(X):
    """Entropy weight method on a non-negative matrix X (n x m): w_j ∝ 1 − e_j, e_j = −Σ p ln p / ln n."""
    X = np.asarray(X, float)
    n, m = X.shape
    w = np.zeros(m)
    if n <= 1:
        return np.full(m, 1. / m)
    for j in range(m):
        s = X[:, j].sum()
        if s <= 0:
            continue                                   # constant/zero column: e_j = 1, weight 0
        p = X[:, j] / s
        p = p[p > 0]
        e = -(p * np.log(p)).sum() / math.log(n)
        d = 1. - e
        w[j] = d if d > 1e-12 else 0.                 # a uniform column has e = 1 up to rounding
    if w.sum() <= 0:
        return np.full(m, 1. / m)
    return w / w.sum()


def dswca_scores(ind):
    X = np.column_stack([_minmax(ind['eps'], 'cost'), _minmax(ind['D'], 'cost'), _minmax(ind['E'], 'benefit'), _minmax(ind['S2'], 'cost')])
    w = entropy_weights(X)
    return X @ w, w, X


def dswca_cluster(a, positions, score, m_lo, m_hi, c_take):
    """Algorithm 1 of the paper applied repeatedly until every node is a head, a member, or cannot be placed."""
    a = np.asarray(a, bool)
    n = len(a)
    nb = neighbor_lists(a)
    xy = np.asarray(positions, float)[:, :2]
    unassigned = set(range(n))
    head_of = {}
    members = {}
    deferred = set()
    log = dict(heads_window=0, heads_capped=0, joined=0, joined_late=0, off=0)

    def key(i):
        return (score[i], -i)

    def try_join(i):
        cands = [y for y in nb[i] if y in members and len(members[y]) - 1 < m_hi]
        if not cands:
            return False
        y = max(cands, key=key)
        members[y].add(i)
        head_of[i] = y
        unassigned.discard(i)
        return True

    while True:
        cand = [i for i in unassigned if i not in deferred]
        if not cand:
            break
        i = max(cand, key=key)
        M = [j for j in nb[i] if j in unassigned and j != i]
        if len(M) >= m_lo:
            if len(M) <= m_hi:
                take = M
                log['heads_window'] += 1
            else:
                take = sorted(M, key=lambda j: (float(np.hypot(*(xy[j] - xy[i]))), j))[:c_take]
                log['heads_capped'] += 1
            members[i] = {i, *take}
            head_of[i] = i
            for j in take:
                head_of[j] = i
            unassigned.difference_update(members[i])
            deferred.difference_update(members[i])
        elif try_join(i):
            log['joined'] += 1
        else:
            deferred.add(i)
    for i in sorted(deferred, key=key, reverse=True):
        if i in unassigned and try_join(i):
            log['joined_late'] += 1
    off = sorted(unassigned)
    log['off'] = len(off)
    partition = [dict(head=int(h), members=sorted(int(v) for v in ms), off_cluster=False) for h, ms in sorted(members.items())]
    partition += [dict(head=int(v), members=[int(v)], off_cluster=True) for v in off]
    return partition, log, head_of


def dswca(adjacency, positions, velocities, params):
    """DSWCA (Wang et al. 2021) initialization stage on one snapshot.

    params: L, U (window [L-1, U-1] on member counts, c = (L+U)/2 - 1); optional energy, c_take.
    Returns {'status','partition','meta','state'}; off-cluster nodes are flagged singleton entries.
    """
    L, U = int(params['L']), int(params['U'])
    m_lo, m_hi = L - 1, U - 1
    c = (m_lo + m_hi) / 2.
    c_take = int(params.get('c_take', math.floor(c + 0.5)))
    ind = dswca_indicators(adjacency, positions, velocities, params.get('energy'))
    score, w, X = dswca_scores(ind)
    partition, log, head_of = dswca_cluster(adjacency, positions, score, m_lo, m_hi, c_take)
    meta = dict(method='DSWCA', L=L, U=U, member_window=[m_lo, m_hi], c=c, c_take=c_take, entropy_weights=[float(x) for x in w],
                n_heads=sum(1 for p in partition if not p['off_cluster']), n_off=log['off'], log=log,
                scores={int(i): float(score[i]) for i in range(len(score))})
    return dict(status='success', partition=partition, meta=meta, state=dict(head_of=head_of, score=score))
