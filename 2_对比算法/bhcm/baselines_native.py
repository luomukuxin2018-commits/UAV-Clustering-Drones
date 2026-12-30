"""Native CWCA and FWCA implementations for the journal extension (WP1, 2026-10-16).

依据：
- CWCA：Li, Gong, Wang, Liu, Feng, Gao, "A Capacity-Constrained Weighted Clustering Algorithm for UAV Self-Organizing
  Networks Under Interference", Drones 9(8):527, 2025, doi:10.3390/drones9080527.
  
- FWCA：Wang, Xiao, Zhao, Liu, "A Fast Weighted Clustering Algorithm for FANET", IEEE VTC2024-Spring,
  doi:10.1109/VTC2024-Spring62846.2024.10683555。

本模块只实现原文算法；不使用候选池、不做可行性验证（合法性只由 vendor/validation.validate_partition 事后判定）。
原文未给出的细节在 Q3_加权分簇基线/deviations.md 逐项登记；本文件头只列公式与取值。

================================================================ CWCA（Li 等 2025，§4）
阶段 1  容量受限 K-means++ 划分（Algorithm 1）
  输入 K（分区数）、Nmax（每区容量上限）、relaxation 起始值与 maxRelaxation。
  步骤 1–4：随机选第一个中心；之后按到最近已选中心距离平方为概率选下一个中心（K-means++ 播种），直到 K 个。
  步骤 5–6：按"到最近中心的距离"升序，依次把节点分到它最近的分区——该分区未满（< Nmax）才分；满则本轮不分（Algorithm 1 第 9–12 行）。
  步骤 7：未分配节点进入动态松弛：容量放宽为 Nmax + relaxation（原文"初始松弛容量 Nmax+1"），按距离优先把未分配节点分到最近的
          未满（< 放宽容量）分区；仍有未分配则 relaxation += 1，直到全部分配或达到 maxRelaxation。
  无 Lloyd 迭代（Algorithm 1 没有）。划分只看欧氏距离，不看链路。
阶段 2  CH 与 BCH 选举（Algorithm 2，式 (2)–(25)）
  对分区内每个节点 i（Nk 为分区节点数）：
    连通因子   fC_i = n_i / (Nk − 1)，n_i = 分区内邻居数（式 (1)(2)）；
    剩余能量   fE_i = E_ir / E_i（式 (3)）；
    移动相似   fm_i = η1 fv_i + η2 fa_i，fv = |分区内平均速度差向量| / vmax，fa 同理用加速度（式 (8)–(22)）；
    外部干扰   fEPR_i = m / M（Hello 误包率，式 (23)）；
    平均距离   fD_i = Σ_{j≠i} d(i,j) / ((Nk − 1) Dmax)，Dmax 为分区内最大节点间距（式 (24)）；
    权重       W_i = λ1(1 − fC_i) + λ2(1 − fE_i) + λ3 fm_i + λ4 fEPR_i + λ5 fD_i（式 (25)）。
  W 最小者为 CH，次小者为 BCH；相等时取连通度高者（Algorithm 2 第 11–13 行）。
  参数（原文表 1）：λ1 = 0.25, λ2 = 0.15, λ3 = 0.10, λ4 = 0.30, λ5 = 0.20。
阶段 3  动态维护（§4.3：成员加入最近 CH、连续 3 次未收到 Hello 判离线、BCH 接管）——本计划只把 CWCA 用于静态构造（18 §4.1），未实现。

================================================================ FWCA（Wang 等 2024，§II）
A  簇头选举得分（式 (1)）：S_i = w1 E_i + w2 D_i + w3 M_i + w4 T_i，得分高者更可能成为 CH。
   剩余能量 E_i = E_i0 − E_ic（式 (2)）。
   理想度差：σ = √N 为理想簇规模，δ = √N − 1 为理想 CH 度（式 (5)(6)）；
             D_i = |d_i − δ|  若 δ < d_i < 2δ + 1，否则 1.5|d_i − δ|（式 (8)），d_i 为邻居数。
   相对移动性：v̄_i = Σ_{j∈N_i}|v_i − v_j| / d_i（速率差均值，式 (9)）；θ̄_i = Σ arccos(v_i·v_j/(|v_i||v_j|)) / d_i（式 (10)）；
             M_i = v̄_i θ̄_i（式 (11)）。
   链路到期时间：T_ij 为 j 相对 i 以相对速度 v_ji 直线运动、离开半径 R 圆的时间（式 (12)–(20) 的几何式，这里用等价闭式）；
             T_i = Σ_j T_ij / d_i（式 (21)）。
   权重 w 由 AHP 求判断矩阵主特征向量（式 (22)–(25)），重要性排序 T > M = D > E（原文只给排序，不给矩阵数值）。
B  分簇过程（7 步）：
   1 交换 HELLO；2 算得分并广播竞争消息；3 收到邻居竞争消息加入候选 CH 表；4 自己得分超过候选表最大值则成为 CH 并广播；
   5 收到邻居 CH 广播，若该 CH 是自己候选表中得分最高者则加入；6 CH 把加入者记入成员表，其他节点把已加入者从候选表删除；
   7 仍未入簇的节点若邻居中有 CH，则加入得分最高的 CH；否则对剩余节点重复 2–7，直到全部入簇。
C  簇维护（3 条规则）：
   1 簇间切换：CM 收不到 CH 的 HELLO 即为离簇节点；邻居中若有非孤立 CH，加入得分最高者；否则保持离簇，再次进入 CH 范围时重新加入。
   2 CH 更新：孤立节点进入另一孤立节点范围时触发分簇；孤立节点重复分簇阶段直到全部入簇。运行时间超过阈值时全网回到初始状态重新分簇。
   3 CH 合并：两个非孤立 CH 互在范围内时计算二者 LET，超过阈值（原文示例 30 s）则判断合并：得分低的 CH 簇规模小于阈值时放弃 CH 身份，
     其 CM 若与新 CH 相邻则加入新簇，否则执行簇间切换。

本实现的取值（原文未给处见 deviations.md）：
  AHP 判断矩阵（Saaty 标度，指标次序 E, D, M, T）：T:M = 2, T:D = 2, M:D = 1, T:E = 4, M:E = 2, D:E = 2 → w = (1, 2, 2, 4)/9，CR = 0。
  指标归一化：Ê = E/E0；D̂ = D_i / max_j D_j；M̂ = M_i / max_j M_j；T̂ = min(T_i, T_cap)/T_cap；
             S_i = w1 Ê_i + w2 (1 − D̂_i) + w3 (1 − M̂_i) + w4 T̂_i（惩罚型指标取 1 − ·，使"得分高者为 CH"与原文意图一致）。
  同步轮次模型：每轮同时执行步骤 2–7；得分相等时节点编号小者胜。
  LET 阈值 30 s；合并的簇规模阈值 σ = √N；全网周期性重分簇阈值不启用（recluster_period=None）；HELLO 周期 = 1 个时刻。
"""
import math
import numpy as np

# ----------------------------------------------------------------------------------------------- shared
CWCA_LAMBDA = (0.25, 0.15, 0.10, 0.30, 0.20)     # λ1 connectivity, λ2 energy, λ3 mobility, λ4 interference, λ5 distance (Table 1)
CWCA_ETA = (0.5, 0.5)                             # η1, η2 of f_m (paper: empirical, η1 + η2 = 1; values not given; unused when static)
FWCA_AHP_MATRIX = np.array([[1., 1 / 2, 1 / 2, 1 / 4],     # order: E, D, M, T ; importance T > M = D > E
                            [2., 1., 1., 1 / 2],
                            [2., 1., 1., 1 / 2],
                            [4., 2., 2., 1.]])
FWCA_RI = {1: 0., 2: 0., 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24}
FWCA_LET_THRESHOLD_S = 30.                        # paper: "e.g. 30s"
FWCA_T_CAP_S = 300.                               # LET cap for normalisation (= trace horizon)


def neighbor_lists(a):
    a = np.asarray(a, bool)
    return [np.flatnonzero(a[v]).tolist() for v in range(len(a))]


def ahp_weights(matrix=FWCA_AHP_MATRIX):
    """Principal eigenvector of the AHP judgment matrix, with the consistency ratio (Eq. 22–25)."""
    m = np.asarray(matrix, float)
    n = len(m)
    vals, vecs = np.linalg.eig(m)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    lam = float(vals[k].real)
    ci = (lam - n) / (n - 1)
    cr = ci / FWCA_RI[n] if FWCA_RI[n] else 0.
    return dict(weights=w, lambda_max=lam, CI=ci, CR=cr)


FWCA_WEIGHTS = ahp_weights()['weights']           # (w_E, w_D, w_M, w_T) ≈ (0.111, 0.222, 0.222, 0.444)


def link_expiration_time(pi, pj, vi, vj, R):
    """Time until node j leaves the radius-R disk of node i under straight-line relative motion (paper Fig. 2, Eq. 12–20).

    Closed form of the same geometry: |p + v t| = R with p = Pj − Pi, v = vj − vi.
    Returns inf when the relative velocity is zero; 0 when already outside.
    """
    p = np.asarray(pj, float)[:2] - np.asarray(pi, float)[:2]
    v = np.asarray(vj, float)[:2] - np.asarray(vi, float)[:2]
    vv = float(v @ v)
    pp = float(p @ p)
    if pp > R * R:
        return 0.
    if vv < 1e-18:
        return math.inf
    pv = float(p @ v)
    disc = pv * pv - vv * (pp - R * R)
    return max(0., (-pv + math.sqrt(max(disc, 0.))) / vv)


def _classify(adjacency, partition, L, U, H):
    """Per-cluster violation categories of a raw partition (18 §4.2 report): |C|<L, |C|>U, radius>H, disconnected."""
    a = np.asarray(adjacency, bool)
    out = dict(clusters=len(partition), below_L=0, above_U=0, radius_gt_H=0, disconnected=0, violating=0)
    for c in partition:
        g = list(c['members'])
        h = c['head']
        bad = False
        if len(g) < L:
            out['below_L'] += 1
            bad = True
        if len(g) > U:
            out['above_U'] += 1
            bad = True
        allowed = set(g)
        dist = {h: 0}
        front = [h]
        while front:
            nxt = []
            for v in front:
                for w in np.flatnonzero(a[v]):
                    w = int(w)
                    if w in allowed and w not in dist:
                        dist[w] = dist[v] + 1
                        nxt.append(w)
            front = nxt
        if len(dist) != len(allowed):
            out['disconnected'] += 1
            bad = True
        elif max(dist.values()) > H:
            out['radius_gt_H'] += 1
            bad = True
        out['violating'] += bad
    return out


classify_violations = _classify


# ----------------------------------------------------------------------------------------------- CWCA
def cwca_partition(positions, K, Nmax, rng, max_relaxation=None):
    """Algorithm 1: capacity-constrained K-means++ partition. Returns (parts, centers, info)."""
    xy = np.asarray(positions, float)[:, :2]
    n = len(xy)
    if not 1 <= K <= n:
        raise ValueError('K must be in [1, n]')
    centers = [int(rng.integers(n))]
    d2 = np.sum((xy - xy[centers[0]]) ** 2, axis=1)
    for _ in range(1, K):
        total = float(d2.sum())
        if total > 0:
            c = int(rng.choice(n, p=d2 / total))
        else:                                                   # all remaining points coincide with chosen centers
            c = int(rng.choice([v for v in range(n) if v not in centers]))
        centers.append(c)
        d2 = np.minimum(d2, np.sum((xy - xy[c]) ** 2, axis=1))
    cdist = np.sqrt(((xy[:, None, :] - xy[centers][None, :, :]) ** 2).sum(-1))     # n × K
    nearest = cdist.argmin(1)
    order = np.lexsort((np.arange(n), cdist.min(1)))                                   # ascending distance to nearest centre, then id
    assign = -np.ones(n, int)
    count = np.zeros(K, int)
    for v in order:                                                                    # first round: nearest partition only
        k = int(nearest[v])
        if count[k] < Nmax:
            assign[v] = k
            count[k] += 1
    relaxation = 0
    first_round_unassigned = int((assign < 0).sum())
    while (assign < 0).any():
        relaxation += 1
        if max_relaxation is not None and relaxation > max_relaxation:
            relaxation -= 1
            break
        cap = Nmax + relaxation
        for v in order:
            if assign[v] >= 0:
                continue
            for k in np.argsort(cdist[v], kind='stable'):
                if count[k] < cap:
                    assign[v] = int(k)
                    count[k] += 1
                    break
    forced = 0
    for v in np.flatnonzero(assign < 0):                                               # only reachable with a finite max_relaxation
        assign[v] = int(nearest[v])
        count[nearest[v]] += 1
        forced += 1
    parts = [sorted(np.flatnonzero(assign == k).tolist()) for k in range(K)]
    return parts, centers, dict(first_round_unassigned=first_round_unassigned, relaxation=relaxation, forced=forced,
                                sizes=[len(p) for p in parts])


def cwca_factors(adjacency, positions, part, inrange=None, energy=None, velocities=None, accelerations=None,
                 vmax=None, amax=None, eta=CWCA_ETA):
    """Five CH-selection factors (Eq. 2, 3, 22, 23, 24) for every node of one partition. Returns dict node -> factors."""
    a = np.asarray(adjacency, bool)
    xy = np.asarray(positions, float)[:, :2]
    nodes = list(part)
    Nk = len(nodes)
    sub = a[np.ix_(nodes, nodes)]
    d = np.sqrt(((xy[nodes][:, None, :] - xy[nodes][None, :, :]) ** 2).sum(-1))
    Dmax = float(d.max()) if Nk > 1 else 0.
    out = {}
    for q, i in enumerate(nodes):
        n_i = int(sub[q].sum())
        fC = n_i / (Nk - 1) if Nk > 1 else 1.
        fE = float(energy[i]) if energy is not None else 1.
        fv = fa = 0.
        if velocities is not None and Nk > 1:
            vel = np.asarray(velocities, float)[:, :2]
            diff = (vel[i] - vel[[j for j in nodes if j != i]]).mean(0)
            fv = float(np.linalg.norm(diff)) / float(vmax) if vmax else 0.
        if accelerations is not None and Nk > 1:
            acc = np.asarray(accelerations, float)[:, :2]
            diff = (acc[i] - acc[[j for j in nodes if j != i]]).mean(0)
            fa = float(np.linalg.norm(diff)) / float(amax) if amax else 0.
        fm = eta[0] * fv + eta[1] * fa
        if inrange is not None:
            M = int(np.asarray(inrange, bool)[i].sum()) - (1 if inrange[i][i] else 0)
            received = int(a[i].sum())
            fEPR = (M - received) / M if M > 0 else 0.
        else:
            fEPR = 0.
        fD = float(d[q].sum()) / ((Nk - 1) * Dmax) if Nk > 1 and Dmax > 0 else 0.
        out[i] = dict(n=n_i, fC=fC, fE=fE, fm=fm, fEPR=fEPR, fD=fD)
    return out


def cwca_weight(f, lam=CWCA_LAMBDA):
    return lam[0] * (1 - f['fC']) + lam[1] * (1 - f['fE']) + lam[2] * f['fm'] + lam[3] * f['fEPR'] + lam[4] * f['fD']


def cwca_elect(factors, lam=CWCA_LAMBDA):
    """Algorithm 2 within one partition: minimum weight is CH, second minimum is BCH; ties -> higher connectivity, then lower id."""
    ranked = sorted(factors, key=lambda i: (cwca_weight(factors[i], lam), -factors[i]['n'], i))
    return ranked[0], (ranked[1] if len(ranked) > 1 else None), ranked


def cwca(adjacency, positions, params):
    """CWCA (Li et al. 2025): capacity-constrained K-means++ partition, then weighted CH/BCH election per partition.

    params: K (partitions), Nmax (capacity), seed; optional radius (in-range matrix for f_EPR), energy, velocities,
    accelerations, vmax, amax, max_relaxation, lam, eta.
    Returns {'status', 'partition': [{'head','members','backup'}], 'meta'}; the partition is a raw output, never validated here.
    """
    a = np.asarray(adjacency, bool)
    xy = np.asarray(positions, float)
    n = len(a)
    K, Nmax = int(params['K']), int(params['Nmax'])
    rng = np.random.default_rng(int(params['seed']))
    parts, centers, info = cwca_partition(xy, K, Nmax, rng, params.get('max_relaxation'))
    inrange = params.get('inrange')
    if inrange is None and params.get('radius') is not None:
        d2 = ((xy[:, None, :2] - xy[None, :, :2]) ** 2).sum(-1)
        inrange = d2 <= float(params['radius']) ** 2
        np.fill_diagonal(inrange, False)
    lam = tuple(params.get('lam', CWCA_LAMBDA))
    partition, weights = [], {}
    for part in parts:
        if not part:
            continue
        f = cwca_factors(a, xy, part, inrange=inrange, energy=params.get('energy'), velocities=params.get('velocities'),
                         accelerations=params.get('accelerations'), vmax=params.get('vmax'), amax=params.get('amax'),
                         eta=tuple(params.get('eta', CWCA_ETA)))
        ch, bch, _ = cwca_elect(f, lam)
        for i in part:
            weights[i] = cwca_weight(f[i], lam)
        partition.append(dict(head=int(ch), members=[int(v) for v in part], backup=None if bch is None else int(bch)))
    meta = dict(method='CWCA', K=K, Nmax=Nmax, seed=int(params['seed']), centers=[int(c) for c in centers], lam=list(lam),
                partition_info=info, weights={int(k): float(v) for k, v in weights.items()},
                interference_factor_source='in-range links absent from adjacency' if inrange is not None else 'none (f_EPR = 0)')
    return dict(status='success', partition=partition, meta=meta)


# ----------------------------------------------------------------------------------------------- FWCA
def fwca_indicators(adjacency, positions, velocities, N, R, energy=None, energy0=1., T_cap=FWCA_T_CAP_S):
    """Four raw indicators E, D, M, T per node (Eq. 2, 8, 9–11, 20–21) and the ideal degree delta."""
    a = np.asarray(adjacency, bool)
    xy = np.asarray(positions, float)[:, :2]
    n = len(a)
    vel = np.zeros((n, 2)) if velocities is None else np.asarray(velocities, float)[:, :2]
    nb = neighbor_lists(a)
    delta = math.sqrt(N) - 1.
    speed = np.linalg.norm(vel, axis=1)
    E = np.ones(n) * energy0 if energy is None else np.asarray(energy, float)
    D = np.zeros(n)
    M = np.zeros(n)
    T = np.zeros(n)
    for i in range(n):
        d_i = len(nb[i])
        diff = abs(d_i - delta)
        D[i] = diff if delta < d_i < 2 * delta + 1 else 1.5 * diff
        if d_i == 0:
            continue
        vbar = float(np.mean([abs(speed[i] - speed[j]) for j in nb[i]]))
        angles = []
        for j in nb[i]:
            if speed[i] > 0 and speed[j] > 0:
                c = float(vel[i] @ vel[j]) / (speed[i] * speed[j])
                angles.append(math.acos(max(-1., min(1., c))))
            else:
                angles.append(0.)
        M[i] = vbar * float(np.mean(angles))
        T[i] = float(np.mean([min(link_expiration_time(xy[i], xy[j], vel[i], vel[j], R), T_cap) for j in nb[i]]))
    return dict(E=E, D=D, M=M, T=T, delta=delta, degree=np.array([len(x) for x in nb]))


def fwca_scores(ind, weights=FWCA_WEIGHTS, energy0=1., T_cap=FWCA_T_CAP_S):
    """Eq. (1) with normalised indicators; penalty indicators enter as (1 - normalised)."""
    Dmax = float(ind['D'].max()) if len(ind['D']) else 0.
    Mmax = float(ind['M'].max()) if len(ind['M']) else 0.
    Ehat = ind['E'] / energy0
    Dhat = ind['D'] / Dmax if Dmax > 0 else np.zeros_like(ind['D'])
    Mhat = ind['M'] / Mmax if Mmax > 0 else np.zeros_like(ind['M'])
    That = np.minimum(ind['T'], T_cap) / T_cap
    return weights[0] * Ehat + weights[1] * (1 - Dhat) + weights[2] * (1 - Mhat) + weights[3] * That


def _key(score):
    return lambda i: (float(score[i]), -int(i))      # higher score wins; equal scores -> lower id wins


def fwca_cluster(nb, score, unclustered, ch, cm, max_rounds=None):
    """Clustering process (steps 2–7) in synchronous rounds over `unclustered`; mutates ch (set) and cm (dict node->head).

    Returns the number of rounds. Nodes in `unclustered` may already have CH neighbours (maintenance re-entry); step 7 handles them.
    """
    key = _key(score)
    unclustered = set(unclustered)
    rounds = 0
    while unclustered:
        rounds += 1
        if max_rounds is not None and rounds > max_rounds:
            raise RuntimeError('FWCA clustering did not converge')
        cand = {i: [j for j in nb[i] if j in unclustered] for i in unclustered}
        new_ch = sorted(i for i in unclustered if all(key(i) > key(j) for j in cand[i]))      # step 4 (empty list -> CH)
        for i in new_ch:
            ch.add(i)
            unclustered.discard(i)
        for i in sorted(unclustered):                                                           # step 5
            if cand[i]:
                top = max(cand[i], key=key)
                if top in ch:
                    cm[i] = top
                    unclustered.discard(i)
        for i in sorted(unclustered):                                                           # step 7
            chs = [j for j in nb[i] if j in ch]
            if chs:
                cm[i] = max(chs, key=key)
                unclustered.discard(i)
    return rounds


def fwca_state_to_partition(n, ch, cm, off):
    """Clusters = CH + its CMs; off-cluster nodes are exported as flagged singletons so that every node appears once."""
    members = {h: [h] for h in sorted(ch)}
    for v, h in cm.items():
        members[h].append(v)
    partition = [dict(head=int(h), members=sorted(int(v) for v in members[h]), off_cluster=False) for h in sorted(ch)]
    partition += [dict(head=int(v), members=[int(v)], off_cluster=True) for v in sorted(off)]
    return partition


def fwca(adjacency, positions, velocities, params):
    """FWCA (Wang et al. 2024) clustering process on one snapshot.

    params: N (network size for delta; default len(adjacency)), R (communication radius for LET), optional energy, energy0,
    T_cap, weights, max_rounds. Returns {'status','partition','meta','state'}; partition entries have 'head','members','off_cluster'.
    """
    a = np.asarray(adjacency, bool)
    n = len(a)
    N = int(params.get('N', n))
    R = float(params['R'])
    T_cap = float(params.get('T_cap', FWCA_T_CAP_S))
    weights = np.asarray(params.get('weights', FWCA_WEIGHTS), float)
    ind = fwca_indicators(a, positions, velocities, N, R, params.get('energy'), params.get('energy0', 1.), T_cap)
    score = fwca_scores(ind, weights, params.get('energy0', 1.), T_cap)
    nb = neighbor_lists(a)
    ch, cm = set(), {}
    rounds = fwca_cluster(nb, score, range(n), ch, cm, params.get('max_rounds'))
    partition = fwca_state_to_partition(n, ch, cm, set())
    meta = dict(method='FWCA', N=N, R=R, delta=ind['delta'], weights=[float(w) for w in weights], rounds=rounds,
                n_ch=len(ch), scores={int(i): float(score[i]) for i in range(n)}, T_cap=T_cap)
    return dict(status='success', partition=partition, meta=meta, state=dict(ch=ch, cm=cm, off=set()))


def fwca_maintain(adjacency, positions, velocities, state, params):
    """One HELLO period of FWCA cluster maintenance (paper §II-C rules 1–3) applied in place to `state`.

    state: dict(ch=set, cm={node: head}, off=set). params as in fwca() plus let_threshold (30 s), size_threshold (default sqrt(N)),
    recluster_period (None = disabled) and t (current tick, for the period rule). Returns an event dict.
    """
    a = np.asarray(adjacency, bool)
    n = len(a)
    N = int(params.get('N', n))
    R = float(params['R'])
    T_cap = float(params.get('T_cap', FWCA_T_CAP_S))
    weights = np.asarray(params.get('weights', FWCA_WEIGHTS), float)
    let_threshold = float(params.get('let_threshold', FWCA_LET_THRESHOLD_S))
    size_threshold = float(params.get('size_threshold', math.sqrt(N)))
    period = params.get('recluster_period')
    xy = np.asarray(positions, float)[:, :2]
    vel = np.zeros((n, 2)) if velocities is None else np.asarray(velocities, float)[:, :2]
    nb = neighbor_lists(a)
    nbset = [set(x) for x in nb]
    ind = fwca_indicators(a, xy, vel, N, R, params.get('energy'), params.get('energy0', 1.), T_cap)
    score = fwca_scores(ind, weights, params.get('energy0', 1.), T_cap)
    key = _key(score)
    ch, cm, off = state['ch'], state['cm'], state['off']
    ev = dict(detached=0, switched=0, rejoined=0, merged=0, merge_members_joined=0, merge_members_switched=0,
              merge_members_off=0, elected=0, re_clustered_nodes=0, full_recluster=False, off_after=0)
    # rule 2b: periodic full re-clustering (disabled unless recluster_period is set)
    if period is not None and params.get('t') is not None and params.get('t0') is not None and \
            params['t'] > params['t0'] and (params['t'] - params['t0']) % int(period) == 0:
        ch.clear()
        cm.clear()
        off.clear()
        fwca_cluster(nb, score, range(n), ch, cm, params.get('max_rounds'))
        ev['full_recluster'] = True
        ev['off_after'] = 0
        return ev

    def join_best(i, exclude=None):
        chs = [j for j in nb[i] if j in ch and j != exclude]
        if chs:
            cm[i] = max(chs, key=key)
            return True
        return False

    # rule 1: inter-cluster switching
    for i in sorted(cm):
        h = cm[i]
        if h not in ch or h not in nbset[i]:
            del cm[i]
            off.add(i)
            ev['detached'] += 1
    for i in sorted(off):
        if join_best(i):
            off.discard(i)
            ev['switched'] += 1
    # rule 3: CH merge (higher-score CH absorbs an adjacent lower-score CH whose cluster is small and whose link lasts > threshold)
    sizes = {h: 1 for h in ch}
    for v, h in cm.items():
        sizes[h] += 1
    for hi in sorted(ch, key=key, reverse=True):
        if hi not in ch:
            continue
        for lo in sorted((j for j in nb[hi] if j in ch and key(j) < key(hi)), key=key, reverse=True):
            if lo not in ch:
                continue
            if len(nb[hi]) == 0 or len(nb[lo]) == 0:
                continue                                                       # isolated CHs do not merge
            if link_expiration_time(xy[hi], xy[lo], vel[hi], vel[lo], R) <= let_threshold:
                continue
            if sizes[lo] >= size_threshold:
                continue
            ch.discard(lo)
            ev['merged'] += 1
            former = [v for v, h in cm.items() if h == lo]
            cm[lo] = hi
            sizes[hi] += 1
            for v in sorted(former):
                if hi in nbset[v]:
                    cm[v] = hi
                    sizes[hi] += 1
                    ev['merge_members_joined'] += 1
                elif join_best(v, exclude=lo):
                    sizes[cm[v]] += 1
                    ev['merge_members_switched'] += 1
                else:
                    del cm[v]
                    off.add(v)
                    ev['merge_members_off'] += 1
            del sizes[lo]
    # rule 1 again for nodes that went off during merges and now see a CH (same tick): the paper's "inter-cluster switching"
    for i in sorted(off):
        if join_best(i):
            off.discard(i)
            ev['rejoined'] += 1
    # rule 2: off-cluster nodes that meet another off-cluster node repeat the clustering stage among themselves
    participants = {i for i in off if any(j in off for j in nb[i])}
    if participants:
        before = set(ch)
        sub_nb = [[j for j in nb[i] if j in participants or j in ch] for i in range(n)]
        fwca_cluster(sub_nb, score, participants, ch, cm, params.get('max_rounds'))
        off.difference_update(participants)
        ev['elected'] = len(ch - before)
        ev['re_clustered_nodes'] = len(participants)
    ev['off_after'] = len(off)
    return ev


def fwca_velocities(trace, t):
    """Per-tick velocity from consecutive frozen positions (1-s ticks): v(t) = x(t) − x(t−1); zero at t = 0."""
    if t == 0:
        return np.zeros_like(np.asarray(trace[0][1], float))
    return np.asarray(trace[t][1], float) - np.asarray(trace[t - 1][1], float)


def scenario_radius(scenario):
    """Communication radius of the frozen platforms (bhcm.platforms.generate)."""
    if scenario.startswith('A-'):
        return {'A-nom': 500., 'A-hd': 500., 'A-sp': 475.}[scenario]
    if scenario.startswith('R'):
        return 500.
    if scenario.startswith('GM'):
        return 650.
    raise ValueError(scenario)
