import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / '代码文件' / '实验项目' / 'BHCM_v10_实验'
Q64 = PROJECT / 'Q64_新测试批_补充对比'
R1_GATE = HERE.parent / 'R1_严格逐簇闭环_本地补实验_20261221'
sys.path[:0] = [str(p) for p in (HERE, Q64, PROJECT, R1_GATE)]

import numpy as np
import samestart
from methods import Ctx
from q64run import make_arms
from state_sync import fork, rehead, snapshot, synchronize
from strict_gate import StrictGate
from q64run import Checker


def context(t, n, edges, L=2, U=4, H=2):
    a = np.zeros((n, n), dtype=bool)
    for x, y in edges:
        a[x, y] = a[y, x] = True
    xy = np.column_stack((np.arange(n), np.zeros(n))).astype(float)
    return Ctx(t, a, xy, np.zeros_like(xy), np.zeros_like(xy), 5.0, L, U, H)


def groups(arm):
    return {h: tuple(ms) for ms, h in arm.clusters()}


def init(arm, ctx, cluster_map):
    arm.init_from(cluster_map.values(), list(cluster_map), ctx)
    return arm


def decide(gate, before, trial, launch, due):
    old = tuple((g, h) for h, g in before.items())
    new = tuple((g, h) for h, g in groups(trial).items())
    frame, outcome, accepted = gate.resolve_real(
        Checker(due.a, due.L, due.U, due.H), due.t, 'baseline', launch.t,
        old, new, 0, range(due.n), 'test-graph')
    return {h: g for g, h in frame}, outcome, accepted


class StateSynchronizationTests(unittest.TestCase):
    def test_all_admitted_matches_native_history_for_each_q64_arm(self):
        initial = {0: (0, 1, 2), 3: (3, 4, 5)}
        edges = [(0, 1), (1, 2), (3, 4), (4, 5)]
        graphs = [edges, [(0, 1), (1, 2), (3, 4), (4, 5), (2, 6)],
                  [(0, 1), (4, 5), (2, 6)], [(0, 1), (2, 6), (4, 5), (5, 6)],
                  [(0, 1), (0, 2), (3, 4), (4, 5)], edges]
        start = context(0, 7, edges)
        for method in ('O1s', 'O2s', 'O3s', 'Vs'):
            with self.subTest(method=method):
                metadata = {'unit': 'test-state-sync', 'N': 7, 'L': 2, 'U': 4, 'H': 2}
                native = init(make_arms(metadata, method), start, initial)
                live = init(make_arms(metadata, method), start, initial)
                for tick, graph in enumerate(graphs):
                    launch = context(tick, 7, graph)
                    due = context(tick + 1, 7, graph)
                    before = groups(live)
                    original_snapshot = snapshot(method, live)
                    native.step(launch)
                    candidate = fork(method, live)
                    if method == 'Vs':
                        self.assertIs(candidate.ctx, live.ctx)
                        self.assertIs(candidate.previous_vib, live.previous_vib)
                    candidate.step(launch)
                    self.assertEqual(snapshot(method, live), original_snapshot)
                    if method == 'Vs':
                        self.assertEqual(live.previous_vib, candidate._r2_origin.previous_vib)
                    effective = groups(candidate)
                    synchronize(method, live, candidate, before, effective, due, launch_ctx=launch,
                                accepted=set(effective.values()))
                    self.assertEqual(groups(live), groups(native))
                    self.assertEqual(snapshot(method, live), snapshot(method, native))
                    json.dumps(snapshot(method, live))
                    if method == 'Vs':
                        self.assertEqual(live.previous_vib, native.previous_vib)
                        self.assertEqual(live.vib, native.vib)

    def test_dswca_and_fwca_apply_only_admitted_components(self):
        initial = {0: (0, 1), 2: (2, 3), 6: (6,)}
        base = [(0, 1), (2, 3)]
        start = context(0, 7, base)
        launch = context(1, 7, base + [(0, 4), (2, 5)])
        due = context(2, 7, base + [(0, 4)])
        for method, arm in (('O1s', samestart.DSWCA(2, 4, merge_f=None)),
                            ('O3s', samestart.FWCA(2, 4, 7, let_threshold=60))):
            with self.subTest(method=method):
                live = init(arm, start, initial)
                trial = fork(method, live)
                trial.step(launch)
                gate = StrictGate(7)
                effective, outcome, accepted = decide(gate, initial, trial, launch, due)
                self.assertEqual(outcome, 'partial')
                self.assertEqual(effective, {0: (0, 1, 4), 2: (2, 3), 6: (6,)})
                synchronize(method, live, trial, initial, effective, due, launch_ctx=launch, accepted=accepted)
                self.assertEqual(groups(live), effective)
                self.assertEqual(live.pending if method == 'O1s' else live.st['off'], {5})
                following = fork(method, live)
                following.step(due)
                self.assertEqual(groups(following), effective)

    def test_cwca_rejected_removals_keep_advancing_observed_misses(self):
        initial = {0: (0, 1, 2), 3: (3, 4)}
        healthy = [(0, 1), (0, 2), (3, 4)]
        live = init(samestart.CWCA(2, 4, 2, 1), context(0, 5, healthy), initial)
        backup = live.cl[0]['backup']
        for t in range(1, 6):
            launch = context(t, 5, [(3, 4)])
            due = context(t + 1, 5, healthy)
            trial = fork('O2s', live)
            trial.step(launch)
            effective, outcome, accepted = decide(StrictGate(5), initial, trial, launch, due)
            self.assertEqual(outcome, 'noop' if t < 3 else 'rejected')
            synchronize('O2s', live, trial, initial, effective, due, launch_ctx=launch, accepted=accepted)
            self.assertEqual(groups(live), initial)
            self.assertEqual(live.mmiss, {1: t, 2: t, 4: 0})
            self.assertEqual(live.hmiss, {0: t, 1: 0})
            self.assertEqual(live.cl[0]['backup'], backup)
            self.assertEqual(live.next_id, 2)

        new_head = ({1, 2} - {backup}).pop()
        repaired = {new_head: initial[0], 3: initial[3]}
        ctx = context(7, 5, [(new_head, v) for v in initial[0] if v != new_head] + [(3, 4)])
        rehead('O2s', live, initial, repaired, ctx)
        self.assertEqual(groups(live), repaired)
        self.assertEqual(live.cl[0]['backup'], backup)
        self.assertEqual(live.cl[0]['head'], new_head)
        self.assertEqual(live.mmiss, {0: 0, backup: 0, 4: 0})
        self.assertEqual(live.hmiss, {1: 0})
        self.assertEqual(live.next_id, 2)

    def test_cwca_delayed_proposal_cannot_observe_a_new_head_retroactively(self):
        initial = {0: (0, 1, 2)}
        initial_graph = [(0, 1), (0, 2)]
        live = init(samestart.CWCA(2, 4, 1, 1), context(0, 3, initial_graph, H=1), initial)
        launch = context(1, 3, initial_graph, H=1)
        candidate = fork('O2s', live)
        candidate.step(launch)
        repaired = {1: initial[0]}
        due = context(3, 3, [(0, 1), (1, 2)], H=1)
        rehead('O2s', live, initial, repaired, due)
        synchronize('O2s', live, candidate, repaired, repaired, due, launch_ctx=launch,
                    accepted=set(repaired.values()))
        self.assertEqual(live.mmiss, {0: 0, 2: 0})
        self.assertEqual(live.hmiss, {})
        self.assertEqual(live.next_id, 1)

    def test_vmasc_rejected_split_preserves_parent_and_advances_link_history(self):
        initial = {0: (0, 1, 2)}
        healthy = [(0, 1), (1, 2)]
        live = init(samestart.VMaSC(3, 4, 2), context(0, 3, healthy, L=3), initial)
        for t in range(1, 8):
            launch = context(t, 3, [(1, 2)], L=3)
            due = context(t + 1, 3, healthy, L=3)
            trial = fork('Vs', live)
            trial.step(launch)
            effective, outcome, accepted = decide(StrictGate(3), initial, trial, launch, due)
            self.assertEqual(outcome, 'noop' if t == 1 else 'rejected')
            synchronize('Vs', live, trial, initial, effective, due, launch_ctx=launch, accepted=accepted)
            self.assertEqual(groups(live), initial)
            self.assertEqual(live.parent, [-1, 0, 1])
            self.assertEqual(live.children, [{1}, {2}, set()])
            self.assertEqual(live.hop, [0, 1, 2])
            self.assertEqual(live.last_heard, [0, 0, t])
            self.assertEqual(live.previous_vib, [set(), {2}, {1}])
        restored = fork('Vs', live)
        restored.step(due)
        self.assertEqual(groups(restored), initial)
        self.assertEqual(restored.last_heard, [0, due.t, due.t])

    def test_vmasc_incumbent_repair_retains_unaffected_arcs_and_observations(self):
        initial = {0: (0, 1, 2, 3)}
        edges = [(0, 1), (1, 2), (1, 3)]
        start = context(0, 4, edges)
        live = init(samestart.VMaSC(2, 4, 2), start, initial)
        previous_vib = live.previous_vib
        effective = {1: initial[0]}
        rehead('Vs', live, initial, effective, context(4, 4, edges))
        self.assertEqual(groups(live), effective)
        self.assertEqual(live.state, ['CM', 'CH', 'CM', 'CM'])
        self.assertEqual(live.parent, [1, -1, 1, 1])
        self.assertEqual(live.hop, [1, 0, 1, 1])
        self.assertEqual(live.last_heard, [4, 0, 0, 0])
        self.assertEqual(live.born, [0, 4, 0, 0])
        self.assertIs(live.previous_vib, previous_vib)

    def test_vmasc_partial_admission_keeps_separate_trees(self):
        initial = {0: (0, 1, 2), 3: (3, 4, 5)}
        healthy = [(0, 1), (1, 2), (3, 4), (4, 5)]
        live = init(samestart.VMaSC(2, 4, 3), context(0, 7, healthy, H=3), initial)
        launch = context(2, 7, [(0, 1), (1, 2), (2, 6), (4, 5)], H=3)
        due = context(3, 7, healthy + [(2, 6)], H=3)
        trial = fork('Vs', live)
        trial.step(launch)
        effective, outcome, accepted = decide(StrictGate(7), initial, trial, launch, due)
        self.assertEqual(outcome, 'partial')
        self.assertEqual(set(effective.values()), {(0, 1, 2, 6), (3, 4, 5)})
        synchronize('Vs', live, trial, initial, effective, due, launch_ctx=launch, accepted=accepted)
        self.assertEqual(groups(live), effective)
        self.assertEqual(live.parent[3:], [-1, 3, 4, live.parent[6]])
        self.assertEqual(live.last_heard[3:6], [0, 0, 2])
        self.assertEqual(live.root(6), next(h for h, g in effective.items() if 6 in g))
        self.assertEqual(live.member, list(map(len, live.children)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
