"""E1 graph checks and a fixed-queue replay against the original Q64 wrapper."""
from math import ceil
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment as run
from controllers import ARMS, RegionalFeedback, lr_state, partition, run_single
from p1_common import R, np, part, write
from state_sync import snapshot
from strict_gate import StrictGate


def graph(n, edges):
    a = np.zeros((n, n), bool)
    for u, v in edges:
        a[u, v] = a[v, u] = True
    return a


def trace(n, frames):
    return SimpleNamespace(N=n, r=1., positions=np.zeros((len(frames), n, 2)),
                           adjacency=lambda t: frames[t], keys=[run.hashbytes(np.packbits(a)) for a in frames])


class GateTest(unittest.TestCase):
    def resolve(self, edges, before, candidate, constraint=(2, 4, 1)):
        gate = StrictGate(8)
        check = R.Checker(graph(8, edges), *constraint)
        result, status, _ = gate.resolve_real(check, 2, 'local', 1, before, candidate, 'q0', range(8), 'g2')
        return result, status, gate.events[-1]

    def test_all_accepted(self):
        after = (((0, 1), 0), ((4, 5), 4))
        result, status, event = self.resolve([(0, 1), (4, 5)], (), after)
        self.assertEqual((result, status), (after, 'installed'))
        self.assertEqual([d['score_new'] for d in event['decisions']], [2, 2])

    def test_partial_accepted(self):
        before = (((0, 1), 0), ((2, 3), 2))
        after = (((0, 2), 0), ((1, 3), 1), ((4, 5), 4))
        result, status, event = self.resolve([(0, 1), (2, 3), (4, 5)], before, after)
        self.assertEqual((result, status), (before+(((4, 5), 4),), 'partial'))
        self.assertEqual([d['accepted'] for d in event['decisions']], [False, True])

    def test_legal_candidate_rejected_on_coverage_loss(self):
        before = (((0, 1, 2), 0),)
        after = (((0, 1), 0),)
        result, status, event = self.resolve([(0, 1), (0, 2)], before, after)
        self.assertEqual((result, status), (before, 'rejected'))
        self.assertTrue(event['decisions'][0]['coverage_decrease'])
        self.assertEqual(event['decisions'][0]['invalid'], [])

    def test_real_singleton_promotion_is_checked(self):
        result, status, event = self.resolve([], (), (((7,), 7),))
        self.assertEqual((result, status), ((), 'rejected'))
        self.assertEqual(event['decisions'][0]['old_unassigned'], [7])
        self.assertEqual(event['decisions'][0]['invalid'], [((7,), 'size')])
        result, status, _ = self.resolve([], (((7,), 7),), ())
        self.assertEqual((result, status), ((), 'installed'))

    def test_release_tick_repairs_head_preserving_members(self):
        before = (((0, 1, 2), 0),)
        result, status, event = self.resolve([(0, 1), (1, 2)], before, (((0, 1, 2), 2),))
        self.assertEqual((result, status), ((((0, 1, 2), 1),), 'noop'))
        self.assertEqual(event['scored_old'], result)

    def test_regional_placeholder_identity_on_rejection(self):
        tr = trace(2, [graph(2, [])]*3)
        bridge = RegionalFeedback(tr)
        groups, heads, off = {0: [0], 1: [1]}, {0: 0, 1: 1}, {0, 1}
        call = dict(id='q0', kind='local', t_launch=1)
        job = dict(call=call, ids=[0], proposal=[((0,), 0)], roles={(0,): 'straggler'})
        check = R.Checker(tr.adjacency(2), 2, 3, 1)
        bridge.settle(check, 2, job, groups, heads, off, set(), {}, {}, [], 2)
        self.assertEqual(call['outcome'], 'rejected')
        self.assertEqual(off, {0, 1})


class QueueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e = next(e for e in run.design() if e['unit'] == run.KNOWN)
        cls.unit, cls.c, _, cls.groups, cls.heads, series = run.load_short(e)
        tr = series['short']
        cls.limit = 21
        cls.tr = SimpleNamespace(N=tr.N, r=tr.r, positions=tr.positions[:cls.limit+1],
                                adjacency=tr.adjacency, keys=tr.keys[:cls.limit+1])
        cls.initial = part(zip(cls.groups, cls.heads, strict=True))
        assert sum(len(g) for g, _ in cls.initial) == 386

    def test_fixed_release_replays_frozen_q64(self):
        delays = [1, 3, 2, 1, 30] + [1]*self.limit
        for arm in (name for name in ARMS if name != 'TRrs'):
            with self.subTest(arm=arm):
                original_input, original_output, original_proposal = [], [], []

                def state(obj):
                    return lr_state(obj) if arm == 'LRc' else snapshot(arm, obj)

                def fixed_step(obj, ctx):
                    delay = delays[len(original_input)]
                    original_input.append(state(obj))
                    obj.step(ctx)
                    original_output.append(state(obj))
                    original_proposal.append(partition(obj))
                    return delay-.25, 0.

                frozen = R.make_arms(dict(unit=self.unit, N=self.tr.N, L=self.c[0], U=self.c[1], H=self.c[2]), arm)
                scenes = [dict(cap=self.tr.N, cap_ex=self.tr.N)] * len(self.tr.positions)
                with patch.object(R, 'step_time', side_effect=fixed_step):
                    recorder, steps, _, _ = R.arm_loop(frozen, self.tr, *self.c, self.groups, self.heads,
                                                       scenes, lambda t: None)
                actual = run_single(arm, self.tr, self.c, self.unit, self.groups, self.heads,
                                    self.limit, native_delays=delays)
                self.assertEqual([event['state'] for event in actual['launches']], original_input)
                self.assertEqual([event['state_proposed'] for event in actual['calls']], original_output)
                self.assertEqual([event['proposal'] for event in actual['calls']], original_proposal)
                self.assertEqual([(e['t_launch'], e['delay']) for e in actual['calls']],
                                 [(e['t'], ceil(e['v_s'])) for e in steps])
                for t, frame in enumerate(actual['frames'], 1):
                    reconstructed = part((np.flatnonzero(recorder.cid[t] == k).tolist(),
                                          recorder.head[t][recorder.cid[t] == k][0])
                                         for k in np.unique(recorder.cid[t]) if k >= 0)
                    self.assertEqual(frame, reconstructed)
                self.assertEqual(actual['calls'][-1]['outcome'], 'censored')
                self.assertGreater(actual['calls'][-1]['t_release'], self.limit)
                self.assertEqual(sum(len(g) for g, _ in actual['frames'][0]), 386)

    def test_strict_four_arms_measured(self):
        for arm in ARMS[:4]:
            with self.subTest(arm=arm):
                actual = run_single(arm, self.tr, self.c, self.unit, self.groups, self.heads, self.limit)
                scores = run.check_run(actual, self.tr, self.c, self.initial, self.limit, arm)
                self.assertEqual(scores['evaluated_uav_ticks'], 400*self.limit)
                self.assertEqual(scores['illegal_installations'], 0)
                self.assertGreaterEqual(scores['unassigned_uav_ticks'], 14)


if __name__ == '__main__':
    run.psutil.Process().cpu_affinity([1])
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__('__main__'))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    write(run.ROOT/'diagnostics'/'e1_pass.json', dict(tests=result.testsRun, completed=run.now(),
                                                   configuration=run.configuration()))
