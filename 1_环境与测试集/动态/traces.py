"""Q50: Q45 generator copied byte-for-byte apart from this header, namespace, split,
test paths/filenames and the spent Q45 namespace (plan section 7)."""
"""Q41 traces: a text copy of Q35_动态维护对照组_GPT/traces.py (SHA-256 bb94c606..., kept as sources/traces_q35gpt_orig.py)
with these changes only (Q41 plan 00_实验方案.md section 3):
  * namespace NS_SEED 'bhcm-q41-dev-20261031', split 'dev-q41', files under this folder (new development traces; the Q35
    namespace and every spent test set are left alone);
  * a third mobility M3 (common heading): the vendor Gauss-Markov formulas of M2 unchanged except that every UAV (every
    formation centre for gauss_clusters) relaxes to ONE swarm-wide mean heading theta(t) instead of its own fixed mean
    heading mdir; theta(t) drifts as a random walk (normal steps, SD THETA_DRIFT rad per tick, own random stream). No
    reflection at the region edge (the region only places the tick-0 positions; a reflected UAV would fly against the
    swarm, i.e. move independently); the no-fly circles still reflect (heading mirrored about the circle normal);
    formation members keep their slot motion and are not mirrored at the region edge either;
  * gen writes the 60 M1/M2 traces and the 30 M3 traces only (no S1 comparison variants).
Every M1 and M2 value is drawn exactly as in Q35, only under the new namespace.

Original Q35 docstring follows.
Q35 traces: development trajectories for the dynamic-maintenance control group, plan 00_实验方案.md sections 2, 4 (F7),
7 and 9 step 2. No clustering method runs here.

Time-0 positions: text copies of Q21_同类约束分簇对比/run.py positions / base / calibrate / content_hash / ruled_out and the
screening loop of Q25_静态分簇30秒对比确认/run.py gen (neither script is imported: both run on import). Changes against the
copies, none of which alters a drawn value:
  * gseed reads the module namespace NS_SEED (namespace() swaps it, as Q25 does for Q21's R.NS_SEED);
  * positions / base take an optional info dict that receives the no-fly circles (holes) and the formation centres and
    labels (gauss_clusters) drawn inside positions, so that the motion models can use them;
  * ruled_out uses components() (scipy) instead of q14lib.neighbours / _components (same components, same Lemma 1 test).

Per graph setting (mobility M1/M2 x N x family x degree, 60 settings, block 0 = one development trace each):
  radius     Q25 calibration.json (calib split, Q25 namespace); `calcheck` re-runs the bisection and compares
  time 0     Q25 screening: redraw while any of the three constraint sets fails Lemma 1, at most 50 draws; when all 50 fail
             the 50th draw is kept and flagged (S3)
  links      Gilbert-Elliott per pair (bhcm/vendor/mobility.py), bad fraction 0.05, mean bad run 5 ticks; the time-0 bad
             state is the static 5% deletion mask of the screened graph (i.i.d. Bernoulli(0.05) = the GE stationary law),
             so the time-0 graph is exactly the screened graph
  M1         anchored: random walk inside the +-45 m box around the time-0 position, each coordinate +-2 m per tick,
             reflected at the box and the region edge; a step that would enter a no-fly circle is not taken
  M2         Gauss-Markov (vendor formulas: alpha 0.85, mean speed 5 m/tick, sigma 1.5), reflected at the region edge and
             at the no-fly circles. gradient: S1 option (iii), step scaled by 1/(0.5 + x/s) (stationary density of a
             velocity-jump walk ~ 1/speed, so the 0.5 -> 1.5 profile is kept; the density-weighted mean factor is 1).
             gauss_clusters: S2 formation motion (centres Gauss-Markov reflected at the region edge, member slots +-2 m
             per tick around the centre, kept within the formation radius, member positions mirrored at the region edge)
  extra      gradient under M2 with plain Gauss-Markov (S1 option (i)), same seeds, only for the shape comparison
301 ticks; all randomness from SHA-256 seeds of (namespace, key, domain); no wall clock enters any drawn value.

Storage per trace (npz written with fixed zip timestamps, so a rerun gives byte-identical files):
  positions (T, N, 2) float64, bad_bits (T, ceil(M/8)) uint8 = np.packbits of the upper-triangle GE bad state
  (np.triu_indices(N, 1) order), radius, region, holes, formation centres / labels, metadata JSON.
  adjacency(t) = (squared distance <= radius^2) & not bad, as the static base().

Subcommands (from BHCM_v10_实验, venv python, -X utf8):
  calcheck   re-run the Q25 bisection in the Q25 namespace, compare with Q25 calibration.json -> calibration_check.json
  gen        60 development traces + 6 S1 (i) comparison traces, traces_manifest_dev.json, freshness check (F7)
  fresh      freshness check only (rewrites freshness_dev.json)
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_k] = '1'
import argparse, contextlib, hashlib, io, json, math, re, sys, time, zipfile
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent / '数据'   # [整理] 原为 HERE.parent
sys.path.insert(0, str(HERE.parents[1])); import layout; layout.use('dynamic')   # [整理] 原为 sys.path.insert(0, str(ROOT))
from bhcm.io import sha, now, dump, log
from bhcm.vendor.mobility import GilbertElliott

NS_SEED = 'bhcm-q64-test-20261108'
Q25_NS_SEED = 'bhcm-q25-static-30s-20261026'
SPLIT = 'test-q64'
NS = (100, 200, 400)
FAMILIES = ('uniform_rgg', 'corridor', 'gradient', 'holes', 'gauss_clusters')
DEGREES = (8, 12)
CONSTRAINTS = ((5, 10, 2), (8, 12, 3), (10, 20, 4))
MOBILITIES = ('M1', 'M2')
THETA_DRIFT = 0.05
MAX_DRAWS = 50
TICKS = 301
BLOCK = 0
BAD_FRACTION, MEAN_BAD = 0.05, 5.0
M1_BOX, M1_STEP = 45.0, 2.0
GM = dict(alpha=0.85, mean_speed=5.0, sigma=1.5)
S2_STEP = 2.0
Q25_CAL = ROOT / 'Q25_静态分簇30秒对比确认' / 'calibration.json'
TRACE_DIR = ROOT / 'Q64_新测试批_补充对比' / 'traces'   # [整理] 原为 HERE / 'traces'，清单里的路径因此不变
MANIFEST = HERE / 'traces_manifest_test.json'
FRESHNESS = HERE / 'freshness_test.json'
SPENT = ('test-q22', 'test-q24', 'test-q25', 'bhcm-dyn-test-v5-20261024', 'bhcm-dyn-test-q27-20261027', 'bhcm-q35-test-20261030', 'bhcm-q45-cmp-20261101')


# ----------------------------------------------------------------------------------------------
# Time-0 graphs (text copies, see the module docstring)
# ----------------------------------------------------------------------------------------------

@contextlib.contextmanager
def namespace(ns):
    global NS_SEED
    old = NS_SEED; NS_SEED = ns
    try:
        yield
    finally:
        NS_SEED = old


def gseed(iid, domain):
    return int.from_bytes(hashlib.sha256(json.dumps([NS_SEED, iid, domain], separators=(',', ':')).encode()).digest()[:8], 'big')


def positions(N, family, iid, info=None):
    rng = np.random.default_rng(gseed(iid, 'positions')); s = 370 * math.sqrt(N)
    if family == 'uniform_rgg':
        xy = rng.uniform(0, s, (N, 2))
    elif family == 'gauss_clusters':
        m = max(3, N // 50); c = rng.uniform(.2 * s, .8 * s, (m, 2)); R = .6 * s / math.sqrt(m)
        g = np.arange(N) % m; rho = R * np.sqrt(rng.uniform(0, 1, N)); th = rng.uniform(0, 2 * math.pi, N)
        xy = np.clip(c[g] + np.column_stack([rho * np.cos(th), rho * np.sin(th)]), 0, s)
        if info is not None: info.update(centers=c, group=g, formation_radius=R)
    elif family == 'corridor':
        xy = np.column_stack([rng.uniform(0, 4 * s, N), rng.uniform(0, s / 4, N)])
    elif family == 'holes':
        hc = rng.uniform(.2 * s, .8 * s, (3, 2)); pts = []
        while len(pts) < N:
            p = rng.uniform(0, s, 2)
            if np.all(np.sum((hc - p) ** 2, axis=1) > (.15 * s) ** 2): pts.append(p)
        xy = np.array(pts)
        if info is not None: info.update(holes=hc, hole_radius=.15 * s)
    elif family == 'gradient':
        u = rng.uniform(0, 1, N); a, b = .5, 1.
        t = (-a + np.sqrt(a * a + 2 * b * u)) / b
        xy = np.column_stack([t * s, rng.uniform(0, s, N)])
    else:
        raise ValueError(family)
    perm = np.random.default_rng(gseed(iid, 'node_permutation')).permutation(N)
    if info is not None and 'group' in info: info['group'] = info['group'][perm]
    return xy[perm]


def base(N, family, d, block, split, draw=0, info=None):
    iid = f'n{N}-{family}-d{d}-i{block:03d}'; key = f'{split}-{iid}' + (f'-r{draw}' if draw else '')
    xy = positions(N, family, key, info)
    keep = np.triu(np.random.default_rng(gseed(key, 'edge_deletions')).random((N, N)) >= .05, 1)
    dist = np.sum((xy[:, None] - xy[None]) ** 2, axis=-1)
    return iid, xy, keep, dist


def calibrate(N):
    rows = []
    for f in FAMILIES:
        for target in DEGREES:
            bs = [base(N, f, target, b, 'calib') for b in range(5)]; lo, hi = 0., 370 * math.sqrt(32 * N)
            for _ in range(40):
                mid = (lo + hi) / 2; deg = np.mean([2 * np.sum(k & (d <= mid ** 2)) / N for _, _, k, d in bs])
                lo, hi = (mid, hi) if deg < target else (lo, mid)
            r = (lo + hi) / 2
            rows.append(dict(N=N, family=f, target_degree=target, radius=r, achieved=float(np.mean([2 * np.sum(k & (d <= r * r)) / N for _, _, k, d in bs]))))
    return rows


def content_hash(xy, a):
    h = hashlib.sha256(); h.update(np.ascontiguousarray(np.asarray(xy, float)).tobytes()); h.update(np.packbits(np.asarray(a, bool)).tobytes())
    return h.hexdigest()


def components(a):
    """Component sizes of the undirected graph a (scipy; same partition as q14lib._components)."""
    n, lab = connected_components(csr_matrix(np.asarray(a, bool)), directed=False)
    return np.bincount(lab, minlength=n)


def ruled_out(a, L, U):
    return any(-(-int(c) // U) > int(c) // L for c in components(a))


# ----------------------------------------------------------------------------------------------
# Lemma 1 and the servable bound (plan 2.5)
# ----------------------------------------------------------------------------------------------

def lemma1_ok(c, L, U):
    """Lemma 1: a connected block of c UAVs can be split into clusters of L..U only if ceil(c/U) <= floor(c/L)."""
    return -(-c // U) <= c // L


def servable_cap(c, L, U):
    """Most UAVs of a connected block of c that can sit in legal clusters: 0 if c < L, c if Lemma 1 holds, else min(floor(c/L) U, c)."""
    if c < L: return 0
    return c if lemma1_ok(c, L, U) else min((c // L) * U, c)


# ----------------------------------------------------------------------------------------------
# Region and motion models
# ----------------------------------------------------------------------------------------------

def region(N, family):
    s = 370 * math.sqrt(N)
    return (4 * s, s / 4) if family == 'corridor' else (s, s)


def valid(xy, W, Hh, holes=None, hole_radius=0.):
    ok = (xy[:, 0] >= 0) & (xy[:, 0] <= W) & (xy[:, 1] >= 0) & (xy[:, 1] <= Hh)
    if holes is not None:
        for c in holes: ok &= np.sum((xy - c) ** 2, axis=1) > hole_radius ** 2
    return ok


def _reflect_rect(xy, d, md, W, Hh):
    """vendor GaussMarkov.step boundary rule on a W x Hh rectangle: mirror the position, mirror the direction, reset the mean direction."""
    for k, side in ((0, W), (1, Hh)):
        lo = xy[:, k] < 0; hi = xy[:, k] > side
        xy[lo, k] *= -1; xy[hi, k] = 2 * side - xy[hi, k]
        m = lo | hi
        if k == 0: d[m] = np.pi - d[m]
        else: d[m] = -d[m]
        md[m] = d[m]


def _reflect_holes(xy, d, md, holes, rho):
    """Mirror a position that entered a no-fly circle radially back out, mirror the heading about the circle normal."""
    if holes is None: return
    for c in holes:
        v = xy - c; r = np.hypot(v[:, 0], v[:, 1]); m = r <= rho
        if not m.any(): continue
        n = v[m] / np.maximum(r[m], 1e-12)[:, None]
        xy[m] = c + n * (2 * rho - r[m])[:, None]
        vx, vy = np.cos(d[m]), np.sin(d[m]); dot = vx * n[:, 0] + vy * n[:, 1]
        d[m] = np.arctan2(vy - 2 * dot * n[:, 1], vx - 2 * dot * n[:, 0]); md[m] = d[m]


class Anchored:
    """M1: random walk inside the +-box square around the anchor, +-step per coordinate per tick."""

    def __init__(self, xy, W, Hh, rng, holes=None, hole_radius=0., box=M1_BOX, step=M1_STEP):
        self.anchor = np.array(xy, float); self.xy = self.anchor.copy(); self.rng = rng
        self.W, self.Hh, self.holes, self.rho, self.box, self.stp = W, Hh, holes, hole_radius, box, step

    def step(self):
        old = self.xy; p = old + self.rng.uniform(-self.stp, self.stp, old.shape)
        lo, hi = self.anchor - self.box, self.anchor + self.box
        p = np.where(p < lo, 2 * lo - p, p); p = np.where(p > hi, 2 * hi - p, p)
        for k, side in ((0, self.W), (1, self.Hh)):
            p[:, k] = np.where(p[:, k] < 0, -p[:, k], p[:, k]); p[:, k] = np.where(p[:, k] > side, 2 * side - p[:, k], p[:, k])
        bad = ~valid(p, self.W, self.Hh, self.holes, self.rho); p[bad] = old[bad]
        self.xy = p
        return p.copy()


class GaussMarkovRegion:
    """M2: bhcm/vendor/mobility.py GaussMarkov.step formulas from given start positions on a W x Hh rectangle with no-fly
    circles. speed_factor(x) multiplies the step (S1 option iii). A node whose reflected position is still invalid
    (overlapping circles) stays where it was and turns around."""

    def __init__(self, xy, W, Hh, rng, holes=None, hole_radius=0., speed_factor=None, alpha=GM['alpha'], mean_speed=GM['mean_speed'], sigma=GM['sigma']):
        self.xy = np.array(xy, float); self.N = len(self.xy); self.rng = rng
        self.W, self.Hh, self.holes, self.rho, self.f = W, Hh, holes, hole_radius, speed_factor
        self.alpha, self.ms, self.sigma = alpha, mean_speed, sigma
        self.speed = np.full(self.N, mean_speed); self.dir = rng.uniform(0, 2 * np.pi, self.N); self.mdir = self.dir.copy()

    def step(self):
        a, s = self.alpha, math.sqrt(1 - self.alpha ** 2)
        self.speed = np.clip(a * self.speed + (1 - a) * self.ms + s * self.sigma * self.rng.normal(size=self.N), 0, 3 * self.ms)
        self.dir = a * self.dir + (1 - a) * self.mdir + s * 0.5 * self.rng.normal(size=self.N)
        k = self.speed if self.f is None else self.speed * self.f(self.xy[:, 0])
        old = self.xy.copy()
        self.xy = self.xy + np.c_[k * np.cos(self.dir), k * np.sin(self.dir)]
        _reflect_rect(self.xy, self.dir, self.mdir, self.W, self.Hh)
        _reflect_holes(self.xy, self.dir, self.mdir, self.holes, self.rho)
        bad = ~valid(self.xy, self.W, self.Hh, self.holes, self.rho)
        if bad.any():
            self.xy[bad] = old[bad]; self.dir[bad] += np.pi; self.mdir[bad] = self.dir[bad]
        return self.xy.copy()


class Formation:
    """M2 for gauss_clusters (S2): formation centres follow Gauss-Markov (vendor formulas) reflected at the region edge;
    each member's offset (its slot) moves +-step per coordinate per tick, is mirrored back inside the formation radius,
    and the member's position centre + offset is mirrored at the region edge. The offset itself is not changed by the
    edge, so a squeezed formation regains its shape once its centre moves away (updating the offset at the edge made
    formations shrink irreversibly: rms radius 0.06-0.31 of the time-0 value after 6000 ticks in the first version)."""

    def __init__(self, xy, centers, group, R, side, rng, step=S2_STEP, alpha=GM['alpha'], mean_speed=GM['mean_speed'], sigma=GM['sigma']):
        self.c = np.array(centers, float); self.g = np.asarray(group); self.R, self.side, self.rng, self.stp = R, side, rng, step
        self.off = np.array(xy, float) - self.c[self.g]; self.N = len(self.off); self.m = len(self.c)
        self.alpha, self.ms, self.sigma = alpha, mean_speed, sigma
        self.speed = np.full(self.m, mean_speed); self.dir = rng.uniform(0, 2 * np.pi, self.m); self.mdir = self.dir.copy()

    def step(self):
        a, s = self.alpha, math.sqrt(1 - self.alpha ** 2)
        self.speed = np.clip(a * self.speed + (1 - a) * self.ms + s * self.sigma * self.rng.normal(size=self.m), 0, 3 * self.ms)
        self.dir = a * self.dir + (1 - a) * self.mdir + s * 0.5 * self.rng.normal(size=self.m)
        self.c = self.c + np.c_[self.speed * np.cos(self.dir), self.speed * np.sin(self.dir)]
        _reflect_rect(self.c, self.dir, self.mdir, self.side, self.side)
        self.off = self.off + self.rng.uniform(-self.stp, self.stp, self.off.shape)
        r = np.hypot(self.off[:, 0], self.off[:, 1]); m = r > self.R
        self.off[m] *= ((2 * self.R - r[m]) / r[m])[:, None]
        p = self.c[self.g] + self.off
        for k in range(2):
            p[:, k] = np.where(p[:, k] < 0, -p[:, k], p[:, k]); p[:, k] = np.where(p[:, k] > self.side, 2 * self.side - p[:, k], p[:, k])
        self.xy = p
        return p.copy()


def _outside_holes(xy, holes, rho):
    ok = np.ones(len(xy), bool)
    if holes is not None:
        for c in holes: ok &= np.sum((xy - c) ** 2, axis=1) > rho ** 2
    return ok


class CommonHeading:
    """M3 for every layout but gauss_clusters: GaussMarkovRegion.step with the mean heading of every UAV replaced by the
    swarm-wide theta(t) (random walk, SD THETA_DRIFT per tick, drawn from its own stream h_rng), all UAVs starting on
    theta(0); no reflection at the region edge; the no-fly circles reflect as in M2 (the mean-heading reset of the
    circle rule has no effect here: the mean heading is theta)."""

    def __init__(self, xy, rng, h_rng, holes=None, hole_radius=0., alpha=GM['alpha'], mean_speed=GM['mean_speed'], sigma=GM['sigma'], drift=THETA_DRIFT):
        self.xy = np.array(xy, float); self.N = len(self.xy); self.rng, self.h_rng = rng, h_rng
        self.holes, self.rho, self.drift = holes, hole_radius, drift
        self.alpha, self.ms, self.sigma = alpha, mean_speed, sigma
        self.theta = float(h_rng.uniform(0, 2 * np.pi))
        self.speed = np.full(self.N, mean_speed); self.dir = np.full(self.N, self.theta); self.mdir = self.dir.copy()

    def step(self):
        a, s = self.alpha, math.sqrt(1 - self.alpha ** 2)
        self.theta += self.drift * float(self.h_rng.normal())
        self.speed = np.clip(a * self.speed + (1 - a) * self.ms + s * self.sigma * self.rng.normal(size=self.N), 0, 3 * self.ms)
        self.dir = a * self.dir + (1 - a) * self.theta + s * 0.5 * self.rng.normal(size=self.N)
        old = self.xy.copy()
        self.xy = self.xy + np.c_[self.speed * np.cos(self.dir), self.speed * np.sin(self.dir)]
        _reflect_holes(self.xy, self.dir, self.mdir, self.holes, self.rho)
        bad = ~_outside_holes(self.xy, self.holes, self.rho)
        if bad.any():
            self.xy[bad] = old[bad]; self.dir[bad] += np.pi
        return self.xy.copy()


class FormationCommon(Formation):
    """M3 for gauss_clusters: Formation.step with the centres relaxing to the swarm-wide theta(t) (as CommonHeading) and
    neither the centres nor the members mirrored at the region edge."""

    def __init__(self, xy, centers, group, R, side, rng, h_rng, drift=THETA_DRIFT, **kw):
        super().__init__(xy, centers, group, R, side, rng, **kw)
        self.h_rng, self.drift = h_rng, drift
        self.theta = float(h_rng.uniform(0, 2 * np.pi)); self.dir = np.full(self.m, self.theta); self.mdir = self.dir.copy()

    def step(self):
        a, s = self.alpha, math.sqrt(1 - self.alpha ** 2)
        self.theta += self.drift * float(self.h_rng.normal())
        self.speed = np.clip(a * self.speed + (1 - a) * self.ms + s * self.sigma * self.rng.normal(size=self.m), 0, 3 * self.ms)
        self.dir = a * self.dir + (1 - a) * self.theta + s * 0.5 * self.rng.normal(size=self.m)
        self.c = self.c + np.c_[self.speed * np.cos(self.dir), self.speed * np.sin(self.dir)]
        self.off = self.off + self.rng.uniform(-self.stp, self.stp, self.off.shape)
        r = np.hypot(self.off[:, 0], self.off[:, 1]); m = r > self.R
        self.off[m] *= ((2 * self.R - r[m]) / r[m])[:, None]
        self.xy = self.c[self.g] + self.off
        return self.xy.copy()


def gradient_factor(s):
    return lambda x: 1.0 / (0.5 + np.clip(x, 0, s) / s)


# ----------------------------------------------------------------------------------------------
# One trace
# ----------------------------------------------------------------------------------------------

def radii():
    return {(r['N'], r['family'], r['target_degree']): r['radius'] for r in json.loads(Q25_CAL.read_text(encoding='utf-8'))}


def split_of(mob): return f'{SPLIT}-{mob.lower()}'
def trace_id(mob, N, family, d, variant=''): return f'{split_of(mob)}-n{N}-{family}-d{d}-i{BLOCK:03d}' + (f'-{variant}' if variant else '')


def screen(N, family, d, split, r):
    """Q25 gen screening loop. Returns (draw, xy, keep, a, info, ruled per constraint)."""
    for draw in range(MAX_DRAWS):
        info = {}
        iid, xy, keep, dist = base(N, family, d, BLOCK, split, draw, info); up = keep & (dist <= r * r); a = up | up.T
        if not any(ruled_out(a, L, U) for L, U, _ in CONSTRAINTS): break
    return draw, xy, keep, a, info, [ruled_out(a, L, U) for L, U, _ in CONSTRAINTS]


def adjacency_from(xy, bad_upper_bool, r, iu):
    N = len(xy); dist = np.sum((xy[:, None] - xy[None]) ** 2, axis=-1)
    bad = np.zeros((N, N), bool); bad[iu] = bad_upper_bool; bad |= bad.T
    a = (dist <= r * r) & ~bad; np.fill_diagonal(a, False)
    return a


def make_trace(mob, N, family, d, variant='', r=None, ticks=TICKS):
    """All arrays of one trace (no file written). S1 = option (i) (user 2026-10-28): gradient under M2 uses the plain
    Gauss-Markov model like every other layout. variant 'gmdensity' = option (iii) (density-dependent speed), kept only to
    reproduce the pre-scan record traces/s1_option_iii; variant 'gmplain' = the pre-scan copy of option (i) in
    traces/s1_option_i (same arrays as the main trace, other metadata)."""
    r = radii()[(N, family, d)] if r is None else r
    split = split_of(mob); tid = trace_id(mob, N, family, d)
    draw, xy0, keep, a0, info, ruled = screen(N, family, d, split, r)
    graph = f'{split}-n{N}-{family}-d{d}-i{BLOCK:03d}' + (f'-r{draw}' if draw else '')
    W, Hh = region(N, family); s = 370 * math.sqrt(N)
    holes, rho = info.get('holes'), info.get('hole_radius', 0.)
    m_rng = np.random.default_rng(gseed(tid, 'mobility')); l_rng = np.random.default_rng(gseed(tid, 'links'))
    if mob == 'M1':
        model, kind = Anchored(xy0, W, Hh, m_rng, holes, rho), 'anchored'
    elif mob == 'M3':
        h_rng = np.random.default_rng(gseed(tid, 'common_heading'))
        if family == 'gauss_clusters':
            model, kind = FormationCommon(xy0, info['centers'], info['group'], info['formation_radius'], s, m_rng, h_rng), 'formation_common'
        else:
            model, kind = CommonHeading(xy0, m_rng, h_rng, holes, rho), 'common_heading'
    elif family == 'gauss_clusters':
        model, kind = Formation(xy0, info['centers'], info['group'], info['formation_radius'], s, m_rng), 'formation'
    elif family == 'gradient' and variant == 'gmdensity':
        model, kind = GaussMarkovRegion(xy0, W, Hh, m_rng, holes, rho, speed_factor=gradient_factor(s)), 'gm_density_speed'
    else:
        model, kind = GaussMarkovRegion(xy0, W, Hh, m_rng, holes, rho), 'gm'
    links = GilbertElliott(N, l_rng, BAD_FRACTION, MEAN_BAD)
    links.bad = np.triu(~keep, 1)                             # time 0 = the static deletion mask of the screened graph
    iu = np.triu_indices(N, 1)
    pos = np.empty((ticks, N, 2)); bits = np.empty((ticks, (len(iu[0]) + 7) // 8), np.uint8)
    centers = np.empty((ticks, len(info['centers']), 2)) if kind in ('formation', 'formation_common') else None
    theta = np.empty(ticks) if mob == 'M3' else None
    xy = xy0.copy()
    for t in range(ticks):
        if t:
            xy = model.step(); links.step()
        pos[t] = xy; bits[t] = np.packbits(links.bad[iu])
        if centers is not None: centers[t] = model.c
        if theta is not None: theta[t] = model.theta
    meta = dict(id=tid + (f'-{variant}' if variant else ''), trace=tid, variant=variant or 'main', mobility=mob, motion=kind, N=N, family=family,
                target_degree=d, block=BLOCK, radius=r, ticks=ticks, region=[W, Hh], graph=graph, draw=draw, draws_used=draw + 1,
                screen_exhausted=bool(any(ruled)), ruled_out_t0={f'L{L}U{U}H{H}': bool(x) for (L, U, H), x in zip(CONSTRAINTS, ruled)},
                seeds=dict(positions=gseed(graph, 'positions'), node_permutation=gseed(graph, 'node_permutation'),
                           edge_deletions=gseed(graph, 'edge_deletions'), mobility=gseed(tid, 'mobility'), links=gseed(tid, 'links')),
                namespace=NS_SEED, content_sha256_t0=content_hash(xy0, a0))
    arrays = dict(positions=pos, bad_bits=bits, radius=np.array(r), region=np.array([W, Hh]))
    if holes is not None: arrays.update(holes=np.asarray(holes), hole_radius=np.array(rho))
    if kind in ('formation', 'formation_common'): arrays.update(formation_centers=centers, formation_group=np.asarray(info['group']), formation_radius=np.array(info['formation_radius']))
    if theta is not None:
        arrays.update(common_heading=theta); meta['seeds']['common_heading'] = gseed(tid, 'common_heading'); meta['theta_drift'] = THETA_DRIFT
    return arrays, meta, a0


def trace_hash(arrays):
    h = hashlib.sha256()
    for k in sorted(arrays): h.update(k.encode()); h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return h.hexdigest()


def save_npz(path, arrays, meta):
    """np.savez_compressed layout with a fixed zip timestamp, so identical arrays give identical bytes."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    items = dict(arrays, metadata=np.array(json.dumps(meta, sort_keys=True)))
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for k in sorted(items):
            buf = io.BytesIO(); np.lib.format.write_array(buf, np.asanyarray(items[k]), allow_pickle=False)
            zi = zipfile.ZipInfo(k + '.npy', date_time=(1980, 1, 1, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, buf.getvalue())


class Trace:
    """Loaded trace: .meta, .positions, .adjacency(t)."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.arrays = {k: z[k] for k in z.files if k != 'metadata'}; self.meta = json.loads(str(z['metadata']))
        self.positions = self.arrays['positions']; self.r = float(self.arrays['radius']); self.N = self.positions.shape[1]
        self.iu = np.triu_indices(self.N, 1); self.M = len(self.iu[0])

    def bad_upper(self, t):
        return np.unpackbits(self.arrays['bad_bits'][t], count=self.M).astype(bool)

    def adjacency(self, t):
        return adjacency_from(self.positions[t], self.bad_upper(t), self.r, self.iu)


def settings():
    return [(mob, N, f, d) for mob in MOBILITIES for N in NS for f in FAMILIES for d in DEGREES]


def extra_settings():
    return [('M2', N, 'gradient', d) for N in NS for d in DEGREES]


# ----------------------------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------------------------

def calcheck():
    q25 = json.loads(Q25_CAL.read_text(encoding='utf-8'))
    with namespace(Q25_NS_SEED): mine = [r for N in NS for r in calibrate(N)]
    ref = {(r['N'], r['family'], r['target_degree']): r for r in q25}
    rows = [dict(N=r['N'], family=r['family'], target_degree=r['target_degree'], radius_recomputed=r['radius'], radius_q25=ref[(r['N'], r['family'], r['target_degree'])]['radius'],
                 equal=r['radius'] == ref[(r['N'], r['family'], r['target_degree'])]['radius'], achieved=r['achieved']) for r in mine]
    dump(HERE / 'calibration_check.json', dict(created=now(), namespace=Q25_NS_SEED, rows=rows, all_equal=all(x['equal'] for x in rows)))
    print('calibration all equal:', all(x['equal'] for x in rows), 'max abs diff', max(abs(x['radius_recomputed'] - x['radius_q25']) for x in rows))


def gen():
    global BLOCK
    if MANIFEST.exists(): raise SystemExit(f'{MANIFEST.name} exists; never regenerate')
    rad = radii(); rows = []; timing = []
    jobs = [(b, s, '') for b in range(3) for s in settings()]
    for BLOCK, (mob, N, f, d), variant in jobs:
        t0 = time.perf_counter()
        arrays, meta, a0 = make_trace(mob, N, f, d, variant, rad[(N, f, d)])
        sub = 'test'
        path = TRACE_DIR / sub / (meta['id'] + '.npz'); save_npz(path, arrays, meta)
        rows.append(dict(meta, path=path.relative_to(ROOT).as_posix(), sha256=sha(path), trace_sha256=trace_hash(arrays), bytes=path.stat().st_size,
                         mean_degree_t0=float(a0.sum() / N), n_components_t0=int(len(components(a0)))))
        timing.append(dict(id=meta['id'], seconds=time.perf_counter() - t0, bytes=path.stat().st_size))
        print(meta['id'], 'draws', meta['draws_used'], 'exhausted', meta['screen_exhausted'], f"{timing[-1]['seconds']:.1f}s", flush=True)
    dump(MANIFEST, dict(created=now(), namespace=NS_SEED, split=SPLIT, ticks=TICKS, constraints=CONSTRAINTS, source_sha256=sha(Path(__file__)),
                        calibration=Q25_CAL.relative_to(ROOT).as_posix(), calibration_sha256=sha(Q25_CAL), rows=rows,
                        exhausted=[r['id'] for r in rows if r['screen_exhausted']]))
    dump(HERE / 'gen_timing.json', dict(note='wall-clock seconds for reporting only; no drawn value depends on them', rows=timing,
                                         total_seconds=sum(x['seconds'] for x in timing), total_bytes=sum(x['bytes'] for x in timing)))
    log(HERE, f'gen {len(rows)} traces namespace={NS_SEED} manifest_sha256={sha(MANIFEST)}')


def _walk(x, key, out):
    if isinstance(x, dict):
        for k, v in x.items(): _walk(v, k, out)
    elif isinstance(x, list):
        for v in x: _walk(v, key, out)
    elif isinstance(x, str):
        if re.fullmatch(r'[0-9a-f]{64}', x): out['hashes'].add(x)
        if key and ('namespace' in key.lower() or key in ('split', 'test', 'calibration')): out['namespaces'].add(x)
    elif isinstance(x, int) and not isinstance(x, bool):
        if key and 'seed' in key.lower(): out['seeds'].add(x)


def fresh():
    """F7: compare the new namespace, seeds and hashes with the records of every existing manifest (JSON only; no
    existing input or trace file is opened, in particular not the spent sets)."""
    man = json.loads(MANIFEST.read_text(encoding='utf-8'))
    out = dict(hashes=set(), seeds=set(), namespaces=set()); files = []
    for p in sorted(ROOT.rglob('*.json')):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(('.venv/', HERE.name + '/')) or 'manifest' not in p.name.lower(): continue
        d = json.loads(p.read_text(encoding='utf-8'))
        files.append(rel); _walk(d, None, out)
    rows = man['rows']; my_seeds = [v for r in rows if r['variant'] == 'main' for v in r['seeds'].values()]
    my_seeds31 = [v % 2147483648 for v in my_seeds]
    res = dict(created=now(), namespace=NS_SEED, manifests_checked=len(files), existing_hashes=len(out['hashes']), existing_seeds=len(out['seeds']),
               existing_namespaces=sorted(out['namespaces'] - {''})[:400], namespace_in_existing=NS_SEED in out['namespaces'],
               spent_namespaces_listed=list(SPENT),
               file_sha_overlap=sum(r['sha256'] in out['hashes'] for r in rows), trace_sha_overlap=sum(r['trace_sha256'] in out['hashes'] for r in rows),
               t0_content_overlap=sum(r['content_sha256_t0'] in out['hashes'] for r in rows),
               seed_overlap=sum(s in out['seeds'] for s in my_seeds), seed31_overlap=sum(s in out['seeds'] for s in my_seeds31),
               internal_t0_duplicates=len({r['trace']: r['content_sha256_t0'] for r in rows if r['variant'] == 'main'}) - len({r['content_sha256_t0'] for r in rows if r['variant'] == 'main'}),
               internal_seed_duplicates=len(my_seeds) - len(set(my_seeds)), manifests=files)
    dump(FRESHNESS, res)
    print({k: v for k, v in res.items() if k not in ('manifests', 'existing_namespaces')})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['calcheck', 'gen', 'fresh'])
    a = ap.parse_args()
    dict(calcheck=calcheck, gen=gen, fresh=fresh)[a.cmd]()


if __name__ == '__main__':
    main()
