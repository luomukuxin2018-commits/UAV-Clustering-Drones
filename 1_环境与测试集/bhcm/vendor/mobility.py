# Source: 会议论文/ICCC2026/补充实验/动态补充_20261009/mobility.py
# Original SHA-256: 1b18d718ff9cd6ebda59f61c4a5122a2e88098beefac411e802c3484ed39d934
# Relocation only: imports made relative; source remains read-only.
"""Mobility and link processes for the v10 dynamic study (re-implementation).

* RPGM: reference point group mobility. Group reference points follow random
  waypoint at group speed; each member keeps a bounded random offset around its
  reference point.
* Gauss-Markov: per-node velocity with memory alpha, mean speed and direction.
* Gilbert-Elliott links: every in-range pair carries a two-state Markov chain
  (good/bad); a bad link is absent. Mean bad duration is 1/p_bg ticks, so link
  failures persist instead of flickering independently every tick.

All randomness derives from SHA-256 seeds of (namespace, scenario, block, domain).
"""
import hashlib, json, math
import numpy as np

NAMESPACE = 'iccc2026-dynamic-v10-20261009'


def rng_for(scenario, block, domain):
    raw = json.dumps([NAMESPACE, scenario, int(block), domain], separators=(',', ':')).encode()
    return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(raw).digest()[:16], 'big')))


def _grid(N, side, rng):
    nr = math.isqrt(N); xs = []
    for j in range(nr):
        for k in range(N // nr):
            xs.append(((k + .5) * side / (N // nr), (j + .5) * side / nr))
    xy = np.array(xs[:N], float)
    return xy + rng.uniform(-45, 45, xy.shape)


class RPGM:
    def __init__(self, N, side, rng, sizes=(24, 20, 18, 16, 12, 10), speed=(3.0, 8.0), radius=450.0, member_speed=5.0):
        self.N, self.side, self.rng = N, side, rng
        groups = len(sizes); assert sum(sizes) == N
        self.gid = np.repeat(np.arange(groups), sizes)
        cols = 3; rows = math.ceil(groups / cols)
        self.ref = np.array([((i % cols + .5) * side / cols, (i // cols + .5) * side / rows) for i in range(groups)], float)
        self.wp = rng.uniform(0, side, (groups, 2)); self.spd = rng.uniform(*speed, groups)
        self.speed_range = speed; self.radius = radius; self.member_speed = member_speed
        self.off = self._disk(N); self.owp = self._disk(N)
        self.ospd = rng.uniform(0.5, member_speed, N)

    def step(self):
        d = self.wp - self.ref; dist = np.linalg.norm(d, axis=1)
        arrive = dist <= self.spd
        self.ref = np.where(arrive[:, None], self.wp, self.ref + d / np.maximum(dist, 1e-9)[:, None] * self.spd[:, None])
        for g in np.flatnonzero(arrive):
            self.wp[g] = self.rng.uniform(0, self.side, 2); self.spd[g] = self.rng.uniform(*self.speed_range)
        # members follow random waypoints inside the group disk (standard RPGM)
        d = self.owp - self.off; dist = np.linalg.norm(d, axis=1); arrive = dist <= self.ospd
        self.off = np.where(arrive[:, None], self.owp, self.off + d / np.maximum(dist, 1e-9)[:, None] * self.ospd[:, None])
        k = int(arrive.sum())
        if k:
            self.owp[arrive] = self._disk(k); self.ospd[arrive] = self.rng.uniform(0.5, self.member_speed, k)
        return self.positions()

    def _disk(self, k):
        ang = self.rng.uniform(0, 2 * np.pi, k); rad = self.radius * np.sqrt(self.rng.uniform(0, 1, k))
        return np.c_[rad * np.cos(ang), rad * np.sin(ang)]

    def positions(self):
        return np.clip(self.ref[self.gid] + self.off, 0, self.side)


class GaussMarkov:
    def __init__(self, N, side, rng, alpha=0.85, mean_speed=5.0, sigma=1.5):
        self.N, self.side, self.rng = N, side, rng
        self.xy = _grid(N, side, rng)
        self.alpha, self.ms, self.sigma = alpha, mean_speed, sigma
        self.speed = np.full(N, mean_speed); self.dir = rng.uniform(0, 2 * np.pi, N); self.mdir = self.dir.copy()

    def step(self):
        a, s = self.alpha, math.sqrt(1 - self.alpha ** 2)
        self.speed = np.clip(a * self.speed + (1 - a) * self.ms + s * self.sigma * self.rng.normal(size=self.N), 0, 3 * self.ms)
        self.dir = a * self.dir + (1 - a) * self.mdir + s * 0.5 * self.rng.normal(size=self.N)
        self.xy += np.c_[self.speed * np.cos(self.dir), self.speed * np.sin(self.dir)]
        # reflect at the boundary and steer the mean direction back inside
        for k in range(2):
            lo = self.xy[:, k] < 0; hi = self.xy[:, k] > self.side
            self.xy[lo, k] *= -1; self.xy[hi, k] = 2 * self.side - self.xy[hi, k]
            if k == 0: self.dir[lo | hi] = np.pi - self.dir[lo | hi]
            else: self.dir[lo | hi] = -self.dir[lo | hi]
            self.mdir[lo | hi] = self.dir[lo | hi]
        return self.xy.copy()

    def positions(self):
        return self.xy.copy()


class GilbertElliott:
    def __init__(self, N, rng, bad_fraction, mean_bad=5.0):
        self.rng = rng; self.p_bg = 1.0 / mean_bad
        self.p_gb = bad_fraction * self.p_bg / (1 - bad_fraction)
        u = rng.random((N, N)); self.bad = np.triu(u < bad_fraction, 1)  # stationary start

    def step(self):
        u = self.rng.random(self.bad.shape)
        self.bad = np.triu(np.where(self.bad, u >= self.p_bg, u < self.p_gb), 1)
        return self.bad | self.bad.T


SCENARIOS = {
    # name: (mobility, radius m, bad fraction)
    'rpgm_ge05': ('rpgm', 500.0, 0.05),
    'rpgm_ge10': ('rpgm', 500.0, 0.10),
    'gm_ge05': ('gm', 650.0, 0.05),
}


RPGM_KW = {'radius': 450.0, 'member_speed': 5.0}


def trace(scenario, block, N=100, ticks=301):
    """Yield (t, positions, adjacency) for t = 0..ticks-1 (1-s ticks)."""
    mob, r, bad = SCENARIOS[scenario]
    side = 370 * math.sqrt(N)
    m_rng, l_rng = rng_for(scenario, block, 'mobility'), rng_for(scenario, block, 'links')
    model = RPGM(N, side, m_rng, **RPGM_KW) if mob == 'rpgm' else GaussMarkov(N, side, m_rng)
    links = GilbertElliott(N, l_rng, bad)
    xy = model.positions(); out = []
    for t in range(ticks):
        if t: xy = model.step()
        down = links.step()
        dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        a = (dist <= r) & ~down; np.fill_diagonal(a, False)
        out.append((t, xy.copy(), a))
    return out
