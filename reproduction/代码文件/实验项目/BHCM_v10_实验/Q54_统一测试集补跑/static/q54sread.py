"""Q54 static offline readout. Fixed seeds, fixed tau, aggregate output only."""
import argparse, copy, hashlib, json, math, os, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import norm
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
Q54 = HERE.parent
CFG = json.loads((HERE/'config_static.json').read_text(encoding='utf-8'))
B = 10000; SEED = 20261028; ALPHA = .05
SEED_G = 20261029; SEED_TAU = 20261030
DELTA = .005; RATE_MARGIN = -.02
T = 30.; MAIN = 30.; READ = (1.,5.,10.,30.)
MAIN_SIZES = (100,200,400); EXTRA_SIZES = (500,); SIZES = MAIN_SIZES+EXTRA_SIZES
OPP = ('J1','J2','J3','J4'); NEW = ('G',)
SEGS = ((None,1.),(1.,2.),(2.,5.),(5.,10.),(10.,20.),(20.,30.))
W_FULL = 6.7
C_N = dict(zip(SIZES, ('#9ecae1','#4292c6','#08519c','#08306b')))
OUT = str(Q54/'figures')
LABELS = dict(tcpu=('CPU time (s, log scale)','CPU 时间（秒，对数刻度）'),
              gap=(r'$\bar h(t)-\bar h(30)$',r'$\bar h(t)-\bar h(30)$'),
              start=('start','起点'),period=('Period','时段'),
              drop=(r'Mean decrease of $\bar h$',r'$\bar h$ 的平均下降'),
              improving=('Instances still improving (%)','仍有改进的实例（%）'))

def cluster_bca(pairs, alpha=ALPHA, nulls=(0.,), seed=SEED):
    """pairs: (cluster, value). Estimate = mean over units; BCa over clusters; range at level 1 - alpha; for each null
    value m the one-sided tail shares P(theta <= m) and P(theta >= m) by inverting the BCa construction."""
    if not pairs: return dict(n=0, clusters=0, mean=None, lo=None, hi=None, below={}, above={})
    by = defaultdict(list)
    for c, d in pairs: by[c].append(float(d))
    keys = sorted(by); s = np.array([sum(by[k]) for k in keys]); n = np.array([len(by[k]) for k in keys], float); G = len(keys)
    est = float(s.sum() / n.sum()); out = dict(n=int(n.sum()), clusters=G, mean=est, lo=None, hi=None, below={}, above={})
    if G < 2: return out
    rng = np.random.default_rng(seed); th = np.empty(B)
    for i in range(0, B, 1000):
        idx = rng.integers(0, G, (min(1000, B - i), G)); th[i:i + len(idx)] = s[idx].sum(1) / n[idx].sum(1)
    if np.ptp(th) < 1e-14:
        out.update(lo=est, hi=est)
        for m in nulls: out['below'][m] = 1. if est <= m else 0.; out['above'][m] = 1. if est >= m else 0.
        return out
    jk = np.array([(s.sum() - s[g]) / (n.sum() - n[g]) for g in range(G)]); d = jk.mean() - jk
    den = 6 * float(np.sum(d * d)) ** 1.5; acc = float(np.sum(d ** 3)) / den if den > 0 else 0.
    prop = float(np.mean(th < est) + .5 * np.mean(th == est)); prop = min(max(prop, .5 / B), 1 - .5 / B); z0 = norm.ppf(prop)

    def qt(a):
        z = norm.ppf(a); return float(np.quantile(th, norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))))
    out.update(lo=qt(alpha / 2), hi=qt(1 - alpha / 2))
    for m in nulls:
        g0 = float(np.mean(th <= m)); g0 = min(max(g0, .5 / B), 1 - .5 / B); w = norm.ppf(g0) - z0
        y = w / (1 + acc * w); z = y - z0; out['below'][m] = float(norm.cdf(z)); out['above'][m] = float(1 - norm.cdf(z))
    return out


def holm(ps):
    out = [None] * len(ps); valid = sorted((p, i) for i, p in enumerate(ps) if p is not None); prev = 0.
    for r, (p, i) in enumerate(valid):
        prev = max(prev, min(1., p * (len(valid) - r))); out[i] = prev
    return out


def get(r, arm, t):
    if arm == 'B3E+':
        x = next(z for z in r[arm]['readings'] if z['t_read'] == t); ok = bool(x['legal'] and x['Kstar_hit'])
        return dict(ok=ok, hbar=x['hbar'] if ok else None, J=x.get('J'))
    x = next((z for z in r[arm]['readings'] if z['t_read'] == t), None)
    if x is None: return None
    x = x['native']; ok = bool(x.get('legal') and x.get('Kstar_hit')); return dict(ok=ok, hbar=x.get('hbar') if ok else None, J=x.get('J'))


def compare(rs, opp, t):
    p1, p2, only_a, only_b, both = [], [], 0, 0, 0
    for r in rs:
        a, b = get(r, 'B3E+', t), get(r, opp, t)
        if b is None: continue
        p1.append((r['graph'], float(a['ok']) - float(b['ok'])))
        only_a += a['ok'] and not b['ok']; only_b += b['ok'] and not a['ok']
        if a['ok'] and b['ok']: both += 1; p2.append((r['graph'], a['hbar'] - b['hbar']))
    return p1, p2, dict(n=len(p1), both=both, only_B3Ep=only_a, only_opp=only_b,
                        legal_B3Ep=sum(get(r, 'B3E+', t)['ok'] for r in rs if get(r, opp, t) is not None),
                        legal_opp=sum(get(r, opp, t)['ok'] for r in rs if get(r, opp, t) is not None))


def verdict(er, low_good, margin):
    if low_good: better, ok, worse = er['hi'] < 0, er['hi'] < margin, er['lo'] > margin
    else: better, ok, worse = er['lo'] > 0, er['lo'] > margin, er['hi'] < margin
    return better, ok, worse


def name_of(better, ok, worse, low_good):
    return ('better' if low_good else 'higher') if better else 'non-inferior' if ok else ('worse' if low_good else 'lower') if worse else 'not shown non-inferior'


def specs_for(rs, sizes, t=MAIN):
    out = []
    for N in sizes:
        sub = [r for r in rs if r['N'] == N]
        for o in OPP:
            p1, p2, counts = compare(sub, o, t)
            out.append(dict(test=f'N{N} {o} hbar', N=N, opp=o, pairs=p2, low_good=True, margin=DELTA, counts=counts))
            out.append(dict(test=f'N{N} {o} share', N=N, opp=o, pairs=p1, low_good=False, margin=RATE_MARGIN, counts=counts))
    return out


def main_tests(rs):
    sp = specs_for(rs, MAIN_SIZES); m = len(sp)
    est = [cluster_bca(s['pairs'], nulls=(0., s['margin'])) for s in sp]
    # primary p: hbar -> superiority (P(theta >= 0)), share -> non-inferiority (P(theta <= margin)); two-sided style as Q24
    pp = []
    for e, s in zip(est, sp):
        if e['mean'] is None or s['margin'] not in e['above']: pp.append(None); continue
        pp.append(min(1., 2 * e['above'][0.]) if s['low_good'] else min(1., 2 * e['below'][s['margin']]))
    order = sorted(range(m), key=lambda i: pp[i] if pp[i] is not None else 9.); ph = holm(pp)
    levels = [None] * m; stopped = [False] * m; ok_so_far = True
    for rank, i in enumerate(order):
        levels[i] = ALPHA / (m - rank); stopped[i] = not ok_so_far
        ok_so_far = ok_so_far and ph[i] is not None and ph[i] < ALPHA
    tests = []
    for i, s in enumerate(sp):
        e = est[i]
        if pp[i] is None: tests.append(dict(test=s['test'], verdict='no data or fewer than 2 graphs', n=e['n'], counts=s['counts'])); continue
        er = cluster_bca(s['pairs'], alpha=levels[i], nulls=(0., s['margin']))
        better, ok, worse = verdict(er, s['low_good'], s['margin'])
        if stopped[i]: better = ok = False
        tests.append(dict(test=s['test'], N=s['N'], opp=s['opp'], estimate=e['mean'], lo=er['lo'], hi=er['hi'], level=levels[i], margin=s['margin'],
                          p_primary=pp[i], p_holm=ph[i], holm_rank=order.index(i) + 1, holm_stopped=stopped[i], n=e['n'], clusters=e['clusters'],
                          verdict=name_of(better, ok, worse, s['low_good']), counts=s['counts']))
    wording = {}
    for N in MAIN_SIZES:
        tt = [t for t in tests if t.get('N') == N]
        hb = [t for t in tt if t['test'].endswith('hbar')]; sh = [t for t in tt if t['test'].endswith('share')]
        wording[N] = dict(all_better=len(hb) == 4 and all(t['verdict'] == 'better' for t in hb),
                          shares_ok=len(sh) == 4 and all(t['verdict'] in ('higher', 'non-inferior') for t in sh),
                          hbar={t['opp']: t['verdict'] for t in hb}, share={t['opp']: t['verdict'] for t in sh})
        wording[N]['better_than_four'] = wording[N]['all_better'] and wording[N]['shares_ok']
    return tests, wording


def plain_tests(rs, sizes, opps=OPP, t=MAIN):
    out = []
    for N in sizes:
        sub = [r for r in rs if r['N'] == N]
        for o in opps:
            p1, p2, counts = compare(sub, o, t)
            for kind, pairs, low_good, margin in (('hbar', p2, True, DELTA), ('share', p1, False, RATE_MARGIN)):
                e = cluster_bca(pairs, nulls=(0., margin))
                if e['lo'] is None: out.append(dict(test=f'N{N} {o} {kind} {t:g}s', verdict='no data or fewer than 2 graphs', n=e['n'], counts=counts)); continue
                out.append(dict(test=f'N{N} {o} {kind} {t:g}s', estimate=e['mean'], lo=e['lo'], hi=e['hi'], n=e['n'], clusters=e['clusters'],
                                verdict=name_of(*verdict(e, low_good, margin), low_good), counts=counts))
    return out


def b30(r):
    x = next(z for z in r['B3E+']['readings'] if z['t_read'] == T)
    return bool(x['legal'] and x['Kstar_hit']), x.get('hbar')


def stop(r, tau):
    """(stop time, hbar, reason) of B3E+tau on row r, or None when B3E+ has no legal K* result at 30 s."""
    ok, h30 = b30(r)
    if not ok: return None
    tl = r['B3E+']['timeline']; floor = r['N'] - r['Kstar']
    for k, e in enumerate(tl):
        if e['t'] > T: prev = tl[k - 1]; return T, prev['J'] / floor, 'cap'
        if e['J'] == floor: return e['t'], e['J'] / floor, 'bound'
        nxt = tl[k + 1]['t'] if k + 1 < len(tl) else math.inf
        if e['t'] + tau < nxt:
            ts = e['t'] + tau
            return (T, e['J'] / floor, 'cap') if ts > T else (ts, e['J'] / floor, 'stall')
    return T, tl[-1]['J'] / floor, 'cap'                      # tau = inf and the record ends before 30 s


def opp(r, o):
    x = next((z for z in r[o]['readings'] if z['t_read'] == T), None)
    if x is None: return None
    x = x['native']; ok = bool(x.get('legal') and x.get('Kstar_hit')); return ok, (x.get('hbar') if ok else None)


def holm_tests(specs, seed):
    """Q25 analyze.main_tests with the seed passed through; specs: dict(test, pairs, low_good, margin, ...)."""
    m = len(specs); est = [cluster_bca(s['pairs'], nulls=(0., s['margin']), seed=seed) for s in specs]; pp = []
    for e, s in zip(est, specs):
        if e['mean'] is None or s['margin'] not in e['above']: pp.append(None); continue
        p = s.get('order_null', 0. if s['low_good'] else s['margin'])
        pp.append(min(1., 2 * (e['above'][p] if s['low_good'] else e['below'][p])))
    order = sorted(range(m), key=lambda i: pp[i] if pp[i] is not None else 9.); ph = holm(pp)
    levels = [None] * m; stopped = [False] * m; ok_so_far = True
    for rank, i in enumerate(order):
        levels[i] = ALPHA / (m - rank); stopped[i] = not ok_so_far
        ok_so_far = ok_so_far and ph[i] is not None and ph[i] < ALPHA
    out = []
    for i, s in enumerate(specs):
        er = cluster_bca(s['pairs'], alpha=levels[i], nulls=(0., s['margin']), seed=seed)
        if s['low_good']: better, ok, worse = er['hi'] < 0, er['hi'] < s['margin'], er['lo'] > s['margin']
        else: better, ok, worse = er['lo'] > 0, er['lo'] > s['margin'], er['hi'] < s['margin']
        if stopped[i]: better = ok = False
        v = ('better' if s['low_good'] else 'higher') if better else 'non-inferior' if ok else ('worse' if s['low_good'] else 'lower') if worse else 'not shown non-inferior'
        out.append(dict(test=s['test'], estimate=est[i]['mean'], lo=er['lo'], hi=er['hi'], level=levels[i], holm_rank=order.index(i) + 1,
                        holm_stopped=stopped[i], p_holm=ph[i], n=est[i]['n'], clusters=est[i]['clusters'], verdict=v))
    return out


def pairs_vs(rs, o, tau):
    p1, p2 = [], []
    for r in rs:
        b = opp(r, o)
        if b is None: continue
        s = stop(r, tau); a_ok = s is not None
        p1.append((r['graph'], float(a_ok) - float(b[0])))
        if a_ok and b[0]: p2.append((r['graph'], s[1] - b[1]))
    return p1, p2


def loss_pairs(rs, tau):
    return [(r['graph'], stop(r, tau)[1] - b30(r)[1]) for r in rs if stop(r, tau) is not None]


def load_records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def hbar_at(inst, t):
    """hbar at CPU time t, or nan before the start solution exists."""
    i = np.searchsorted(inst['t'], t, side='right') - 1
    return inst['h'][i] if i >= 0 else np.nan


def hbar_eff(inst, t):
    """Same, but before the start solution exists the start value is used (no improvement can happen then)."""
    return inst['h'][0] if t is None or t < inst['t'][0] else hbar_at(inst, t)


def bca(pairs, alpha=ALPHA, nulls=(0.,)):
    return cluster_bca(pairs,alpha=alpha,nulls=nulls,seed=SEED_G)


def g_compare(rs, arm_a, opp, t):
    p1, p2, only_a, only_b, both = [], [], 0, 0, 0
    for r in rs:
        a, b = get(r, arm_a, t), get(r, opp, t)
        if a is None or b is None: continue
        p1.append((r['graph'], float(a['ok']) - float(b['ok'])))
        only_a += a['ok'] and not b['ok']; only_b += b['ok'] and not a['ok']
        if a['ok'] and b['ok']: both += 1; p2.append((r['graph'], a['hbar'] - b['hbar']))
    return p1, p2, dict(n=len(p1), both=both, only_first=only_a, only_opp=only_b,
                        legal_first_count=sum(get(r, arm_a, t)['ok'] for r in rs if get(r, opp, t) is not None and get(r, arm_a, t) is not None),
                        legal_opp_count=sum(get(r, opp, t)['ok'] for r in rs if get(r, opp, t) is not None and get(r, arm_a, t) is not None))


def main_g_tests(rs):
    sp = []
    for N in MAIN_SIZES:
        sub = [r for r in rs if r['N'] == N]
        for o in NEW:
            p1, p2, counts = g_compare(sub, 'B3E+', o, MAIN)
            sp.append(dict(test=f'N{N} {o} hbar', N=N, opp=o, pairs=p2, low_good=True, margin=DELTA, counts=counts))
            sp.append(dict(test=f'N{N} {o} share', N=N, opp=o, pairs=p1, low_good=False, margin=RATE_MARGIN, counts=counts))
    m = len(sp); est = [bca(s['pairs'], nulls=(0., s['margin'])) for s in sp]; pp = []
    for e, s in zip(est, sp):
        if e['mean'] is None or s['margin'] not in e['above']: pp.append(None); continue
        pp.append(min(1., 2 * e['above'][0.]) if s['low_good'] else min(1., 2 * e['below'][s['margin']]))
    order = sorted(range(m), key=lambda i: pp[i] if pp[i] is not None else 9.); ph = holm(pp)
    levels = [None] * m; stopped = [False] * m; ok_so_far = True
    for rank, i in enumerate(order):
        levels[i] = ALPHA / (m - rank); stopped[i] = not ok_so_far
        ok_so_far = ok_so_far and ph[i] is not None and ph[i] < ALPHA
    tests = []
    for i, s in enumerate(sp):
        e = est[i]
        if pp[i] is None: tests.append(dict(test=s['test'], verdict='no data or fewer than 2 graphs', n=e['n'], counts=s['counts'])); continue
        er = bca(s['pairs'], alpha=levels[i], nulls=(0., s['margin']))
        better, ok, worse = verdict(er, s['low_good'], s['margin'])
        if stopped[i]: better = ok = False
        tests.append(dict(test=s['test'], N=s['N'], opp=s['opp'], estimate=e['mean'], lo=er['lo'], hi=er['hi'], level=levels[i], margin=s['margin'],
                          p_primary=pp[i], p_holm=ph[i], holm_rank=order.index(i) + 1, holm_stopped=stopped[i], n=e['n'], clusters=e['clusters'],
                          verdict=name_of(better, ok, worse, s['low_good']), counts=s['counts']))
    return tests


def g_plain(rs, first, opps, sizes, t=MAIN):
    out = []
    for N in sizes:
        sub = [r for r in rs if r['N'] == N]
        for o in opps:
            p1, p2, counts = g_compare(sub, first, o, t)
            for kind, pairs, low_good, margin in (('hbar', p2, True, DELTA), ('share', p1, False, RATE_MARGIN)):
                e = bca(pairs, nulls=(0., margin))
                if e['lo'] is None: out.append(dict(test=f'N{N} {first}-{o} {kind} {t:g}s', verdict='no data', n=e['n'], counts=counts)); continue
                out.append(dict(test=f'N{N} {first}-{o} {kind} {t:g}s', estimate=e['mean'], lo=e['lo'], hi=e['hi'], n=e['n'], clusters=e['clusters'],
                                verdict=name_of(*verdict(e, low_good, margin), low_good), counts=counts,
                                tighter=sum(x < -1e-12 for _, x in pairs) if kind == 'hbar' else None, looser=sum(x > 1e-12 for _, x in pairs) if kind == 'hbar' else None))
    return out


def tr(k, zh):
    return LABELS[k][1 if zh else 0]


def style(zh):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': ['Palatino Linotype', 'SimSun'] if zh else ['Palatino Linotype'],
        'mathtext.fontset': 'custom', 'mathtext.rm': 'SimSun' if zh else 'Palatino Linotype',
        'mathtext.it': 'Palatino Linotype:italic', 'mathtext.bf': 'Palatino Linotype:bold', 'mathtext.fallback': 'stix',
        'axes.unicode_minus': False, 'font.size': 8, 'axes.labelsize': 8,
        'axes.titlesize': 8.5, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5,
        'ytick.major.size': 2.5, 'lines.linewidth': 1.2, 'lines.markersize': 4, 'legend.frameon': False,
        'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'pdf.fonttype': 42,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#e6e6e6', 'grid.linewidth': .5, 'axes.axisbelow': True})


def tag(ax, s):
    ax.set_title('(%s)' % s, loc='left', fontweight='bold', pad=4)


def zhfont(fig):
    """mathtext has no font fallback, so a label with both math and Chinese is set in SimSun as a whole."""
    import matplotlib
    for t in fig.findobj(matplotlib.text.Text):
        if '$' in t.get_text() and re.search(r'[一-鿿　-〿＀-￯]', t.get_text()):
            t.set_fontfamily('SimSun')


def save(fig, k, zh):
    import matplotlib.pyplot as plt
    zhfont(fig)
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, 'fig%s_%s' % (k, 'zh' if zh else 'en'))
    fig.savefig(base + '.pdf', bbox_inches='tight', pad_inches=.02)
    fig.savefig(base + '.png', bbox_inches='tight', pad_inches=.02, dpi=200)
    plt.close(fig)


def timeline_gap(rs):
    """Mean of hbar(t) - hbar(30 s) over the legal instances, as in plot_b3ep_timeline.py (read only)."""
    grid = np.logspace(np.log10(.1), np.log10(30.), 240)
    data = {N: [] for N in SIZES}
    for r in rs:
        b = r['B3E+']
        if 'timeline' not in b:
            continue
        x30 = next(z for z in b['readings'] if z['t_read'] == 30.)
        if not (x30['legal'] and x30['Kstar_hit']):
            continue
        t = np.array([e['t'] for e in b['timeline']]); h = np.array([e['J'] for e in b['timeline']], float) / (r['N'] - r['Kstar'])
        idx = np.searchsorted(t, grid, side='right') - 1
        hg = np.where(idx >= 0, h[np.maximum(idx, 0)], np.nan)
        h30 = h[np.searchsorted(t, 30., side='right') - 1]
        data[r['N']].append(hg - h30)
    out = {}
    for N in SIZES:
        g = np.array(data[N]); have = ~np.isnan(g)
        out[N] = (len(g), np.where(have.mean(0) >= .95, np.nanmean(g, 0), np.nan))
    return grid, out


def fig61(zh, tl, segments):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    grid, gap = tl
    seg = {}
    for r in segments:
        seg.setdefault(int(r['N']), []).append((float(r['mean_drop']), 100 * float(r['share_improving'])))
    labels = [tr('start', zh) + '–1', '1–2', '2–5', '5–10', '10–20', '20–30']
    fig, ax = plt.subplots(1, 3, figsize=(W_FULL, 2.15), gridspec_kw=dict(width_ratios=(1.05, 1, 1)))
    for N in SIZES:
        ax[0].plot(grid, gap[N][1], color=C_N[N], label='$N$=%d' % N)
    ax[0].set_xscale('log'); ax[0].set_xticks([.1, .3, 1, 3, 10, 30]); ax[0].set_xticklabels(['0.1', '0.3', '1', '3', '10', '30'])
    ax[0].set_xlabel(tr('tcpu', zh)); ax[0].set_ylabel(tr('gap', zh)); ax[0].set_ylim(bottom=0)
    ax[0].legend(loc='upper right')
    w = .2
    for k, N in enumerate(SIZES):
        x = np.arange(6) + (k - 1.5) * w
        ax[1].bar(x, [d for d, _ in seg[N]], w * .92, color=C_N[N], label='$N$=%d' % N)
        ax[2].bar(x, [s for _, s in seg[N]], w * .92, color=C_N[N], label='$N$=%d' % N)
    for a in ax[1:]:
        a.set_xticks(range(6)); a.set_xticklabels(labels, rotation=30, ha='right'); a.set_xlabel(tr('period', zh) + (' (s)' if not zh else '（秒）'))
    ax[1].set_ylabel(tr('drop', zh)); ax[2].set_ylabel(tr('improving', zh)); ax[2].set_ylim(0, 100)
    for a, s in zip(ax, 'abc'):
        tag(a, s)
    zhfont(fig); fig.tight_layout(w_pad=1.2)
    save(fig, '6-1', zh)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest_rows():
    return [r for name in ('manifest_q51.json','manifest_q53.json')
            for r in json.loads((HERE/name).read_text(encoding='utf-8'))['rows']]


def load_combined(raw):
    manifests={r['id']:r for r in manifest_rows() if not r['ruled_out']}
    records=[]; paths={}; conditions={}
    for n,group,count in ((51,'A',600),(53,'B',525)):
        directory=ROOT/('Q51_静态分簇最优差距与簇数敏感性' if n==51 else 'Q53_400与500架精确模型度量')
        old=[r for r in load_records(directory/'server_pull/all/raw/formal/results.jsonl') if r['kind']=='H']
        new=load_records(Path(raw)/group/'results.jsonl')
        ids={r['id'] for r in manifests.values() if r['N'] in CFG['groups'][group]['sizes']}
        assert len(old)==len(new)==count and {r['id'] for r in old}=={r['id'] for r in new}==ids
        by={r['id']:r for r in new}
        for r in old:
            extra=by[r['id']]; row=manifests[r['id']]
            assert extra['instance_sha256']==row['sha256']
            p=directory/'server_pull/all/inputs/test'/Path(row['path']).name
            assert sha(p)==row['sha256']; paths[r['id']]=p
            for arm in extra['arm_order']: r[arm]=extra[arm]
            records.append(r)
        arms=new[0]['arm_order']
        conditions[group]=dict(processes=CFG['groups'][group]['processes'],cores=CFG['groups'][group]['cores'],
                               max_cpu_s={a:max(r[a]['cpu_s'] for r in new) for a in arms},
                               max_rss_kb=max(r['max_rss_kb'] for r in new),
                               excluded_by_N={str(N):sum(r['N']==N and r['ruled_out'] for r in manifest_rows()) for N in CFG['groups'][group]['sizes']})
    assert len(records)==1125
    return sorted(records,key=lambda r:r['id']),paths,conditions


def segments_of(rs):
    rows=[]
    for N in SIZES:
        insts=[]
        for r in rs:
            if r['N']!=N or not b30(r)[0]: continue
            tl=r['B3E+']['timeline']
            inst=dict(t=np.array([e['t'] for e in tl]),h=np.array([e['J'] for e in tl])/(r['N']-r['Kstar']))
            for x in r['B3E+']['readings']:
                if x['legal'] and x['Kstar_hit']: assert abs(hbar_at(inst,x['t_read'])-x['hbar'])<=1e-12
            insts.append(inst)
        h30=np.array([hbar_at(i,30.) for i in insts]); total=np.array([hbar_eff(i,None) for i in insts])-h30
        for a,b in SEGS:
            d=np.array([hbar_eff(i,a)-hbar_eff(i,b) for i in insts])
            moved=np.array([np.any((i['t']>(a if a is not None else -1.)) & (i['t']<=b) & (np.arange(len(i['t']))>0)) for i in insts])
            rows.append(dict(N=N,segment=[a,b],instances=len(insts),mean_drop=float(d.mean()),
                             share_of_total=float(d.sum()/total.sum()) if total.sum() else 0.,
                             instances_improving=int(moved.sum()),share_improving=float(moved.mean())))
    return rows


def shape(rs,paths):
    acc=defaultdict(lambda:defaultdict(list))
    for r in rs:
        with np.load(paths[r['id']],allow_pickle=False) as z: a=np.asarray(z['adjacency'],bool)
        u,w=np.nonzero(np.triu(a,1))
        for arm in ('B3E+',)+OPP+('G',):
            if not r[arm]['saved30']['legal']: continue
            cl=r[arm]['saved30']['clusters']; owner=np.empty(len(a),int)
            for i,(_,ms) in enumerate(cl): owner[ms]=i
            acc[r['N']][arm].append(int(np.sum(owner[u]!=owner[w])))
    means={N:{a:float(np.mean(v)) for a,v in d.items()} for N,d in acc.items()}
    return {str(N):dict(mean_cut_edges=d,ratio_to_algorithm1={a:d[a]/d['B3E+'] for a in OPP+('G',)}) for N,d in means.items()}


def estimate_row(label,pairs,seed):
    e=cluster_bca(pairs,nulls=(0.,DELTA),seed=seed)
    return dict(test=label,estimate=e['mean'],lo=e['lo'],hi=e['hi'],n=e['n'],clusters=e['clusters'],
                verdict=name_of(*verdict(e,True,DELTA),True),level=.05,seed=seed)


def static_summary(rs,paths,conditions):
    s1,_=main_tests(rs); s2=main_g_tests(rs)
    specs=[]
    for N in MAIN_SIZES:
        sub=[r for r in rs if r['N']==N]
        for arm in OPP: specs.append(dict(test=f'N{N} {arm} hbar',pairs=pairs_vs(sub,arm,7.)[1],low_good=True,margin=DELTA))
        specs.append(dict(test=f'N{N} loss',pairs=loss_pairs(sub,7.),low_good=True,margin=DELTA,order_null=DELTA))
    s3=holm_tests(specs,SEED_TAU)
    for t in s3:
        if t['test'].endswith('loss'): t['verdict']='loss < 0.005' if t['verdict'] in ('better','non-inferior') else 'not shown < 0.005'
    s4=[t for t in plain_tests(rs,(500,)) if ' hbar ' in t['test']]
    s4 += [t for t in g_plain(rs,'B3E+',('G',),(500,)) if ' hbar ' in t['test']]
    s4 += [estimate_row('N500 loss',loss_pairs([r for r in rs if r['N']==500],7.),SEED_TAU)]
    s4 += [estimate_row(f'N{N} G tau7',pairs_vs([r for r in rs if r['N']==N],'G',7.)[1],SEED_TAU) for N in SIZES]
    for sec in (1.,5.,10.): s4 += [dict(t,seed=SEED_G) for t in g_plain(rs,'B3E+',('G',),SIZES,sec) if ' hbar ' in t['test']]
    j2q21=[dict(t,seed=SEED) for t in plain_tests(rs,SIZES,('J2q21',)) if ' hbar ' in t['test']]
    s4 += j2q21
    assert [len(x) for x in (s1,s2,s3,s4)]==[24,6,15,26]
    statements=[dict(row,group=group,descriptive=group=='S4') for group,rows in (('S1',s1),('S2',s2),('S3',s3),('S4',s4)) for row in rows]
    counts={}; times={}; baseline={}; exclusive={}; invariance={}
    for N in SIZES:
        sub=[r for r in rs if r['N']==N]; legal=[r for r in sub if b30(r)[0]]
        counts[str(N)]={a:sum(get(r,a,30.)['ok'] for r in sub) for a in ('B3E+',)+OPP+('G',)}
        counts[str(N)]['instances']=len(sub)
        baseline[str(N)]=float(np.mean([b30(r)[1] for r in legal]))
        exclusive[str(N)]={a:compare(sub,a,30.)[2]['only_opp'] for a in OPP+('G',)}
        st=[stop(r,7.) for r in legal]; reasons=Counter(s[2] for s in st)
        loss=next(t for t in (s3 if N in MAIN_SIZES else s4) if t['test']==f'N{N} loss')
        times[str(N)]=dict(n=len(st),mean=float(np.mean([s[0] for s in st])),
                           mean_without_rule=float(np.mean([stop(r,math.inf)[0] for r in legal])),
                           reasons={k:reasons[k] for k in ('stall','bound','cap')},loss=loss)
        invariance[str(N)]=dict(instances=len(sub),legal_unchanged=all((stop(r,7.) is not None)==b30(r)[0] for r in sub),
                                cluster_count_unchanged=all(next(x for x in r['B3E+']['readings'] if x['t_read']==30)['K']==r['Kstar'] for r in legal))
    clipped=copy.deepcopy(rs)
    for r in clipped:
        tl=[e for e in r['B3E+']['timeline'] if e['t']<=24]
        x=next(x for x in r['B3E+']['readings'] if x['t_read']==30)
        x.update(legal=bool(tl),Kstar_hit=bool(tl),J=tl[-1]['J'] if tl else None,hbar=tl[-1]['J']/(r['N']-r['Kstar']) if tl else None)
    c1,_=main_tests(clipped); c2=main_g_tests(clipped)
    changed=[a['test'] for a,b in zip(s1+s2,c1+c2) if a['test'].endswith('hbar') and a['verdict']!=b['verdict']]
    grid,gaps=timeline_gap(rs)
    out=dict(statements=statements,counts=counts,baseline_hbar=baseline,only_opponent_legal=exclusive,
             stop_times=times,invariance=invariance,segments=segments_of(rs),shape=shape(rs,paths),
             j2q21=j2q21,read24=dict(changed=bool(changed),items=changed),running_conditions=conditions,
             timeline=dict(grid=grid.tolist(),by_N={str(n):dict(instances=v[0],gap=[None if np.isnan(x) else float(x) for x in v[1]]) for n,v in gaps.items()}))
    out['j2q21_range_sentence']=('仍比它少 '+f"{min(abs(t['estimate']) for t in j2q21):.4f}–{max(abs(t['estimate']) for t in j2q21):.4f}"
                                 if all(t['hi']<0 for t in j2q21) else '按规模分别列出配对差和区间，不使用绝对值范围。')
    out['table3_note_zh']='J1–J4 使用 24 项 Holm 族，G 单独使用 6 项 Holm 族。'+ '；'.join(t['test']+'：'+t['verdict'] for t in s1+s2 if t['test'].endswith('hbar'))+'。'
    out['table3_note_en']='J1–J4 use a family of 24 Holm comparisons; G uses a separate family of 6. '+ '; '.join(t['test']+': '+t['verdict'] for t in s1+s2 if t['test'].endswith('hbar'))+'.'
    out['holm_stops']={g:dict(first_failed=next((t['test'] for t in sorted(ts,key=lambda x:x['holm_rank']) if t['p_holm']>=ALPHA),None),
                                 later_stopped=[t['test'] for t in ts if t['holm_stopped']]) for g,ts in (('S1',s1),('S2',s2),('S3',s3))}
    return out


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def interval(row,field='estimate'):
    return f"{row[field]:.4f} [{row['lo']:.4f}, {row['hi']:.4f}]"


def report_tables(s,d):
    sections=[]
    sections.append('**表 2（Z）**\n\n'+table(['$N$','平均用时（秒）加规则 / 不加','$\\bar h$ 的增加（95% 置信区间）','停止原因：停滞 / 达到 $N-K$ / 用满 $T_{\\max}$'],
        [[n,f"{v['mean']:.2f} / {v['mean_without_rule']:.2f}",interval(v['loss']),' / '.join(str(v['reasons'][k]) for k in ('stall','bound','cap'))] for n,v in s['stop_times'].items()])+'\n\n表注：$N=100$–400 的区间经 Holm 校正，$N=500$ 的区间不校正。')
    ts=s['statements']
    sections.append('**表 3（W）**\n\n'+table(['$N$','算法 1 的 $\\bar h$']+list(OPP)+['G'],
        [[str(n),f"{s['baseline_hbar'][str(n)]:.3f}"]+[interval(next(t for t in ts if t['group'] in ('S1','S2') and t['test']==f'N{n} {a} hbar')) for a in OPP+('G',)] for n in MAIN_SIZES])+'\n\n'+s['table3_note_zh']+'\n\n'+s['table3_note_en'])
    sections.append('**表 4（V）**\n\n'+table(['$N$','实例数','算法 1']+list(OPP)+['G'],[[n]+[v[k] for k in ('instances','B3E+')+OPP+('G',)] for n,v in s['counts'].items()]))
    names=dict(TR='本文方法',R0='R0',R='R',O1='DSWCA',O2n='CWCA-N',O2='CWCA-A',O3n='FWCA-N',O3='FWCA-A')
    arms=tuple(names)
    sections.append('**表 8（D-2）**\n\n'+table(['方法']+[m+' '+n for m in ('M1','M2') for n in ('100','200','400','等权')],
        [[names[a]]+[interval(d['levels'][a][m]['equal_weight' if n=='等权' else 'by_N'][n] if n!='等权' else d['levels'][a][m]['equal_weight'],'D') for m in ('M1','M2') for n in ('100','200','400','等权')] for a in arms]))
    sections.append('**表 9（D-4）**\n\n'+table(['方法']+[m+' '+k for m in ('M1','M2') for k in ('人数不足','人数过多','跳数不合格','不在簇中')],
        [[names[a]]+[f"{d['secondary'][a][m]['unserved_'+k+'_pp']['equal_weight']['D']:.2f}" for m in ('M1','M2') for k in ('small','large','hop','off')] for a in arms]))
    sections.append('**表 10（D-5）**\n\n'+table(['方法']+[m+' '+k for m in ('M1','M2') for k in ('$T$','$T/300$','每时刻迁移')],
        [[names[a]]+[f"{d['secondary'][a][m][k]['equal_weight']['D']:.4f}" for m in ('M1','M2') for k in ('T','T_over_300','changed_per_tick')] for a in arms if a!='R0'])+
        '\n\n四个对手另行运行，计算时间只作描述。The four opponents were run separately, and their computing times are only described.')
    sections.append('**图 2（6-1）图注**\n\n算法 1 的改进过程，合格实例数按规模为 '+ '、'.join(f"{n}：{s['timeline']['by_N'][str(n)]['instances']}" for n in SIZES)+'。')
    rows=[[r['group'],r['test'],interval(r),r['level'] if 'level' in r else .05,r['verdict']] for r in ts]
    for r in d['statements']:
        rows.append([r['group'],r['mobility']+' '+r['comparison']+' '+r['size'] if r['group']=='D1' else r['mobility'],interval(r,'D') if r['group']=='D1' else '',.05 if r['group']=='D1' else '',r['statement']])
    assert len(rows)==129
    sections.append('**语句表**\n\n'+table(['组','项','点估计与区间','alpha','判定'],rows))
    sections.append('**Holm 停止位置**\n\n'+table(['族','首个失败项','后续停止项'],
        [[g,v['first_failed'],'、'.join(v['later_stopped'])] for g,v in s['holm_stops'].items()]))
    body=[]
    def leaves(section,label,value,path):
        if isinstance(value,dict):
            for k,v in value.items(): leaves(section,label,v,path+'.'+str(k))
        elif isinstance(value,list):
            for i,v in enumerate(value): leaves(section,label,v,path+f'[{i}]')
        else: body.append([section,label,value,path])
    for section,label,key in [('6.1.0','实例与合格数','counts'),('6.1.0','静态运行条件','running_conditions'),
                              ('6.1.1','改进时间曲线','segments'),('6.1.1 / 摘要 / 结论','停滞规则','stop_times'),
                              ('6.1.3','算法 1 平均跳数','baseline_hbar'),('6.1.3','对手单侧合格','only_opponent_legal'),
                              ('6.1.3','J2q21 比较','j2q21'),('6.1.3','簇间连边','shape')]:
        leaves(section,label,s[key],'static.'+key)
    for section,label,key in [('6.2.0','起点未分簇','initial_unclustered'),('6.2.0','起点来源分类','start_origin'),
                              ('6.2.0','筛选耗尽','screen_exhausted'),('6.2.1','七种比较最小下端','minimum_lower_end'),
                              ('6.2.1','高于项数','higher_statement_count'),('6.2.2','未服务总量与主要原因','unserved_summary'),
                              ('6.2.2','对手延迟计数','rival_delay'),('6.2.3','时间与迁移比值','ratios'),
                              ('6.2.4','触发运行数','triggered_run_counts'),('6.2.4','重分记录','rebuild'),
                              ('6.2.4','重分次数','rebuild_events'),('6.2.6','两遍之差','TR_rep2_minus_rep1_pp'),
                              ('6.2.6','两遍最大绝对差','TR_repeat_max_abs_pp')]:
        leaves(section,label,d[key],'dynamic.'+key)
    for a in ('TR','R0','R','O1','O2n','O2','O3n','O3','TRnoT','TRnoG','TRnoL','TRnoLS'):
        leaves('6.2 / 摘要 / P7 / 结论',a+' 服务水平',d['levels'][a],'dynamic.levels.'+a)
        leaves('6.2',a+' 次读数',d['secondary'][a],'dynamic.secondary.'+a)
    sections.append('**正文数字表**\n\n'+table(['位置','内容','新值','出处字段'],body))
    sections.append('**24 秒读数**\n\n'+json.dumps(s['read24'],ensure_ascii=False))
    sections.append('**运行条件表**\n\n'+table(['部分','汇总'],[['动态',json.dumps(d['running_conditions'],ensure_ascii=False)],['静态',json.dumps(s['running_conditions'],ensure_ascii=False)]]))
    return '\n\n'.join(sections)+'\n'


def time_trial():
    begin=time.perf_counter(); rs=[]
    man={r['id']:r for r in manifest_rows()}
    for group in ('trial_A','trial_B'):
        rows=load_records(HERE/'raw'/group/'results.jsonl'); rs+=rows
        for r in rows:
            p=ROOT/man[r['id']]['path']; assert sha(p)==man[r['id']]['sha256']
            with np.load(p,allow_pickle=False) as z: z['adjacency']; z['positions']
    elapsed=time.perf_counter()-begin
    pairs=[(r['graph'],r[a]['cpu_s']) for r in rs for a in r['arm_order']]
    begin=time.perf_counter(); cluster_bca(pairs,seed=SEED); boot=time.perf_counter()-begin
    print('STATIC_READ_SECONDS',elapsed,'PROJECTED_SECONDS',elapsed*2250/len(rs))
    print('BCA_SECONDS',boot,'PROJECTED_SECONDS',boot*71*2*100/len(rs))


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    sub.add_parser('time-trial')
    p=sub.add_parser('read'); p.add_argument('--raw',type=Path,default=Q54/'server_pull/all/static/raw')
    a=ap.parse_args()
    if a.cmd=='time-trial': time_trial(); return
    rs,paths,conditions=load_combined(a.raw); out=static_summary(rs,paths,conditions)
    summary=Q54/'summary'; summary.mkdir(exist_ok=True)
    (summary/'static.json').write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf-8')
    dynamic=json.loads((summary/'formal.json').read_text(encoding='utf-8'))
    (summary/'report_tables.md').write_text(report_tables(out,dynamic),encoding='utf-8')
    for zh in (False,True): style(zh); fig61(zh,timeline_gap(rs),out['segments'])
    print('STATIC_SUMMARY_OK','instances',len(rs),'statements',len(out['statements']))


if __name__=='__main__': main()


