"""Bilingual vector plots for Figures 3–7, using the archived Q54 and Q65 summaries."""
import csv, io, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.container import ErrorbarContainer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'tools'))


PAPER = os.path.dirname(HERE)
EXP = os.path.join(PAPER, '代码文件', '实验项目', 'BHCM_v10_实验')
STATIC = os.path.join(EXP, 'Q54_统一测试集补跑', 'summary', 'static.json')
Q65 = os.path.join(EXP, 'Q65_TRrs测试批离线读数', 'summary', 'q65.json')
TRADE = os.path.join(EXP, 'Q65_TRrs测试批离线读数', 'summary', 'q65_tradeoff.csv')
OUT_DRAFT = os.path.join(PAPER, '图件草图_20261110')
OUT_FINAL = os.path.join(HERE, 'figures')
FINAL_NAME = {'draft_fig3_en': 'fig6-11', 'draft_fig4_en': 'fig6-12', 'draft_fig5b_en': 'fig6-13', 'draft_fig6a_en': 'fig6-14',
              'draft_fig7_bars_en': 'fig6-10'}
MODE = {'final': True, 'zh': False}
ZH_TEXT = {
    'Difference in $\\bar h$, partitioning method minus Algorithm 1': '$\\bar h$ 之差，划分方法减算法 1',
    'without stall rule': '不设停滞规则', 'with stall rule': '设停滞规则',
    'Increase of $\\bar h$ with stall rule': '设停滞规则后 $\\bar h$ 的增加',
    'Migration per time step\n$\\Phi_{\\mathrm{step}}$ (UAVs)': '每时刻迁移量 $\\Phi_{\\mathrm{step}}$\n（UAV 数）',
    'M1 (lighter)': 'M1（浅色）', 'M2 (darker)': 'M2（深色）',
    '0 (no migration)': '0（不迁移）',
    'Reference higher': '参照方法更高', 'This paper’s method higher': '本文方法更高',
    'Mean difference': '均值差',
    'Mean hop difference: method − Algorithm 1': '平均跳数差：该方法 − 算法 1',
    '(a) All methods': '(a) 全部方法', '(b) G and J2 enlarged': '(b) G 与 J2 放大', '(b) GR and J2 enlarged': '(b) GR 与 J2 放大',
    '(a) TR and reference methods': '(a) TR 与参照方法', '(b) R0': '(b) R0',
    '(c) Own start': '(c) 自身起点', '(d) Same start': '(d) 同起点',
    'TR and reference methods': 'TR 与参照方法',
    'Compared methods: own start': '对比方法：自身起点',
    'Compared methods: start of this paper': '对比方法：本文起点',
    'Mean CPU time (s)': '平均 CPU 时间（秒）',
    'Reference 0.002': '参考值 0.002',
    'CPU time (s)\nlog scale': 'CPU 时间（秒）\n对数刻度',
    '$\\leftarrow$ lower': '$\\leftarrow$ 更低', 'higher $\\rightarrow$': '更高 $\\rightarrow$',
    'off scale': '超出横轴',
    'Difference in $A_{\\mathrm{node}}$ (pp), this paper minus the method': '$A_{\\mathrm{node}}$ 之差（pp），TRrs 减对照方法',
    'Migration\nper time step': '每时刻\n迁移量',
    'Computing time $T$\nper run (s)': '每次运行的\n计算时间 $T$（秒）',
    'without the rule': '不设规则', 'with the rule': '设规则', 'Mean running time (s)': '平均用时（秒）',
    '0.002 used on the\ndevelopment\ninstances': '开发实例上\n用的 0.002', 'CPU time (s, log scale)': 'CPU 时间（秒，对数刻度）', 'Increase of $\\bar h$ with the rule': '设规则后 $\\bar h$ 的增加',
    'Algorithm 1 more compact $\\rightarrow$': '算法 1 更紧凑 $\\rightarrow$',
    '$\\bar h$ of the compared method minus $\\bar h$ of Algorithm 1': '对比方法的 $\\bar h$ 减算法 1 的 $\\bar h$',
    'This paper’s method': '本文方法', 'Every 10 s': '每 10 秒重分', 'Every 30 s': '每 30 秒重分',
    '$\\leftarrow$ this paper lower ': '$\\leftarrow$ 本文更低 ', ' this paper higher $\\rightarrow$': ' 本文更高 $\\rightarrow$',
    'M2, $N=400$': 'M2, $N=400$', 'own start': '自身起点', 'start of this paper': '本文的起点',
    'Difference in $A_{\\mathrm{node}}$, TRrs minus comparator (pp)': '$A_{\\mathrm{node}}$ 之差，TRrs 减对照方法（pp）',
    'R-s higher': 'R-s 更高', 'R-s mean\nhigher': 'R-s 均值\n更高', 'TRrs mean\nhigher': 'TRrs 均值\n更高', 'this paper higher': '本文更高', 'this paper lower': '本文更低',
    'this paper’s method higher': '本文方法更高', 'this paper’s method\nhigher': '本文方法更高',
    'Migration cost $c$ (s)': '迁移代价 $c$（秒）', '$A_{\\mathrm{node}}$ after charging $c$ (%)': '扣除 $c$ 后的 $A_{\\mathrm{node}}$（%）',
    'from the start of this paper': '从本文的起点出发', '$A_{\\mathrm{node}}$ (%)': '$A_{\\mathrm{node}}$（%）',
    'UAVs migrated per time step': '每时刻迁移的 UAV 数', 'Computing time $T$ per run (s)': '每次运行的计算时间 $T$（秒）',
    'higher is better $\\rightarrow$': '越高越好 $\\rightarrow$', '$\\leftarrow$ lower is better': '$\\leftarrow$ 越低越好',
    'not timed': '不计时'}
ZH_TEXT.update({'73% saved': '节省 73%', '64% saved': '节省 64%', '51% saved': '节省 51%', '48% saved': '节省 48%', '0 = Algorithm 1': '0 = 算法 1'})
ZH_PATTERN = ((r'^to (\d+)%$', r'减到 \1%'),)
W = 7.0
INK, MUTED, GRID = '#102F45', '#425E71', '#DAE4EB'
ACCENT = '#BD4A12'
REF_BLUE = '#235C93'
BLUE = {'TR': '#446680', 'Rf64': REF_BLUE, 'Rp10': '#007F77', 'Rp30': '#367F9B', 'LRc': '#446680', 'R0': '#446680'}
GREY_FACE, GREY_EDGE = '#CBC9D0', '#737888'
C_N = {100: '#2577AD', 200: '#007F77', 400: '#454586', 500: '#91365D'}
CONDITION = {'M1': '#F7D3AF', 'M2': '#E9945D', 'M2_400': '#CF6D3C'}
CONDITION_NEG = {'M1': '#C7E3EB', 'M2': '#73B6CC', 'M2_400': '#4183AE'}
BAR_PAIR = {'ours': ('#F4BA98', ACCENT), 'ref': ('#B8CEDF', REF_BLUE), 'cmp': ('#CBC9D0', '#737888')}
N_MARK = {100: 'o', 200: 's', 400: 'D', 500: '^'}
N_LINE = {100: '-', 200: '--', 400: '-.', 500: ':'}
NAME = {'TRrs': 'This paper’s method', 'TR': 'TR', 'R0': 'R0', 'Rf64': 'R-s', 'Rp10': 'Every 10 s', 'Rp30': 'Every 30 s', 'LRc': 'LRc',
        'V': 'VMaSC-A', 'O1': 'DSWCA', 'O2': 'CWCA-A', 'O3': 'FWCA-A'}
FS = 7.25                       # smallest text
VALUES = {}


def lighten(color, amount=.25):
    rgb = np.asarray(matplotlib.colors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * amount)


def style(zh=False):
    MODE['zh'] = zh
    plt.rcParams.update({'axes.unicode_minus':False,'axes.grid':True,'axes.grid.axis':'y','axes.axisbelow':True,
                         'pdf.fonttype':42,'legend.frameon':False,'axes.spines.right':False,'axes.spines.top':False})
    plt.rcParams.update({'font.family': ['DejaVu Sans'], 'font.size': 8,
                         'mathtext.fontset': 'dejavusans', 'axes.labelsize': 8, 'axes.titlesize': 8.5,
                         'axes.titleweight': 'bold', 'axes.titlepad': 7, 'xtick.labelsize': 7.3, 'ytick.labelsize': 7.5,
                         'legend.fontsize': 7.5, 'grid.color': GRID, 'grid.linewidth': .46, 'grid.linestyle': '-',
                         'axes.edgecolor': '#8EA5B5', 'axes.linewidth': .55, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.major.size': 2,
                         'ytick.major.size': 2, 'xtick.major.width': .5, 'ytick.major.width': .5,
                         'lines.solid_capstyle':'round','hatch.linewidth': .4})


def load(p):
    return json.load(io.open(p, encoding='utf-8'))


def save(fig, name):
    labels = {'(a)':'(a) Search progress','(b)':'(b) CPU time','(c)':'(c) Hop penalty'} if name=='draft_fig3_en' else {}
    if name=='draft_fig7_bars_en': labels={'(a)':'(a) Compliance','(b)':'(b) Migration','(c)':'(c) Computing time'}
    if name=='draft_fig6a_en':labels={'(a) M2':'(a) M2 · Free motion','(b) M1':'(b) M1 · Small-range motion'}
    labels.update({'This paper’s method':'TRrs', 'This paper’s method higher':'TRrs higher', 'this paper’s method\\nmean higher':'TRrs mean\\nhigher'})
    ZH_TEXT.update({'(a) Search progress':'(a) 搜索过程','(b) CPU time':'(b) CPU 时间','(c) Hop penalty':'(c) 平均跳数增量','(a) Compliance':'(a) 合格率','(b) Migration':'(b) 迁移量','(c) Computing time':'(c) 计算时间','TRrs':'TRrs','TRrs higher':'TRrs 更高','TRrs mean\\nhigher':'TRrs 均值\\n更高','(a) M2 · Free motion':'(a) M2 · 自由运动','(b) M1 · Small-range motion':'(b) M1 · 小范围运动'})
    for text in fig.findobj(matplotlib.text.Text):
        value=text.get_text()
        if value in labels:text.set_text(labels[value])
        if re.match(r'^\\([a-d]\\)',text.get_text()):text.set_color(INK);text.set_fontweight('bold')
    if name=='draft_fig7_bars_en':
        for ax in fig.axes:
            ls=[label.get_text() for label in ax.get_yticklabels()]
            if ls and 'TRrs' in ls:ax.set_yticklabels(ls)
    if MODE['zh']:              # translate the finished figure: every text that has a Chinese version is replaced
        left = set()
        for a in fig.axes:      # tick labels are redrawn from the tick formatter, so they are set again through the axis
            labs = [t.get_text() for t in a.get_yticklabels()]
            if any(x in ZH_TEXT for x in labs):
                a.set_yticks(a.get_yticks()); a.set_yticklabels([ZH_TEXT.get(x, x) for x in labs])
        for t in fig.findobj(matplotlib.text.Text):
            x = t.get_text()
            if x in ZH_TEXT:
                t.set_text(ZH_TEXT[x])
            else:
                for pat, sub in ZH_PATTERN:
                    if re.match(pat, x):
                        t.set_text(re.sub(pat, sub, x))
                if re.search(r'[A-Za-z]{4,}', re.sub(r'\$[^$]*\$', '', x)) and x == t.get_text():
                    left.add(x)
            if re.search(r'[\u4e00-\u9fff]', t.get_text()):
                t.set_fontstyle('normal')
        left -= {'TRrs','VMaSC-A', 'DSWCA', 'FWCA-A', 'CWCA-A'}
        assert not left, ('texts without a Chinese version', left)
    # Keep the same sans-serif family after bilingual text replacement, including mixed math/CJK labels.
    for t in fig.findobj(matplotlib.text.Text):
        t.set_fontfamily('Microsoft YaHei' if re.search(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]', t.get_text()) else 'Arial')
        t.set_fontstyle('normal')
    # Plain charcoal intervals remain visible over the lighter bar fills without an outline effect.
    for a in fig.axes:
        for c in a.containers:
            if isinstance(c, ErrorbarContainer) and c.has_xerr:
                for artist in (*c.lines[1], *c.lines[2]):
                    artist.set_path_effects([])
                    artist.set_color('#1E293B')
                    artist.set_linewidth(.8)
    if MODE['final']:
        if name not in FINAL_NAME:
            plt.close(fig); return
        os.makedirs(OUT_FINAL, exist_ok=True)
        base = os.path.join(OUT_FINAL, '%s_%s' % (FINAL_NAME[name], 'zh' if MODE['zh'] else 'en'))
        dpi = 600
    else:
        os.makedirs(OUT_DRAFT, exist_ok=True)
        base = os.path.join(OUT_DRAFT, name)
        dpi = 300
    fig.savefig(base + '.pdf', bbox_inches='tight', pad_inches=.03)
    # PDFs are the publication masters.
    plt.close(fig)


def tag(ax, s, extra=None):
    ax.set_title('(%s)' % s, loc='left', fontweight='bold', pad=4)
    if extra:                  # a short corner label naming the motion, not a title
        ax.text(.985, .975, extra, transform=ax.transAxes, ha='right', va='top', fontsize=8, color=MUTED)


def side_text(ax, y, left, right, x0=0.):
    """meaning of the two sides of the zero line, written at height y (axes fraction)"""
    tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    if left:
        ax.text(x0, y, left + ' ', transform=tr, ha='right', va='center', fontsize=FS, color=MUTED, style='italic')
    if right:
        ax.text(x0, y, ' ' + right, transform=tr, ha='left', va='center', fontsize=FS, color=MUTED, style='italic')


# ---------------------------------------------------------------- Figure 3: stall rule
def fig3():
    st = load(STATIC)['stop_times']
    sizes = (100, 200, 400, 500)
    d = {N: st[str(N)] for N in sizes}
    VALUES['fig3'] = {str(N): dict(mean_with=d[N]['mean'], mean_without=d[N]['mean_without_rule'],
                                   loss=[d[N]['loss'][k] for k in ('estimate', 'lo', 'hi')]) for N in sizes}
    cited_pct = {100: 27, 200: 36, 400: 49, 500: 52}
    cited_saved = {100: 73, 200: 64, 400: 51, 500: 48}
    cited_loss = {100: '0.001', 200: '0.002', 400: '0.003', 500: '0.003'}
    fig = plt.figure(figsize=(W, 2.84))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1.12, .95))
    ax0 = fig.add_subplot(gs[0])
    ax = [fig.add_subplot(gs[1]), None]
    ax[1] = fig.add_subplot(gs[2], sharey=ax[0])
    tl = load(STATIC)['timeline']
    grid = np.array(tl['grid'])
    VALUES['fig3']['curve'] = {}
    for N in sizes:
        g = np.array([np.nan if v is None else v for v in tl['by_N'][str(N)]['gap']], float)
        VALUES['fig3']['curve'][str(N)] = dict(instances=tl['by_N'][str(N)]['instances'], first=float(g[~np.isnan(g)][0]),
                                               n_points=int((~np.isnan(g)).sum()))
        ax0.plot(grid, g, color=C_N[N], lw=1.4, ls=N_LINE[N], marker=N_MARK[N], ms=3.4,
                 markevery=({100: 0., 200: .045, 400: .09, 500: .135}[N], .18),
                 mfc='white', mec=C_N[N], mew=.65, label='$N=%d$' % N)
    ax0.set_xscale('log'); ax0.set_xticks([.1, .3, 1, 3, 10, 30]); ax0.set_xticklabels(['0.1', '0.3', '1', '3', '10', '30'])
    ax0.minorticks_off()
    ax0.set_xlim(.09, 33); ax0.set_ylim(0, .037); ax0.set_yticks([0, .01, .02, .03])
    ax0.set_xlabel('CPU time (s, log scale)'); ax0.set_ylabel('$\\bar h(t)-\\bar h(30)$')
    ax0.legend(loc='upper right', handlelength=2.1, borderaxespad=.2, labelspacing=.25)
    ax0.grid(axis='y'); ax0.grid(axis='x', visible=False)
    tag(ax0, 'a')
    y = {N: 3 - i for i, N in enumerate(sizes)}
    a = ax[0]
    full_face, full_edge = '#E3EAF0', '#B6C7D1'
    for N in sizes:
        x0, x1 = d[N]['mean_without_rule'], d[N]['mean']
        # Both bars start at zero. The narrower orange bar overlays time retained,
        # while the exposed grey segment is the actual saved CPU time.
        a.barh(y[N], x0, .52, facecolor=full_face, edgecolor=full_edge, linewidth=.4, zorder=2)
        a.barh(y[N], x1, .32, facecolor=ACCENT, edgecolor=ACCENT, linewidth=.4, zorder=3)
        pct = int(round(100 * x1 / x0))
        VALUES['fig3'][str(N)]['pct'] = pct
        saved = int(round(100 * (1 - x1 / x0)))
        assert pct == cited_pct[N] and saved == cited_saved[N], (N, pct, saved)
        bracket_y = y[N] + .35
        a.plot([x1, x1, x0, x0], [bracket_y - .055, bracket_y, bracket_y, bracket_y - .055],
               color=MUTED, lw=.55, solid_capstyle='butt', zorder=4)
        a.text((x1 + x0) / 2, y[N], '%d%% saved' % saved,
               ha='center', va='center', fontsize=FS, color=INK)
    hand = [Patch(facecolor=full_face, edgecolor=full_edge, linewidth=.4, label='without stall rule'),
            Patch(facecolor=ACCENT, edgecolor=ACCENT, linewidth=.4, label='with stall rule')]
    a.legend(handles=hand, loc='upper right', borderaxespad=.2, handlelength=1.4, labelspacing=.25)
    a.set_xlim(0, 31); a.set_ylim(-.55, 4.18)
    a.set_yticks([y[N] for N in sizes]); a.set_yticklabels(['$N=%d$' % N for N in sizes])
    a.set_xlabel('Mean CPU time (s)')
    b = ax[1]
    # A reference region, not a pass/fail classification. In particular the
    # N=200 CI crosses 0.002 although its point estimate is smaller than 0.002.
    b.axvspan(0, .002, facecolor='#F5F6F7', zorder=0)
    b.axvline(.002, color=MUTED, ls=(0, (2, 2)), lw=.75, zorder=1)
    b.text(.97, .97, 'Reference 0.002', transform=b.transAxes,
           ha='right', va='top', fontsize=FS, color=MUTED,
           bbox=dict(facecolor='white', edgecolor='none', pad=1.0))
    for N in sizes:
        m, lo, hi = (d[N]['loss'][k] for k in ('estimate', 'lo', 'hi'))
        b.barh(y[N], m, .45, facecolor=lighten(C_N[N], .25), edgecolor=C_N[N], linewidth=.4, zorder=2)
        b.errorbar(m, y[N], xerr=[[m - lo], [hi - m]], fmt='none', ecolor=INK, capsize=2.0,
                   elinewidth=.75, capthick=.75, zorder=3)
        assert '%.3f' % m == cited_loss[N]
        b.text(m, y[N] + .27, cited_loss[N], ha='center', va='bottom', fontsize=FS, color=INK,
               bbox=dict(facecolor='white', edgecolor='none', pad=.6), zorder=5)
    b.set_xlim(0, .0042); b.set_xticks([0, .002, .004]); b.set_xticklabels(['0', '0.002', '0.004'])
    b.set_xlabel('Increase of $\\bar h$ with stall rule')
    b.tick_params(axis='y', labelleft=False)
    for q, s in zip(ax, 'bc'):
        q.grid(axis='x'); q.grid(axis='y', visible=False); q.tick_params(axis='y', length=0); tag(q, s)
        q.axvline(0, color=INK, lw=.65, zorder=4)
    fig.tight_layout(w_pad=1.0)
    save(fig, 'draft_fig3_en')



# ---------------------------------------------------------------- Figure 4: excess hop count of the compared methods
def fig4():
    from matplotlib.patches import Rectangle, ConnectionPatch

    s = load(STATIC)
    stm = {x['test']: x for x in s['statements'] if x['group'] in ('S1', 'S2')}
    sizes = (100, 200, 400)
    # Reverse the paired difference and swap CI endpoints together. These are
    # matched-instance differences, not reconstructed absolute mean hop counts.
    val = {m: {N: (-stm['N%d %s hbar' % (N, m)]['estimate'], -stm['N%d %s hbar' % (N, m)]['hi'],
                   -stm['N%d %s hbar' % (N, m)]['lo']) for N in sizes} for m in ('J1', 'J2', 'J3', 'J4', 'G')}
    order = sorted(val, key=lambda m: np.mean([val[m][N][0] for N in sizes]))
    VALUES['fig4'] = {'order': order, 'excess': {m: {str(N): list(val[m][N]) for N in sizes} for m in val}}
    cited = {('J2', 100): '0.003', ('J2', 200): '0.007', ('J2', 400): '0.008',
             ('G', 100): '0.004', ('G', 200): '0.005', ('G', 400): '0.003'}
    off = {100: .24, 200: 0., 400: -.24}
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.04), gridspec_kw=dict(width_ratios=(1.25, 1)))

    def draw(a, meths, labels):
        y0 = {m: len(meths) - 1 - i for i, m in enumerate(meths)} if len(meths) > 2 else {meths[0]: 3.35, meths[1]: 1.05}
        for m in meths:
            for N in sizes:
                c, lo, hi = val[m][N]
                bar_y = y0[m] + off[N] * (1.45 if len(meths) == 2 else 1.)
                a.barh(bar_y, c, .29 if len(meths) == 2 else .20,
                       facecolor=lighten(C_N[N], .25), edgecolor=C_N[N], linewidth=.4, zorder=2)
                a.errorbar(c, bar_y, xerr=[[c - lo], [hi - c]], fmt='none',
                           ecolor=INK, capsize=1.7, elinewidth=.75, capthick=.75, zorder=3)
                if labels and (m, N) in cited:
                    assert '%.3f' % c == cited[(m, N)]
                    a.text(hi + .00025, bar_y, cited[(m, N)], ha='left', va='center', fontsize=FS, color=INK,
                           bbox=dict(facecolor='white', edgecolor='none', pad=.5), zorder=5)
        a.axvline(0, color=ACCENT, lw=1.0, zorder=4)
        a.set_yticks(list(y0.values())); a.set_yticklabels([{'G': 'GR'}.get(m, m) for m in y0])
        a.set_ylim(-.55, 4.55); a.tick_params(axis='y', length=0)
        a.grid(axis='x'); a.grid(axis='y', visible=False)
        a.spines['left'].set_visible(False)

    draw(ax[0], order, False)
    ax[0].set_xlim(-.002, .09); ax[0].set_xticks([0, .02, .04, .06, .08])
    draw(ax[1], order[:2], True)
    ax[1].set_xlim(-.0003, .0115); ax[1].set_xticks([0, .002, .004, .006, .008, .01])
    hand = [Patch(facecolor=lighten(C_N[N], .25), edgecolor=C_N[N], linewidth=.4, label='$N=%d$' % N) for N in sizes]
    ax[0].set_title('(a) All methods', loc='left'); ax[1].set_title('(b) GR and J2 enlarged', loc='left')
    fig.tight_layout(w_pad=2.0, rect=(0, .09, 1, .85))
    fig.legend(handles=hand, loc='upper center', ncol=3, bbox_to_anchor=(.52, 1.008), columnspacing=1.8, handlelength=1.6)
    fig.text(.045, .885, '0 = Algorithm 1', ha='left', va='center', fontsize=FS, color=ACCENT)
    fig.text(.975, .885, 'Algorithm 1 more compact $\\rightarrow$', ha='right', va='center', fontsize=FS, color=ACCENT)
    fig.supxlabel('Difference in $\\bar h$, partitioning method minus Algorithm 1', fontsize=8, y=.01)

    # Only the upper guide is connected. A lower diagonal would cut through
    # unrelated method rows in the all-methods panel, so it is omitted.
    zoom = Rectangle((0, 2.55), .0115, 1.9, facecolor='none', edgecolor='#A6B2BC',
                     linewidth=.65, linestyle=(0, (3, 3)), zorder=5)
    ax[0].add_patch(zoom)
    link = ConnectionPatch(xyA=(.0115, 4.45), coordsA=ax[0].transData,
                           xyB=(0, 4.45), coordsB=ax[1].transData,
                           color='#B9C3CB', lw=.6, linestyle=(0, (3, 3)), zorder=1, clip_on=False)
    fig.add_artist(link)
    save(fig, 'draft_fig4_en')



# ---------------------------------------------------------------- Figure 5: differences in compliance rate
REF = ('TR', 'Rf64', 'Rp10', 'Rp30', 'LRc')
CMP = ('V', 'O1', 'O3', 'O2')
COLS = (('M1', 'ew', 'M1'), ('M2', 'ew', 'M2'), ('M2', '400', 'M2_400'))
CITED5 = {('TR', 'M1'): '+0.006', ('TR', 'M2'): '+1.09', ('TR', 'M2_400'): '+2.97', ('Rf64', 'M1'): '+0.13', ('Rf64', 'M2'): '−1.42',
          ('Rf64', 'M2_400'): '−2.56', ('Rp10', 'M1'): '+1.14', ('Rp10', 'M2'): '+0.59', ('Rp10', 'M2_400'): '−0.15',
          ('LRc', 'M1'): '+1.69', ('LRc', 'M2'): '+5.21', ('R0', 'M1'): '+1.96', ('R0', 'M2'): '+48.39',
          ('V', 'M1'): '+9.84', ('V', 'M2'): '+11.55', ('Vs', 'M1'): '+6.57', ('Vs', 'M2'): '+9.27'}


def fig5(variant):
    """variant 'a': R0 in the right panel. variant 'b': R0 in the left panel with arrows for its two large values."""
    if MODE['final']:
        return fig5_bars()
    dif = load(Q65)['A2']['differences']
    get = lambda arm, mo, lev: tuple(dif['TRrs-' + arm][mo][lev][k] for k in ('estimate', 'lo', 'hi'))
    V = VALUES.setdefault('fig5', {})
    mk = {'M1': dict(marker='o', hollow=True, off=.27), 'M2': dict(marker='o', hollow=False, off=0.),
          'M2_400': dict(marker='D', hollow=False, off=-.27)}

    def point(a, arm, key, x, y, col, lab=True, lab_dx=None):
        c, lo, hi = x
        V['%s %s' % (arm, key)] = [c, lo, hi]
        m = mk[key]
        a.errorbar(c, y, xerr=[[c - lo], [hi - c]], fmt=m['marker'], ms=5.2 if m['marker'] == 'o' else 4.6, color=col,
                   mfc='white' if m['hollow'] else col, mec=col if m['hollow'] else INK, mew=1.3 if m['hollow'] else .4,
                   ecolor='#444444', capsize=1.8, elinewidth=.8, zorder=3)
        if lab and (arm, key) in CITED5:
            t = CITED5[(arm, key)]
            assert ('%+.*f' % (len(t.split('.')[-1]), c)).replace('-', '−') == t, (arm, key, c, t)
            a.text(max(hi, c + (lab_dx or .12) * 1.4) + (lab_dx or .12), y, t, ha='left', va='center', fontsize=FS, color=INK)

    fig, ax = plt.subplots(1, 2, figsize=(W, 3.04), gridspec_kw=dict(width_ratios=(1, 1.08)))
    # ---- left: reference methods
    a = ax[0]
    rows = list(REF) if variant == 'a' else ['TR', 'R0', 'Rf64', 'Rp10', 'Rp30', 'LRc']
    y0 = {arm: len(rows) - 1 - i for i, arm in enumerate(rows)}
    a.axvline(0, color=INK, lw=.8, zorder=2)
    for arm in rows:
        for mo, lev, key in COLS:
            x = get(arm, mo, lev)
            if arm == 'R0' and key != 'M1':          # far outside the range, given as a number at the edge
                V['%s %s' % (arm, key)] = list(x)
                yy = y0[arm] + mk[key]['off']
                # These estimates exceed the axis: an edge arrow and a value label, without a false-position data point.
                a.annotate('', xy=(6.72, yy), xytext=(6.08, yy), arrowprops=dict(arrowstyle='-|>', color=BLUE['R0'], lw=1.2,
                                                                                 mutation_scale=8))
                a.text(5.94, yy, ('%+.2f' % x[0]).replace('-', '−'), ha='right', va='center', fontsize=FS, color=INK)
                if key == 'M2':
                    a.text(5.65, yy + .32, 'off scale', ha='center', va='center', fontsize=FS, color=MUTED)
                continue
            point(a, arm, key, x, y0[arm] + mk[key]['off'], BLUE[arm])
        if y0[arm]:
            a.axhline(y0[arm] - .5, color='#dddddd', lw=.5, zorder=0)
    a.set_xlim(-3.7, 6.75); a.set_xticks(range(-3, 7))
    a.set_xticklabels([str(v).replace('-', '−') for v in range(-3, 7)])
    a.set_yticks(list(y0.values())); a.set_yticklabels([NAME[k] for k in y0])
    a.set_ylim(-.62, len(rows) - .2); a.tick_params(axis='y', length=0)
    a.text(.025, .975, '$\\leftarrow$ lower', transform=a.transAxes, ha='left', va='top', fontsize=FS, color=MUTED)
    a.text(.975, .975, 'higher $\\rightarrow$', transform=a.transAxes, ha='right', va='top', fontsize=FS, color=MUTED)
    hand = [Line2D([], [], ls='', marker='o', ms=5.2, mfc='white', mec=MUTED, mew=1.3, label='M1'),
            Line2D([], [], ls='', marker='o', ms=5.2, mfc=MUTED, mec=INK, mew=.4, label='M2'),
            Line2D([], [], ls='', marker='D', ms=4.6, mfc=MUTED, mec=INK, mew=.4, label='M2, $N=400$')]
    a.legend(handles=hand, loc='lower left', handletextpad=.2, borderaxespad=.3, labelspacing=.3)
    # ---- right: compared methods, own start joined to the start of this paper
    b = ax[1]
    rows = (['R0'] if variant == 'a' else []) + list(CMP)
    y0 = {arm: len(rows) - 1 - i for i, arm in enumerate(rows)}
    for arm in rows:
        if arm == 'R0':
            for mo, lev, key in COLS:
                point(b, 'R0', key, get('R0', mo, lev), y0[arm] + mk[key]['off'], BLUE['R0'], lab_dx=.7)
            b.axhline(y0[arm] - .5, color='#bbbbbb', lw=.6, zorder=0)
            continue
        for mo, dy, hollow in (('M1', .19, True), ('M2', -.19, False)):
            own, same = get(arm, mo, 'ew'), get(arm + 's', mo, 'ew')
            V['%s %s' % (arm, mo)] = list(own); V['%ss %s' % (arm, mo)] = list(same)
            yy = y0[arm] + dy
            b.plot([same[0], own[0]], [yy, yy], color=GREY_EDGE, lw=1.6, zorder=2, solid_capstyle='butt')
            for x, marker in ((own, 'o'), (same, 's')):
                b.errorbar(x[0], yy, xerr=[[x[0] - x[1]], [x[2] - x[0]]], fmt=marker, ms=5.2 if marker == 'o' else 4.8,
                           color=GREY_EDGE, mfc='white' if hollow else GREY_FACE, mec=GREY_EDGE if hollow else INK,
                           mew=1.3 if hollow else .4, ecolor='#444444', capsize=1.6, elinewidth=.7, zorder=3)
            if arm == 'V':
                for x, k, ha, dx in ((own, 'V', 'left', 1.4), (same, 'Vs', 'right', -1.4)):
                    t = CITED5[(k, mo)]
                    assert ('%+.2f' % x[0]) == t
                    b.text(x[0] + dx, yy, t, ha=ha, va='center', fontsize=FS, color=INK)
        if y0[arm]:
            b.axhline(y0[arm] - .5, color='#dddddd', lw=.5, zorder=0)
    b.axvline(0, color=INK, lw=.8, zorder=2)
    b.set_xlim(-1.5, 62 if variant == 'a' else 51); b.set_xticks(range(0, 61 if variant == 'a' else 51, 10))
    b.set_yticks(list(y0.values())); b.set_yticklabels([NAME[k] for k in y0])
    b.set_ylim(-.62, len(rows) - .2); b.tick_params(axis='y', length=0)
    b.text(.025, .975, 'higher $\\rightarrow$', transform=b.transAxes, ha='left', va='top', fontsize=FS, color=MUTED)
    hand = [Line2D([], [], ls='', marker='o', ms=5.2, mfc=GREY_FACE, mec=INK, mew=.4, label='own start'),
            Line2D([], [], ls='', marker='s', ms=4.8, mfc=GREY_FACE, mec=INK, mew=.4, label='start of this paper')]
    b.legend(handles=hand, loc='upper right', bbox_to_anchor=(1., .93), handletextpad=.2, borderaxespad=.3, labelspacing=.3)
    for q, s in zip(ax, 'ab'):
        q.grid(axis='x'); q.grid(axis='y', visible=False); tag(q, s)
    fig.supxlabel('Difference in $A_{\\mathrm{node}}$, TRrs minus comparator (pp)', fontsize=8, y=.01)
    fig.tight_layout(w_pad=1.4, pad=.7)
    save(fig, 'draft_fig5%s_en' % variant)


def fig5_bars():
    """Final compliance-rate comparison: zero-based grouped bars; R0 receives its complete range."""
    dif = load(Q65)['A2']['differences']
    get = lambda arm, mo, lev: tuple(dif['TRrs-' + arm][mo][lev][k] for k in ('estimate', 'lo', 'hi'))
    V = VALUES.setdefault('fig5', {})
    # Preserve the existing numeric manifest, including its deterministic item order.
    for arm in ('TR', 'R0', 'Rf64', 'Rp10', 'Rp30', 'LRc'):
        for mo, lev, key in COLS:
            V['%s %s' % (arm, key)] = list(get(arm, mo, lev))
    for arm in CMP:
        for mo in ('M1', 'M2'):
            for name in (arm, arm + 's'):
                V['%s %s' % (name, mo)] = list(get(name, mo, 'ew'))
    fig, ax = plt.subplots(2, 2, figsize=(W, 5.3))
    offsets = {'M1': .27, 'M2': 0., 'M2_400': -.27}

    def draw_bar(a, arm, mo, lev, key, y, color, height=.23, label=True):
        c, lo, hi = get(arm, mo, lev)
        V['%s %s' % (arm, key)] = [c, lo, hi]
        face = (CONDITION if c >= 0 else CONDITION_NEG)[key]
        edge = tuple(np.asarray(matplotlib.colors.to_rgb(face)) * .85)
        a.barh(y, c, height, facecolor=face, edgecolor=edge, linewidth=.35, zorder=2)
        a.errorbar(c, y, xerr=[[c - lo], [hi - c]], fmt='none', ecolor=INK,
                   elinewidth=.65, capsize=1.7, capthick=.65, zorder=3)
        if label:
            t = (('%+.3f' if (arm, key) == ('TR', 'M1') else '%+.2f') % c).replace('-', '−')
            if (arm, key) in CITED5:
                assert t == CITED5[(arm, key)], (arm, key, c, t)
            pad = .14 if a is ax[0, 0] else .8
            if arm == 'R0' and c > 30:
                # Place the value inside the bar; the complete CI remains visible at the outer end.
                a.text(c * .65, y, t, ha='center', va='center', fontsize=FS, color=INK)
            else:
                a.text((lo - pad) if c < 0 else (hi + pad), y, t,
                       ha='right' if c < 0 else 'left', va='center', fontsize=FS, color=INK,
                       zorder=5)

    def setup(a, labels, ys, limit, ticks, panel, title):
        for i, yy in enumerate(ys):
            if i % 2 == 0:
                a.axhspan(yy - .48, yy + .48, color='#F2F6F9', lw=0, zorder=0)
        a.axvline(0, color=ACCENT, lw=.9, zorder=4)
        a.set_xlim(*limit); a.set_xticks(ticks)
        a.set_yticks(ys); a.set_yticklabels(labels); a.tick_params(axis='y', length=0)
        a.grid(axis='x'); a.grid(axis='y', visible=False)
        a.set_title('(%s) %s' % (panel, title), loc='left')
        a.spines['left'].set_visible(False)

    # (a) reference methods except R0: one group per method, top-to-bottom M1/M2/M2 at N=400.
    a = ax[0, 0]
    for i, arm in enumerate(REF):
        y = len(REF) - 1 - i
        for mo, lev, key in COLS:
            draw_bar(a, arm, mo, lev, key, y + offsets[key], BLUE[arm])
    setup(a, [NAME[k] for k in REF], list(range(len(REF) - 1, -1, -1)), (-4.5, 7.1), [-4, -2, 0, 2, 4, 6], 'a',
          'TR and reference methods')
    a.set_ylim(-.6, len(REF) + .1)
    a.axvspan(-4.5, 0, color='#F1F6FA', alpha=.65, lw=0, zorder=0)
    a.text(.015, .985, 'Reference higher', transform=a.transAxes, ha='left', va='top', fontsize=FS, color=REF_BLUE)
    a.text(.985, .985, 'This paper’s method higher', transform=a.transAxes, ha='right', va='top', fontsize=FS, color=ACCENT)

    # (b) R0: no clipped means, pseudo-position markers or out-of-scale arrows.
    a = ax[0, 1]
    ys = [3.2, 2.0, .8]
    for (mo, lev, key), y in zip(COLS, ys):
        draw_bar(a, 'R0', mo, lev, key, y, BLUE['R0'], height=.52)
    setup(a, ['M1', 'M2', 'M2, $N=400$'], ys, (0, 60), [0, 20, 40, 60], 'b', 'R0')
    a.set_ylim(-.6, 4.6)

    # (c)/(d): identical method order and scales make the two starting deployments directly comparable.
    for p, suffix, title in ((0, '', 'Own start'), (1, 's', 'Same start')):
        a = ax[1, p]
        for i, arm in enumerate(CMP):
            y = len(CMP) - 1 - i
            for mo, off in (('M1', .19), ('M2', -.19)):
                draw_bar(a, arm + suffix, mo, 'ew', mo, y + off, GREY_FACE, height=.33)
        setup(a, [NAME[k] for k in CMP], list(range(len(CMP) - 1, -1, -1)), (0, 56), [0, 10, 20, 30, 40, 50],
              'cd'[p], title)
        a.set_ylim(-.6, len(CMP) - .4)
    hand = [Patch(facecolor=color, edgecolor='#9AA4AB', linewidth=.35, label=label)
            for color, label in [('#DFE3E6', 'M1'), ('#A9B4BD', 'M2'), ('#748493', 'M2, $N=400$')]]
    fig.tight_layout(w_pad=2.1, h_pad=1.8, rect=(0, .055, 1, .94))
    fig.legend(handles=hand, loc='upper center', ncol=3, bbox_to_anchor=(.54, 1.005), columnspacing=1.8, handletextpad=.5)
    fig.supxlabel('Difference in $A_{\\mathrm{node}}$, TRrs minus comparator (pp)', fontsize=8, y=.01)
    save(fig, 'draft_fig5b_en')


# ---------------------------------------------------------------- Figure 6: migration cost
C6 = (0, .05, .1, .2)
# Method identity is fixed across the level curves and the trade-off panels.
LINES6 = (('TRrs', ACCENT, 'o', 1.9), ('Rf64', BLUE['Rf64'], '^', 1.5), ('Rp10', BLUE['Rp10'], 's', 1.35))


def cstar():
    be = load(Q65)['B']['break_even']['TRrs-Rf64']['M2']['ew']
    v = sorted(abs(be[k]) for k in ('lo', 'estimate', 'hi'))      # the plan's formula gives the crossing with the other sign
    VALUES.setdefault('fig6', {})['cstar'] = [v[1], v[0], v[2]]
    return v[1], v[0], v[2]


def band(a, cs, top):
    a.axvspan(cs[1], cs[2], color='#edf1f4', lw=0, zorder=0)
    a.axvline(cs[0], color=MUTED, lw=.8, ls=(0, (2, 2)), zorder=1)
    unit = '秒' if MODE['zh'] else 's'
    a.text(cs[2] + .004, top, ('$c^{\\ast}$ = %.3f ' + unit + ' [%.3f, %.3f]') % cs,
           ha='left', va='center', fontsize=FS, color=INK,
           fontfamily='Microsoft YaHei' if MODE['zh'] else 'Arial')


def fig6_levels():
    B = load(Q65)['B']
    cs = cstar()
    V = VALUES['fig6'].setdefault('levels', {})
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.60), sharey=True)
    for p, mo in enumerate(('M2', 'M1')):
        a = ax[p]
        ours = np.array([B['levels']['TRrs']['%g' % c][mo]['ew']['estimate'] for c in C6])
        ref = np.array([B['levels']['Rf64']['%g' % c][mo]['ew']['estimate'] for c in C6])
        # Shading follows the plotted means. Interpolation locates the crossing from these curves.
        a.fill_between(C6, ours, ref, where=ours >= ref, interpolate=True, color=ACCENT, alpha=.12, lw=0, zorder=.5)
        a.fill_between(C6, ours, ref, where=ours < ref, interpolate=True, color=REF_BLUE, alpha=.10, lw=0, zorder=.5)
        for arm, col, mkr, lw in LINES6:
            ys = [B['levels'][arm]['%g' % c][mo]['ew']['estimate'] for c in C6]
            for c, v in zip(C6, ys):
                V['%s %s c=%g' % (arm, mo, c)] = v
            a.plot(C6, ys, color=col, lw=lw, ls=(0, (4, 2)) if arm == 'Rp10' else '-', zorder=2)
            a.plot(C6, ys, mkr, ms=4.5 if mkr == 'o' else 4.2, color=col, mfc='white' if mo == 'M1' else col,
                   mec=col, mew=.95 if mo == 'M1' else .4, ls='', zorder=3)
            dy = {('M2', 'TRrs'): .22, ('M2', 'Rp10'): -.25, ('M1', 'TRrs'): .1}.get((mo, arm), 0)
            a.text(.205, ys[-1] + dy, NAME[arm], ha='left', va='center', fontsize=7.5, color=INK)
        if mo == 'M2':
            band(a, cs, 100.2)
            a.text(cs[1] - .004, 93.9, 'R-s mean\nhigher', ha='right', va='center', fontsize=FS, color=MUTED, style='italic')
            a.text(cs[2] + .004, 93.9, 'TRrs mean\nhigher', ha='left', va='center', fontsize=FS, color=MUTED, style='italic')
        a.set_xlim(-.008, .272); a.set_xticks(C6); a.set_xticklabels(['0', '0.05', '0.1', '0.2'])
        a.set_ylim(93, 100.65); a.set_yticks(range(93, 101))
        a.set_xlabel('Migration cost $c$ (s)'); a.grid(True, axis='y'); a.grid(False, axis='x')
        a.set_title('(%s) %s' % ('ab'[p], mo), loc='left')
    ax[0].set_ylabel('$A_{\\mathrm{node}}$ after charging $c$ (%)')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'draft_fig6a_en')


def fig6_diff():
    B = load(Q65)['B']
    cs = cstar()
    V = VALUES['fig6'].setdefault('differences', {})
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.75), sharey=True)
    for p, mo in enumerate(('M2', 'M1')):
        a = ax[p]
        a.axhline(0, color=INK, lw=.8, zorder=1)
        for arm, col, mkr, lw in LINES6[1:]:
            pts = [tuple(B['differences']['TRrs-' + arm]['%g' % c][mo]['ew'][k] for k in ('estimate', 'lo', 'hi')) for c in C6]
            for c, v in zip(C6, pts):
                V['%s %s c=%g' % (arm, mo, c)] = list(v)
            ys = [q[0] for q in pts]
            a.plot(C6, ys, color=col, lw=lw, ls=(0, (4, 2)) if arm == 'Rp10' else '-', zorder=2)
            a.errorbar(C6, ys, yerr=[[q[0] - q[1] for q in pts], [q[2] - q[0] for q in pts]], fmt=mkr, ms=5 if mkr == 'o' else 4.6,
                       color=col, mfc='white' if mo == 'M1' else col, mec=col if mo == 'M1' else INK,
                       mew=1.3 if mo == 'M1' else .4, ecolor='#444444', capsize=1.8, elinewidth=.8, ls='', zorder=3)
            a.text(.205, ys[-1], 'minus ' + NAME[arm], ha='left', va='center', fontsize=7.5, color=INK)
        if mo == 'M2':
            band(a, cs, 5.9)
        a.text(.258, .22, 'this paper higher', ha='right', va='bottom', fontsize=FS, color=MUTED, style='italic')
        a.text(.258, -.22, 'this paper lower', ha='right', va='top', fontsize=FS, color=MUTED, style='italic')
        a.set_xlim(-.008, .262); a.set_xticks(C6); a.set_xticklabels(['0', '0.05', '0.1', '0.2'])
        a.set_ylim(-2.2, 6.4); a.set_yticks(range(-2, 7)); a.set_yticklabels([str(v).replace('-', '−') for v in range(-2, 7)])
        a.set_xlabel('Migration cost $c$ (s)'); a.grid(True, axis='both')
        tag(a, 'ab'[p]); a.text(.985, .04, mo, transform=a.transAxes, ha='right', va='bottom', fontsize=8, color=MUTED)
    ax[0].set_ylabel('Difference in $A_{\\mathrm{node}}$ after charging $c$ (pp)')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'draft_fig6b_en')


# ---------------------------------------------------------------- Figure 7: compliance rate, migration and computing time
X0 = .02                        # where R0, which does not migrate, is drawn


def area(t):
    return 8 + 1.7 * t


def fig7():
    d = {}
    for r in csv.DictReader(io.open(TRADE, encoding='utf-8')):
        if r['level'] == 'ew':
            d[(r['arm'], r['motion'])] = (float(r['changed_per_tick']), float(r['A_node_pct']), float(r['T_s']))
    VALUES['fig7'] = {'%s %s' % k: list(v) for k, v in d.items()}
    refs = ('TR', 'R0', 'Rf64', 'Rp10', 'Rp30', 'LRc')
    lab = {  # label offsets in points
        'M1': {'TRrs': (-8, 5, 'right'), 'TR': (7, 6, 'left'), 'R0': (7, -2, 'left'), 'Rf64': (0, -19, 'center'),
               'Rp10': (0, 8, 'center'), 'Rp30': (0, -14, 'center'), 'LRc': (0, -14, 'center'),
               'V': (7, -3, 'left'), 'O1': (9, 3, 'left'), 'O2': (7, -3, 'left'), 'O3': (8, -3, 'left')},
        'M2': {'TRrs': (-8, 4, 'right'), 'R0': (7, -2, 'left'), 'Rf64': (0, -19, 'center'),
               'V': (7, -8, 'left'), 'O1': (7, -9, 'left'), 'O2': (7, -3, 'left'), 'O3': (7, -9, 'left')}}
    inset_arms = ('TRrs', 'TR', 'LRc', 'Rp30', 'Rp10')
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.35))

    def draw(a, mo, arms, labels, scale=1.):
        for arm in arms:
            x, y, t = d[(arm, mo)]
            x = max(x, X0)
            base = arm[:-1] if arm.endswith('s') and arm[:-1] in CMP else arm
            if arm == 'TRrs':
                a.scatter(x, y, s=area(t) * 1.7 * scale, marker='*', facecolor=ACCENT, edgecolor=INK, linewidth=.5, zorder=5)
            elif arm in refs:
                a.scatter(x, y, s=area(t) * scale, marker='o', facecolor=BLUE[arm], edgecolor=INK, linewidth=.5, zorder=4)
            else:
                same = arm != base
                a.scatter(x, y, s=area(t) * scale, marker='o', facecolor='white' if same else GREY_FACE, edgecolor=GREY_EDGE,
                          linewidth=1.1 if same else .6, zorder=3)
            if arm in labels:
                dx, dy, ha = labels[arm]
                a.annotate(NAME[base], (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=FS,
                           color=INK if (arm in refs or arm == 'TRrs') else MUTED,
                           fontweight='bold' if arm == 'TRrs' else 'normal')
    allarms = ['TRrs'] + list(refs) + [k + s for k in CMP for s in ('', 's')]
    for p, mo in enumerate(('M1', 'M2')):
        a = ax[p]
        for k in CMP:          # a thin line joins the own start of a compared method to the start of this paper
            a.plot([d[(k, mo)][0], d[(k + 's', mo)][0]], [d[(k, mo)][1], d[(k + 's', mo)][1]], color=GREY_EDGE, lw=.7, zorder=2)
        draw(a, mo, allarms, lab[mo])
        a.set_xscale('log'); a.set_xlim(X0 / 1.9, 320)
        a.set_ylim(64 if mo == 'M1' else 44, 102)
        a.set_xticks([X0, .1, 1, 10, 100]); a.set_xticklabels(['0', '0.1', '1', '10', '100'])
        a.set_xlabel('UAVs migrated per time step (log scale)'); a.grid(True, axis='both')
        tag(a, 'ab'[p]); a.text(.985, .03, mo, transform=a.transAxes, ha='right', va='bottom', fontsize=8, color=MUTED)
    ax[0].set_ylabel('$A_{\\mathrm{node}}$ (%)')
    # the direction that is better, in the empty lower left of (a)
    ax[0].annotate('', xy=(.045, .66), xytext=(.2, .42), xycoords='axes fraction',
                   arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=1.3, mutation_scale=10))
    ax[0].text(.215, .40, 'better: higher compliance rate,\nless migration', transform=ax[0].transAxes, ha='left', va='top', fontsize=FS,
               color=MUTED, style='italic')
    # enlarged window for the five crowded points of (b)
    ins = ax[1].inset_axes([.07, .215, .43, .40])
    draw(ins, 'M2', inset_arms, {'TRrs': (8, 2, 'left'), 'TR': (8, -3, 'left'), 'LRc': (8, -2, 'left'),
                                 'Rp30': (8, -2, 'left'), 'Rp10': (-8, -10, 'right')})
    ins.set_xscale('log'); ins.set_xlim(.85, 11); ins.set_ylim(90.8, 98.2)
    ins.set_xticks([1, 3, 10]); ins.set_xticklabels(['1', '3', '10']); ins.set_yticks([92, 94, 96, 98])
    ins.tick_params(labelsize=FS, length=2); ins.grid(True, axis='both')
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_linewidth(.6); sp.set_color(MUTED)
    ax[1].indicate_inset_zoom(ins, edgecolor=MUTED, linewidth=.6, alpha=1)
    hand = [Line2D([], [], ls='', marker='o', ms=area(t) ** .5, mfc='#e6e6e6', mec=GREY_EDGE, mew=.6, label='$T$ = %g s' % t)
            for t in (1, 40, 115)]
    fig.legend(handles=hand, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.045), columnspacing=2.2, handletextpad=.6)
    fig.tight_layout(w_pad=1.2)
    save(fig, 'draft_fig7_en')


# ---------------------------------------------------------------- Figure 7 without a scatter plot: one row per method
ROWS7 = [('TRrs', 'TRrs', ACCENT), ('TR', 'TR', BLUE['TR']), ('Rf64', 'R-s', BLUE['Rf64']),
         ('Rp10', 'Every 10 s', BLUE['Rp10']), ('Rp30', 'Every 30 s', BLUE['Rp30']), ('LRc', 'LRc', BLUE['LRc']),
         ('R0', 'R0', BLUE['R0']),
         ('V', 'VMaSC-A', None), ('Vs', 'from the start of this paper', None),
         ('O1', 'DSWCA', None), ('O1s', 'from the start of this paper', None),
         ('O3', 'FWCA-A', None), ('O3s', 'from the start of this paper', None),
         ('O2', 'CWCA-A', None), ('O2s', 'from the start of this paper', None)]
# 2026-11-10 (cut to 28 pages): the final figure drops the four rows started from the deployment of this paper
ROWS7_FINAL = [r for r in ROWS7 if not (r[0].endswith('s') and r[0] != 'TRrs')]
CITED7 = {('TRrs', 'M1', 1): '99.54', ('TRrs', 'M2', 1): '97.08',
          ('TRrs', 'M1', 0): '0.16', ('TRrs', 'M1', 2): '13.94',
          ('TRrs', 'M2', 0): '1.18', ('TRrs', 'M2', 2): '39.18',
          ('Rf64', 'M1', 0): '62.24', ('Rf64', 'M2', 0): '63.25'}


# Replacement for figure 6 only. Add fig7_broken() and replace fig7_rows()
# with the version below. All imports/globals come from plot_results.py.
# No additional ZH_TEXT keys are required; existing metric/legend strings are reused.

def fig7_broken():
    """Final three-metric bars with explicit breaks in migration and CPU time.

    Every bar has left=0 and its full frozen width on both segments. The right
    segment clips that same complete rectangle; it never starts a new count.
    VALUES is deliberately untouched, matching the original fig7_rows().
    """
    d = {}
    for r in csv.DictReader(io.open(TRADE, encoding='utf-8')):
        if r['level'] == 'ew':
            d[(r['arm'], r['motion'])] = (
                float(r['changed_per_tick']), float(r['A_node_pct']), float(r['T_s']))
    rows7 = ROWS7_FINAL
    n = len(rows7)
    y = {arm: n - 1 - i for i, (arm, _, _) in enumerate(rows7)}
    # The omitted windows must contain no plotted means.
    for metric, lower_end, upper_start, upper_end in ((0, 18, 55, 68), (2, 50, 105, 120)):
        for arm, _, _ in rows7:
            for mo in ('M1', 'M2'):
                v = d[(arm, mo)][metric]
                assert 0 <= v <= upper_end, (arm, mo, metric, v)
                assert not lower_end < v < upper_start, (arm, mo, metric, v)
    assert all(0 <= d[(arm, mo)][1] <= 100 for arm, _, _ in rows7 for mo in ('M1', 'M2'))

    fig = plt.figure(figsize=(7.0, 4.98))
    outer = fig.add_gridspec(1, 3, left=.117, right=.985, bottom=.16, top=.865,
                             width_ratios=(1.02, 1.04, 1.10), wspace=.20)
    a_rate = fig.add_subplot(outer[0])
    mig = outer[1].subgridspec(1, 2, width_ratios=(1.8, 1), wspace=.13)
    a_mig_lo = fig.add_subplot(mig[0], sharey=a_rate)
    a_mig_hi = fig.add_subplot(mig[1], sharey=a_rate)
    timing = outer[2].subgridspec(1, 2, width_ratios=(1.8, 1), wspace=.13)
    a_time_lo = fig.add_subplot(timing[0], sharey=a_rate)
    a_time_hi = fig.add_subplot(timing[1], sharey=a_rate)
    groups = (
        (1, 'service', (a_rate,), (0, 100), None,
         '$A_{\\mathrm{node}}$ (%)', 'higher is better $\\rightarrow$'),
        (0, 'migration', (a_mig_lo, a_mig_hi), (0, 18), (55, 68),
         'Migration per time step\n$\\Phi_{\\mathrm{step}}$ (UAVs)', '$\\leftarrow$ lower is better'),
        (2, 'time', (a_time_lo, a_time_hi), (0, 50), (105, 120),
         'Computing time $T$\nper run (s)', '$\\leftarrow$ lower is better'))
    method_color = {'TRrs': '#BD4A12', 'TR': '#446680', 'Rf64': '#235C93',
                    'Rp10': '#007F77', 'Rp30': '#367F9B', 'LRc': '#446680', 'R0': '#446680'}
    font = max(7.0, FS)
    offset, height = .195, .34
    label_box = dict(facecolor='white', edgecolor='none', alpha=.94, pad=.35)

    def number(v):
        return ('%.2f' % v) if v >= .005 else ('%.3f' % v)

    def break_marks(left, right):
        # One slash on each exposed edge gives an explicit // at the gap.
        # Slopes are specified in display points, so both marks match in size.
        for axis, xpos in ((left, 1), (right, 0)):
            for ypos in (0, 1):
                axis.plot([xpos], [ypos], marker=[(-1, -.55), (1, .55)],
                          markersize=5.6, linestyle='none', color=INK,
                          markeredgewidth=1.1, transform=axis.transAxes,
                          clip_on=False, zorder=8)

    for panel, (k, metric, axes, low, high, xlabel, better) in enumerate(groups):
        for segment, a in enumerate(axes):
            suffix = 'full' if high is None else ('low' if segment == 0 else 'high')
            a.set_label('fig7.%s.%s' % (metric, suffix))
            a.set_gid('fig7:%s:%s' % (metric, suffix))
            a.set_xlim(low if segment == 0 else high)
            a.set_ylim(-.55, n - .45)
            a.set_axisbelow(True)
            a.axhspan(y['TRrs'] - .48, y['TRrs'] + .48,
                      color='#FFF2E9', zorder=.2, linewidth=0)
            a.axhline(y['R0'] - .5, color='#D7DDE2', lw=.6, zorder=1)
            a.grid(axis='x', color=GRID, linewidth=.5)
            a.grid(axis='y', visible=False)
            a.tick_params(axis='x', labelsize=font, pad=3)
            a.tick_params(axis='y', length=0, labelleft=(a is a_rate))
            for side in ('left', 'right', 'top'):
                a.spines[side].set_visible(False)
            if segment == 0:
                a.axvline(0, color='#697780', lw=.65, zorder=4)
            for arm, _, _ in rows7:
                if arm == 'R0' and k == 2:
                    continue
                base = method_color.get(arm, '#737888')
                for mo, dy, face in (('M1', offset, lighten(base, .54)), ('M2', -offset, base)):
                    value = d[(arm, mo)][k]
                    rect = a.barh(y[arm] + dy, value, height=height, left=0,
                                  color=face, edgecolor='none', clip_on=True, zorder=3).patches[0]
                    rect.set_gid('fig7:%s:%s:%s:%s' % (metric, arm, mo, suffix))

        # Labels are attached only to the segment containing their true endpoint.
        # High-segment labels sit above/below the paired bars, preserving endpoints.
        for arm, _, _ in rows7:
            if arm == 'R0' and k in (0, 2):
                msg = '0 (no migration)' if k == 0 else 'not timed'
                axes[0].text(.035, y[arm], msg,
                             transform=matplotlib.transforms.blended_transform_factory(axes[0].transAxes, axes[0].transData),
                             ha='left', va='center', fontsize=font, color=MUTED)
                continue
            for mo, dy in (('M1', offset), ('M2', -offset)):
                value = d[(arm, mo)][k]
                small = k in (0, 2) and 0 < value < {0: .7, 2: 1.25}[k]
                upper = high is not None and value >= high[0]
                if (arm, mo, k) not in CITED7 and not small and not upper:
                    continue
                txt = number(value)
                if (arm, mo, k) in CITED7:
                    assert txt == CITED7[(arm, mo, k)], (arm, mo, k, txt)
                if upper:
                    a = axes[1]
                    a.annotate(txt, (value, y[arm] + dy),
                               xytext=(0, 6 if mo == 'M1' else -6), textcoords='offset points',
                               ha='center', va='bottom' if mo == 'M1' else 'top',
                               fontsize=font, color=INK, zorder=7)
                else:
                    inside = k == 1 or (k == 2 and value > 28)
                    axes[0].annotate(txt, (value, y[arm] + dy),
                                     xytext=(-3 if inside else 3, 0), textcoords='offset points',
                                     ha='right' if inside else 'left', va='center', fontsize=font,
                                     color='white' if inside and mo == 'M2' else INK,
                                     bbox=None if inside else label_box, zorder=7)

        pos0, pos1 = axes[0].get_position(), axes[-1].get_position()
        center = (pos0.x0 + pos1.x1) / 2
        fig.text(pos0.x0, .932, '(%s)' % 'abc'[panel], fontsize=8.8, fontweight='bold', ha='left')
        fig.text(center, .89, better, fontsize=font, color=MUTED, ha='center', va='center')
        fig.text(center, .065, xlabel, fontsize=8, ha='center', va='center', linespacing=1.4)
        if high is not None:
            break_marks(*axes)

    a_rate.set_xticks([0, 25, 50, 75, 100])
    a_mig_lo.set_xticks([0, 6, 12, 18]); a_mig_hi.set_xticks([55, 68])
    a_time_lo.set_xticks([0, 10, 20, 30, 40, 50]); a_time_hi.set_xticks([105, 120])
    # Endpoint labels face into each segment instead of into the narrow break.
    for lo_axis, hi_axis in ((a_mig_lo, a_mig_hi), (a_time_lo, a_time_hi)):
        lo_axis.get_xticklabels()[-1].set_ha('right')
        hi_axis.get_xticklabels()[0].set_ha('left')
        hi_axis.get_xticklabels()[-1].set_ha('right')
    a_rate.set_yticks([y[arm] for arm, _, _ in rows7])
    a_rate.set_yticklabels([name for _, name, _ in rows7], fontsize=7.5)
    a_rate.get_yticklabels()[0].set_fontweight('bold')
    a_rate.get_yticklabels()[0].set_color(method_color['TRrs'])
    hands = [Patch(facecolor='#D4D7DA', edgecolor='none', label='M1 (lighter)'),
             Patch(facecolor='#64717D', edgecolor='none', label='M2 (darker)')]
    fig.legend(handles=hands, loc='upper center', ncol=2, bbox_to_anchor=(.55, 1.01),
               frameon=False, fontsize=7.5, columnspacing=1.8, handletextpad=.55)
    save(fig, 'draft_fig7_bars_en')


def fig7_rows(kind):
    """kind 'dots': a point per motion, migration and computing time on log axes.
    kind 'bars': a bar per motion, all three axes linear from zero."""
    if MODE['final'] and kind == 'bars':
        return fig7_broken()
    d = {}
    for r in csv.DictReader(io.open(TRADE, encoding='utf-8')):
        if r['level'] == 'ew':
            d[(r['arm'], r['motion'])] = (float(r['changed_per_tick']), float(r['A_node_pct']), float(r['T_s']))
    rows7 = ROWS7_FINAL if MODE['final'] else ROWS7
    n = len(rows7)
    y = {arm: n - 1 - i for i, (arm, _, _) in enumerate(rows7)}
    fig, ax = plt.subplots(1, 3, figsize=(W, 4.45 if kind == 'dots' else 5.0 * (n + .85) / 15.85), sharey=True,
                           gridspec_kw=dict(width_ratios=(1.15, 1, 1)))
    cols = ((1, '$A_{\\mathrm{node}}$ (%)', 'higher is better $\\rightarrow$', 'right'),
            (0, 'Migration per time step\n$\\Phi_{\\mathrm{step}}$ (UAVs)', '$\\leftarrow$ lower is better', 'left'),
            (2, 'Computing time $T$\nper run (s)', '$\\leftarrow$ lower is better', 'left'))
    for p, (k, xlabel, better, side) in enumerate(cols):
        a = ax[p]
        a.axhline(y['R0'] - .5, color='#d5dfe6', lw=.55, zorder=1)
        for arm, name, col in rows7:
            c = col or GREY_EDGE
            face = col or GREY_FACE
            v1, v2 = d[(arm, 'M1')][k], d[(arm, 'M2')][k]
            if arm == 'R0' and k == 2:
                a.text(.04, y[arm], 'not timed', transform=matplotlib.transforms.blended_transform_factory(a.transAxes, a.transData),
                       ha='left', va='center', fontsize=FS, color=MUTED, style='italic')
                continue
            if kind == 'bars' and arm == 'R0' and k == 0:
                assert v1 == v2 == 0
                a.text(.04, y[arm], '0 (no migration)',
                       transform=matplotlib.transforms.blended_transform_factory(a.transAxes, a.transData),
                       ha='left', va='center', fontsize=FS, color=MUTED)
            if kind == 'dots':
                lo = X0 if k == 0 else None
                x1, x2 = (max(v1, lo), max(v2, lo)) if lo else (v1, v2)
                a.plot([x1, x2], [y[arm], y[arm]], color=c, lw=1.1, zorder=2)
                a.plot(x1, y[arm], 'o', ms=5.4, mfc='white', mec=c, mew=1.4, zorder=3)
                a.plot(x2, y[arm], 'o', ms=5.4, mfc=face, mec=INK, mew=.4, zorder=4)
                ends = {'M1': x1, 'M2': x2}
            else:
                pair = BAR_PAIR['ours' if arm == 'TRrs' else ('ref' if col is not None else 'cmp')]
                a.barh(y[arm] + .205, v1, .37, color=pair[0], edgecolor='none', zorder=3)
                a.barh(y[arm] - .205, v2, .37, color=pair[1], edgecolor='none', zorder=3)
                ends = {'M1': v1, 'M2': v2}
            for mo in ('M1', 'M2'):
                # Label sub-percent positive bars without altering their true lengths.
                value = d[(arm, mo)][k]
                small = kind == 'bars' and k in (0, 2) and 0 < value < {0: .7, 2: 1.25}[k]
                if (arm, mo, k) in CITED7 or small:
                    t = ('%.2f' % value) if value >= .005 else ('%.3f' % value)
                    if (arm, mo, k) in CITED7:
                        assert t == CITED7[(arm, mo, k)], (arm, mo, k, t)
                    if kind == 'dots':
                        up = mo == 'M1'
                        a.annotate(t, (ends[mo], y[arm]), xytext=(0, 6 if up else -6), textcoords='offset points', ha='center',
                                   va='bottom' if up else 'top', fontsize=FS, color=INK)
                    else:
                        inside = k == 1 or ends[mo] > 40
                        a.annotate(t, (ends[mo], y[arm] + (.205 if mo == 'M1' else -.205)), xytext=(-3 if inside else 3, -.3),
                                   textcoords='offset points', ha='right' if inside else 'left', va='center', fontsize=FS,
                                   color=INK if not (inside and mo == 'M2') else 'white')
        if kind == 'dots':
            if k == 1:
                a.set_xlim(40, 102); a.set_xticks(range(40, 101, 10))
            elif k == 0:
                a.set_xscale('log'); a.set_xlim(X0 / 1.7, 130)
                a.set_xticks([X0, .1, 1, 10, 100]); a.set_xticklabels(['0', '0.1', '1', '10', '100'])
            else:
                a.set_xscale('log'); a.set_xlim(.02, 250)
                a.set_xticks([.1, 1, 10, 100]); a.set_xticklabels(['0.1', '1', '10', '100'])
            if k != 1:
                xlabel += '\n(log scale)'
        else:
            a.set_xlim(0, {1: 100, 0: 70, 2: 125}[k])
            a.set_xticks({1: range(0, 101, 20), 0: range(0, 71, 10), 2: range(0, 121, 20)}[k])
        a.set_xlabel(xlabel); a.grid(axis='x'); a.grid(axis='y', visible=False); a.tick_params(axis='y', length=0)
        if kind == 'bars':
            a.axvline(0, color=INK, lw=.65, zorder=4)
        a.set_ylim(-.6, n + (.75 if kind == 'dots' else .25))
        a.text(.985 if side == 'right' else .015, .992, better, transform=a.transAxes, ha=side, va='top', fontsize=FS, color=MUTED,
               style='italic')
        tag(a, 'abc'[p])
    ax[0].set_yticks([y[arm] for arm, _, _ in rows7])
    ax[0].set_yticklabels([name for _, name, _ in rows7])
    for lab, (arm, name, col) in zip(ax[0].get_yticklabels(), rows7):
        if arm == 'TRrs':
            lab.set_fontweight('bold')
        if arm.endswith('s') and arm != 'TRrs':
            lab.set_color(MUTED); lab.set_fontsize(FS)
    if kind == 'dots':
        hand = [Line2D([], [], ls='', marker='o', ms=5.4, mfc='white', mec=MUTED, mew=1.4, label='M1'),
                Line2D([], [], ls='', marker='o', ms=5.4, mfc=MUTED, mec=INK, mew=.4, label='M2')]
    else:
        from matplotlib.patches import Patch
        hand = [Patch(facecolor='#D1D6DA', edgecolor='none', label='M1 (lighter)'),
                Patch(facecolor='#6F7D88', edgecolor='none', label='M2 (darker)')]
    fig.legend(handles=hand, loc='upper center', ncol=2, bbox_to_anchor=(.55, 1.035), columnspacing=2., handletextpad=.5)
    fig.tight_layout(w_pad=1.0)
    save(fig, 'draft_fig7_%s_en' % kind)




def main():
    os.makedirs(OUT_FINAL, exist_ok=True)
    if '--drafts' in sys.argv:
        MODE['final'] = False
        style(False)
        fig3(); fig4(); fig5('a'); fig5('b'); fig6_levels(); fig6_diff(); fig7(); fig7_rows('dots'); fig7_rows('bars')
        print('drafts written to', OUT_DRAFT)
        return
    for zh in (False,):
        style(zh)
        fig3(); fig4(); fig5('b'); fig6_levels(); fig7_rows('bars')
    # numbers of the variants that were not chosen are computed too, so that check_results.py covers the same items
    MODE['final'] = False; style(False)
    plt.ioff()
    _save = globals()['save']
    globals()['save'] = lambda fig, name: plt.close(fig)
    fig5('a'); fig6_diff(); fig7()
    globals()['save'] = _save
    io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plot_results_values.json'), 'w', encoding='utf-8',
            newline='\n').write(json.dumps(VALUES, ensure_ascii=False, indent=1) + '\n')
    print('written to', OUT_FINAL)


if __name__ == '__main__':
    main()
