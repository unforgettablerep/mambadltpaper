"""Figures of the DLT-Mamba paper from the result stores of the mambadlt repository.

usage: python figures/src/make_figures.py <mambadlt repository> <out_dir> [--series <series.tsv>]

The stores are read with tables/src/results.py (the filters of the table scripts of that repository); colours, markers
and line styles are those of scripts/color.py there (MODELS: one per model in every figure of the study), so the paper
and the repository draw every model alike. Sized for the two-column CAS layout (figure*, 7.1 in wide; 7-8 pt text), with
TrueType fonts embedded in the PDF.

fig_efficiency       bubble chart as Figure 5 of the S-Mamba paper: test MSE against the training time per iteration,
                     the bubble area proportional to the peak GPU memory (one scale for all panels, key at the bottom),
                     in the efficiency setting of the S-Mamba paper (batch 16); one panel per setting; a model more than
                     60 % above the lowest MSE of its panel is drawn at the top edge with its MSE
fig_lookback         test MSE (logarithmic axis) against the look-back, H = 96, one panel per dataset
fig_robustness       test MSE (mean over the horizons) under Gaussian noise and missing values, zero-shot
fig_case_study       the forecasts of the case study (one test window per dataset, original scale) and
fig_case_neighbours  the PEMS sensors of the case study beside their neighbour shifted by its lag (scaled; the
                     neighbour in the secondary ink, as it is a measured series and not a model); both drawn
                     from output/case_study/series.tsv, which scripts/case_study/case_study.py writes from the saved
                     forecasts (skipped until it exists; --series draws from another file, e.g. for a test)
"""
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tables' / 'src'))
from results import COMPARED, SEED, Stores, dsn  # noqa: E402

S = Stores(sys.argv[1])
OUT = Path(sys.argv[2])
SERIES = sys.argv[sys.argv.index('--series') + 1] if '--series' in sys.argv else None
sys.path.insert(0, str(S.repo / 'scripts'))
from color import MODELS, neutral_dict  # noqa: E402  (the colours of every figure of the study)

LABEL = {'sel_B_ll': 'DLT-Mamba', 'sel_B_samelr': 'DLT-Mamba w/o loss'}
INK, INK2, GRID, SURFACE = neutral_dict['ink'], neutral_dict['ink2'], neutral_dict['grid'], neutral_dict['surface']
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7.5, 'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.labelcolor': INK, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.titlepad': 4,
    'mathtext.fontset': 'stix',
})


def label(arm):
    return LABEL.get(arm, MODELS[arm][0])


def style(ax):
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def legend(fig, arms, lines=False, y=0.0):
    handles = [Line2D([], [], linestyle=MODELS[a][3] if lines else 'none', linewidth=1.3, marker=MODELS[a][2],
                      markersize=5.5, color=MODELS[a][1], markeredgecolor=SURFACE, markeredgewidth=0.6, label=label(a))
               for a in arms]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, y),
               handlelength=3.0 if lines else 1.0, columnspacing=1.6)


def log_ticks(axis, lo, hi, most=7):
    """round tick values on a logarithmic axis: the coarsest family (1; 1, 3; 1, 2, 5; ...; steps of 0.01) that puts at
    least three ticks into [lo, hi], thinned to at most `most`"""
    tiers = [(1,), (1, 3), (1, 2, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8)]
    fams = [sorted({round(m * 10 ** e, 6) for e in range(-3, 4) for m in t}) for t in tiers]
    fams.append([round(0.01 * i, 2) for i in range(1, 100)])
    out = []
    for fam in fams:
        out = [x for x in fam if lo <= x <= hi]
        if len(out) >= 3:
            break
    step = math.ceil(len(out) / most) if out else 1
    out = out[::step]
    axis.set_major_locator(matplotlib.ticker.FixedLocator(out))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    axis.set_minor_locator(NullLocator())


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)
    print('wrote', OUT / f'{name}.pdf')


# ===================================================================================== efficiency
# A bubble chart as Figure 5 of the S-Mamba paper: test MSE against the training time per iteration, the area of every
# bubble proportional to the peak GPU memory of the training loop, on one scale for all panels (key at the bottom); the
# symbol of the model marks the exact position. A model whose MSE is more than 60 % above the lowest of its panel sits at
# the top edge with its MSE, so that the scale stays readable for the others.
EFF = S.efficiency()
FIN = {}
for r in S.rows('output/ablation/final.tsv'):
    if r.get('status') == 'ok' and r.get('seed') == SEED and (r.get('eval_split') or 'standard') == 'standard' \
            and r.get('train_epochs') == 20 and (r.get('vali_protocol') or 'official') == 'full':
        ds, H, arm = r['des'].split('_', 2)
        FIN[(ds, int(H), arm)] = r['mse']
CLIP = 1.6
KEY_GB = (0.5, 2, 8)                         # the size key; 1 GB = 1024 MB (the memory is stored in MiB)
PT2_PER_MB = 28.0 ** 2 / (16 * 1024)         # a bubble of 16 GB is 28 pt wide: area proportional to the memory
SYMBOL = 13                                  # area (pt^2) of the symbol at the centre of a bubble
EFF_W, EFF_H = 7.1, 2.5
fig, axes = plt.subplots(1, 4, figsize=(EFF_W, EFF_H))
fig.subplots_adjust(left=0.062, right=0.995, bottom=0.3, top=0.905, wspace=0.36)


def fit(values, radii, length, log=False, extra_hi=0.0):
    """limits of one axis that keep every bubble inside it: values in data units, radii and length in points; the span
    is solved by fixed-point iteration, since the data units per point depend on it"""
    v = [math.log10(x) for x in values] if log else list(values)
    lo, hi = min(v), max(v)
    span = max(hi - lo, 1e-9)
    for _ in range(50):
        per = span / length
        lo = min(x - r * per for x, r in zip(v, radii))
        hi = max(x + r * per for x, r in zip(v, radii)) + extra_hi * per
        if abs((hi - lo) - span) < 1e-12:
            break
        span = hi - lo
    return (10 ** lo, 10 ** hi) if log else (lo, hi)


for ax, (ds, H) in zip(axes, [('PEMS07', 12), ('ECL', 96), ('Traffic', 96), ('ETTm1', 96)]):
    pts = {a: (EFF[(ds, H)][a]['train_ms_iter'], FIN[(ds, H, a)], EFF[(ds, H)][a]['gpu_mem_mb']) for a in COMPARED}
    best = min(m for _, m, _ in pts.values())
    off = {a for a, (_, m, _) in pts.items() if m > CLIP * best}
    radius = {a: max(math.sqrt(PT2_PER_MB * mb), math.sqrt(SYMBOL)) / 2 + 2.0 for a, (_, _, mb) in pts.items()}
    box = ax.get_position()
    w_pt, h_pt = box.width * EFF_W * 72, box.height * EFF_H * 72
    inside = [a for a in COMPARED if a not in off]
    ax.set_xscale('log')
    ax.set_xlim(*fit([pts[a][0] for a in COMPARED], [radius[a] for a in COMPARED], w_pt, log=True))
    ylo, yhi = fit([pts[a][1] for a in inside], [radius[a] for a in inside], h_pt, extra_hi=9.0 if off else 0.0)
    ax.set_ylim(ylo, yhi)
    for a in sorted(COMPARED, key=lambda a: -pts[a][2]):           # the largest bubble below, the smallest on top
        x, m, mb = pts[a]
        col = MODELS[a][1]
        ax.scatter(x, yhi if a in off else m, s=PT2_PER_MB * mb, marker='o', facecolor=to_rgba(col, 0.28),
                   edgecolor=to_rgba(col, 0.9), linewidth=0.7, zorder=2, clip_on=False)
    for z, a in enumerate(reversed(COMPARED)):                        # the symbols above every bubble, DLT-Mamba last
        x, m, _ = pts[a]
        ax.scatter(x, yhi if a in off else m, s=SYMBOL, marker=MODELS[a][2], color=MODELS[a][1], edgecolor=SURFACE,
                   linewidth=0.5, zorder=10 + z, clip_on=False)
        if a in off:
            ax.annotate(f'{m:.3f}↑', (x, yhi), xytext=(4.5, -0.5), textcoords='offset points', fontsize=6.3, color=INK2,
                        va='center', ha='left', annotation_clip=False)
    lo, hi = ax.get_xlim()
    log_ticks(ax.xaxis, lo, hi)
    ax.set_title(f'{dsn(ds)} ($H$ = {H})')
    ax.set_xlabel('training time (ms/iter)')
    style(ax)
axes[0].set_ylabel('test MSE')
models = [(Line2D([], [], linestyle='none', marker='o', markersize=9, markerfacecolor=to_rgba(MODELS[a][1], 0.28),
                  markeredgecolor=to_rgba(MODELS[a][1], 0.9), markeredgewidth=0.7),
           Line2D([], [], linestyle='none', marker=MODELS[a][2], markersize=math.sqrt(SYMBOL), color=MODELS[a][1],
                  markeredgecolor=SURFACE, markeredgewidth=0.5)) for a in COMPARED]
fig.legend(models, [label(a) for a in COMPARED], handler_map={tuple: HandlerTuple(ndivide=1)}, loc='center',
           ncol=len(COMPARED), frameon=False, bbox_to_anchor=(0.335, 0.075), handlelength=1.2, columnspacing=1.2)
# the size key, drawn in an axes whose data units are points: hollow circles of the bubble scale with their memory
kx0, kw, kh = 0.672, 0.325, 0.15
kax = fig.add_axes((kx0, 0.075 - kh / 2, kw, kh))
kax.set_axis_off()
kw_pt, kh_pt = kw * EFF_W * 72, kh * EFF_H * 72
kax.set_xlim(0, kw_pt)
kax.set_ylim(0, kh_pt)
kax.text(0, kh_pt / 2, 'peak memory', va='center', ha='left', fontsize=7, color=INK2)
x = 50.0
for gb in KEY_GB:
    d = math.sqrt(PT2_PER_MB * gb * 1024)
    kax.scatter(x + d / 2, kh_pt / 2, s=d * d, marker='o', facecolor='none', edgecolor=INK2, linewidth=0.7, clip_on=False)
    kax.text(x + d + 2.5, kh_pt / 2, f'{gb:g} GB', va='center', ha='left', fontsize=7, color=INK)
    x += d + 29.0
save(fig, 'fig_efficiency')

# ===================================================================================== look-back
LB = S.lookback()
LB_DS = ['ETTm1', 'Weather', 'ECL', 'PEMS08']
fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.05))
for ax, ds in zip(axes, LB_DS):
    Ts = sorted(T for d, T in LB if d == ds)
    for z, a in enumerate(reversed(COMPARED)):
        name, col, marker, ls = MODELS[a]
        ax.plot(Ts, [LB[(ds, T)][a]['mse'] for T in Ts], marker=marker, markersize=4, linewidth=1.1, linestyle=ls, color=col,
                markeredgecolor=SURFACE, markeredgewidth=0.5, zorder=2 + z)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(Ts)
    ax.set_xticklabels([str(T) for T in Ts])
    ax.xaxis.set_minor_locator(NullLocator())
    lo, hi = ax.get_ylim()
    log_ticks(ax.yaxis, lo, hi)
    ax.set_title(f'{dsn(ds)} ($H$ = 96)')
    ax.set_xlabel('look-back $T$')
    style(ax)
axes[0].set_ylabel('test MSE (log scale)')
legend(fig, COMPARED, lines=True)
fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.0)
save(fig, 'fig_lookback')

# ===================================================================================== robustness
ROB = S.robustness()
R_ARMS = ['smamba', 'sel_B_samelr', 'sel_B_ll']
R_DS = ['ETTm1', 'ETTm2', 'Weather', 'PEMS04', 'PEMS08']
partial = {ds for ds in R_DS for a in R_ARMS if len(ROB.get((ds, 'noise', 0.0), {}).get(a, {})) < 4}
fig, axes = plt.subplots(2, 5, figsize=(7.1, 3.15))
for j, ds in enumerate(R_DS):
    for i, kind in enumerate(('noise', 'mask')):
        ax = axes[i][j]
        xs = sorted({x for (d, k, x) in ROB if d == ds and k == kind} | {0.0})
        for z, a in enumerate(R_ARMS):
            ys = [S.robust_avg(ROB, ds, kind if x > 0 else 'noise', x, a, 'mse') for x in xs]
            name, col, marker, ls = MODELS[a]
            ax.plot(xs, ys, marker=marker, markersize=3.6, linewidth=1.1, linestyle=ls, color=col, markeredgecolor=SURFACE,
                    markeredgewidth=0.4, zorder=4 if a == 'smamba' else 2 + z)
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{x:g}' for x in xs])
        if i == 0:
            ax.set_title(dsn(ds) + ('*' if ds in partial else ''))
        ax.set_xlabel('noise std' if kind == 'noise' else 'share missing', fontsize=7.5, labelpad=1.5)
        style(ax)
    axes[0][0].set_ylabel('test MSE (noise)')
    axes[1][0].set_ylabel('test MSE (missing)')
legend(fig, R_ARMS, lines=True)
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.6)
save(fig, 'fig_robustness')

# ===================================================================================== case study
CS_ORDER = ['PEMS04', 'PEMS08', 'ETTm1', 'ECL', 'Traffic']
SER = S.series(SERIES)
if SER is None:
    print('case study: output/case_study/series.tsv does not exist yet; run scripts/case_study/case_study.py in the '
          'mambadlt repository (it needs the saved test forecasts) and rerun this script')
else:
    CS_ARMS = ['smamba', 'sel_B_samelr', 'sel_B_ll']
    keys = sorted(SER, key=lambda k: (CS_ORDER.index(k[0]) if k[0] in CS_ORDER else len(CS_ORDER), k[1]))

    def curves(rows, panel):
        out = {}
        for r in rows:
            if r['panel'] == panel:
                out.setdefault(r['series'], []).append((r['step'], r['value']))
        return {k: sorted(v) for k, v in out.items()}

    fig, axes = plt.subplots(1, len(keys), figsize=(7.1, 1.95), squeeze=False)
    for ax, key in zip(axes[0], keys):
        rows = SER[key]
        c = curves(rows, 'forecast')
        truth = c['input'] + c['target']
        ax.plot([t for t, _ in truth], [v for _, v in truth], color=INK, linewidth=0.9, zorder=2)
        # the bias of each forecast in the two halves of the horizon, in % of the range of the target (quoted in the text)
        tgt = dict(c['target'])
        rng = max(tgt.values()) - min(tgt.values())
        half = len(tgt) // 2
        print(f'case study {key[0]}-{key[1]}, channel {rows[0]["channel"]}: mean error (forecast - target) in % of the range '
              f'of the target, first / second half of the horizon: ' + ', '.join(
                  f'{label(a)} {100 * statistics.mean(v - tgt[t] for t, v in c[a][:half]) / rng:+.1f} / '
                  f'{100 * statistics.mean(v - tgt[t] for t, v in c[a][half:]) / rng:+.1f}' for a in CS_ARMS))
        for z, a in enumerate(CS_ARMS):
            name, col, marker, ls = MODELS[a]
            ax.plot([t for t, _ in c[a]], [v for _, v in c[a]], color=col, linewidth=1.1, linestyle=ls, zorder=3 + z)
        ax.axvline(-0.5, color=INK2, linewidth=0.6, zorder=1)
        ax.set_title(f'{dsn(key[0])}, channel {rows[0]["channel"]}')
        ax.set_xlabel('step', fontsize=7.5, labelpad=1.5)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        style(ax)
    axes[0][0].set_ylabel('value')
    handles = [Line2D([], [], color=INK, linewidth=0.9, label='ground truth')] + \
              [Line2D([], [], color=MODELS[a][1], linewidth=1.3, linestyle=MODELS[a][3], label=label(a)) for a in CS_ARMS]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=3.0, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    save(fig, 'fig_case_study')

    nb_keys = [k for k in keys if any(r['panel'] == 'neighbour' for r in SER[k])]
    if nb_keys:
        # the neighbour is a measured series, not a model: drawn in the secondary ink (dashed), not in a model's colour
        fig, axes = plt.subplots(1, len(nb_keys), figsize=(3.5, 2.0) if len(nb_keys) == 1 else (7.1, 2.0), squeeze=False)
        for ax, key in zip(axes[0], nb_keys):
            rows = [r for r in SER[key] if r['panel'] == 'neighbour']
            c = curves(rows, 'neighbour')
            r0 = rows[0]
            ax.plot([t for t, _ in c['neighbour']], [v for _, v in c['neighbour']], color=INK2, linewidth=1.0, linestyle='--', zorder=2)
            ax.plot([t for t, _ in c['sensor']], [v for _, v in c['sensor']], color=INK, linewidth=0.9, zorder=3)
            ax.axvline(-0.5, color=INK2, linewidth=0.6, zorder=1)
            ax.set_title(f'{dsn(key[0])}: sensor {r0["channel"]}, neighbour {r0["neighbour"]} '
                         f'(lag {r0["lag"]}, $|\\rho|$ = {float(r0["ccf"]):.2f})')
            ax.set_xlabel('step', fontsize=7.5, labelpad=1.5)
            style(ax)
        axes[0][0].set_ylabel('scaled value')
        handles = [Line2D([], [], color=INK, linewidth=0.9, label='sensor'),
                   Line2D([], [], color=INK2, linewidth=1.0, linestyle='--', label='neighbour, shifted by its lag')]
        fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=3.0, columnspacing=1.6)
        fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
        save(fig, 'fig_case_neighbours')
