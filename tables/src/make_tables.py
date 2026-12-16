"""Generate the LaTeX tables of the DLT-Mamba paper from the result stores of the mambadlt repository.

usage: python tables/src/make_tables.py <mambadlt repository> <out_dir>

The stores are read with tables/src/results.py, which applies the filters of the table scripts of that repository.
Every number is computed from the stores; the script also prints the derived numbers quoted in the text (changes, sign
tests over the datasets, ratios), so the manuscript can be checked.

datasets.tex           dataset statistics (counted on the data files; ETT holdout rows from
                       output/mechanism/holdout_checks.json; the road networks from output/mechanism/screen_lag.json)
full_traffic.tex,      the three result tables of the S-Mamba paper (its Tables 2-4: Traffic and PEMS; ETT; Electricity,
full_ett.tex,          Exchange, Weather and Solar-Energy), four horizons and Avg, eleven models: DLT-Mamba run in our code
full_other.tex         base and the ten models of the S-Mamba paper as published there (our S-Mamba runs, the paired
                       reference, are in the ablation table)   output/ablation/final.tsv; tables/src/smamba_paper_tables.json
                                          (checked against assets/reported.json)
ablation.tex           one component at a time: change against DLT-Mamba per dataset   output/ablation/final.tsv
holdout.tex            ETT holdout (the months after the benchmark test split), three seeds   output/ablation/final.tsv
efficiency.tex         MSE, parameters, training time, memory and inference time in the efficiency setting of the
                       S-Mamba paper                       output/efficiency/efficiency.tsv, output/ablation/final.tsv
sensitivity.tex        one setting of DLT-Mamba changed at a time, H = 96, three seeds   output/hyperparam/sensitivity.tsv
case_study.tex         the test windows of the case study                                output/case_study/windows.tsv
time_step.tex          lead-lag diagnostic at 5 minutes and 1 hour (PEMS, Traffic), and on the road networks
                                          output/mechanism/time_step.json, output/mechanism/screen_lag.json
road.tex               the lag-rich road networks METR-LA and Seattle: DLT-Mamba, its variants and four baselines,
                       three seeds, every model at its learning rate chosen on validation
                                          output/speed/speed.tsv, speed_lr.tsv (scripts/ablation/speed_table.py)
road_lr.tex            the learning rates chosen on validation for the road networks (supplementary material)
                                          src/configs/selected_lr.json
screen.tex             the model-free screening of the candidate road and sensor networks (supplementary material)
                                          output/mechanism/screen_lag.json
road_masked.tex        METR-LA without its filled readings, as road.tex (supplementary material): test passes of the
                       checkpoints of the runs of road.tex       output/speed/speed_masked.tsv (speed_table.py)
lookback.tex           look-back 48 to 720 at H = 96, five models                         output/lookback/lookback.tsv
lookback_seeds.tex     the same for DLT-Mamba and PatchTST over three seeds (ETTm1, Weather)   output/lookback/lookback.tsv
robustness.tex         zero-shot Gaussian noise and missing values                        output/robustness/robustness.tsv
baselines.tex          our runs of S-Mamba and the baselines against the published MSE    final.tsv, lookback.tsv
factorial.tex          S-Mamba, the loss alone, the branch alone and both, with the interaction (benchmark split, ETT
                       holdout, road networks)      scripts/ablation/factorial.py of the mambadlt repository (splits())
dev_sites.tex          development: where the lag signal enters, change of the test MSE and of the best validation loss
                       against S-Mamba          scripts/ablation/vali_select.py of the mambadlt repository (sites())
vali_select.tex        development: the two choices made with test errors in view, made again on the best validation
                       loss of the same runs      scripts/ablation/vali_select.py (pairs()); headline() and
                                                  references() (the S-Mamba runs of the DLT repository) printed
"""
import collections
import json
import statistics
import sys
from pathlib import Path

from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import (COMPARED, DS_ALL, PAPER_OF, PUB_NAME, PUBLISHED, SEED, SPEED_DS, Stores, change, dsn,  # noqa: E402
                     horizons, mean_of)

S = Stores(sys.argv[1])
OUT = Path(sys.argv[2])
STD, HOLD = S.final('standard'), S.final('holdout')
OURS = r'\textbf{\model{}}'
NAME = {'sel_B_ll': OURS, 'smamba': 'S-Mamba', 'itransformer': 'iTransformer', 'patchtst': 'PatchTST', 'dlinear': 'DLinear'}
THREE_SEEDS = sorted({ds for (ds, H), c in STD.items() if len(c.get('sel_B_ll', {})) > 1}, key=DS_ALL.index)


def tpct(d, nd=1):
    """signed percentage for a table cell, with a real minus sign; 0.0 without a sign when it rounds to zero"""
    t = f'{100 * d:+.{nd}f}'
    if float(t) == 0:
        return f'{0:.{nd}f}'
    return t.replace('-', '$-$', 1) if t.startswith('-') else t


def pct(d, nd=1):
    return f'{100 * d:+.{nd}f}%'


def fp(p):
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'


def write(name, lines):
    (OUT / name).write_text('\n'.join(l for l in lines if l is not None) + '\n')
    print(f'-- wrote {name}')


def marked(vals, nd=3, second=True):
    """cells of one comparison (lower is better): best in \\best, second best in \\second, at the displayed precision"""
    r = [None if v is None else round(v, nd) for v in vals]
    distinct = sorted({x for x in r if x is not None})
    b = distinct[0] if distinct else None
    s = distinct[1] if second and len(distinct) > 1 else None
    out = []
    for v, x in zip(vals, r):
        if v is None:
            out.append('--')
            continue
        t = f'{v:.{nd}f}'
        out.append(f'\\best{{{t}}}' if x == b else (f'\\second{{{t}}}' if x == s else t))
    return out


def sign(values, worse=False):
    """datasets in which the change is negative (better) or positive (worse), with a two-sided sign test"""
    k = sum((v > 0) if worse else (v < 0) for v in values)
    return k, len(values), binomtest(k, len(values)).pvalue


def fmt_params(n):
    return f'{n / 1e6:.2f}M' if n >= 1e6 else (f'{n / 1e3:.1f}K' if n >= 1e3 else str(int(n)))


def star(ds):
    return dsn(ds) + ('$^\\ast$' if ds in THREE_SEEDS else '')


# ===================================================================================== datasets
# Variates, time steps, granularity and split counted on the data files (verified for the DLT study on 2026-11-18, the
# loaders of both code bases); the holdout rows of the ETT files from output/mechanism/holdout_checks.json.
DATASETS = [('Traffic', 862, 17544, '1 hour', '7:1:2'), ('PEMS03', 358, 26208, '5 min', '6:2:2'),
            ('PEMS04', 307, 16992, '5 min', '6:2:2'), ('PEMS07', 883, 28224, '5 min', '6:2:2'),
            ('PEMS08', 170, 17856, '5 min', '6:2:2'), ('ETTm1 \\& ETTm2', 7, 69680, '15 min', '12:4:4'),
            ('ETTh1 \\& ETTh2', 7, 17420, '1 hour', '12:4:4'), ('Electricity', 321, 26304, '1 hour', '7:1:2'),
            ('Exchange', 8, 7588, '1 day', '7:1:2'), ('Weather', 21, 52696, '10 min', '7:1:2'),
            ('Solar-Energy', 137, 52560, '10 min', '7:1:2')]
HOLD_ROWS = {ds: v['periods']['holdout']['rows'] for ds, v in S.mechanism('holdout_checks').items()}
print('\n== datasets; ETT holdout rows:', HOLD_ROWS)
SCREEN = {r['name']: r for r in S.mechanism('screen_lag')}
ROAD = {'METR-LA': SCREEN['METR-LA'], 'Seattle': SCREEN['Seattle, January-April']}   # the rows of the screening that are used
for ds, r in ROAD.items():
    print(f"  {ds}: {r['variables']} variates, {r['steps']} steps of {r['step']}, filled (missing) readings "
          f"{100 * r['filled']:.2f} %")


def thousands(n):
    return f'{n:,}'.replace(',', '{,}')


lines = [r'\begin{tabular}{lrrccr}', r'\toprule',
         r'Dataset & Variates & Time steps & Granularity & Split & Holdout \\', r'\midrule']
for name, c, n, gran, split in DATASETS:
    hold = '--'
    if name.startswith('ETT'):
        pair = [d for d in HOLD_ROWS if d[:4] == name[:4]]
        assert len({HOLD_ROWS[d] for d in pair}) == 1, pair
        hold = thousands(HOLD_ROWS[pair[0]])
        months = {'ETTm': 12 * 30 * 24 * 4, 'ETTh': 12 * 30 * 24}[name[:4]]     # 12 months of 30 days in the loader
        assert months * 20 // 12 + HOLD_ROWS[pair[0]] == n, (name, months, n)
    lines.append(f'{name} & {c} & {thousands(n)} & {gran} & {split} & {hold} \\\\')
lines.append(r'\midrule')
for ds, r in ROAD.items():                       # split 6:2:2 as on PEMS (the loader of the road networks is that of PEMS)
    assert r['step'] == '5 min', r
    lines.append(f"{dsn(ds)} & {r['variables']} & {thousands(r['steps'])} & 5 min & 6:2:2 & -- \\\\")
lines += [r'\bottomrule', r'\end{tabular}']
write('datasets.tex', lines)

# ===================================================================================== full results (three tables)
# The three result tables of the S-Mamba paper (its Tables 2-4: traffic-related, ETT, other datasets), four horizons and
# Avg, with eleven models: DLT-Mamba run in our code base and the ten models of the S-Mamba paper as published there
# (S-Mamba and nine baselines; tables/src/smamba_paper_tables.json). Our S-Mamba runs (same code, protocol and seeds as
# DLT-Mamba) are not in these tables; they are the paired reference of the text and of the ablation table. Avg of our
# runs: the mean over the horizons of the seed means; Avg of the published models: the Avg row of the S-Mamba paper.
print('\n== full results: eleven models, four horizons and Avg (the three tables of the S-Mamba paper)')
print('datasets with three seeds:', THREE_SEEDS)
PAPER = json.load(open(Path(__file__).resolve().parent / 'smamba_paper_tables.json'))
PAPER_MODELS = PAPER['models']
PAPER = PAPER['results']
for m in PUBLISHED:                  # the transcription agrees with the published results held by the mambadlt repository
    for ds in DS_ALL:
        for h in [str(H) for H in horizons(ds)] + ['avg']:
            ref = S.reported[m][ds]['Avg' if h == 'avg' else h]
            assert list(ref) == PAPER[m][ds][h], (m, ds, h, ref, PAPER[m][ds][h])
print(f'  transcription of the S-Mamba paper: {len(PAPER_MODELS)} models; the six held by the mambadlt repository agree '
      'in every cell')
FULL = [('ours', 'sel_B_ll')] + [('pub', m) for m in PAPER_MODELS]
FULL_NAME = {('ours', 'sel_B_ll'): OURS, ('pub', 'S_Mamba'): 'S-Mamba'}
FULL_TABLES = [('full_traffic.tex', ['Traffic', 'PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']),
               ('full_ett.tex', ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2']),
               ('full_other.tex', ['ECL', 'Exchange', 'Weather', 'Solar'])]


def label(k):
    return FULL_NAME.get(k, PUB_NAME.get(k[1], k[1]))


def full_value(k, ds, H):
    """(MSE, MAE) of one model in one row of the full tables; H 'Avg' for the mean over the four horizons"""
    src, m = k
    if src == 'pub':
        return tuple(PAPER[m][ds]['avg' if H == 'Avg' else str(H)])
    if H == 'Avg':
        return S.avg(STD, ds, m)
    c = STD[(ds, H)][m]
    return mean_of(c.values(), 'mse'), mean_of(c.values(), 'mae')


def rank_of(vals, i, nd=3):
    """rank of entry i at the displayed precision (1 + the number of strictly lower values)"""
    r = [round(v, nd) for v in vals]
    return 1 + sum(x < r[i] for x in r)


places = collections.defaultdict(collections.Counter)      # (table, 'best'|'second', 'H'|'Avg') -> model -> count
ranks = {}                                                  # (dataset, H, metric) -> rank of DLT-Mamba among the eleven
NCOL = 2 + 2 * len(FULL)
for name, datasets in FULL_TABLES:
    lines = [r'\begin{tabular}{c|c|' + '|'.join(['cc'] * len(FULL)) + '}', r'\toprule',
             r'\multicolumn{2}{c|}{Models} & ' + ' & '.join(
                 r'\multicolumn{2}{c' + ('|' if i < len(FULL) - 1 else '') + '}{' + label(k) + '}' for i, k in enumerate(FULL)) + r' \\',
             ' '.join(r'\cmidrule(lr){' + f'{3 + 2 * i}-{4 + 2 * i}' + '}' for i in range(len(FULL))),
             r'\multicolumn{2}{c|}{Metric} & ' + ' & '.join(['MSE & MAE'] * len(FULL)) + r' \\', r'\midrule']
    for di, ds in enumerate(datasets):
        rows = []
        for H in list(horizons(ds)) + ['Avg']:
            vals = [full_value(k, ds, H) for k in FULL]
            cells = []
            for j, metric in enumerate(('MSE', 'MAE')):
                col = marked([v[j] for v in vals])
                cells.append(col)
                for k, t in zip(FULL, col):
                    for kind in ('best', 'second'):
                        if t.startswith('\\' + kind + '{'):
                            places[(name, kind, 'Avg' if H == 'Avg' else 'H')][k] += 1
                ranks[(ds, H, metric)] = rank_of([v[j] for v in vals], 0)
            rows.append(f' & {H} & ' + ' & '.join(f'{a} & {b}' for a, b in zip(*cells)) + r' \\')
        lines.append(r'\multirow{5}{*}{\rotatebox{90}{' + star(ds) + '}}' + rows[0])
        lines += rows[1:4] + [r'\cmidrule(lr){2-' + str(NCOL) + '}', rows[4]]
        if di < len(datasets) - 1:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    write(name, lines)
for name, datasets in FULL_TABLES:
    for scope in ('H', 'Avg'):
        n = len(datasets) * (4 if scope == 'H' else 1) * 2
        print(f'  {name} {scope:3s} ({n} cells, MSE and MAE): best ' +
              ', '.join(f'{label(k)} {c}' for k, c in places[(name, "best", scope)].most_common()) + '; second ' +
              ', '.join(f'{label(k)} {c}' for k, c in places[(name, "second", scope)].most_common()))
for scope in ('H', 'Avg'):
    tot_b, tot_s = collections.Counter(), collections.Counter()
    for name, _ in FULL_TABLES:
        tot_b.update(places[(name, 'best', scope)])
        tot_s.update(places[(name, 'second', scope)])
    print(f'  all tables, {scope}: best ' + ', '.join(f'{label(k)} {c}' for k, c in tot_b.most_common()) +
          '; second ' + ', '.join(f'{label(k)} {c}' for k, c in tot_s.most_common()))
for metric in ('MSE', 'MAE'):
    rk = collections.Counter(ranks[(ds, H, metric)] for ds in DS_ALL for H in horizons(ds))
    ra = {ds: ranks[(ds, 'Avg', metric)] for ds in DS_ALL}
    print(f'  rank of DLT-Mamba among the eleven, {metric}: horizons {dict(sorted(rk.items()))}; Avg per dataset {ra}')
print('  Avg per dataset (MSE): the three lowest at the displayed precision; DLT-Mamba against the best other model')
for ds in DS_ALL:
    for j, metric in enumerate(('MSE', 'MAE')):
        vals = {k: full_value(k, ds, 'Avg')[j] for k in FULL}
        order = sorted(FULL, key=lambda k: (round(vals[k], 3), vals[k]))
        other = min((k for k in FULL if k != ('ours', 'sel_B_ll')), key=lambda k: vals[k])
        pub = min((k for k in FULL if k[0] == 'pub'), key=lambda k: vals[k])
        print(f'    {ds:9s} {metric}: ' + ', '.join(f'{label(k)} {vals[k]:.3f}' for k in order[:3]) +
              f'; DLT-Mamba {vals[("ours", "sel_B_ll")]:.4f} vs best other {label(other)} {vals[other]:.4f} '
              f'({pct(vals[("ours", "sel_B_ll")] / vals[other] - 1)}), vs best published {label(pub)} {vals[pub]:.3f} '
              f'({pct(vals[("ours", "sel_B_ll")] / vals[pub] - 1)})')
print('  our S-Mamba against the published S-Mamba (Avg row; MSE / MAE):')
for ds in DS_ALL:
    o, p = S.avg(STD, ds, 'smamba'), PAPER['S_Mamba'][ds]['avg']
    q = S.published('S_Mamba', ds)
    print(f'    {ds:9s} {pct(o[0] / p[0] - 1)} / {pct(o[1] / p[1] - 1)}   (against the mean of the published horizons: '
          f'{pct(o[0] / q[0] - 1)} / {pct(o[1] / q[1] - 1)})')
low = collections.Counter()
for ds in DS_ALL:
    o, p = S.avg(STD, ds, 'sel_B_ll'), PAPER['S_Mamba'][ds]['avg']
    low['mse'] += round(o[0], 3) < p[0]
    low['mse_eq'] += round(o[0], 3) == p[0]
    low['mae'] += round(o[1], 3) < p[1]
print(f'  DLT-Mamba Avg below the published S-Mamba at the displayed precision: MSE {low["mse"]}/13 (equal {low["mse_eq"]}), '
      f'MAE {low["mae"]}/13')

# paired comparison with our S-Mamba (same code, protocol and seeds)
print('\n== paired comparison with S-Mamba (ours): mean over the horizons of the change on the shared seeds')
changes = {ds: S.ds_change(STD, ds, 'sel_B_ll', 'smamba') for ds in DS_ALL}
for ds in DS_ALL:
    print(f'  {ds:9s} {pct(changes[ds][0])} / {pct(changes[ds][1])}')
k_mse, n, p_mse = sign([changes[d][0] for d in DS_ALL])
k_mae, _, p_mae = sign([changes[d][1] for d in DS_ALL])
print(f'  better than S-Mamba (ours): MSE {k_mse}/{n} (p {fp(p_mse)}), MAE {k_mae}/{n} (p {fp(p_mae)})')
sets = [(ds, H) for ds in DS_ALL for H in horizons(ds)]
better = [change(STD[s], 'sel_B_ll', 'smamba') for s in sets]
print(f'  settings better (MSE): {sum(b[0] < 0 for b in better)} of {len(better)}; (MAE): {sum(b[1] < 0 for b in better)}')
runs = [(STD[s]['sel_B_ll'][sd]['mse'] < STD[s]['smamba'][sd]['mse']) for s in sets for sd in STD[s]['sel_B_ll'] if sd in STD[s]['smamba']]
print(f'  runs better (MSE, paired by seed): {sum(runs)} of {len(runs)}')
three = [s for s in sets if len(STD[s]['sel_B_ll']) > 1]
allthree = [s for s in three if all(STD[s]['sel_B_ll'][sd]['mse'] < STD[s]['smamba'][sd]['mse'] for sd in STD[s]['sel_B_ll'])]
print(f'  settings with three seeds where all three are better: {len(allthree)} of {len(three)};',
      'not:', [s for s in three if s not in allthree])
pems = [changes[d] for d in DS_ALL if d.startswith('PEMS')]
rest = [changes[d] for d in DS_ALL if not d.startswith('PEMS') and d != 'Traffic']
print('  PEMS MSE change {:.1f}..{:.1f} %, MAE {:.1f}..{:.1f} %; other datasets (not Traffic) MSE {:.1f}..{:.1f} %, MAE {:.1f}..{:.1f} %'.format(
    100 * min(c[0] for c in pems), 100 * max(c[0] for c in pems), 100 * min(c[1] for c in pems), 100 * max(c[1] for c in pems),
    100 * min(c[0] for c in rest), 100 * max(c[0] for c in rest), 100 * min(c[1] for c in rest), 100 * max(c[1] for c in rest)))
pems_runs = [STD[s]['sel_B_ll'][sd]['mse'] < STD[s]['smamba'][sd]['mse'] for s in sets if s[0].startswith('PEMS')
             for sd in STD[s]['sel_B_ll'] if sd in STD[s]['smamba']]
print(f'  PEMS runs better (MSE): {sum(pems_runs)} of {len(pems_runs)}')
for H in horizons('Traffic'):
    c = change(STD[('Traffic', H)], 'sel_B_ll', 'smamba')
    print(f'  Traffic H={H}: {pct(c[0])} / {pct(c[1])}')

# ===================================================================================== controls (paired, every dataset)
print('\n== controls on the benchmark split: per-dataset mean change, datasets better (sign test)')
CONTRASTS = [('sel_B_ll', 'smamba', 'DLT-Mamba vs S-Mamba'), ('sel_B_samelr', 'smamba', 'w/o loss vs S-Mamba'),
             ('smamba_ll', 'smamba', 'S-Mamba+loss vs S-Mamba'), ('sel_B_ll', 'smamba_ll', 'branch: DLT-Mamba vs S-Mamba+loss'),
             ('sel_B_ll', 'sel_B_nolag_ll', 'lags: DLT-Mamba vs lag 0'), ('sel_B_ll', 'sel_B_mae', 'neighbours: DLT-Mamba vs MAE')]
for x, y, lab in CONTRASTS:
    ch = {ds: S.ds_change(STD, ds, x, y) for ds in DS_ALL}
    km, nn, pm = sign([ch[d][0] for d in DS_ALL])
    ka, _, pa = sign([ch[d][1] for d in DS_ALL])
    print(f'  {lab}: MSE better {km}/{nn} (p {fp(pm)}), MAE {ka}/{nn} (p {fp(pa)}); ' +
          ', '.join(f'{d} {100 * ch[d][0]:+.1f}/{100 * ch[d][1]:+.1f}' for d in DS_ALL))

# ===================================================================================== ablation
print('\n== ablation: change against DLT-Mamba (positive = the variant is worse)')
VARIANTS = [('sel_B_samelr', r'w/o loss ($\lambda = 0$)'), ('smamba_ll', r'w/o branch (S-Mamba + loss)'),
            ('sel_B_nolag_ll', r'w/o lags (lag 0)'), ('sel_B_mae', r'w/o loss neighbours (MSE + MAE)'),
            ('sel_B_ll_randnb', r'random neighbours'), ('sel_B_ll_static', r'static kernels (\dlt{})'),
            ('sel_ll', r'signal in $\mathbf{B}$, $\mathbf{C}$, $\boldsymbol{\Delta}$'), ('smamba', r'S-Mamba (neither)')]
lines = [r'\begin{tabular}{l|c|' + 'c' * len(DS_ALL) + '|c}', r'\toprule',
         'Variant & & ' + ' & '.join(dsn(d) for d in DS_ALL) + r' & Worse in \\', r'\midrule']
for i, (v, lab) in enumerate(VARIANTS):
    ch = {ds: S.ds_change(STD, ds, v, 'sel_B_ll') for ds in DS_ALL}
    got = [d for d in DS_ALL if ch[d]]
    for j, metric in enumerate(('MSE', 'MAE')):
        k, n, p = sign([ch[d][j] for d in got], worse=True)
        cells = [tpct(ch[d][j]) if ch[d] else '--' for d in DS_ALL]
        head = r'\multirow{2}{*}{' + lab + '}' if j == 0 else ''
        lines.append(f'{head} & {metric} & ' + ' & '.join(cells) + f' & {k}/{n} ({fp(p)}) \\\\')
        print(f'  {v:16s} {metric}: worse in {k}/{n} (p {fp(p)}); ' + ', '.join(f'{d} {100 * ch[d][j]:+.1f}' for d in got))
    if i < len(VARIANTS) - 1:
        lines.append(r'\midrule' if v in ('sel_ll',) else r'\cmidrule(lr){1-' + str(len(DS_ALL) + 3) + '}')
lines += [r'\bottomrule', r'\end{tabular}']
write('ablation.tex', lines)
for v in ('sel_B_ll_randnb', 'sel_B_ll_static', 'sel_ll'):
    tot = [0.0, 0.0]
    for c in STD.values():
        for sd in set(c.get(v, {})) & set(c.get('sel_B_ll', {})):
            tot[0] += c[v][sd]['mse']
            tot[1] += c['sel_B_ll'][sd]['mse']
    print(f'  {v}: summed MSE over the shared settings {pct(tot[0] / tot[1] - 1)}')

# ===================================================================================== branch x loss (supplement)
# S-Mamba, the loss alone (smamba_ll), the branch alone (sel_B_samelr) and both (sel_B_ll) on the seeds the four share:
# splits() of scripts/ablation/factorial.py of the mambadlt repository (benchmark split, seed 2021: smamba_ll ran one
# seed; ETT holdout and road networks, seeds 2021-2023; the road networks have no branch-only run)
print('\n== branch x loss: change against S-Mamba (interaction: both - branch - loss + S-Mamba, in % of S-Mamba)')
FAC = S.script('factorial').splits()
FAC_EFFECTS = ('loss', 'branch', 'both', 'interaction')
FAC_TITLE = {'Benchmark split': 'Benchmark split (seed 2021)', 'ETT holdout': 'ETT holdout (three seeds)',
             'Road networks': 'Road networks (three seeds; no run of the branch alone)'}
lines = [r'\begin{tabular}{l|c|cccc|c|cccc}', r'\toprule',
         r' & \multicolumn{5}{c|}{MSE} & \multicolumn{5}{c}{MAE} \\', r'\cmidrule(lr){2-6} \cmidrule(lr){7-11}',
         r'Dataset & S-Mamba & Loss & Branch & Both & Inter. & S-Mamba & Loss & Branch & Both & Inter. \\']
for title, dec in FAC:
    lines += [r'\midrule', r'\multicolumn{11}{l}{\emph{' + FAC_TITLE[title] + r'}} \\', r'\midrule']
    for ds, r in dec.items():
        cells = []
        for k in ('mse', 'mae'):
            cells.append(f"{r['value'][k]['smamba']:.3f}")
            cells += [tpct(r['effect'][k][e]) if e in r['effect'][k] else '--' for e in FAC_EFFECTS]
        lines.append(f'{dsn(ds)} & ' + ' & '.join(cells) + r' \\')
        print(f'  {title} {ds} (seeds {r["seeds"]}): MSE ' + ', '.join(
            f'{e} {pct(r["effect"]["mse"][e])}' + (' [{} .. {}]'.format(*(pct(x) for x in r['range']['mse'][e])) if r['range'] else '')
            for e in FAC_EFFECTS if e in r['effect']['mse']) + '; MAE ' +
            ', '.join(f'{e} {pct(r["effect"]["mae"][e])}' for e in FAC_EFFECTS if e in r['effect']['mae']))
lines += [r'\bottomrule', r'\end{tabular}']
write('factorial.tex', lines)
FAC_BENCH = dict(FAC)['Benchmark split']


def fac_range(datasets, e, k='mse', dec=None):
    v = [(dec or FAC_BENCH)[d]['effect'][k][e] for d in datasets]
    return f'{100 * min(v):+.1f} .. {100 * max(v):+.1f} %'


PEMS = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']
for e in FAC_EFFECTS:
    print(f'  PEMS {e}: MSE {fac_range(PEMS, e)}, MAE {fac_range(PEMS, e, "mae")}')
print('  PEMS share of the branch alone in both (MSE): ' + ', '.join(
    f'{d} {FAC_BENCH[d]["effect"]["mse"]["branch"] / FAC_BENCH[d]["effect"]["mse"]["both"]:.3f}' for d in PEMS))
CALM = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Exchange', 'Weather']
for e in FAC_EFFECTS:
    print(f'  ETT, Exchange, Weather {e}: MSE {fac_range(CALM, e)}; all but PEMS and Traffic: '
          f'{fac_range([d for d in DS_ALL if d not in PEMS + ["Traffic"]], e)}')
FAC_HOLD = dict(FAC)['ETT holdout']
for e in FAC_EFFECTS:
    print(f'  holdout {e}: MSE {fac_range(list(FAC_HOLD), e, dec=FAC_HOLD)}, MAE {fac_range(list(FAC_HOLD), e, "mae", FAC_HOLD)}')

# ===================================================================================== ETT holdout
print('\n== ETT holdout (three seeds)')
HARMS = [('smamba', 'S-Mamba'), ('smamba_ll', 'S-Mamba + loss'), ('sel_B_ll', OURS)]
lines = [r'\begin{tabular}{c|c|cc|cc|cc|cc}', r'\toprule',
         r'\multicolumn{2}{c|}{Models} & ' + ' & '.join(r'\multicolumn{2}{c|}{' + lab + '}' for _, lab in HARMS) +
         r' & \multicolumn{2}{c}{Change (\%)} \\',
         r'\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(lr){9-10}',
         r'\multicolumn{2}{c|}{Metric} & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE \\', r'\midrule']
HOLD_DS = ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2']
hold_ch = {}
for di, ds in enumerate(HOLD_DS):
    body = []
    for H in horizons(ds):
        c = HOLD[(ds, H)]
        vals = [(mean_of(c[a].values(), 'mse'), mean_of(c[a].values(), 'mae')) for a, _ in HARMS]
        ch = change(c, 'sel_B_ll', 'smamba')
        mse, mae = marked([v[0] for v in vals], second=False), marked([v[1] for v in vals], second=False)
        body.append(f' & {H} & ' + ' & '.join(f'{a} & {b}' for a, b in zip(mse, mae)) + f' & {tpct(ch[0])} & {tpct(ch[1])} \\\\')
        print(f'  {ds}-{H}: seeds {[len(c[a]) for a, _ in HARMS]}; DLT-Mamba vs S-Mamba {pct(ch[0])} / {pct(ch[1])}; '
              f'vs S-Mamba+loss {pct(change(c, "sel_B_ll", "smamba_ll")[0])}')
    vals = [S.avg(HOLD, ds, a) for a, _ in HARMS]
    ch = S.ds_change(HOLD, ds, 'sel_B_ll', 'smamba')
    hold_ch[ds] = ch
    mse, mae = marked([v[0] for v in vals], second=False), marked([v[1] for v in vals], second=False)
    lines.append(r'\multirow{4}{*}{\rotatebox{90}{' + ds + '}}' + body[0])
    lines += body[1:]
    lines += [r'\cmidrule(lr){2-10}',
              ' & Avg & ' + ' & '.join(f'{a} & {b}' for a, b in zip(mse, mae)) + f' & {tpct(ch[0])} & {tpct(ch[1])} \\\\']
    if di < len(HOLD_DS) - 1:
        lines.append(r'\midrule')
    for x, y, lab in CONTRASTS:
        v = S.ds_change(HOLD, ds, x, y)
        print(f'    {ds} {lab}: {pct(v[0])} / {pct(v[1])}')
lines += [r'\bottomrule', r'\end{tabular}']
write('holdout.tex', lines)
for x, y, lab in CONTRASTS:
    v = [S.ds_change(HOLD, d, x, y) for d in HOLD_DS]
    km, nn, pm = sign([z[0] for z in v])
    ka, _, pa = sign([z[1] for z in v])
    print(f'  holdout {lab}: MSE better {km}/{nn} (p {fp(pm)}), MAE {ka}/{nn} (p {fp(pa)})')
hs = [(d, H) for d in HOLD_DS for H in horizons(d)]
print('  holdout settings better (MSE): {} of {}; runs better: {} of {}'.format(
    sum(change(HOLD[s], 'sel_B_ll', 'smamba')[0] < 0 for s in hs), len(hs),
    sum(HOLD[s]['sel_B_ll'][sd]['mse'] < HOLD[s]['smamba'][sd]['mse'] for s in hs for sd in HOLD[s]['sel_B_ll']),
    sum(len(HOLD[s]['sel_B_ll']) for s in hs)))
for s in hs:
    if s[0] == 'ETTm1':
        c = HOLD[s]
        print(f'  {s}: S-Mamba+loss better than S-Mamba in {sum(c["smamba_ll"][sd]["mse"] < c["smamba"][sd]["mse"] for sd in c["smamba"])} of 3 runs')

# ===================================================================================== validation losses quoted in the text
print('\n== best validation MSE of DLT-Mamba and of DLT-Mamba without the loss against S-Mamba (same seeds)')


def vali_change(cells, ds, H, arm):
    c = cells[(ds, H)]
    seeds = sorted(set(c[arm]) & set(c['smamba']))
    return statistics.mean(c[arm][s]['best_vali'] for s in seeds) / statistics.mean(c['smamba'][s]['best_vali'] for s in seeds) - 1


for split, cells, datasets in (('holdout', HOLD, HOLD_DS), ('benchmark', STD, ['Traffic'])):
    for ds in datasets:
        for arm in ('sel_B_ll', 'sel_B_samelr'):
            v = [vali_change(cells, ds, H, arm) for H in horizons(ds)]
            print(f'  {split} {ds} {arm}: mean {pct(statistics.mean(v))}; per horizon ' + ', '.join(pct(x) for x in v))

# ===================================================================================== efficiency
print('\n== efficiency (batch 16, 3 epochs; MSE of the final evaluation, seed 2021)')
EFF = S.efficiency()
FIN = {(ds, H): {a: c[a][SEED] for a in c if SEED in c[a]} for (ds, H), c in STD.items()}
for r in S.rows('output/ablation/final.tsv'):                     # the baselines of the final evaluation (seed 2021)
    if r.get('status') == 'ok' and r.get('seed') == SEED and (r.get('eval_split') or 'standard') == 'standard' and r.get('train_epochs') == 20:
        ds, H, arm = r['des'].split('_', 2)
        if arm in ('itransformer', 'patchtst', 'dlinear'):
            FIN.setdefault((ds, int(H)), {})[arm] = r
EFF_SETTINGS = [('PEMS07', 12), ('ECL', 96), ('Traffic', 96), ('ETTm1', 96)]   # order of the S-Mamba efficiency figure
print('  device:', {r.get('device') for c in EFF.values() for r in c.values()})
lines = [r'\begin{tabular}{c|l|c|r|r|r|r}', r'\toprule',
         r'Setting & Model & MSE & Param. & Train (ms/iter) & Memory (MB) & Inference (ms) \\', r'\midrule']
for si, (ds, H) in enumerate(EFF_SETTINGS):
    c = EFF[(ds, H)]
    mse = marked([FIN[(ds, H)][a]['mse'] for a in COMPARED])
    base = c['smamba']
    for i, a in enumerate(COMPARED):
        r = c[a]
        head = r'\multirow{5}{*}{\rotatebox{90}{' + f'{dsn(ds)}-{H}' + '}}' if i == 0 else ''
        lines.append(f'{head} & {NAME[a]} & {mse[i]} & {fmt_params(r["n_params"])} & {r["train_ms_iter"]:.1f} & '
                     f'{r["gpu_mem_mb"]:.0f} & {r["infer_ms"]:.2f} \\\\')
        print(f'  {ds}-{H} {a:12s} MSE {FIN[(ds, H)][a]["mse"]:.4f}  params {r["n_params"] / 1e6:.3f}M ({r["n_params"] / base["n_params"]:.3f}x)  '
              f'train {r["train_ms_iter"]:.1f} ms ({r["train_ms_iter"] / base["train_ms_iter"]:.2f}x S-Mamba)  '
              f'mem {r["gpu_mem_mb"]:.0f} MB ({r["gpu_mem_mb"] / base["gpu_mem_mb"]:.2f}x)  infer {r["infer_ms"]:.2f} ms ({r["infer_ms"] / base["infer_ms"]:.2f}x)')
    ours = c['sel_B_ll']
    for a in ('itransformer', 'patchtst', 'dlinear'):
        print(f'    DLT-Mamba / {a}: train {ours["train_ms_iter"] / c[a]["train_ms_iter"]:.2f}x, memory {ours["gpu_mem_mb"] / c[a]["gpu_mem_mb"]:.2f}x, '
              f'MSE {pct(FIN[(ds, H)]["sel_B_ll"]["mse"] / FIN[(ds, H)][a]["mse"] - 1)}')
    if si < len(EFF_SETTINGS) - 1:
        lines.append(r'\midrule')
lines += [r'\bottomrule', r'\end{tabular}']
write('efficiency.tex', lines)

# ===================================================================================== sensitivity
print('\n== sensitivity (H = 96, three seeds)')
SENS = S.sensitivity()
SENS_DS = sorted(SENS, key=lambda d: ['ETTh2', 'ETTm1', 'Weather', 'PEMS04', 'PEMS08'].index(d))
SETTINGS = [('a', r'Loss weight $\lambda$', 0.5), ('k', r'Neighbours $k$', 8), ('L', r'Maximum lag $L$', 48),
            ('R', r'Basis size $R$', 4), ('d', r'Width $m$', 64)]


def sens_stats(ds, key):
    v = [r['mse'] for r in SENS[ds].get(key, {}).values()]
    return (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else None


lines = [r'\begin{tabular}{l|l|' + 'c' * len(SENS_DS) + '}', r'\toprule',
         'Setting & Value & ' + ' & '.join(dsn(d) for d in SENS_DS) + r' \\', r'\midrule']
for si, (s, lab, frozen) in enumerate(SETTINGS):
    values = sorted({v for ds in SENS_DS for (t, v) in SENS[ds] if t == s} | {frozen})
    col = {ds: marked([sens_stats(ds, (None, None) if v == frozen else (s, v))[0] for v in values], nd=4, second=False) for ds in SENS_DS}
    for vi, v in enumerate(values):
        head = r'\multirow{' + str(len(values)) + '}{*}{' + lab + '}' if vi == 0 else ''
        vt = f'{v:g}' + (' (default)' if v == frozen else '')
        lines.append(f'{head} & {vt} & ' + ' & '.join(col[ds][vi] for ds in SENS_DS) + r' \\')
    if si < len(SETTINGS) - 1:
        lines.append(r'\midrule')
    for ds in SENS_DS:
        base = sens_stats(ds, (None, None))
        print(f'  {s} {ds}: ' + ', '.join(f'{v:g}: {sens_stats(ds, (None, None) if v == frozen else (s, v))[0]:.4f} '
                                         f'({pct(sens_stats(ds, (None, None) if v == frozen else (s, v))[0] / base[0] - 1)})' for v in values))
lines += [r'\bottomrule', r'\end{tabular}']
write('sensitivity.tex', lines)
for ds in SENS_DS:
    b = sens_stats(ds, (None, None))
    print(f'  {ds}: default {b[0]:.4f} +- {b[1]:.4f} (n {b[2]}, std {100 * b[1] / b[0]:.1f} % of the mean)')
p09 = [sens_stats(ds, ('a', 0.9))[0] / sens_stats(ds, (None, None))[0] - 1 for ds in SENS_DS]
print(f'  a = 0.9 vs 0.5: {[round(100 * x, 1) for x in p09]}, better in {sum(x < 0 for x in p09)}/5 (p {fp(binomtest(sum(x < 0 for x in p09), 5).pvalue)})')
for s in ('k', 'L', 'R', 'd'):
    for ds in SENS_DS:
        b = sens_stats(ds, (None, None))[0]
        ch = [sens_stats(ds, (t, v))[0] / b - 1 for (t, v) in SENS[ds] if t == s]
        print(f'  {s} {ds}: changes {min(ch) * 100:+.1f} .. {max(ch) * 100:+.1f} %')
        std = [sens_stats(ds, (t, v))[1] / sens_stats(ds, (t, v))[0] for (t, v) in SENS[ds] if t == s]
        if ds in ('Weather', 'PEMS08'):
            print(f'      seed std of these settings: up to {100 * max(std):.1f} % of the mean')

# ===================================================================================== look-back (appendix)
print('\n== look-back (H = 96, seed 2021)')
LB = S.lookback()
LB_DS = [d for d in ('ETTm1', 'Weather', 'ECL', 'PEMS08') if any(k[0] == d for k in LB)]
lines = [r'\begin{tabular}{c|c|' + '|'.join(['cc'] * len(COMPARED)) + '}', r'\toprule',
         r'\multicolumn{2}{c|}{Models} & ' + ' & '.join(r'\multicolumn{2}{c' + ('|' if i < len(COMPARED) - 1 else '') + '}{' + NAME[a] + '}'
                                                         for i, a in enumerate(COMPARED)) + r' \\',
         ' '.join(r'\cmidrule(lr){' + f'{3 + 2 * i}-{4 + 2 * i}' + '}' for i in range(len(COMPARED))),
         r'\multicolumn{2}{c|}{Look-back} & ' + ' & '.join(['MSE & MAE'] * len(COMPARED)) + r' \\', r'\midrule']
wins, ranks = collections.Counter(), collections.defaultdict(list)
for di, ds in enumerate(LB_DS):
    Ts = sorted(T for d, T in LB if d == ds)
    for ti, T in enumerate(Ts):
        c = LB[(ds, T)]
        mse = marked([c[a]['mse'] for a in COMPARED])
        mae = marked([c[a]['mae'] for a in COMPARED])
        head = r'\multirow{' + str(len(Ts)) + r'}{*}{\rotatebox{90}{' + dsn(ds) + '}}' if ti == 0 else ''
        lines.append(f'{head} & {T} & ' + ' & '.join(f'{x} & {y}' for x, y in zip(mse, mae)) + r' \\')
        order = sorted(COMPARED, key=lambda a: c[a]['mse'])
        wins[order[0]] += 1
        for rk, a in enumerate(order):
            ranks[a].append(rk + 1)
        o = c['sel_B_ll']['mse']
        other = min((c[a]['mse'], a) for a in COMPARED if a != 'sel_B_ll')
        print(f'  {ds}-{T}: lowest {order[0]}; DLT-Mamba vs S-Mamba {pct(o / c["smamba"]["mse"] - 1)}, vs best other ({other[1]}) {pct(o / other[0] - 1)}; '
              f'best epochs {[c[a].get("best_epoch") for a in COMPARED]}')
    if di < len(LB_DS) - 1:
        lines.append(r'\midrule')
lines += [r'\bottomrule', r'\end{tabular}']
write('lookback.tex', lines)
print('  lowest MSE per model:', dict(wins), '; mean rank:', {a: round(statistics.mean(v), 2) for a, v in ranks.items()})
for T in sorted({T for _, T in LB}):
    m = [LB[(d, T)]['sel_B_ll']['mse'] / min(LB[(d, T)][a]['mse'] for a in COMPARED if a != 'sel_B_ll') - 1 for d in LB_DS]
    print(f'  look-back {T}: DLT-Mamba vs the best other model, mean {pct(statistics.mean(m))}')
for ds in LB_DS:
    Ts = sorted(T for d, T in LB if d == ds)
    print(f'  {ds} {Ts[0]}->{Ts[-1]}: ' + ', '.join(f'{a} {pct(LB[(ds, Ts[-1])][a]["mse"] / LB[(ds, Ts[0])][a]["mse"] - 1)}' for a in COMPARED))

# ----------------------------------------------------------------------------- look-back over three seeds (appendix)
# DLT-Mamba and PatchTST, the two closest at the long look-backs on ETTm1 and Weather, also ran with seeds 2022 and 2023.
print('\n== look-back over the seeds (H = 96)')
LBS = S.lookback_seeds()
SEED_CELLS = sorted([k for k, c in LBS.items() if sum(len(c.get(a, {})) > 1 for a in COMPARED) > 1],
                    key=lambda k: (DS_ALL.index(k[0]), k[1]))
SEED_ARMS = [a for a in COMPARED if all(len(LBS[k].get(a, {})) > 1 for k in SEED_CELLS)]
assert SEED_ARMS == ['sel_B_ll', 'patchtst'], SEED_ARMS
lines = [r'\begin{tabular}{c|c|cc|c|c}', r'\toprule',
         r' & & \multicolumn{2}{c|}{MSE (mean $\pm$ std)} & & \\', r'\cmidrule(lr){3-4}',
         r'Dataset & $T$ & ' + OURS + r' & PatchTST & Change & Lower \\', r'\midrule']
seed_ds = [d for d in DS_ALL if any(k[0] == d for k in SEED_CELLS)]
for di, ds in enumerate(seed_ds):
    Ts = [T for d, T in SEED_CELLS if d == ds]
    for ti, T in enumerate(Ts):
        a, b = (LBS[(ds, T)][x] for x in SEED_ARMS)
        seeds = sorted(set(a) & set(b))
        ma, mb = (statistics.mean(c[s]['mse'] for s in seeds) for c in (a, b))
        sa, sb = (statistics.stdev(c[s]['mse'] for s in seeds) for c in (a, b))
        ca, cb = marked([ma, mb], nd=4, second=False)
        lower = sum(a[s]['mse'] < b[s]['mse'] for s in seeds)
        head = r'\multirow{' + str(len(Ts)) + '}{*}{' + dsn(ds) + '}' if ti == 0 else ''
        lines.append(f'{head} & {T} & {ca} $\\pm$ {sa:.4f} & {cb} $\\pm$ {sb:.4f} & {tpct(ma / mb - 1)} & {lower}/{len(seeds)} \\\\')
        print(f'  {ds}-{T}: DLT-Mamba {ma:.4f} +- {sa:.4f}, PatchTST {mb:.4f} +- {sb:.4f} (seeds {seeds}): {pct(ma / mb - 1)}, '
              f'DLT-Mamba lower in {lower}/{len(seeds)} seeds; seed 2021 alone {pct(a[SEED]["mse"] / b[SEED]["mse"] - 1)}')
    if di < len(seed_ds) - 1:
        lines.append(r'\midrule')
lines += [r'\bottomrule', r'\end{tabular}']
write('lookback_seeds.tex', lines)

# ===================================================================================== robustness (appendix)
print('\n== robustness (zero-shot, seed 2021)')
ROB = S.robustness()
R_ARMS = [('smamba', 'S-Mamba'), ('sel_B_samelr', r'w/o loss'), ('sel_B_ll', OURS)]
R_DS = sorted({k[0] for k in ROB}, key=DS_ALL.index)
LEVELS = sorted({(k[1], k[2]) for k in ROB}, key=lambda t: (t[0] != 'noise', t[1]))
partial = []
for ds in R_DS:
    for a, _ in R_ARMS:
        clean = ROB.get((ds, 'noise', 0.0), {}).get(a, {})
        if len(clean) < 4:
            partial.append((ds, a, sorted(clean)))
print('  datasets whose means leave out a horizon (no valid clean pass):', partial)


def robust_block(datasets):
    out = [r'\begin{tabular}[t]{c|l|ccc|cc}', r'\toprule',
           r'\multicolumn{2}{c|}{} & \multicolumn{3}{c|}{MSE} & \multicolumn{2}{c}{Change (\%)} \\',
           r'\cmidrule(lr){3-5} \cmidrule(lr){6-7}',
           r'\multicolumn{2}{c|}{Input} & ' + ' & '.join(lab for _, lab in R_ARMS) + r' & MSE & MAE \\', r'\midrule']
    for di, ds in enumerate(datasets):
        for li, (kind, x) in enumerate(LEVELS):
            vals = [S.robust_avg(ROB, ds, kind, x, a, 'mse') for a, _ in R_ARMS]
            mae = [S.robust_avg(ROB, ds, kind, x, a, 'mae') for a, _ in R_ARMS]
            cells = marked(vals, second=False)
            ch = (vals[2] / vals[0] - 1, mae[2] / mae[0] - 1)
            label = dsn(ds) + ('$^\\ast$' if any(p[0] == ds for p in partial) else '')
            head = r'\multirow{' + str(len(LEVELS)) + r'}{*}{\rotatebox{90}{' + label + '}}' if li == 0 else ''
            lev = 'clean' if x == 0 else (f'noise {x:g}' if kind == 'noise' else f'missing {x:g}')
            out.append(f'{head} & {lev} & ' + ' & '.join(cells) + f' & {tpct(ch[0])} & {tpct(ch[1])} \\\\')
        if di < len(datasets) - 1:
            out.append(r'\midrule')
    return out + [r'\bottomrule', r'\end{tabular}']


lines = robust_block(R_DS[:3]) + [r'\hspace{6pt}'] + robust_block(R_DS[3:])
write('robustness.tex', lines)
for ds in R_DS:
    clean = [S.robust_avg(ROB, ds, 'noise', 0.0, a, 'mse') for a, _ in R_ARMS]
    for kind, x in LEVELS:
        if x == 0:
            continue
        v = [S.robust_avg(ROB, ds, kind, x, a, 'mse') for a, _ in R_ARMS]
        print(f'  {ds} {kind} {x:g}: degradation ' + ' / '.join(pct(vi / ci - 1) for vi, ci in zip(v, clean)) +
              f'; DLT-Mamba vs S-Mamba {pct(v[2] / v[0] - 1)}')
final_rows = {(r['des'], r['seed']): r for r in S.rows('output/ablation/final.tsv', last=False)
              if r.get('status') == 'ok' and (r.get('eval_split') or 'standard') == 'standard'}
gap = [abs(r['mse'] / final_rows[(r['des'], r['seed'])]['mse'] - 1) for (ds, kind, x), c in ROB.items() if kind == 'noise' and x == 0
       for arm in c.values() for r in arm.values() if (r['des'], r['seed']) in final_rows]
print(f'  clean passes against the final evaluation: largest relative difference of the MSE {max(gap):.1e} ({len(gap)} passes)')

# ===================================================================================== baselines against published (appendix)
print('\n== our runs against the published MSE (look-back 96, seed 2021)')
B_SET = [('ETTm1', 96), ('Weather', 96), ('ECL', 96), ('Traffic', 96), ('PEMS07', 12), ('PEMS08', 96)]
B_ARMS = ['smamba', 'itransformer', 'patchtst', 'dlinear']


def our_run(arm, ds, H):
    """the final evaluation where it has the run (seed 2021), else the look-back study at look-back 96 (H = 96)"""
    r = FIN.get((ds, H), {}).get(arm)
    if r is None and H == 96:
        r = LB.get((ds, 96), {}).get(arm)
    return r


lines = [r'\begin{tabular}{l|' + '|'.join(['ccc'] * len(B_ARMS)) + '}', r'\toprule',
         ' & ' + ' & '.join(r'\multicolumn{3}{c' + ('|' if i < len(B_ARMS) - 1 else '') + '}{' + NAME[a] + '}'
                            for i, a in enumerate(B_ARMS)) + r' \\',
         ' '.join(r'\cmidrule(lr){' + f'{2 + 3 * i}-{4 + 3 * i}' + '}' for i in range(len(B_ARMS))),
         'Setting & ' + ' & '.join(['Ours & Publ. & Change'] * len(B_ARMS)) + r' \\', r'\midrule']
rows = {key: [] for key in B_SET}
for a in B_ARMS:
    for ds, H in B_SET:
        r, ref = our_run(a, ds, H), S.published(PAPER_OF[a], ds, H)
        d = r['mse'] / ref[0] - 1
        ch = tpct(d)
        rows[(ds, H)] += [f'{r["mse"]:.3f}', f'{ref[0]:.3f}', r'\textbf{' + ch + '}' if d > 0.10 else ch]
        print(f'  {a} {ds}-{H}: ours {r["mse"]:.4f} / published {ref[0]:.3f} ({pct(d)}); best epoch {r.get("best_epoch")}')
for ds, H in B_SET:
    lines.append(f'{dsn(ds)}-{H} & ' + ' & '.join(rows[(ds, H)]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('baselines.tex', lines)
s96 = [r['mse'] for sd, r in STD[('PEMS08', 96)]['smamba'].items()]
print(f'  S-Mamba PEMS08-96 over its seeds in the final evaluation: {statistics.mean(s96):.4f} +- {statistics.stdev(s96):.4f} (n {len(s96)})')

# ===================================================================================== case study
print('\n== case study (scaled MSE; H = 96, seed 2021)')
CS_ARMS = [('smamba', 'S-Mamba'), ('sel_B_samelr', 'w/o loss'), ('sel_B_ll', OURS)]
CS_ORDER = ['PEMS04', 'PEMS08', 'ETTm1', 'ECL', 'Traffic']
WIN = sorted(S.windows(), key=lambda r: CS_ORDER.index(r['dataset']))
lines = [r'\begin{tabular}{l|r|r|ccc|ccc|ccc}', r'\toprule',
         r' & & & \multicolumn{3}{c|}{Channel in the window} & \multicolumn{3}{c|}{All channels in the window} & '
         r'\multicolumn{3}{c}{Whole test split} \\',
         r'\cmidrule(lr){4-6} \cmidrule(lr){7-9} \cmidrule(lr){10-12}',
         r'Dataset & Channel & Window & ' + ' & '.join([' & '.join(lab for _, lab in CS_ARMS)] * 3) + r' \\', r'\midrule']
for r in WIN:
    cells = []
    for scope in ('channel', 'window', 'test'):
        cells += marked([r[f'{a}_mse_{scope}'] for a, _ in CS_ARMS], nd=4, second=False)
    if r['rule'].startswith('limitation') and r is not WIN[0]:
        lines.append(r'\midrule')
    lines.append(f"{dsn(r['dataset'])}-{r['pred_len']} & {r['channel']} & {r['window']} & " + ' & '.join(cells) + r' \\')
    print(f"  {r['dataset']}-{r['pred_len']} channel {r['channel']} window {r['window']} ({r['rule']}): " +
          '; '.join(f"{scope} " + ' / '.join(f"{r[f'{a}_mse_{scope}']:.4f}" for a, _ in CS_ARMS) for scope in ('channel', 'window', 'test')) +
          f"; DLT-Mamba vs S-Mamba on the channel {pct(r['sel_B_ll_mse_channel'] / r['smamba_mse_channel'] - 1)}, "
          f"window {pct(r['sel_B_ll_mse_window'] / r['smamba_mse_window'] - 1)}, test {pct(r['sel_B_ll_mse_test'] / r['smamba_mse_test'] - 1)}")
lines += [r'\bottomrule', r'\end{tabular}']
write('case_study.tex', lines)
for r in WIN:      # the whole-test MSE of the case-study runs against the final evaluation (same checkpoints)
    for a, _ in CS_ARMS:
        ref = FIN.get((r['dataset'], r['pred_len']), {}).get(a)
        if ref:
            print(f"    {r['dataset']} {a}: case-study test MSE {r[f'{a}_mse_test']:.5f}, final evaluation {ref['mse']:.5f}")

# ===================================================================================== time step (Section 5.6)
print('\n== time step: lead-lag diagnostic at 5 minutes and 1 hour')
TS = S.mechanism('time_step')
lines = [r'\begin{tabular}{l|r|r|c|c|c|c}', r'\toprule',
         r'Series & Variates & Steps & Peak $|\rho|$ & Lag 0 (\%) & Test (\%) & Train (\%) \\', r'\midrule']
for t in TS:
    lines.append(f"{t['series']} & {t['variables']} & {thousands(t['steps'])} & {t['ccf_peak']:.2f} & "
                 f"{100 * t['lag0_share']:.0f} & {tpct(t['nb_test'])} & {tpct(t['nb_train'])} \\\\")
    print(f"  {t['series']}: peak |CCF| {t['ccf_peak']:.3f}, lag 0 {100 * t['lag0_share']:.1f} %, neighbour correction test "
          f"{pct(t['nb_test'])}, train {pct(t['nb_train'])}")
lines.append(r'\midrule')
for ds, r in ROAD.items():                       # the same diagnostic (shared ridge forecaster, look-back 96, horizon 24)
    lines.append(f"{dsn(ds)}, 5 minutes & {r['variables']} & {thousands(r['steps'])} & {r['ccf_peak']:.2f} & "
                 f"{100 * r['lag0_share']:.0f} & {tpct(r['nb_test'])} & {tpct(r['nb_train'])} \\\\")
for name in ('PEMS08', 'PEMS04', 'METR-LA', 'Seattle, January-April'):
    r = SCREEN[name]
    print(f"  screening, {name}: peak |CCF| {r['ccf_peak']:.3f}, lag 0 {100 * r['lag0_share']:.1f} %, lag >= 1 "
          f"{100 * r['lag_ge1_share']:.1f} %, lag >= 3 {100 * r['lag_ge3_share']:.1f} %, neighbour correction test "
          f"{pct(r['nb_test'])}, train {pct(r['nb_train'])}")
lines += [r'\bottomrule', r'\end{tabular}']
write('time_step.tex', lines)

# The screening of the candidate road and sensor networks (supplement): every candidate of screen_lag.json, the
# references PEMS08 and PEMS04 first. The criterion, fixed before any model ran on a candidate: lagged pairs (peak at
# lag 1 or more) at least PEMS08's share, a neighbour correction of the test MSE of at least 10 %, at least 100 variables.
REF = SCREEN['PEMS08']['lag_ge1_share']
lines = [r'\begin{tabular}{l|c|r|r|c|c|c|c|c|c}', r'\toprule',
         r'Series & Step & Variates & Steps & Peak $|\rho|$ & Lag $\geq 1$ (\%) & Lag $\geq 3$ (\%) & Test (\%) & '
         r'Val.\ (\%) & Passes (test\,/\,val.) \\', r'\midrule']
SCREEN_NAMES = {'Seattle': 'Seattle, 2015', 'Seattle, January-April': 'Seattle, January--April 2015',
                'SHMETRO': 'Shanghai metro', 'China PM2.5': 'PM2.5, 218 stations'}
for r in S.mechanism('screen_lag'):
    ok = r['lag_ge1_share'] >= REF and r['nb_test'] <= -0.10 and r['variables'] >= 100
    ok_val = r['lag_ge1_share'] >= REF and r['nb_val'] <= -0.10 and r['variables'] >= 100
    if not r.get('reference'):
        assert ok == r['qualifies'] and ok_val == r['qualifies_val'], r['name']
    verdict = 'reference' if r.get('reference') else ('yes' if ok else 'no') + r'\,/\,' + ('yes' if ok_val else 'no')
    lines.append(f"{SCREEN_NAMES.get(r['name'], r['name'])} & {r['step']} & {r['variables']} & {thousands(r['steps'])} & "
                 f"{r['ccf_peak']:.2f} & {100 * r['lag_ge1_share']:.1f} & {100 * r['lag_ge3_share']:.1f} & "
                 f"{tpct(r['nb_test'])} & {tpct(r['nb_val'])} & {verdict} \\\\")
    if r['name'] == 'PEMS04':
        lines.append(r'\midrule')
    print(f"  screening table, {r['name']}: lag >= 1 {100 * r['lag_ge1_share']:.1f} %, test {pct(r['nb_test'])}, validation "
          f"{pct(r['nb_val'])}, training {pct(r['nb_train'])}, {r['variables']} variables -> {verdict}")
lines += [r'\bottomrule', r'\end{tabular}']
write('screen.tex', lines)
LS = S.mechanism('lag_structure')
print('  lag structure of the selected pairs (training split):', {d: (round(100 * v['lag0_share'], 1), v['median_abs_lag']) for d, v in LS.items()})
print('  ETT periods (holdout checks): lag-0 share and median non-zero lag:',
      {d: (round(100 * v['lag0_share'], 1), v['median_nonzero_lag']) for d, v in S.mechanism('holdout_checks').items()})

# ===================================================================================== lag-rich road networks (Section 5.5)
# METR-LA and Seattle Loop (its first four months), three seeds; every model at the learning rate chosen on validation
# (the variants of DLT-Mamba at S-Mamba's): the cells of scripts/ablation/speed_table.py of the mambadlt repository.
# DLT-Mamba and the four re-run baselines are ranked; the variants of DLT-Mamba that ran on every setting follow, unranked.
print('\n== lag-rich road networks: mean of three seeds, every model at its learning rate chosen on validation')
SP, SP_LEFT, SP_LR, SP_PROV = S.speed()
assert not SP_PROV, f'learning rates not final: {sorted(SP_PROV)}'
SP_MODELS = ['sel_B_ll', 'smamba', 'itransformer', 'patchtst', 'dlinear']
SP_VARIANTS = [(v, lab) for v, lab in (('sel_B_nolag_ll', r'w/o lags$^{\dagger}$'), ('smamba_ll', r'w/o branch$^{\ddagger}$'))
               if all(SP.get((d, H), {}).get(v) for d in SPEED_DS for H in horizons(d))]
SP_ARMS = SP_MODELS + [v for v, _ in SP_VARIANTS]
print('  rows left out:', dict(SP_LEFT) or 'none', '; variants with every setting:', [v for v, _ in SP_VARIANTS])
print('  seeds per setting:', {a: sorted({len(SP[(d, H)].get(a, {})) for d in SPEED_DS for H in horizons(d)}) for a in SP_ARMS})


def sp_value(arm, ds, H, cells=None):
    cells = SP if cells is None else cells
    if H == 'Avg':
        return S.avg(cells, ds, arm)
    c = cells[(ds, H)].get(arm)
    return tuple(mean_of(c.values(), k) for k in ('mse', 'mae')) if c else None


def road_table(name, cells, datasets):
    """write a table of the road networks (Table 7; Table S8 without the filled readings): the five models ranked, the
    variants unranked; returns the count of the lowest MSE and MAE of the five models (horizons; Avg)"""
    nsp = 2 + 2 * len(SP_ARMS)
    lines = [r'\begin{tabular}{c|c|' + '|'.join(['cc'] * len(SP_ARMS)) + '}', r'\toprule',
             r'\multicolumn{2}{c|}{Models} & ' + ' & '.join(
                 r'\multicolumn{2}{c' + ('|' if i < len(SP_ARMS) - 1 else '') + '}{' + lab + '}'
                 for i, lab in enumerate([NAME[a] for a in SP_MODELS] + [lab for _, lab in SP_VARIANTS])) + r' \\',
             ' '.join(r'\cmidrule(lr){' + f'{3 + 2 * i}-{4 + 2 * i}' + '}' for i in range(len(SP_ARMS))),
             r'\multicolumn{2}{c|}{Metric} & ' + ' & '.join(['MSE & MAE'] * len(SP_ARMS)) + r' \\', r'\midrule']
    best = collections.Counter()
    for di, ds in enumerate(datasets):
        rows = []
        for H in list(horizons(ds)) + ['Avg']:
            vals = [sp_value(a, ds, H, cells) for a in SP_MODELS]
            cols = [marked([v[j] for v in vals]) for j in (0, 1)]
            for j, metric in enumerate(('MSE', 'MAE')):
                low = min(SP_MODELS, key=lambda a: sp_value(a, ds, H, cells)[j])
                best[(metric, 'Avg' if H == 'Avg' else 'H', low)] += 1
            var = [f'{sp_value(v, ds, H, cells)[j]:.3f}' for v, _ in SP_VARIANTS for j in (0, 1)]
            rows.append(f' & {H} & ' + ' & '.join(f'{a} & {b}' for a, b in zip(*cols)) + ''.join(f' & {x}' for x in var) + r' \\')
            print(f'  {ds:8s} {H!s:4s} ' + ', '.join(f'{a} {sp_value(a, ds, H, cells)[0]:.4f}/{sp_value(a, ds, H, cells)[1]:.4f}'
                                                    for a in SP_ARMS))
        lines.append(r'\multirow{5}{*}{\rotatebox{90}{' + dsn(ds) + '}}' + rows[0])
        lines += rows[1:4] + [r'\cmidrule(lr){2-' + str(nsp) + '}', rows[4]]
        if di < len(datasets) - 1:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    write(name, lines)
    print('  lowest of the five models (horizons; Avg):', {k: c for k, c in sorted(best.items())})
    return best


SP_CONTRASTS = [('sel_B_ll', 'smamba', 'DLT-Mamba vs S-Mamba'), ('sel_B_ll', 'sel_B_nolag_ll', 'lags: DLT-Mamba vs w/o lags'),
                ('sel_B_nolag_ll', 'smamba', 'w/o lags vs S-Mamba'), ('smamba_ll', 'smamba', 'loss: w/o branch vs S-Mamba'),
                ('sel_B_ll', 'smamba_ll', 'branch: DLT-Mamba vs w/o branch'), ('sel_B_ll', 'itransformer', 'DLT-Mamba vs iTransformer')]


def road_numbers(cells, datasets):
    """print the numbers of the text: DLT-Mamba against the best other model (Avg), the paired contrasts"""
    for ds in datasets:
        for j, metric in enumerate(('MSE', 'MAE')):
            other = min((a for a in SP_MODELS if a != 'sel_B_ll'), key=lambda a: sp_value(a, ds, 'Avg', cells)[j])
            mine, theirs = sp_value('sel_B_ll', ds, 'Avg', cells)[j], sp_value(other, ds, 'Avg', cells)[j]
            print(f'  {ds} Avg {metric}: DLT-Mamba {mine:.4f} against the best other model {NAME[other]} {theirs:.4f} ({pct(mine / theirs - 1)})')
    for ds in datasets:
        for x, y, lab in SP_CONTRASTS:
            if not all(cells[(ds, H)].get(x) and cells[(ds, H)].get(y) for H in horizons(ds)):
                print(f'  {ds} {lab}: not every setting has both arms')
                continue
            m = S.ds_change({k: v for k, v in cells.items() if k[0] == ds}, ds, x, y)
            per = [change(cells[(ds, H)], x, y) for H in horizons(ds)]
            pairs = [(cells[(ds, H)][x][sd], cells[(ds, H)][y][sd]) for H in horizons(ds) for sd in sorted(cells[(ds, H)][x])
                     if sd in cells[(ds, H)][y]]
            seeds = {H: ', '.join(f'{100 * (cells[(ds, H)][x][sd]["mse"] / cells[(ds, H)][y][sd]["mse"] - 1):+.1f}'
                                  for sd in sorted(cells[(ds, H)][x]) if sd in cells[(ds, H)][y]) for H in horizons(ds)}
            print(f'  {ds} {lab}: {pct(m[0])} / {pct(m[1])}; MSE per horizon ' +
                  ', '.join(f'{H}: {pct(c[0])} ({seeds[H]})' for H, c in zip(horizons(ds), per)) +
                  f'; runs lower MSE {sum(a["mse"] < b["mse"] for a, b in pairs)}/{len(pairs)}, MAE {sum(a["mae"] < b["mae"] for a, b in pairs)}/{len(pairs)}')


sp_best = road_table('road.tex', SP, SPEED_DS)
road_numbers(SP, SPEED_DS)

# METR-LA without its filled readings (supplementary material): the test passes of the suite speed_masked of the mambadlt
# repository, each of the checkpoint of a run above, scored on the target values the data file has
print('\n== the road networks without their filled readings (METR-LA): test passes of the checkpoints of the runs above')
SPM, SPM_DIFF, SPM_LEFT = S.speed_masked()
SPM_DS = [d for d in SPEED_DS if any((d, H) in SPM for H in horizons(d))]
assert SPM_DS == ['METR-LA'] and not SPM_LEFT, (SPM_DS, dict(SPM_LEFT))
assert all(set(SPM[(d, H)].get(a, {})) == set(SP[(d, H)][a]) for d in SPM_DS for H in horizons(d) for a in SP_ARMS), \
    'a run without the test pass of its checkpoint'
SPM_FILLED = [x['filled'] for d in SPM_DS for H in horizons(d) for a in SP_ARMS for x in SPM[(d, H)][a].values()]
print(f'  {len(SPM_DIFF)} test passes, each of the checkpoint of its run; plain test MSE within {100 * max(SPM_DIFF):.4f} % of '
      f'the run\'s; filled share of the test targets {100 * statistics.mean(SPM_FILLED):.1f} % '
      f'({100 * min(SPM_FILLED):.2f} to {100 * max(SPM_FILLED):.2f} % by horizon)')
road_table('road_masked.tex', SPM, SPM_DS)
road_numbers(SPM, SPM_DS)

# the learning rates chosen on validation (supplementary material)
print('\n== learning rates chosen on validation for the road networks')
LR_MODELS = [('S_Mamba', r'S-Mamba, \model{}'), ('iTransformer', 'iTransformer'), ('PatchTST', 'PatchTST'), ('DLinear', 'DLinear')]


def sci(x):
    m, e = f'{x:.0e}'.split('e')
    return f'${m}{{\\times}}10^{{{int(e)}}}$' if m != '1' else f'$10^{{{int(e)}}}$'


lines = [r'\begin{tabular}{l|cccc|cccc}', r'\toprule',
         r'Dataset & \multicolumn{4}{c|}{' + dsn(SPEED_DS[0]) + r'} & \multicolumn{4}{c}{' + dsn(SPEED_DS[1]) + r'} \\',
         r'Horizon & ' + ' & '.join(str(H) for d in SPEED_DS for H in horizons(d)) + r' \\', r'\midrule']
for m, lab in LR_MODELS:
    lines.append(lab + ' & ' + ' & '.join(sci(SP_LR[m][d][H]) for d in SPEED_DS for H in horizons(d)) + r' \\')
    print(f'  {m}: ' + '; '.join(f'{d} ' + ', '.join(f'{H}: {SP_LR[m][d][H]:g}' for H in horizons(d)) for d in SPEED_DS))
lines += [r'\bottomrule', r'\end{tabular}']
write('road_lr.tex', lines)



# ===================================================================================== development (supplement)
# The two choices made with test errors in view (the site of the lag signal, the branch's learning rate), made again on
# the best validation loss of the same runs: scripts/ablation/vali_select.py of the mambadlt repository
print('\n== development: where the lag signal enters, change of the test MSE (best validation loss) against S-Mamba')
VS = S.script('vali_select')
lines = [r'\begin{tabular}{l|c|c|c|ccc}', r'\toprule',
         r' & Output & Variate & Selection & \multicolumn{3}{c}{One selection parameter} \\', r'\cmidrule(lr){5-7}',
         r' & correction & token & $\mathbf{B}$, $\mathbf{C}$, $\boldsymbol{\Delta}$ & $\mathbf{B}$ & $\mathbf{C}$ & '
         r'$\boldsymbol{\Delta}$ \\', r'\midrule']
for label, n, v in VS.sites():
    low_t, low_v = (min(VS.SITES, key=lambda k: v[k][i]) for i in (0, 1))
    cells = []
    for k in VS.SITES:
        t, w = tpct(v[k][0] / 100), tpct(v[k][1] / 100)
        cells.append((r'\best{' + t + '}' if k == low_t else t) + ' (' + (r'\underline{' + w + '}' if k == low_v else w) + ')')
    if label.startswith('PEMS'):
        lines.append(r'\midrule')
    lines.append(f'{label} & ' + ' & '.join(cells) + r' \\')
    print(f'  {label} ({n} settings): ' + ', '.join(f'{k} {v[k][0]:+.1f} ({v[k][1]:+.1f})' for k in VS.SITES) +
          f'; lowest on test {low_t}, on validation {low_v}')
lines += [r'\bottomrule', r'\end{tabular}']
write('dev_sites.tex', lines)

print('\n== development: the pairs, on test (validation)')
PAIR_LABEL = {'B': r'$\mathbf{B}$ against $\mathbf{B}$, $\mathbf{C}$, $\boldsymbol{\Delta}$, development (branch at $3 \times 10^{-3}$)',
              'rate': r"Backbone's rate against $3 \times 10^{-3}$, development ($\mathbf{B}$ alone)",
              'final': r'$\mathbf{B}$ against $\mathbf{B}$, $\mathbf{C}$, $\boldsymbol{\Delta}$, final evaluation (with the loss)'}
lines = [r'\begin{tabular}{l|c|c|c|c}', r'\toprule',
         r'Comparison (first arm against second) & Settings & Mean change (\%) & Settings lower & Datasets lower \\', r'\midrule']
for name, p in VS.pairs().items():
    lines.append(f"{PAIR_LABEL[name]} & {p['settings']} & {tpct(p['mean'][0] / 100)} ({tpct(p['mean'][1] / 100)}) & "
                 f"{p['settings_lower'][0]} ({p['settings_lower'][1]}) & {p['datasets_lower'][0]} ({p['datasets_lower'][1]}) of {p['datasets']} \\\\")
    print(f"  {name}: {p['settings']} settings, mean {p['mean'][0]:+.1f} ({p['mean'][1]:+.1f}) %, settings lower "
          f"{p['settings_lower'][0]} ({p['settings_lower'][1]}), datasets lower {p['datasets_lower'][0]} ({p['datasets_lower'][1]}) of "
          f"{p['datasets']}; per dataset " + ', '.join(f'{d} {t:+.1f} ({w:+.1f})' for d, (t, w, _) in p['per_dataset'].items()))
lines += [r'\bottomrule', r'\end{tabular}']
write('vali_select.tex', lines)
HEAD = VS.headline()
print('  the configuration validation prefers (sel_ll) against S-Mamba, final evaluation, seed 2021: MSE lower on '
      f'{sum(v[0] < 0 for v in HEAD.values())}/{len(HEAD)}, MAE on {sum(v[1] < 0 for v in HEAD.values())}; ' +
      ', '.join(f'{d} {a:+.1f}/{b:+.1f}' for d, (a, b) in HEAD.items()))
print('  S-Mamba reference of the development runs (seed 2021) taken from the baseline check of the DLT repository: ' +
      '; '.join(f"{k} {a} of {n} settings (epochs {', '.join(map(str, e))})" for k, (a, n, e) in VS.references().items()))
