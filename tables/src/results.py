"""Reader of the result stores of the mambadlt repository (DLT-Mamba: the lag signal of DLT in the selection of S-Mamba),
shared by tables/src/make_tables.py and figures/src/make_figures.py.

Each loader applies the filters of the table script of that repository that reports the same experiment, so that the
paper and the repository report the same numbers:

    final(split)   output/ablation/final.tsv              scripts/ablation/metrics_table.py, ablation_table.py: ok rows,
                                                           every validation window in order (vali_protocol full), 20 epochs,
                                                           no input perturbation; the last row per (job, seed)
    efficiency()   output/efficiency/efficiency.tsv       scripts/efficiency/efficiency_table.py
    lookback()     output/lookback/lookback.tsv           scripts/lookback/lookback_table.py: seed 2021
    robustness()   output/robustness/robustness.tsv       scripts/robustness/robustness_table.py: ok test passes (the
                                                           passes that loaded the checkpoint of another run carry the
                                                           status wrong_checkpoint and are left out)
    sensitivity()  output/hyperparam/sensitivity.tsv      scripts/hyperparam/sensitivity_table.py
    windows()      output/case_study/windows.tsv          scripts/case_study/case_study.py: the chosen test windows
    series()       output/case_study/series.tsv           the same script: the plotted series (None until it has run)
    mechanism(n)   output/mechanism/<n>.json              scripts/mechanism/*.py: lag structure, time step, ETT periods,
                                                           the lead-lag screening of the road networks (screen_lag)
    speed()        output/speed/speed.tsv, speed_lr.tsv   scripts/ablation/speed_table.py (its load() and rates()): the
                                                           road networks METR-LA and Seattle Loop, three seeds, every model
                                                           at the learning rate chosen on validation
    speed_masked() output/speed/speed_masked.tsv          the same script (its load_masked()): METR-LA scored on the
                                                           readings the data file has, test passes of the runs' checkpoints
    script(name)   scripts/ablation/<name>.py             the audit checks of that repository, as modules: vali_select
                                                           (the two choices made with test errors in view, made again on
                                                           the best validation loss: sites(), pairs(), headline()) and
                                                           factorial (the branch x loss decomposition: splits())

Arms (job names <dataset>_<horizon>_<arm>): sel_B_ll is DLT-Mamba (the paper's name for the configuration), smamba
S-Mamba, sel_B_samelr DLT-Mamba without the loss, smamba_ll S-Mamba with the loss, sel_B_nolag_ll the neighbours at
lag 0, sel_B_mae the loss without neighbours, sel_B_ll_randnb random neighbours, sel_B_ll_static static kernels, sel_ll
the lag signal in B, C and Delta; itransformer, patchtst, dlinear the baselines.
"""
import collections
import csv
import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path

DS_ALL = ['Traffic', 'PEMS03', 'PEMS04', 'PEMS07', 'PEMS08', 'ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'ECL', 'Exchange',
          'Weather', 'Solar']                                                   # order of the S-Mamba paper
DS_NAME = {'ECL': 'Electricity', 'Solar': 'Solar-Energy'}
SPEED_DS = ['METR-LA', 'Seattle']                                               # the lag-rich road networks
PUBLISHED = ['S_Mamba', 'iTransformer', 'RLinear', 'PatchTST', 'TiDE', 'DLinear']  # column order of the S-Mamba paper
PUB_NAME = {'S_Mamba': 'S-Mamba'}
COMPARED = ['sel_B_ll', 'smamba', 'itransformer', 'patchtst', 'dlinear']         # efficiency and look-back comparisons
PAPER_OF = {'smamba': 'S_Mamba', 'itransformer': 'iTransformer', 'patchtst': 'PatchTST', 'dlinear': 'DLinear'}
SEED = 2021


def dsn(d):
    return DS_NAME.get(d, d)


def horizons(d):
    return (12, 24, 48, 96) if d.startswith('PEMS') or d in SPEED_DS else (96, 192, 336, 720)


def mean_of(rows, k):
    return statistics.mean(r[k] for r in rows)


def change(c, x, y):
    """relative change (MSE, MAE) of arm x against arm y of one setting {arm: {seed: row}}, on the seeds both have"""
    seeds = sorted(set(c.get(x, {})) & set(c.get(y, {})))
    if not seeds:
        return None
    a, b = [c[x][s] for s in seeds], [c[y][s] for s in seeds]
    return tuple(mean_of(a, k) / mean_of(b, k) - 1 for k in ('mse', 'mae'))


class Stores:
    def __init__(self, repo):
        self.repo = Path(repo).resolve()
        sys.path.insert(0, str(self.repo))
        from src.utils.result_io import latest, read_results  # typed reader of the stores of that repository
        self._latest, self._read = latest, read_results
        self.reported = json.load(open(self.repo / 'assets' / 'reported.json'))['smamba_paper']

    def rows(self, rel, last=True):
        rows = self._read(self.repo / rel)
        return self._latest(rows) if last else rows

    # ------------------------------------------------------------------ final evaluation (benchmark split, holdout)
    def final(self, split):
        """{(dataset, H): {arm: {seed: row}}}"""
        out = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in self.rows('output/ablation/final.tsv'):
            if r.get('status') != 'ok' or (r.get('eval_split') or 'standard') != split or r.get('train_epochs') != 20 \
                    or (r.get('vali_protocol') or 'official') != 'full' or r.get('noise_level') or r.get('mask_ratio'):
                continue
            ds, H, arm = r['des'].split('_', 2)
            out[(ds, int(H))][arm.replace('_holdout', '')][r['seed']] = r
        return out

    @staticmethod
    def avg(cells, ds, arm):
        """(MSE, MAE) of one arm averaged over the four horizons (each the mean over its seeds); None unless all four ran"""
        per = [cells.get((ds, H), {}).get(arm) for H in horizons(ds)]
        if not all(per):
            return None
        return tuple(statistics.mean(mean_of(p.values(), k) for p in per) for k in ('mse', 'mae'))

    @staticmethod
    def ds_change(cells, ds, x, y):
        """mean over the horizons of the change of arm x against arm y (each horizon on the shared seeds)"""
        v = [change(c, x, y) for (d, H), c in cells.items() if d == ds]
        v = [z for z in v if z]
        return tuple(statistics.mean(z[i] for z in v) for i in (0, 1)) if v else None

    def published(self, model, ds, H=None):
        """published (MSE, MAE) of a baseline (look-back 96); H None: the mean over the four horizons"""
        cell = self.reported[model].get(ds, {})
        if H is not None:
            v = cell.get(str(H))
            return tuple(v) if v else None
        v = [cell.get(str(h)) for h in horizons(ds)]
        return tuple(statistics.mean(x[i] for x in v) for i in (0, 1)) if all(v) else None

    # ------------------------------------------------------------------ efficiency
    def efficiency(self):
        """{(dataset, H): {arm: row}} of the timing runs (batch 16, 3 epochs, seed 2021)"""
        out = collections.defaultdict(dict)
        for r in self.rows('output/efficiency/efficiency.tsv'):
            if r.get('status') != 'ok':
                continue
            ds, H, arm = r['des'].split('_', 2)
            out[(ds, int(H))][arm] = r
        return out

    # ------------------------------------------------------------------ look-back
    def lookback(self):
        """{(dataset, look-back): {arm: row of seed 2021}} at H = 96"""
        out = collections.defaultdict(dict)
        for r in self.rows('output/lookback/lookback.tsv'):
            m = re.match(r'(\w+?)_(\d+)_(.+)_sl(\d+)$', r['des'])
            if r.get('status') == 'ok' and m and r.get('seed') == SEED:
                out[(m.group(1), int(m.group(4)))][m.group(3)] = r
        return out

    def lookback_seeds(self):
        """{(dataset, look-back): {arm: {seed: row}}} at H = 96, every seed (seeds 2022 and 2023 ran for DLT-Mamba and
        PatchTST on ETTm1 and Weather only)"""
        out = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in self.rows('output/lookback/lookback.tsv'):
            m = re.match(r'(\w+?)_(\d+)_(.+)_sl(\d+)$', r['des'])
            if r.get('status') == 'ok' and m:
                out[(m.group(1), int(m.group(4)))][m.group(3)][r['seed']] = r
        return out

    # ------------------------------------------------------------------ robustness
    def robustness(self):
        """{(dataset, kind, level): {arm: {H: row}}}; kind noise (std of Gaussian noise, 0 = clean) or mask (share of
        the input values set to zero)"""
        out = collections.defaultdict(dict)
        for r in self.rows('output/robustness/robustness.tsv', last=False):
            if r.get('status') != 'ok':
                continue
            ds, H, arm = r['des'].split('_', 2)
            kind, x = ('noise', float(r.get('noise_level') or 0.0)) if not r.get('mask_ratio') else ('mask', float(r['mask_ratio']))
            out[(ds, kind, x)].setdefault(arm, {})[int(H)] = r
        return out

    @staticmethod
    def robust_avg(cells, ds, kind, x, arm, k):
        """mean over the horizons that have a valid clean pass of this arm (the rule of robustness_table.py)"""
        per = cells.get((ds, kind, x), {}).get(arm, {})
        clean = cells.get((ds, 'noise', 0.0), {}).get(arm, {})
        Hs = sorted(set(per) & set(clean))
        return statistics.mean(per[H][k] for H in Hs) if Hs and len(Hs) == len(clean) else None

    # ------------------------------------------------------------------ sensitivity
    def sensitivity(self):
        """{dataset: {(setting, value): {seed: row}}}; (None, None) is the frozen configuration"""
        def parse(des):
            tail = des.split('_sel_B_ll', 1)[1].lstrip('_')
            return (tail[0], float(tail[1:])) if tail else (None, None)
        out = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in self.rows('output/hyperparam/sensitivity.tsv'):
            if r.get('status') == 'ok' and '_sel_B_ll' in r['des']:
                out[r['des'].split('_', 1)[0]][parse(r['des'])][r['seed']] = r
        return out

    # ------------------------------------------------------------------ case study and mechanism
    def windows(self):
        """the chosen test windows of the case study: list of dicts (numbers as floats)"""
        with open(self.repo / 'output' / 'case_study' / 'windows.tsv') as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        for r in rows:
            for k, v in r.items():
                if k not in ('dataset', 'rule'):
                    r[k] = float(v) if '.' in v else int(v)
        return rows

    def series(self, path=None):
        """the plotted series of the case study, {(dataset, H): [rows]}; None until case_study.py has written them"""
        path = Path(path) if path else self.repo / 'output' / 'case_study' / 'series.tsv'
        if not path.exists():
            return None
        out = collections.defaultdict(list)
        with open(path) as f:
            for r in csv.DictReader(f, delimiter='\t'):
                r['step'], r['value'] = int(r['step']), float(r['value'])
                out[(r['dataset'], int(r['pred_len']))].append(r)
        return out

    def mechanism(self, name):
        return json.load(open(self.repo / 'output' / 'mechanism' / f'{name}.json'))

    def speed(self):
        """({(dataset, H): {arm: {seed: row}}}, Counter of the rows left out, {backbone: {dataset: {H: rate}}}, the
        settings whose rate is not final): the cells of scripts/ablation/speed_table.py of that repository (load(): the
        suite speed, and the seed-2021 runs of the backbones from the selection runs at their chosen rates) and the chosen
        learning rates (rates(), src/configs/selected_lr.json)"""
        table = self._speed_table()
        cells, left_out = table.load()
        lr, provisional, _ = table.rates()
        return cells, left_out, lr, provisional

    def speed_masked(self):
        """({(dataset, H): {arm: {seed: {'mse', 'mae', 'filled'}}}}, [relative difference of the plain test MSE of each
        pass from its run's], Counter of the passes left out by reason): the test passes of the suite speed_masked that
        tested the checkpoint of a run in the cells of speed() (load_masked() of scripts/ablation/speed_table.py), with
        the MSE and MAE over the target values the data file has (the readings the loader filled left out) and the share
        of the target values that were filled"""
        table = self._speed_table()
        cells, _ = table.load()
        return table.load_masked(cells)

    def _speed_table(self):
        return self.script('speed_table')

    def script(self, name):
        """the module scripts/ablation/<name>.py of that repository (its own filters and rules)"""
        spec = importlib.util.spec_from_file_location(name, self.repo / 'scripts' / 'ablation' / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
