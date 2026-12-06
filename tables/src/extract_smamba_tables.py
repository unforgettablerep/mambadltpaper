"""Transcribe the full results of the S-Mamba paper (Tables 2-4: ten models, thirteen datasets, four horizons and Avg)
into tables/src/smamba_paper_tables.json, from the text layer of the PDF.

usage: pdftotext -layout -f 6 -l 8 "<S-Mamba paper>.pdf" tables.txt
       python tables/src/extract_smamba_tables.py tables.txt tables/src/smamba_paper_tables.json

The PDF is the arXiv version 3 of Wang et al., "Is Mamba Effective for Time Series Forecasting?" (arXiv:2403.11144v3,
27 April 2024; Neurocomputing 619, 2025, 129178). Every row of the tables is one line of the text layer: the horizon (or
Avg) and 20 numbers, MSE and MAE of the ten models in the column order of the paper. make_tables.py checks the
transcription against the published results that the mambadlt repository holds (assets/reported.json: S-Mamba,
iTransformer, RLinear, PatchTST, TiDE and DLinear).
"""
import json
import re
import sys

MODELS = ['S_Mamba', 'iTransformer', 'RLinear', 'PatchTST', 'Crossformer', 'TiDE', 'TimesNet', 'DLinear', 'FEDformer',
          'Autoformer']
LONG = [96, 192, 336, 720]
SHORT = [12, 24, 48, 96]
ORDER = [('Traffic', LONG), ('PEMS03', SHORT), ('PEMS04', SHORT), ('PEMS07', SHORT), ('PEMS08', SHORT),   # Table 2
         ('ETTm1', LONG), ('ETTm2', LONG), ('ETTh1', LONG), ('ETTh2', LONG),                             # Table 3
         ('ECL', LONG), ('Exchange', LONG), ('Weather', LONG), ('Solar', LONG)]                          # Table 4
ROW = re.compile(r'^\s*(?:[A-Za-z-]+\s+)?(\d+|Avg)\s+((?:\d+\.\d{3}\s+){19}\d+\.\d{3})\s*$')


def main(src, dst):
    rows = []
    for line in open(src, encoding='utf-8', errors='replace'):
        m = ROW.match(line)
        if m:
            rows.append((m.group(1), [float(x) for x in m.group(2).split()]))
    assert len(rows) == sum(len(h) + 1 for _, h in ORDER), f'{len(rows)} table rows found'
    results = {m: {} for m in MODELS}
    it = iter(rows)
    for ds, hs in ORDER:
        for h in hs + ['Avg']:
            label, vals = next(it)
            assert label == str(h), (ds, h, label)
            for k, m in enumerate(MODELS):
                results[m].setdefault(ds, {})['avg' if h == 'Avg' else str(h)] = [vals[2 * k], vals[2 * k + 1]]
    out = {'_source': 'Wang et al., "Is Mamba Effective for Time Series Forecasting?", arXiv:2403.11144v3 (Neurocomputing '
                      '619, 2025, 129178), Tables 2-4: look-back 96, MSE and MAE on the normalised scale, per horizon and '
                      'the Avg row as printed; transcribed with tables/src/extract_smamba_tables.py.',
           'models': MODELS, 'results': results}
    with open(dst, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'{len(rows)} rows, {len(MODELS)} models -> {dst}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
