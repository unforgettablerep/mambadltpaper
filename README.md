# DLT-Mamba paper — first draft (v0.1)

Manuscript for **DLT-Mamba: Lag-Conditioned Selective State Spaces for Multivariate Time Series Forecasting**, target
journal *Neurocomputing*. DLT-Mamba keeps S-Mamba (Wang et al., *Is Mamba effective for time series forecasting?*,
Neurocomputing 619, 2025) and adds the input-adaptive distributed-lag transfer branch (DLT-dyn) of the DLT study, whose
lag signal shifts the input matrix B of the selective scan, plus a lag-aligned cross-variable loss. One configuration
(`sel_B_ll` in the code) on all thirteen datasets of the S-Mamba benchmark.

Code and raw results live in the companion repository `unforgettablerep/mambadlt`; the tables and figures of this draft
were generated from its commit `0a957b7` (6 December 2026). The DLT study itself (code `unforgettablerep/DLT`, paper
`unforgettablerep/dltpaper`) is a separate manuscript.

> **Status (2026-12-06).** Everything marked **[TODO]** in red is pending: the figure of the case study (Fig. 5; its
> table is complete), the author information, the declarations, funding and the biographies. No number in the draft
> is invented: every table except Table A.1 is generated from the raw records of the mambadlt repository, and the
> numbers quoted in the text are printed by the generators or come from the records listed under *Sources*.

## Main results (as in the draft)
- With one configuration, DLT-Mamba lowers the MSE of S-Mamba (same code, protocol and seeds) on 12 of 13 datasets
  (sign test over the datasets p = 0.003) and the MAE on all 13: PEMS03/04/07/08 MSE −8.9 % to −11.5 %, the other
  datasets −1.3 % to −2.9 % except Traffic (+11.0 % MSE, −2.6 % MAE). Lowest MSE of all compared models on PEMS04,
  PEMS07, PEMS08 and Weather (Table 3).
- Ablation (Table 4): the loss carries the broad gain; the branch (−4.6 % to −9.8 % on top of the loss) and its lags
  (−1.1 % to −3.2 % against lag 0) carry the PEMS gain; Traffic is harmed by the branch.
- ETT holdout (four later months that no development run used, three seeds; Table 5): −1.7 % to −1.8 % MSE on ETTh1,
  ETTh2 and ETTm2, +2.3 % on ETTm1; MAE lower in all 16 settings.
- Cost (Table 6, Fig. 2): 1.14–1.28 times the training time of S-Mamba, 0.4–1.2 % more parameters.
- Look-back, robustness, sensitivity, case study (Figs. 3–5, Tables 7–8), and the time-step diagnostic that explains
  Traffic (Table 9).

## Journal format (Neurocomputing, Elsevier)
- **Template:** Elsevier CAS double-column class `cas-dc` (TeX Live package `els-cas-templates`), as the S-Mamba
  preprint; Times text (`mathptmx`), Type 1 sans serif for tables and captions (`helvet`) and typewriter (`courier`).
- **Front matter:** title, authors with affiliations and corresponding author, *Highlights* (5 bullets, each ≤ 85
  characters; also as `highlights.tex`, which Elsevier asks for as a separate file), abstract (249 of 250 words),
  6 keywords.
- **Structure as in S-Mamba:** 1 Introduction, 2 Related Work, 3 Preliminaries, 4 Methodology, 5 Experiments,
  6 Discussion and Limitations, 7 Conclusion and Future Work; back matter (CRediT, declaration of generative AI use,
  competing interests, acknowledgements, data availability); Appendices A–E (development of the configuration,
  results per forecast length, look-back and robustness values, reproduction of the baselines); references numbered
  in order of citation (`elsarticle-num`); biographies at acceptance.
- **Tables as in S-Mamba:** caption above the table, the best result in **bold red** (`\best`), the second best
  underlined in purple (`\second`).

## Build
```bash
latexmk -pdf main.tex          # TeX Live with els-cas-templates, psnfss and adjustbox; or upload the folder to Overleaf
latexmk -pdf highlights.tex
```
`main.pdf` and `highlights.pdf` in the repository are the compiled draft. The one overfull box in the log (at
`\maketitle`) comes from the `cas-dc` class and appears in an empty document as well.

## Layout
```
main.tex                  CAS front matter, highlights, abstract, keywords, back matter, \input of the sections
highlights.tex            the highlights as a separate file (keep in sync with main.tex)
sections/                 introduction, related, preliminaries, method, experiments, discussion, conclusion, appendix
figures/architecture.tex  architecture (TikZ, compiled with the paper)
figures/fig_*.{pdf,png}   result figures (generated)
figures/src/make_figures.py
tables/*.tex              generated tables (do not edit by hand)
tables/src/make_tables.py, tables/src/results.py   table generator and the reader of the result stores
references.bib
```

## Regenerating tables and figures
With the mambadlt repository checked out next to this one (`../mambadlt`) and Python 3 with `scipy` and `matplotlib`:
```bash
python tables/src/make_tables.py ../mambadlt tables     # writes tables/*.tex; prints every derived number of the text
python figures/src/make_figures.py ../mambadlt figures  # writes figures/fig_*.pdf and .png
latexmk -pdf main.tex
```
`make_tables.py` prints the changes, sign tests and ratios quoted in the text, so the manuscript can be checked
against its output. The readers in `tables/src/results.py` apply the filters of the table scripts of the mambadlt
repository, so both report the same numbers; the figures use the colours of `scripts/color.py` there.

## Sources (mambadlt repository)
| Paper | Source |
|---|---|
| Table 2 (datasets) | data files; ETT holdout rows `output/mechanism/holdout_checks.json` |
| Tables 3, 4, 5, B.1 (main results, ablation, holdout, per horizon) | `output/ablation/final.tsv`; published baselines `assets/reported.json` |
| Table 6, Fig. 2 (efficiency) | `output/efficiency/efficiency.tsv` (MSE of DLT-Mamba and S-Mamba from `final.tsv`) |
| Fig. 3, Table C.1 (look-back) | `output/lookback/lookback.tsv` |
| Fig. 4, Table D.1 (robustness) | `output/robustness/robustness.tsv` |
| Table 7 (sensitivity) | `output/hyperparam/sensitivity.tsv` |
| Table 8, Fig. 5 (case study) | `output/case_study/windows.tsv`; the figure needs `output/case_study/series.tsv` (pending) |
| Table 9 (time step) | `output/mechanism/time_step.json` |
| Table E.1 (baselines against published) | `final.tsv`, `lookback.tsv`, `assets/reported.json` |
| Table A.1 and Appendix A (development) | **transcribed by hand** from `output/README.md` (sections "Stage 1 (CPU)", "GPU runs: where the branch enters", "GPU runs: B alone on all 13 datasets", "GPU runs: B alone at the backbone's rate", "Channel Mixup", "CPU check: the own-lag path and the lag-aligned cross-variable loss", "Code audit"), `output/ablation/gpu_rate.md`, `output/ablation/ownlag_lagloss.md` |
| Lag structure quoted in the text | `output/mechanism/lag_structure.json` |

## Pending
- **[TODO] Case-study figure (Fig. 5):** run `python scripts/case_study/case_study.py` in the mambadlt repository on the
  machine with the saved test forecasts; it writes `output/case_study/series.tsv`. Then regenerate the figures (command
  above); `figures/fig_case_study.pdf` and `figures/fig_case_neighbours.pdf` replace the placeholder automatically.
- **[TODO] Authors:** names, affiliations, ORCID, CRediT statement, declaration of generative AI use, competing
  interests, funding, repository URL in the data availability statement, biographies and photographs at acceptance.
- **Optional, for the review:** more seeds for the look-back and robustness studies (one seed now) and for the three
  ablations that ran on seven datasets with seed 2021 (random neighbours, static kernels, the signal in B, C and Δ).
