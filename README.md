# DLT-Mamba paper — draft v0.9

Manuscript for **DLT-Mamba: Lag-Conditioned Selective State Spaces for Multivariate Time Series Forecasting**, target
journal *Neurocomputing*. DLT-Mamba keeps S-Mamba (Wang et al., *Is Mamba effective for time series forecasting?*,
Neurocomputing 619, 2025) and adds the input-adaptive distributed-lag transfer branch (DLT-dyn) of the separate DLT
manuscript, cited as `author2026dlt` and not claimed as a contribution, whose lag signal shifts the input matrix B of
the selective scan, plus a lag-aligned cross-variable loss. One configuration
(`sel_B_ll` in the code) on all thirteen datasets of the S-Mamba benchmark and on two lag-rich road networks outside it
(METR-LA and Seattle Loop).

Code and raw results live in the companion repository `unforgettablerep/mambadlt`; the tables and figures of this draft
were generated from its commit `9cac5ef` (16 December 2026). The tables of the benchmark are the same as from `cfd5826`
(7 December); those of the road networks are new in v0.7 and v0.8, and the development, decomposition and screening
tables of the supplement are new or extended in v0.9. The DLT study itself (code `unforgettablerep/DLT`, paper
`unforgettablerep/dltpaper`) is a separate manuscript; Section S1 states what DLT-Mamba takes from it.

> **Status (2026-12-16).** v0.9 is **16 pages including the references** (`main.pdf`, four lines of the last column
> free); the supplementary material (`supplementary.pdf`) has 8 pages, Sections S1–S8 and Tables S1–S12. The
> layout follows the journal articles of the paperlib repository (Neurocomputing 2023–2026, Expert Systems with
> Applications, Pattern Recognition): highlights on the title page, figure captions "Fig. 1.", sentence-case headings,
> the experiments in the subsections of those articles, and the limitations before the conclusion. The three
> full-result tables of the S-Mamba paper (Tables 3–5, eleven models, four forecast lengths and their average) stay.
> What is marked **[TODO]** in red is for the authors: the author information, the declarations, funding and the
> biographies. No number in the draft is invented: every table of results is generated from the raw records of the
> mambadlt repository and the published tables of the S-Mamba paper (Table S1 describes the relation to the DLT
> manuscript), and the numbers quoted in the text are printed by the generators or come from the records listed under
> *Sources*.

## Changes from v0.8 (audit of the manuscript)
An audit listed nine findings; all were checked against the paper, the tables and the records of mambadlt (section
"Paper audit" of its `output/README.md`). What the records could answer is now in the paper; what needs GPU runs is
listed under *Pending*.
- **Choices made on test data (finding 1):** B alone and the backbone's rate for the branch were chosen with benchmark
  test errors in view. Section 5.3 says so, reads the sign tests on the benchmark as descriptive, and reports the two
  choices made again on the best validation loss of the same runs (new Table S3, `vali_select.py` of mambadlt):
  validation keeps the rate (30 of 51 settings, 7 of 13 datasets) but would shift B, C and Δ (preferred on 10 of 13
  datasets); that configuration (`sel_ll`) lowers the MSE of S-Mamba on 12 of 13 datasets (PEMS −8.5 % to −10.3 %)
  and the MAE on 13, so the conclusions stand. Table S2 (sites) is now generated, with the validation change in
  brackets, instead of transcribed. Section S2 says that 36 of the 52 development S-Mamba references (35 of the 51
  stable settings) are runs of the DLT baseline check (ten epochs, five on Electricity and Weather).
- **Branch against loss (finding 2):** new Table S4 and Section S3 (`factorial.py` of mambadlt): S-Mamba, the loss
  alone, the branch alone and both, with the interaction, on the benchmark split (seed 2021), the ETT holdout and the
  road networks (three seeds). On PEMS the branch alone gives 55–100 % of the gain (MSE −5.7 % to −10.3 %; loss
  −1.9 % to −5.3 %; both −8.6 % to −11.5 %); on ETT, Exchange and Weather the branch alone is within −0.4 % to
  +0.7 % and the gain is the loss's. Abstract, highlights 4–5, introduction, Section 5.5 and the conclusion attribute
  the gain accordingly; "a sign test that does not reject does not show equivalence" is stated.
- **Lags against neighbours (finding 3):** the w/o-lags variant is defined precisely (one input-adaptive weight per
  pair at lag 0, the loss at lag 0) and said not to separate branch and loss; the two missing factorial cells
  (`sel_B_ll_loss0`, `sel_B_ll_branch0`) and a permuted-lag loss (`sel_B_ll_permlag`) are implemented in mambadlt but
  not run (Section 6).
- **CvLoss (finding 4):** Section 2.4 and the loss paragraph of Section 4 describe CvLoss as it is (patches of the
  horizon, a complete graph with uniform weights, asynchronous edges between patches, sampled edges, validation-tuned
  weight and patch length) against our step-level lags on the k neighbours; CvLoss was not run (Section 6).
- **DLT manuscript (finding 5):** it is cited (`author2026dlt` in `references.bib`); the branch is stated not to be a
  contribution; Sections 3.3 and 4.1 summarise it in new wording (one subsection instead of two); Table 1 has a DLT
  row; new Section S1 with Table S1 lists, part by part, what is taken and what is new.
- **Screening on test labels (finding 6):** the road networks are a "screened external validation"; the screening
  table (Table S9) has a validation column, on which the same networks pass (METR-LA −12.0 %, Seattle −17.6 %).
- **Missing comparisons, baselines, kernels and gates (findings 7–9):** Section 6 lists CvLoss, LIFT, LagTS, PDFormer,
  MillGNN, DeMa, GPS-Mamba and CMamba as not run, the uninspected kernels and gates, and a later period of a traffic
  network as the missing independent test; Section S6 states that all PEMS08 runs used one data file (SHA-256 in each
  record) and that superiority on PEMS08 is not inferred.
- **Space:** the additions are paid for by shorter wording of the introduction, related work (CvLoss), Sections 5.3
  and 5.5 (the detail of "What the loss trains" moved to Section S3), Section 6, the conclusion and Appendix A;
  four lines of the last column are free (v0.8: three).
- **Generator:** `results.py` gains `script(name)`, which imports a script of mambadlt; `make_tables.py` writes
  `dev_sites.tex`, `vali_select.tex` and `factorial.tex`, adds the validation column to `screen.tex`, and prints the
  decomposition, the validation re-selection and the count of DLT-sourced references.

## Changes from v0.7
- **S-Mamba with the loss alone on the road networks** (`smamba_ll`, 24 runs of 16 December, mambadlt `a388718`):
  Table 7 has the column *w/o branch*‡ (not ranked), and Section 5.6 splits the gain of DLT-Mamba over S-Mamba.
  - METR-LA: the loss alone −2.5 % MSE against S-Mamba (11 of 12 runs), the branch on top of it a further −4.0 % (10 of
    12 runs), the lags −0.3 %. As on PEMS, the branch adds to the loss; unlike PEMS, its lags do not.
  - Seattle: the loss carries the small gain (−1.1 %, 10 of 12 runs); the branch on top of it costs 0.6 % (5 of 12
    runs better), so the unranked *w/o branch* has the lowest average MSE and MAE of all arms there.
  - Abstract ("though its branch helps only on METR-LA and its lags on neither"), introduction, Section 6 and Section 7
    say so; the open "share of the loss" is gone from Sections 5.6 and 6.
- **METR-LA without its filled readings** (84 test passes of the checkpoints of the runs of Table 7, suite
  `speed_masked`): new Table S8 and a paragraph in Section S5; Table 7's caption points to it. 12.2 % of the target
  values of the test windows are filled and left out; the plain errors of the passes equal the runs' within 0.0006 %.
  DLT-Mamba keeps the lowest average MSE and MAE of the five models (0.6157 / 0.4491; iTransformer 0.6460 / 0.4638,
  S-Mamba 0.6645 / 0.4737), −7.0 % / −5.1 % against S-Mamba; iTransformer has the lowest errors at H = 48. The table
  of the visualised forecasts is now Table S9.
- **Generator:** `results.py` reads the passes (`speed_masked()`, through `load_masked()` of `speed_table.py`);
  `make_tables.py` writes `road.tex` and the new `road_masked.tex` with one function and prints the numbers of both.
- **Space:** the new text took the free lines of page 16; shorter wording of Section 5.6, the Appendix A paragraph and
  the data availability placeholder gives them back (three lines of the last column free, as in v0.7).

## Changes from v0.6.1
- **Journal format, after the articles of the paperlib repository.**
  - The five highlights are printed on the title page, between the affiliations and the abstract, as in the
    Neurocomputing articles of 2025–2026 (`\highlightitems` and a copy of `\MaketitleBox` of `cas-common.sty` in
    `main.tex`); `highlights.tex` stays as the separate file Elsevier asks for, with the same bullets.
  - Figure captions read "Fig. 1." instead of the "Figure 1:" of the CAS class.
  - Headings in sentence case ("Related work", "Datasets and evaluation metrics").
  - Experiments in the subsections of those articles: 5.1 Datasets and evaluation metrics (with the definition of MSE
    and MAE), 5.2 Baselines (a paragraph instead of a list), 5.3 Implementation details, 5.4 Main results,
    5.5 Ablation study, 5.6 Generalisation to lag-rich road networks (new), 5.7 Hyperparameter sensitivity,
    5.8 Efficiency analysis, 5.9 Model analysis with 5.9.1 lag structure and time step, 5.9.2 later months, 5.9.3
    look-back length, 5.9.4 robustness and 5.9.5 visualisation of forecasts. The question-style headings of the S-Mamba
    paper are gone; the labels of the sections are unchanged.
  - Section 6 *Limitations and future work* comes before Section 7 *Conclusion* (Ada-FMP, MDU-Net), instead of
    Conclusion and Future Work after S-Mamba. The supplementary paragraph is *Appendix A. Supplementary data*, before
    the data availability statement, as in MPGTimer and Ada-FMP.
- **The road networks METR-LA and Seattle Loop (January–April 2015).**
  - Section 5.6 and Table 7: DLT-Mamba, S-Mamba, iTransformer, PatchTST and DLinear, three seeds, every model at the
    learning rate chosen on validation, and the variant with every neighbour at lag 0 (not ranked). DLT-Mamba has the
    lowest average MSE and MAE of the five on both networks (METR-LA −6.4 % MSE against S-Mamba, Seattle −0.5 %), but
    the lag-0 variant is as accurate (METR-LA DLT-Mamba −0.3 %, Seattle +0.4 %): the neighbours carry the gain there,
    not their lags.
  - The screening that chose them (criterion fixed before any model ran) in Section S5 and Table S6; the settings and
    the selection of the learning rates in Section 5.3 and Section S5, the chosen rates in Table S7.
  - Their rows in Table 2 (datasets) and Table 10 (lead–lag diagnostic); the references of DCRNN (METR-LA) and of Cui et
    al., IEEE T-ITS 21(11), 2020 (Seattle Loop).
  - Abstract, highlights, introduction (third contribution and summary), Section 6 (the lags count on PEMS only; the
    share of the loss on the road networks is open) and Section 7 updated.
- **To stay at 16 pages:** the table of the visual comparison and the choice of its windows moved to Section S6 (Table
  S8); the paragraphs of Section 5 were shortened without dropping a result; the parenthesis on the official loaders
  points to Section S1.
- Not yet in v0.7: S-Mamba with the loss alone (`smamba_ll`) and the masked METR-LA metrics on the road networks
  (added in v0.8).

## Changes from v0.6
- **The seeds of Table 8 stated correctly.** The caption said that the first four variants had the seeds of Tables
  3–5; in the records (`output/ablation/final.tsv` of mambadlt) only w/o loss and S-Mamba also ran with seeds 2022
  and 2023 on PEMS04, PEMS08, Weather, ETTh2 and Exchange. W/o branch, w/o lags and w/o loss neighbours ran with seed
  2021 only, like the three variants below them. Every number was right, because each change is computed on the seeds
  that the variant shares with DLT-Mamba. Only the description of the seeds was wrong. Changed:
  - the caption of Table 8: "Seed 2021, and for w/o loss and S-Mamba the seeds of Tables 3–5";
  - the paragraph *Neighbours, kernels and the parameters of the scan* (Section 5.5) opens with "Three further
    ablations change the branch" instead of "Three further ablations ran with seed 2021";
  - the gaps of the evidence in Section 7: "six of seven ablations" use one seed, not "three of the ablations".
- The layout is unchanged: still 16 pages, every page breaks as in v0.6, and the last column has as much free space
  as before.

## Changes from v0.5
- **Table 8 complete for the three single-seed ablations.** Static kernels and the signal in B, C and Δ now ran on all
  thirteen datasets and random neighbours also on Traffic (`gpu_ablation_fill`, 48 runs, and `gpu_ablation_fill_traffic`,
  4 runs, seed 2021, uploaded on 7 December; mambadlt commit `cfd5826`). On ETT and Exchange, with at most nine
  variates, every other variate is a neighbour (k is capped at C − 1), so random neighbours are the neighbours of
  DLT-Mamba at the same lags; these cells stay "–" and the caption now says why instead of "not run".
- What the new rows show (changes of the variant against DLT-Mamba, seed 2021, printed by `make_tables.py`):
  - **Static kernels (DLT):** the input-adaptive kernels win where the branch carries its gain, on all four PEMS
    datasets (0.5–2.5 %) and on Solar-Energy (0.3 %); static kernels are better on Electricity, Traffic, Exchange and
    Weather (0.4–2.7 %), ETT within 0.2 %; worse in 6 of 13 (p 1.000), summed MSE −0.2 % (was +0.4 % on seven
    datasets).
  - **Random neighbours:** worse on PEMS03, PEMS04 and PEMS08 (1.3–5.0 %), better on Traffic, PEMS07, Electricity,
    Weather and Solar-Energy (0.8–3.0 %); worse in 3 of 8 (p 0.727), summed MSE −0.5 % (was −0.1 %). The ranking adds
    accuracy on three PEMS networks only; elsewhere the selection only bounds the cost of the branch.
  - **Signal in B, C and Δ:** lower MSE on ten of 13 datasets by at most 0.9 % (p 0.092; MAE on eleven, p 0.022),
    higher on PEMS03 (0.1 %), PEMS07 and PEMS08 (2.0 %); summed MSE −0.2 % (was +0.2 % on seven datasets). The draft
    reports this as it is and keeps B: the site was fixed in development, choosing all three now would choose on the
    test splits, and they are worse on two of the four PEMS networks.
- Text changed accordingly: the ablation paragraph and the caption of Table 8 (Section 5.5), the sentence on random
  neighbours and kernels in Section 5.6, the sentence on B in Section 4.3 (B alone is up to 0.9 % behind B, C and Δ on
  ten datasets and ahead on three), the paragraph *B alone* of Section S1 (the final ablation does not repeat the
  development lead of B on Exchange, Electricity and Solar-Energy), and the gaps of the evidence in Section 7 (the
  robustness study, three of the ablations and most of the look-back study use one seed; "the look-back study uses one
  seed" was no longer true after v0.5). Every other table and figure is unchanged.

## Changes from v0.4
- **Fig. 2, the visual comparison, drawn from the case-study series** (`output/case_study/series.tsv`, uploaded on 6
  December with the 15 case-study passes run once more; they reproduce the earlier passes to six decimals, so Table 6 is
  unchanged). Top: input, target and the forecasts of S-Mamba, DLT-Mamba without the loss and DLT-Mamba on the original
  scale, one panel per dataset; bottom: the two PEMS sensors beside their neighbour shifted by one step (scaled), the
  neighbour in the secondary ink and not in a model's colour, with one legend under the panels. Section 5.3 now says
  what the figure shows: on PEMS08 S-Mamba and the model without the loss let the flow fall too far in the second half
  of the horizon (mean error −10.2 % and −10.6 % of the range of the target), DLT-Mamba keeps its level (+1.5 %); on
  PEMS04 S-Mamba stays above the falling flow (+9.6 %) (printed by `make_figures.py`). The draft footnote no longer
  lists the figure as pending.
- **Look-back over three seeds (Table S3, new).** DLT-Mamba and PatchTST also ran with seeds 2022 and 2023 at the five
  look-backs on ETTm1 and Weather (`gpu_lookback_seeds`, 40 runs), where PatchTST was ahead by 0.1–1.9 % from 192 steps
  with seed 2021. Over three seeds DLT-Mamba is lower in every seed at 48 and 96 steps (by 2.8–13.5 % on the mean); from
  192 steps the two are level on ETTm1 (PatchTST lower at 192, DLT-Mamba at 336 and 720, each gap within the seed
  standard deviation of one of the two) and PatchTST stays ahead on Weather (0.2–1.9 %; at 720 steps in every seed).
  Section 5.8 says so in one sentence, Section S2 in a paragraph; Fig. 4 and Table S2 stay those of seed 2021. The new
  table follows Table S2, so robustness is now Table S4 and the baselines Table S5.
- `make_tables.py` writes `lookback_seeds.tex` (reader `Stores.lookback_seeds()` in `results.py`); the other tables are
  unchanged.

## Changes from v0.3
- **Tables 3–5 without our S-Mamba runs.** The three full-result tables list DLT-Mamba and the ten models of the S-Mamba
  paper as published there (eleven models; the published S-Mamba is now labelled S-Mamba, without the dagger). Our
  S-Mamba runs, with the same code, settings, loaders and seeds as DLT-Mamba, remain the paired reference of the text
  (Section 5.3, *Paired comparison with S-Mamba*, which now points to the last row of Table 8) and of Tables 6–10 and
  Figs. 3–5. Of the quoted counts nothing changes: DLT-Mamba is best in 14 and second in 10 of the 26 averages and best
  in 50 and second in 31 of the 104 entries per forecast length (iTransformer: best in 4 and 17); it has the lowest
  average MSE on five datasets and the lowest average MAE on nine. On PEMS04 the next model is now the published S-Mamba,
  15.8 % above DLT-Mamba in average MSE (our S-Mamba was the next model before, 9.6 %). Abstract and Conclusion: eleven
  models instead of twelve.
- **ETT sentence of Section 5.3 corrected.** FEDformer, which has the lowest average MSE on ETTh1, was counted among the
  channel-independent models; the sentence now says that channel-independent models (PatchTST, RLinear) have the lowest
  average MSE on three of the four ETT datasets and FEDformer on ETTh1.

## Changes from v0.2
- **16 pages with the references.** v0.2 printed 21 pages: a page of highlights, the paper, Appendices A–D (about 3.5
  pages) and the references (about 1.5 pages). The highlights are no longer printed in the manuscript (they stay in
  `highlights.tex`, the separate file Elsevier asks for); Appendices A–D are the supplementary material
  (`supplementary.tex`: A → S1 development of the configuration, B → S2 look-back values, C → S3 robustness values, D →
  S4 reproduction of the baselines; Table A.1 → S1, B.1 → S2, C.1 → S3, D.1 → S4), and the paper refers to them as
  Section S1, Table S2 and so on (package `xr`). The text is shorter by about 370 words (9,652 → 9,280 words of LaTeX
  source) without any change to a result: no roadmap paragraph at the end of the Introduction or at the start of Section
  5, Instance Normalisation merged into the Problem Statement (Section 3.1), passages that repeated other sections
  removed (the distributed-lag models and LagTS in Related Work, the reading of the loss in Section 5.5, the branch
  gains in Section 5.6), shorter method summary in the Conclusion and shorter baseline caveats in Future Work (details
  in Section S4). LagNet is no longer cited (47 references).
- **Room for the pending figure.** With two dummy figures of the planned size of Fig. 2 (`fig_case_study.pdf`
  7.1 × 1.95 in, `fig_case_neighbours.pdf` 7.1 × 1.85 in, as `figures/src/make_figures.py` draws them) the paper is
  still 16 pages, with about 40 % of the last column free; text added later (authors, funding) must fit there.

## Changes from v0.1 to v0.2
- **Results tables as in S-Mamba.** The table of averages (old Table 3) and the per-horizon appendix (old Appendix B)
  are replaced by three tables in the layout of S-Mamba's Tables 2–4 — traffic-related datasets (Traffic, PEMS03/04/07/08),
  ETT, and the other datasets (Electricity, Exchange, Weather, Solar-Energy) — each with the four forecast lengths and
  Avg, and with twelve models: DLT-Mamba and S-Mamba run in our code base (paired, same seeds), and all ten models of
  the S-Mamba paper as published there (S-Mamba†, iTransformer, RLinear, PatchTST, Crossformer, TiDE, TimesNet,
  DLinear, FEDformer, Autoformer). Best in bold red, second best underlined in purple, as in S-Mamba.
- **Structure as in S-Mamba.** Experiments: 5.1 Datasets and Baselines (three types of datasets; the ten baselines in
  four families with short introductions), 5.2 Implementation Details, 5.3 Overall Performance (three numbered
  observations, the paired comparison with S-Mamba, the visual comparison), 5.4 Model Efficiency, 5.5 Ablation Study,
  then question-style analyses: 5.6 *Why do the lags help on sensor networks but not on Traffic?*, 5.7 *Does the gain
  hold on later, unseen months?*, 5.8 *Can DLT-Mamba benefit from increasing look-back length?*, 5.9 *Is DLT-Mamba
  robust to noisy and missing inputs?*, 5.10 *How sensitive is DLT-Mamba to its hyper-parameters?*. The former
  Discussion is merged into these sections and into 7 Future Work; 6 Conclusion and 7 Future Work are separate
  sections. Methodology and Related Work open with an introduction instead of an overview subsection.
- **Claims recomputed against twelve models** (abstract, introduction, Section 5.3, conclusion). Of the four added
  baselines, FEDformer has the lowest average MSE on ETTh1 (DLT-Mamba is now third there) and Crossformer the lowest
  MSE on Weather at H = 96 and 192; no average on which DLT-Mamba was best changes. The published averages are now the
  Avg rows printed in the S-Mamba paper instead of the means of its rounded per-horizon values, so on Electricity the
  average MSE of DLT-Mamba (0.169) is below that of S-Mamba† (0.170) instead of level with it, and on PEMS08 its
  average MAE equals that of S-Mamba† (0.224) at the printed precision.
- **Efficiency figure as in S-Mamba (Fig. 3).** A bubble chart as S-Mamba's Figure 5: test MSE against the time of one
  training iteration (logarithmic axis), the area of each bubble proportional to the peak GPU memory, on one scale for
  all four panels, with a size key (0.5, 2 and 8 GB) instead of memory values written on the figure; one colour and
  one symbol per model. Bubbles under about 0.25 GB (every model on ETTm1, DLinear everywhere) are hidden by the
  symbol. A model more than 60 % above the lowest MSE of its panel (DLinear on PEMS07 and Traffic) is drawn at the top
  edge with its MSE.

## Main results (as in the draft)
- With one configuration, DLT-Mamba lowers the MSE of S-Mamba (same code, protocol and seeds) on 12 of 13 datasets (sign
  test over the datasets p = 0.003, descriptive since two choices saw these test splits) and the MAE on all 13:
  PEMS03/04/07/08 MSE −8.9 % to −11.5 %, the other datasets −1.3 % to −2.9 % except Traffic (+11.0 % MSE, −2.6 % MAE).
- Among eleven models (Tables 3–5: DLT-Mamba and the ten models of the S-Mamba paper as published there) it has the
  lowest average MSE on five datasets (PEMS04, PEMS07, PEMS08, Electricity, Weather) and the lowest average MAE on nine;
  it is best in 14 and second in 10 of the 26 averages and best in 50 and second in 31 of the 104 entries per forecast
  length (iTransformer, the next model, is best in 4 and 17). On ETT, the channel-independent PatchTST (ETTm1, ETTm2)
  and RLinear (ETTh2) and FEDformer (ETTh1) have the lowest average MSE, with DLT-Mamba second on three of the four
  datasets.
- Ablation (Table 6) and decomposition (Table S4): the loss carries the broad gain; the branch (alone −5.7 % to
  −10.3 % against S-Mamba, −4.6 % to −9.8 % on top of the loss) and its lags (−1.1 % to −3.2 % against lag 0, branch
  and loss together) carry the PEMS gain; Traffic is harmed by the branch, which the time-step diagnostic
  (Table 10) explains. With seed 2021 on all thirteen datasets: input-adaptive kernels beat static ones where the branch
  carries its gain (PEMS, Solar-Energy); the ranked neighbours beat random ones on three PEMS networks only; B, C and Δ
  together are up to 0.9 % better than B alone on ten datasets and 2.0 % worse on PEMS07 and PEMS08.
- Road networks (Table 7; mean of three seeds): DLT-Mamba has the lowest average MSE and MAE of five models on METR-LA
  (0.5988 / 0.4271; S-Mamba 0.6426 / 0.4501, iTransformer 0.6336 / 0.4475) and on Seattle (0.4596 / 0.3941; S-Mamba
  0.4622 / 0.3968), and the lowest MSE in 7 of the 8 settings (MAE 6). The lag-0 variant: METR-LA 0.6016 / 0.4274,
  Seattle 0.4578 / 0.3920. S-Mamba with the loss alone: METR-LA 0.6254 / 0.4339 (the branch adds −4.0 % MSE on top
  of the loss), Seattle 0.4569 / 0.3909 (the branch costs 0.6 %). METR-LA without its filled readings (Table S11):
  DLT-Mamba 0.6157 / 0.4491, the lowest of five models, −7.0 % MSE against S-Mamba.
- ETT holdout (four later months that no development run used, three seeds; Table 11): −1.7 % to −1.8 % MSE on ETTh1,
  ETTh2 and ETTm2, +2.3 % on ETTm1; MAE lower in all 16 settings.
- Cost (Table 9, Fig. 2): 1.14–1.28 times the training time of S-Mamba, 1.06–1.66 times its peak GPU memory, 0.4–1.2 %
  more parameters.
- Look-back (Fig. 3, Tables S5 and S6): the lowest MSE of the five models at look-backs 48 and 96 on all four datasets;
  from 192 steps PatchTST is ahead on Weather (three seeds) and level with DLT-Mamba on ETTm1 (three seeds), S-Mamba on
  PEMS08 (one seed).
- Robustness, sensitivity and the visualisation of forecasts (Figs. 4 and 5, Table 8; values of Fig. 4 in Table S7,
  errors of Fig. 5 in Table S12).

## Journal format (Neurocomputing, Elsevier)
- **Template:** Elsevier CAS double-column class `cas-dc` (TeX Live package `els-cas-templates`), as the S-Mamba
  preprint; Times text (`mathptmx`), Type 1 sans serif for tables and captions (`helvet`) and typewriter (`courier`).
- **Length:** 16 pages including the references; supplementary material in a separate file.
- **Front matter:** title, authors with affiliations and corresponding author, *Highlights* (5 bullets, each ≤ 85
  characters) printed on the title page as in the Neurocomputing articles of 2025–2026 and kept in the separate file
  `highlights.tex`, abstract (250 words at most), 6 keywords.
- **Structure, after the journal articles of the paperlib repository:** 1 Introduction, 2 Related work,
  3 Preliminaries, 4 Methodology, 5 Experiments (datasets and evaluation metrics, baselines, implementation details,
  main results, ablation study, generalisation to lag-rich road networks, hyperparameter sensitivity, efficiency
  analysis, model analysis), 6 Limitations and future work, 7 Conclusion; back matter (CRediT, declaration of generative
  AI use, competing interests, acknowledgements, Appendix A. Supplementary data, data availability); references
  numbered in order of citation (`elsarticle-num`); biographies at acceptance. Supplementary material
  (`supplementary.tex`): S1 development of the configuration, S2 look-back values, S3 robustness values, S4 reproduction
  of the baselines, S5 road networks (screening, data, learning rates, masked scores), S6 visualisation of forecasts.
- **Headings and captions:** sentence-case headings; figure captions "Fig. 1." below the figure; table captions above
  the table.
- **Tables as in S-Mamba:** the full-result tables with a rotated dataset label, the four forecast lengths and Avg below
  a rule, MSE and MAE per model between vertical rules; the best result in **bold red** (`\best`), the second best
  underlined in purple (`\second`).

## Build
```bash
latexmk -pdf main.tex supplementary.tex && latexmk -pdf main.tex   # TeX Live with els-cas-templates, psnfss, adjustbox
latexmk -pdf highlights.tex
```
The paper and the supplementary material refer to each other's numbers through the `xr` package (`main.aux`,
`supplementary.aux`), so `main.tex` is compiled once more after `supplementary.tex`; on Overleaf, compile both files
(the second compilation of each picks up the other's numbers). `main.pdf`, `supplementary.pdf` and `highlights.pdf` in
the repository are the compiled draft. The one overfull box in the log (at `\maketitle`) comes from the `cas-dc` class.

## Layout
```
main.tex                  CAS front matter, abstract, keywords, back matter, \input of the sections
supplementary.tex         the supplementary material (Sections S1-S8), \input of sections/supplement.tex
highlights.tex            the highlights as a separate file (printed on the title page: \highlightitems, main.tex)
sections/                 introduction, related, preliminaries, method, experiments, conclusion (6 and 7), supplement
figures/architecture.tex  architecture (TikZ, compiled with the paper)
figures/fig_*.{pdf,png}   result figures (generated)
figures/src/make_figures.py
tables/*.tex              generated tables (do not edit by hand)
tables/src/make_tables.py, tables/src/results.py   table generator and the reader of the result stores
tables/src/smamba_paper_tables.json                the published results of the ten models of the S-Mamba paper
tables/src/extract_smamba_tables.py                its transcription from the text layer of the S-Mamba PDF
references.bib
```

## Regenerating tables and figures
With the mambadlt repository checked out next to this one (`../mambadlt`) and Python 3 with `scipy` and `matplotlib`:
```bash
python tables/src/make_tables.py ../mambadlt tables     # writes tables/*.tex; prints every derived number of the text
python figures/src/make_figures.py ../mambadlt figures  # writes figures/fig_*.pdf and .png
latexmk -pdf main.tex
```
`make_tables.py` prints the changes, sign tests, ranks and counts of first and second places quoted in the text, so the
manuscript can be checked against its output. The readers in `tables/src/results.py` apply the filters of the table
scripts of the mambadlt repository, so both report the same numbers; the figures use the colours of `scripts/color.py`
there.

The published results of the S-Mamba paper (Tables 2–4 of arXiv:2403.11144v3, all ten models, every forecast length
and the Avg rows) were transcribed once with
`pdftotext -layout -f 6 -l 8 <paper>.pdf tables.txt && python tables/src/extract_smamba_tables.py tables.txt
tables/src/smamba_paper_tables.json`. `make_tables.py` asserts that the transcription equals, cell by cell, the
published results that the mambadlt repository holds (`assets/reported.json`: S-Mamba, iTransformer, RLinear,
PatchTST, TiDE, DLinear); Crossformer, TimesNet, FEDformer and Autoformer come from the transcription alone. The Avg
of a published model is the Avg row of the S-Mamba paper; the Avg of our runs is the mean over the four forecast
lengths of the seed means.

## Sources (mambadlt repository)
| Paper | Source |
|---|---|
| Table 2 (datasets) | data files; ETT holdout rows `output/mechanism/holdout_checks.json`; road networks `output/mechanism/screen_lag.json` |
| Tables 3–5 (full results), 6 (ablation), 11 (holdout) | `output/ablation/final.tsv`; published results `tables/src/smamba_paper_tables.json` (checked against `assets/reported.json`) |
| Table 7 (road networks, with w/o lags and w/o branch) | `output/speed/speed.tsv`, `speed_lr.tsv`, read by `scripts/ablation/speed_table.py` (`load()`) |
| Table 8 (sensitivity) | `output/hyperparam/sensitivity.tsv` |
| Table 9, Fig. 2 (efficiency) | `output/efficiency/efficiency.tsv` (MSE from `final.tsv`) |
| Table 10 (time step and road networks) | `output/mechanism/time_step.json`, `output/mechanism/screen_lag.json` |
| Fig. 3, Table S5 (look-back, seed 2021) | `output/lookback/lookback.tsv` |
| Table S6 (look-back of DLT-Mamba and PatchTST, seeds 2021–2023) | `output/lookback/lookback.tsv` |
| Fig. 4, Table S7 (robustness) | `output/robustness/robustness.tsv` |
| Fig. 5, Table S12 (visualisation of forecasts) | `output/case_study/windows.tsv`, `output/case_study/series.tsv` |
| Table S8 (baselines against published) | `final.tsv`, `lookback.tsv`, `assets/reported.json` |
| Table S9 (screening of the road networks, test and validation) | `output/mechanism/screen_lag.json` |
| Table S10 (learning rates of the road networks) | `src/configs/selected_lr.json`, read by `scripts/ablation/speed_table.py` (`rates()`) |
| Table S11 (METR-LA without its filled readings) | `output/speed/speed_masked.tsv`, read by `scripts/ablation/speed_table.py` (`load_masked()`: each pass matched to the checkpoint of its run) |
| Table S1 and Section S1 (relation to the DLT manuscript) | the DLT manuscript (`unforgettablerep/dltpaper`, draft v0.4) and its code; the count of shared runs from `scripts/ablation/vali_select.py` (`references()`) |
| Tables S2, S3 (development: sites, the two choices on validation) | `scripts/ablation/vali_select.py` (`sites()`, `pairs()`, `headline()`), which reads the development runs as `scripts/ablation/rate_table.py` does (`load()`) and `output/ablation/lag_sites.tsv` |
| Table S4 and Section S3 (decomposition into branch and loss) | `scripts/ablation/factorial.py` (`splits()`): `final.tsv` and, for the road networks, `speed_table.py` (`load()`) |
| Section S2 (development, text) | `output/README.md` (sections "Stage 1 (CPU)", "GPU runs: where the branch enters", "GPU runs: B alone on all 13 datasets", "GPU runs: B alone at the backbone's rate", "Channel Mixup", "CPU check: the own-lag path and the lag-aligned cross-variable loss", "Code audit", "Paper audit"), `output/ablation/gpu_rate.md`, `output/ablation/ownlag_lagloss.md`, `output/ablation/vali_select.md` |
| Section S7 (screening, data, learning rates and masked scores of the road networks) | `output/README.md`, sections "Lag-rich road networks: METR-LA and Seattle Loop" and "Paper audit"; `output/speed/speed_lr.md` |
| Lag structure quoted in the text | `output/mechanism/lag_structure.json` |

## Pending
- **Runs for the audit (GPU; commands in `output/README.md` of mambadlt, end of "Next runs"):** the two missing cells of
  the lag factorial and the permuted-lag loss on the benchmark split (156 runs, seed 2021), the lag cells on the ETT
  holdout (96 runs, three seeds), and the branch alone and the lag cells on METR-LA and Seattle (72 runs, three seeds);
  then `python scripts/ablation/factorial.py` and a new table. Not implemented yet: CvLoss itself as a loss of the
  same model, an inspection of the learned basis, kernels and gates (and the lag signal permuted at test time) from
  checkpoints, and runs of LIFT, LagTS, PDFormer, MillGNN, DeMa, GPS-Mamba and CMamba. An independent test on a later
  period of a high-frequency traffic network that no step has seen would replace the screened external validation.
- **[TODO] Authors:** names, affiliations, ORCID, CRediT statement, declaration of generative AI use, competing
  interests, funding, repository URL in the data availability statement, biographies and photographs at acceptance.
- **Optional, for the review:** more seeds for the robustness study (one seed now), for the look-back study beyond
  DLT-Mamba and PatchTST on ETTm1 and Weather (three seeds now), and for the three ablations that ran with seed 2021
  (random neighbours, static kernels, the signal in B, C and Δ). The most useful of these is the signal in B, C and Δ
  with seeds 2022 and 2023 on ETTh2, Exchange, Weather, PEMS04 and PEMS08 (40 runs, about 1.6 GPU h; command in
  `output/README.md` of mambadlt): it would show whether its lead of at most 0.9 % outside PEMS07 and PEMS08 exceeds
  the spread over seeds. Text added later (authors, funding) has
  about four lines of the last column of page 16.
