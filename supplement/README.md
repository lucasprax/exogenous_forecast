# What Do Exogenous Variables Add to School Enrollment Forecasts?

This supplement separates independent review of the reported aggregates from refitting on restricted inputs. The figures are vector PDFs. The manuscript and tables use English labels. The original file and variable names are retained for traceability.

## Where each result comes from

| Manuscript item | Aggregate file | Script |
|---|---|---|
| Table 2 | eligibility.csv | describe_sample.py |
| Section III-D, reconciliation | reconciliation.csv, sample_years.csv | extract_totals.py, panel.py |
| Tables 3 and 8, sample and errors by stage | sample_stage.csv, sample_schools.csv | describe_sample.py |
| Tables 5, 6, 9 and 10, Figs. 2-4 | main_metrics.csv, main_pairs.csv | main_study.py, evaluate_main.py, main_figures.py |
| Selected settings | main_choices.csv | main_study.py |
| Table 7, overlap between layers | overlap_checks.csv | overlap_checks.py, evaluate_checks.py |
| Section V-C, draws, seeds and rate variation | main_draws.csv, main_seeds.csv, main_signal.csv | evaluate_main.py, evaluate_checks.py |
| Section V-F, inherited constants | sensitivity.csv | sensitivity.py |
| Table 11 and Section V-G | local_metrics.csv, local_pairs.csv | local_benchmark.py, evaluate_local.py |
| Section IV-E, archived local procedure | replay_check.csv | replay_check.py |
| Table 5 and Section V-B, RMSE by layer and municipalities with disasters | layer_rmse.csv, s2id_exposure.csv | review_checks.py |
| Section V-F, ridge with a selected penalty | ridge_tuned.csv, ridge_choices.csv | review_checks.py |
| Section V-F, up to 3,000 trees | tree_limit.csv, tree_limit_choices.csv | tree_limit.py |
| Section III-A, comparison with the 2022 Census, and Section IV, clipping ranges | national_profile.csv, clipping.csv | review_checks.py |
| Section V-E, earlier high school estimates | stage.csv, external_db_ablation_by_stage.csv | summarize.py, archived |

sample_keys.csv lists the INEP school codes and the stage codes of the 3,636 sampled series.

In main_metrics.csv and main_pairs.csv, design is reconciled (main sample), supplied (histories as received) or all_series (reconciled, with series already at zero). Protocol is tuned (settings selected on the year before the target), fixed or none (benchmarks). The specification history is own history, cohort is history plus adjacent grades, external is the 15 IDEB, INSE, IBGE and S2ID fields, placebo is the same fields taken from another school (mean of ten draws), fixed and mixed are the flow equations with constant and measured rates, and all has the 42 fields. The all-x rows drop layer x, and all-cohort also drops the flow equations. In overlap_checks.csv, noshare is cohort without C/(1+M), and a star marks the mean of ten draws.

### How missing counts are resolved

The public files of 2017-2022 have enrollment by school and stage, without grades. panel.py --full compares each official total with the observed grades. If they already add up to the total, the missing grades are zero. If one grade is missing in early childhood or grades 1-9, it equals the remainder. Other gaps stay missing. reconciliation.csv counts each case by year and stage. The 2023 and 2024 extracts have counts by grade and are used directly.

### History of the analysis

An earlier version used the supplied histories and fixed settings. A first check with selected settings on those histories, with 24 settings, six tree counts up to 1,000 and a learning rate of 0.025, gave a gain of 0.049 for external indicators (95% interval 0.017 to 0.082), concentrated in 2025. The present design was then fixed, with reconciled histories and a wider range of trees, before any of its scores were computed. All versions are reported in Table 9 or here. The checks in review_checks.py and tree_limit.py were added after the main results were known.

### Why the archived local forecasts are not evidence

The archived forecasts cover 1,463 series. The multi-year run copied the last historical row to make each forecast, so its lagged inputs were one year out of date. In 2024 the stored two-year mean used the 2023 count in all 2,420 series examined, whereas the copied row did so in 6.3%. On the 1,463 series, a separate 2024 run with current lags had an MAE of 10.899, against 12.489 for the multi-year run. A third 2024 run had 7.412 because the 2024 outcome was among its inputs. The procedure was not available for rerunning, so the whole difference cannot be attributed to the outdated inputs. A comparison with these forecasts would overstate the gain of the global models.

### Earlier high school estimates

In the archived 2024 design, a broader block of 30 external and flow fields gained 0.516 students in high school (95% interval 0.168 to 0.893). That design took the output of the local procedure as an input. With a revised release of the procedure the gain was 0.283 (-0.231 to 0.781). The layered study uses no such input and does not confirm the gain.

The kernel model, forecast blends, feature pruning, permutation importance and two-part model are earlier experiments on the same data. They are kept for transparency and are outside the scope of the paper. Their figures go to earlier_figures.

## Independent use

Unzip the package into a writable directory, enter the supplement directory and use a fresh Python environment. The reference run used Python 3.14.8 on Linux x86-64.

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    python demo.py
    python rebuild.py

The synthetic example generates one grade in 80 fictional schools, skips unreported counts, retains observed zeros, constructs lagged predictors, trains on 404 rows through 2024 and scores 80 forecasts in 2025. It uses the same history model, scoring code and paired school bootstrap as the research scripts. Expected MAE is 21.050 for persistence, 23.450 with the zero fallback and 18.921 for the history model. These numbers illustrate the workflow only.

Open tables.html directly or regenerate it with rebuild.py. The script reads the included CSVs and writes tables.html, the manuscript figures in the sibling figures directory and the earlier figures in earlier_figures. It verifies common sample sizes and the decomposition of absolute error. For quantitative tables the report presents the underlying estimates with more rows or precision than the manuscript. The literature comparison, procedures and parameter descriptions are in the LaTeX project. The eligibility counts and secondary_controls.csv are archived summaries. Aggregate reconstruction does not recover underlying school records or recompute confidence intervals. The plotting scripts and dictionary.py use only bundled inputs.

## Refitting on authorized records

See INPUTS.md for the file layout, schema, source restrictions and access procedure. No external Python modules from the study repository are needed. The study data and original operational forecasting system are excluded. Work in a copy because a full run overwrites summary files, including the machine-dependent timing results.

    export ENROLLMENT_ROOT=/path/to/authorized/study
    sh run.sh

By default the root is two directories above this supplement. run.sh creates temporary row-level files, removes those files on exit and runs all of the following steps.

1. panel.py constructs historical rows, checks the 13,167 balanced outcomes and applies the calendar in RELEASES. The reconciled pass replaces counts and school attributes using the mapped 2023 and 2024 Census extracts. Before 2023, both designs use the supplied history.
2. refit.py and summarize.py run the original expanding-window controls, alternative learners, timing and grouped permutation. Archived forecasts are inputs to the historical comparisons.
3. availability_models.py trains the additional models. The matched tree and SVR use identical target rows. Weight selection uses only 2024 errors. The full grid in matched_weights.csv includes all eligible keys in each year, including 39 extra keys in 2025. The 2025 grid is descriptive.
4. evaluate_gaps.py reads both source histories, checks the key intersection, computes grouped scores and paired intervals, and saves aggregates only.
5. panel.py --full builds the reconciled sample. main_study.py fits the layered study and evaluate_main.py computes its scores and intervals. overlap_checks.py, sensitivity.py and local_benchmark.py run the additional checks. The layered study took about 50 minutes on 12 cores and the whole set about two hours.
6. svr_check.py uses kernel.py to repeat the separate archived SVR check. dictionary.py reconstructs the importance summaries. rebuild.py produces the browser-readable report and vector figures.

## Files and definitions

| File | Contents |
|---|---|
| study_inputs.py | Grade crosswalks, predecessor links and 2025 readers. |
| sources.csv, availability.csv | Publication evidence, allowed editions, nonmissing indicator counts and affected rows. |
| audit.csv, mismatch.csv | Previous-year status by source for the 2,909 keys and modality differences by stage. A gap is an absent or nonnumeric count in the supplied series. Unknown denotes an unavailable mapped Census value. |
| metrics.csv, pairs.csv | Original balanced and expanded refits, score subsets and paired contrasts. |
| gap_metrics.csv | Model and subset metrics. Under and over are sums of positive shortfalls and excesses before rounding. Missed counts exactly zero forecasts with a positive target. Missed enrollment sums those targets. |
| gap_pairs.csv | Baseline MAE minus candidate MAE. The gap_minus_recent rows subtract the recent-record gain from the gap gain in each common school draw. The municipality rows use municipality identifiers for resampling. |
| stage.csv | Original-history contrasts, including five disjoint stage groups. The pooled and overlapping groups are descriptive. |
| dictionary.csv, importance.csv | The 372 fitted inputs of the archived 2024 ensemble and ten program additions inferred from the longitudinal schema. Their importance cells are empty. |
| permutation.csv | Within-grade permutations, 50 draws per block. The history permutation holds the SES offset fixed. |
| runtime.csv, runtime_svr.csv | One reference run in seconds, excluding feature assembly. |
| multiyear_*, secondary_*, iterative_refinement_*, standardized_ranking_*, external_db_* | Aggregate artifacts of the archived comparisons, validation and screening. Some original model names are in Portuguese. |

The b prefix denotes the balanced intersection with archived local procedure. The e prefix denotes the expanded annual sample without archived local procedure. The s prefix adds elapsed years and a recent-count flag to the supplied-history models. The r prefix denotes reconciled models with those inputs and a prior-zero flag. The no_indicators suffix removes the availability inputs while retaining the dated flow terms. A leading z applies the zero override to the following forecast on supplied-history gaps. For restored and extended subsets, unprefixed fitted models already use reconciled inputs. The overlap subset is the 2024 check on 2,834 keys also evaluated in 2025.

The suffix census in e_census means the model excluding five flow terms. The standalone census forecast is the previous Census value with the latest supplied count as fallback. The suffix cohort denotes the seven additional cohort inputs. Fixed uses constant approval and vulnerability rates of 0.92 and 0.35. Ref and dated select the reference-year and April release lookups. Short restricts training targets to 2023 onward. Matched SVR and blend use that same short window. The 2025 common set contains 2,909 keys, the restored set 39 and the extended set 2,948.

Intervals use 20,000 resamples and seed 20261215. Lo and hi are 95% endpoints. Adjlo and adjhi are 99% endpoints, used for Bonferroni adjustment over at most five comparisons, such as the five stages or the four external sources. Original nominal 2024 endpoints use Python random.Random and order statistics. The NumPy recomputation can differ slightly. The corresponding archived estimates appear in external_db_ablation_by_stage.csv and multiyear_cluster_bootstrap.csv.

In the supplied histories, outcomes for 2020-2024 contain no zero counts. The 2025 outcomes come from the Census and include 594 zeros.

April 30 is a simulated origin. Dates constrain which editions may be used. They cannot recover revisions within an edition. The 2025 roster, reconciliation and availability experiments are retrospective. Neither an actual procurement date nor prospective performance can be inferred from them.
