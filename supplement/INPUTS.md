# Authorized inputs

The independent example and aggregate workflow require none of the files below. To request restricted inputs, contact the corresponding author identified in the manuscript, specifying the research purpose, requested files, years and data safeguards. Release depends on authorization from the data holders. The supplement contains no school-level records or implementation of the operational archived local procedure. Public references for the Census and indicators are in sources.csv. Public files alone cannot recover the sample or archived forecasts.

Paths are relative to ENROLLMENT_ROOT. The exact field crosswalks appear in study_inputs.py. All school and stage keys must be integer codes. Missing observations must be left empty. A recorded numeric zero is retained. Input archives should come from a trusted study copy. Python pickle files can execute code during loading.

## 05_amostras_e_dados

| Relative path | Required fields and structure |
|---|---|
| amostras/samples/full_zip_3636.csv | Two columns in order, cod_entidade and cod_etapa_ensino. One row per distinct school and grade. |
| amostras/mec-prospeccao-amostra500-2025.zip | Members mec-prospeccao-amostra-2025/prospeccao_split/{school}/{grade}/input.csv in UTF-8, with YEAR, TARGET, QT_MAT_BAS, QT_DOC_BAS, QT_TUR_BAS and QT_SALAS_UTILIZADAS. They represent reference year, grade enrollment, school enrollment, teachers, classes and rooms in use. |
| dados/censo_cache/censo_2023.csv and censo_2024.csv | One row per CO_ENTIDADE, CO_MUNICIPIO, the four capacity fields above and all columns in STAGE_CENSUS_COLS. Missing mapped components are skipped only when another component is available. |
| dados/censo_cache/stage_totals_2017_2022.csv | Output of extract_totals.py, from microdados_censo_escolar_YYYY.zip at download.inep.gov.br/dados_abertos. One row per school and year with the four capacity fields and enrollment by stage. |
| dados/microdados_censo_escolar_2025_.zip | Semicolon-delimited Latin-1 files under microdados_censo_escolar_2025/dados/. Tabela_Matricula_2025.csv requires CO_ENTIDADE and INEP_2025_STAGE_COLUMNS. Tabela_Escola_2025.csv requires CO_ENTIDADE, CO_MUNICIPIO, SG_UF, TP_DEPENDENCIA and TP_LOCALIZACAO. |
| dados/cache_exogenas_municipais_todas_escolas_t1.pkl | Trusted pandas DataFrame keyed by ESCOLA and YEAR with ideb_taxa_aprovacao_lag1 and inse_pc_vuln_123_lag1. The layered study also needs the other IDEB, INSE, IBGE and S2ID columns listed at the top of layers.py. Approval in (0,1] is a fraction, larger values are percentages. The vulnerability share is a percentage. The dated lookup uses the edition year plus one. |

For grades 25 through 28 the historical mapping sums the grade-specific PROP, CT and NM columns. In 2025 it sums PROP, IFTP_CT, IFTP_QP and NM. Adult code 71 uses QT_MAT_EJA_MED_NPROF. A row with no mapped values remains unavailable. No historical zero is inferred from the absence of a supplied row alone during reconstruction.

The 2024 check in replay_check.py also reads amostras/amostra_v4_2300.zip and two files of archived 2024 forecasts in dados/.

## 03_resultados_completos

Both CSVs have the same school and grade keys as the sample. They must contain numeric target counts and forecasts.

- results_integration/multiyear_balanced_predictions.csv adds prediction_year, target, archived_prediction, ses_065, candidate_prediction, history_only_prediction, enrollment_history_only_prediction, svr_prediction, pred_v5_19vars, pred_v5_full_plus_svr and pred_v5_19_plus_svr. Supply one row per school, grade and year on the 2017–2025 intersection.
- results_v5_exogenous_experiments/2024_exploratory_predictions.csv requires target, censo_no_external_db_prediction and corrected_prediction for each of the 2,300 keys. These are the outcome, the control without the external block and the full archived forecast.

Column and file names of the archived local procedure were replaced by neutral names in this package (prefix archived), and the results folder is called results_integration. Files supplied on request follow the names used here.
