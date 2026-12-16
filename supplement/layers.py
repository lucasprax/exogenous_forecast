"""Layered exogenous-input experiment: refits by source, year and seed.

Usage: python layers.py panel.csv reconciled.csv private_errors.pkl
No archived local procedure field is used. Only aggregates are written beside this script.
"""
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from io import TextIOWrapper
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from panel import KEYS, HISTORY, COHORT, EXT, DATA, HERE, eligible
from refit import boosting

SEEDS = [10, 1, 2, 3, 4]
GAP = ['gap', 'recent', 'previous_zero']
RAW = ['QT_MAT_BAS', 'QT_DOC_BAS', 'QT_TUR_BAS', 'QT_SALAS_UTILIZADAS']
CAPACITY = ['sch_total', 'sch_teachers', 'sch_classes', 'sch_rooms', 'sch_per_teacher',
            'sch_per_class', 'sch_per_room', 'sch_growth', 'sch_grade_share']
IDEB = ['ideb_taxa_aprovacao_lag1', 'ideb_nota_lag1', 'ideb_nota_saeb_lag1']
INSE = ['inse_pc_vuln_123_lag1', 'inse_pc_extreme_12_lag1', 'inse_pc_high_678_lag1', 'inse_muni_diff_lag1']
IBGE = ['ibge_populacao_estimada_lag1', 'ibge_pop_growth_lag1', 'ibge_pib_per_capita_lag1', 'ibge_pib_growth_lag1']
S2ID = ['s2id_num_desastres_lag1', 's2id_total_afetados_lag1', 's2id_escolas_atingidas_lag1', 's2id_prejuizo_total_lag1']
DIRECT = IDEB + INSE + IBGE + S2ID
FIXED = ['fixed_' + x for x in EXT]
MIXED = ['dated_' + x for x in EXT]
B = HISTORY + COHORT
SETS = {
    'history': HISTORY, 'history+capacity': HISTORY + CAPACITY, 'history+external': HISTORY + DIRECT,
    'cohort': B, 'cohort+capacity': B + CAPACITY,
    'cohort+fixed': B + FIXED, 'cohort+mixed': B + MIXED,
    'cohort+ideb': B + IDEB, 'cohort+inse': B + INSE, 'cohort+ibge': B + IBGE, 'cohort+s2id': B + S2ID,
    'cohort+external': B + DIRECT, 'cohort+placebo': B + ['placebo_' + x for x in DIRECT],
    'all': B + CAPACITY + MIXED + DIRECT,
    'all-cohort': HISTORY + CAPACITY + DIRECT, 'all-capacity': B + MIXED + DIRECT,
    'all-mixed': B + CAPACITY + DIRECT, 'all-external': B + CAPACITY + MIXED,
    'exogenous': COHORT + CAPACITY + DIRECT + MIXED,
}
# Fields that embed the own-series level are removed from the exogenous-only fit.
SETS['exogenous'] = (['cohort_step2_lag2', 'previous_cohort', 'cohort_survival_rate_hist', 'cohort_csm_pred_lag1',
                      'engineered_cohort_share_of_school'] + [c for c in CAPACITY if c != 'sch_grade_share'] + DIRECT)

def school_records():
    """School totals for every year, pooled over the grade files of a school."""
    out = {}
    with ZipFile(DATA / 'amostras/mec-prospeccao-amostra500-2025.zip') as z:
        for name in z.namelist():
            if not name.endswith('input.csv'): continue
            school = int(name.split('/')[-3])
            with z.open(name) as src:
                for row in csv.DictReader(TextIOWrapper(src, encoding='utf-8-sig')):
                    year = int(float(row['YEAR']))
                    if year > 2024: continue
                    v = [float(row[c] or 'nan') for c in RAW]
                    if np.isfinite(v[0]): out[school, year] = v
    return out

def enrich(d, school, cache):
    d = d.copy()
    s, t = d[KEYS[0]].to_numpy(), d.prediction_year.to_numpy()
    nan4 = [np.nan] * 4
    now = np.array([school.get((a, b - 1), nan4) for a, b in zip(s, t)])
    old = np.array([school.get((a, b - 2), nan4) for a, b in zip(s, t)])
    now, old = [np.where(a >= 0, a, np.nan) for a in (now, old)]   # negative codes mean not reported
    total, teachers, classes, rooms = now.T
    d['sch_total'], d['sch_teachers'], d['sch_classes'], d['sch_rooms'] = now.T
    for name, den in [('teacher', teachers), ('class', classes), ('room', rooms)]:
        d['sch_per_' + name] = total / np.where(den > 0, den, np.nan)
    d['sch_growth'] = np.log1p(total) - np.log1p(old[:, 0])
    d['sch_grade_share'] = d.last_target / (1 + total)
    # Cache entry y holds reference years no later than y-1.
    def entry(source, year):
        if source == 'ibge': return year - 2      # reference year <= t-3, allowing for late municipal GDP
        if source == 's2id': return year          # event year t-1
        edition = eligible(source, year)
        return edition + 1 if edition else -1
    for source, cols in [('ideb', IDEB), ('inse', INSE), ('ibge', IBGE), ('s2id', S2ID)]:
        idx = pd.MultiIndex.from_arrays([s, [entry(source, y) for y in t]])
        values = cache[cols].reindex(idx).to_numpy()
        for j, c in enumerate(cols): d[c] = values[:, j]
    d.loc[d[IDEB[0]] <= 0, IDEB] = np.nan
    # Placebo: every school receives the complete external trajectory of a randomly chosen other school.
    rng = np.random.default_rng(20261215)
    schools = np.unique(s); donor = dict(zip(schools, rng.permutation(schools)))
    q = np.array([donor[x] for x in s])
    for source, cols in [('ideb', IDEB), ('inse', INSE), ('ibge', IBGE), ('s2id', S2ID)]:
        idx = pd.MultiIndex.from_arrays([q, [entry(source, y) for y in t]])
        values = cache[cols].reindex(idx).to_numpy()
        for j, c in enumerate(cols): d['placebo_' + c] = values[:, j]
    return d

def fit(job):
    design, year, name, seed, learner = job
    d = DATASETS[design]
    tr, te = d[d.prediction_year < year], d[d.prediction_year == year]
    assert tr.prediction_year.max() < year
    cols = SETS[name] + (GAP if design == 'reconciled' and name != 'exogenous' else []) 
    X, Z = tr[cols + ['stage']].copy(), te[cols + ['stage']].copy()
    levels = sorted(tr.stage.astype(str).unique())
    offset = name != 'exogenous'
    y = tr.target - tr.ses_065 if offset else tr.target
    if learner == 'ridge':
        X['stage'], Z['stage'] = X.stage.astype(str), Z.stage.astype(str)
        model = make_pipeline(ColumnTransformer([
            ('n', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler()), cols),
            ('c', OneHotEncoder(handle_unknown='ignore'), ['stage'])]), Ridge(1.0))
    elif learner == 'catboost':
        from catboost import CatBoostRegressor
        X['stage'], Z['stage'] = X.stage.astype(str), Z.stage.astype(str)
        model = CatBoostRegressor(iterations=450, depth=5, learning_rate=.035, loss_function='MAE', l2_leaf_reg=12,
                                  random_seed=seed, thread_count=3, verbose=False, allow_writing_files=False, cat_features=['stage'])
    else:
        for a in (X, Z):
            g = a.stage.astype(str)
            a['stage'] = pd.Categorical(g.where(g.isin(levels)), categories=levels)
        model = boosting().set_params(random_state=seed, n_jobs=3)
    model.fit(X, y)
    pred = np.maximum(model.predict(Z) + (te.ses_065.to_numpy() if offset else 0), 0)
    return job, te.index.to_numpy(), pred

def build():
    school = school_records()
    cache = pd.read_pickle(DATA / 'dados/cache_exogenas_municipais_todas_escolas_t1.pkl').set_index(['ESCOLA', 'YEAR'])
    h, r = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
    key = set(map(tuple, h.loc[h.prediction_year == 2025, KEYS[:2]].to_numpy()))
    r['common'] = [tuple(x) in key for x in r[KEYS[:2]].to_numpy()]
    updated = dict(school)
    for y in (2023, 2024):
        c = pd.read_csv(DATA / f'dados/censo_cache/censo_{y}.csv', low_memory=False)
        for row in c[['CO_ENTIDADE'] + RAW].itertuples(index=False, name=None):
            if np.isfinite(row[1]): updated[int(row[0]), y] = list(map(float, row[1:]))
    return {'supplied': enrich(h, school, cache), 'reconciled': enrich(r, updated, cache)}

import os
DATASETS = {} if os.environ.get('LAYERS_NOBUILD') else build()   # main_study.py builds its own
if __name__ == '__main__':
    print(DATASETS['supplied'].groupby('prediction_year')[CAPACITY + DIRECT].agg(lambda x: x.notna().mean()).round(2).T.to_string(), flush=True)
    periods = [('supplied', y) for y in range(2020, 2026)] + [('reconciled', 2025)]
    jobs = [(d, y, n, s, 'lightgbm') for d, y in periods for n in SETS for s in SEEDS]
    jobs += [(d, y, n, 10, m) for d, y in periods for m in ['ridge', 'catboost']
             for n in ['history', 'cohort', 'cohort+capacity', 'cohort+external', 'cohort+mixed', 'cohort+fixed', 'all']]
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(fit, jobs, chunksize=4))
    pieces = []
    for (d, y, n, s, m), ix, p in res:
        q = DATASETS[d].loc[ix]
        pieces.append(pd.DataFrame(dict(design=d, year=y, spec=n, seed=s, learner=m, row=ix, school=q[KEYS[0]].to_numpy(),
            group=q.group.to_numpy(), recent=q.recent.to_numpy(), target=q.target.to_numpy(), pred=p,
            common=q.common.to_numpy() if d == 'reconciled' else True)))
    pd.concat(pieces, ignore_index=True).to_pickle(sys.argv[3])
    print('fits', len(jobs))
