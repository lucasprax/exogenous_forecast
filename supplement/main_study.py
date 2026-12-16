"""Main experiment: exogenous layers on reconciled histories with settings selected for each specification.

Usage: python main_study.py panel.csv full.csv private_main.pkl
full.csv comes from panel.py --full. Only series with students in their latest observed count are trained on and scored.
For target year t, every specification is fitted on years before t-1 and scored on t-1 for 24 settings and eight tree
counts. The best setting is refitted on all years before t with five seeds. The population, the grid and the list of
specifications were fixed before any score of this experiment was seen."""
import itertools, os, sys, time
os.environ['LAYERS_NOBUILD'] = '1'
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import layers
from layers import B, DIRECT, IDEB, INSE, IBGE, S2ID, RAW, KEYS, SEEDS, DATA, HERE, eligible, enrich, school_records, SETS
from refit import boosting
DRAWS = 10
TREES = [50, 100, 150, 250, 375, 500, 750, 1000]
GRID = [dict(num_leaves=a, min_child_samples=b, colsample_bytree=c, reg_lambda=d) for a, b, c, d in itertools.product([5, 15, 31], [35, 100], [.3, .8], [10, 100])]
def entry(source, t):
    if source == 'ibge': return t - 2
    if source == 's2id': return t
    e = eligible(source, t); return e + 1 if e else -1
def add_donors(d, cache):
    s = np.unique(d[KEYS[0]]); new = {}
    for k in range(DRAWS):
        donor = dict(zip(s, np.random.default_rng(20261215 + k).permutation(s))); q = d[KEYS[0]].map(donor).to_numpy()
        for source, cols in [('ideb', IDEB), ('inse', INSE), ('ibge', IBGE), ('s2id', S2ID)]:
            v = cache[cols].reindex(pd.MultiIndex.from_arrays([q, [entry(source, t) for t in d.prediction_year]])).to_numpy()
            for j, c in enumerate(cols): new[f'p{k}_{c}'] = v[:, j]
        i = [f'p{k}_{c}' for c in IDEB]; a = np.column_stack([new[c] for c in i]).astype(float); a[~(a[:, 0] > 0)] = np.nan
        for j, c in enumerate(i): new[c] = a[:, j]
    return pd.concat([d, pd.DataFrame(new, index=d.index)], axis=1)
SCHOOL = {}
def build_main(full=None):
    cache = pd.read_pickle(DATA / 'dados/cache_exogenas_municipais_todas_escolas_t1.pkl').set_index(['ESCOLA', 'YEAR']); school = school_records(); now = dict(school)
    T = pd.read_csv(DATA / 'dados/censo_cache/stage_totals_2017_2022.csv')
    for r in T[['CO_ENTIDADE', 'year'] + RAW].itertuples(index=False, name=None):
        if np.isfinite(r[2]): now[int(r[0]), int(r[1])] = list(map(float, r[2:]))
    for y in (2023, 2024):
        c = pd.read_csv(DATA / f'dados/censo_cache/censo_{y}.csv', low_memory=False)
        for r in c[['CO_ENTIDADE'] + RAW].itertuples(index=False, name=None):
            if np.isfinite(r[1]): now[int(r[0]), y] = list(map(float, r[1:]))
    SCHOOL.update(now)
    f = pd.read_csv(full or sys.argv[2], low_memory=False)
    # Gaps before 2017 cannot be resolved, so 2017 rows need a count in 2016.
    f = f[f.prediction_year.gt(2017) | f.gap.eq(1)].reset_index(drop=True)
    out = {'all_series': add_donors(enrich(f, now, cache), cache)}
    out['reconciled'] = out['all_series'][out['all_series'].last_target.gt(0)].reset_index(drop=True)
    if full is None: out['supplied'] = enrich(pd.read_csv(sys.argv[1], low_memory=False), school, cache)
    for d in out.values(): d['inse_available'] = (d.prediction_year >= 2024).astype(int)
    return out
for k in range(DRAWS):
    SETS[f'ext{k}'] = B + [f'p{k}_' + c for c in DIRECT]; SETS[f'inse{k}'] = B + [f'p{k}_' + c for c in INSE]
SETS['cohort+marker'] = B + ['inse_available']
def xy(d, name, last, year):
    tr, te = d[d.prediction_year <= last], d[d.prediction_year == year]; lev = sorted(tr.stage.astype(str).unique()); out = []
    for q in (tr, te):
        x = q[SETS[name] + ['stage']].copy(); g = x.stage.astype(str); x['stage'] = pd.Categorical(g.where(g.isin(lev)), categories=lev); out.append(x)
    return tr, te, *out
def rows(design, year, name, protocol, learner, seed, te, pred):
    return pd.DataFrame(dict(design=design, protocol=protocol, learner=learner, year=year, spec=name, seed=seed, row=te.index, school=te[KEYS[0]].to_numpy(), group=te.group.to_numpy(), stage=te.stage.astype(int).to_numpy(),
        target=te.target.to_numpy(), pred=np.maximum(pred, 0)))
def run(job):
    protocol, design, year, name, learner = job; d = D[design]; choice = None
    if protocol == 'fixed':
        tr, te, X, Z = xy(d, name, year - 1, year); fr = []
        for s in ([10] if learner == 'ridge' else SEEDS):
            if learner == 'lightgbm': p = boosting().set_params(random_state=s, n_jobs=1).fit(X, tr.target - tr.ses_065).predict(Z) + te.ses_065.to_numpy()
            else:
                layers.DATASETS['tmp'] = d; _, ix, p = layers.fit(('tmp', year, name, s, learner)); assert (ix == te.index).all()
            fr.append(rows(design, year, name, protocol, learner, s, te, p))
        return job, pd.concat(fr), None
    tr, va, X, Z = xy(d, name, year - 2, year - 1); best = None
    for p in GRID:
        m = boosting().set_params(learning_rate=.05, n_estimators=max(TREES), random_state=10, n_jobs=1, **p).fit(X, tr.target - tr.ses_065)
        for n in TREES:
            e = abs(np.maximum(m.predict(Z, num_iteration=n) + va.ses_065, 0) - va.target).mean()
            if best is None or e < best[0]: best = (e, n, p)
    tr, te, X, Z = xy(d, name, year - 1, year)
    fr = [rows(design, year, name, protocol, learner, s, te, boosting().set_params(learning_rate=.05, n_estimators=best[1], random_state=s, n_jobs=1, **best[2]).fit(X, tr.target - tr.ses_065).predict(Z) + te.ses_065.to_numpy()) for s in SEEDS]
    return job, pd.concat(fr), dict(design=design, year=year, spec=name, validation_mae=best[0], trees=best[1], **best[2])
MAIN = ['history', 'history+capacity', 'history+external', 'cohort', 'cohort+capacity', 'cohort+external', 'cohort+fixed', 'cohort+mixed', 'all']
SOURCES = ['cohort+ideb', 'cohort+inse', 'cohort+ibge', 'cohort+s2id']
D = build_main() if len(sys.argv) > 3 and sys.argv[0].endswith('main_study.py') else {}
if __name__ == '__main__':
    Y = range(2025, 2019, -1); E = [f'ext{k}' for k in range(DRAWS)]; I = [f'inse{k}' for k in range(DRAWS)]
    J = [('fixed', 'reconciled', y, n, l) for y in Y for l in ['catboost', 'ridge'] for n in ['history', 'cohort', 'cohort+external', 'cohort+fixed', 'cohort+mixed', 'all']]
    J += [('fixed', 'reconciled', y, n, 'lightgbm') for y in Y for n in MAIN + SOURCES + E] + [('fixed', k, y, n, 'lightgbm') for k in ['all_series', 'supplied'] for y in Y for n in MAIN]
    J += [('tuned', 'reconciled', y, n, 'lightgbm') for y in Y for n in MAIN + SOURCES + ['all-cohort', 'all-capacity', 'all-external']]
    J += [('tuned', 'reconciled', 2025, n, 'lightgbm') for n in ['cohort+marker'] + I] + [('tuned', 'reconciled', y, n, 'lightgbm') for y in Y for n in E]
    J += [('tuned', 'supplied', y, n, 'lightgbm') for y in Y for n in MAIN + ['cohort+inse']]
    print('jobs', len(J), {k: (v.prediction_year.ge(2020).sum(), v.shape) for k, v in D.items()}, flush=True); t0 = time.time(); fr, ch = [], []
    with ProcessPoolExecutor(12) as pool:
        for i, f in enumerate(as_completed([pool.submit(run, j) for j in J])):
            j, a, c = f.result(); fr.append(a); ch += [c] if c else []
            if i % 25 == 24: print(i + 1, round(time.time() - t0), flush=True)
    pd.DataFrame(ch).sort_values(['design', 'year', 'spec']).to_csv(HERE / 'main_choices.csv', index=False)
    pd.concat(fr, ignore_index=True).to_pickle(sys.argv[3]); print('done', round(time.time() - t0), flush=True)
