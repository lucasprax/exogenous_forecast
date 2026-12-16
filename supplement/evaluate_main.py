"""Scores and paired intervals of main_study.py. Usage: python evaluate_main.py private_main.pkl full.csv"""
import sys
import numpy as np
import pandas as pd
from panel import DATA, HERE, KEYS
e = pd.read_pickle(sys.argv[1]); f = pd.read_csv(sys.argv[2], low_memory=False); f = f[f.prediction_year.gt(2017) | f.gap.eq(1)].reset_index(drop=True); f = f[f.last_target.gt(0)].reset_index(drop=True); f = f[f.prediction_year.ge(2020)]
bench = [pd.DataFrame(dict(design='reconciled', protocol='none', learner='none', year=f.prediction_year, spec=n, seed=0, row=f.index, school=f[KEYS[0]], group=f.group, stage=f.stage.astype(int), target=f.target, pred=f[c])) for n, c in [('persistence', 'last_target'), ('ses', 'ses_065'), ('csr', 'csr')]]
e = pd.concat([e, *bench], ignore_index=True); e['draw'] = -1
for kind, name in [('ext', 'cohort+placebo'), ('inse', 'cohort+inse_placebo')]:
    k = e.spec.str.fullmatch(kind + r'\d'); e.loc[k, 'draw'] = e.loc[k, 'spec'].str[-1].astype(int); e.loc[k, 'spec'] = name
e['d'] = e.pred - e.target; e['ae'] = e.d.abs(); G = ['design', 'protocol', 'learner']; M = []
period = lambda q: [('2020-2025', q), ('2020-2024', q[q.year.lt(2025)])] + [(str(y), q[q.year.eq(y)]) for y in range(2020, 2026)]
for key, q0 in e.groupby(G + ['spec']):
    for per, q in period(q0):
        for sub, z in [('all', q)] + (list(q.groupby('group')) if per == '2020-2025' else []):
            if not len(z) or (per.startswith('2020-') and q.year.nunique() < (6 if per == '2020-2025' else 5)): continue   # controls fitted for 2025 only
            m = z.groupby(['draw', 'seed']).agg(n=('ae', 'size'), mae=('ae', 'mean'), rmse=('d', lambda x: (x ** 2).mean() ** .5), under=('d', lambda x: -x[x < 0].sum()), over=('d', lambda x: x[x > 0].sum()), tot=('target', 'sum'))
            M.append(dict(zip(G + ['spec'], key), period=per, subset=sub, n=int(m.n.iloc[0]), schools=z.school.nunique(), mae=m.mae.mean(), seed_sd=m.mae.std(), rmse=m.rmse.mean(), wape=100 * (m.mae * m.n / m.tot).mean(), under=m.under.mean(), over=m.over.mean()))
pd.DataFrame(M).to_csv(HERE / 'main_metrics.csv', index=False)
muni = pd.concat([pd.read_csv(DATA / f'dados/censo_cache/censo_{y}.csv', usecols=['CO_ENTIDADE', 'CO_MUNICIPIO']) for y in (2024, 2023)]).drop_duplicates('CO_ENTIDADE').set_index('CO_ENTIDADE').CO_MUNICIPIO
assert e.school.isin(muni.index).all() and muni.reindex(e.school.unique()).notna().all()
C = [('history', x) for x in ['cohort', 'history+capacity', 'history+external', 'all']] + [('cohort', 'cohort+' + x) for x in 'capacity external ideb inse ibge s2id placebo fixed mixed marker inse_placebo'.split()]
C += [('cohort+placebo', 'cohort+external'), ('cohort+inse_placebo', 'cohort+inse'), ('cohort+fixed', 'cohort+mixed'), ('cohort', 'all'), ('all-cohort', 'all'), ('all-capacity', 'all'), ('all-external', 'all'), ('csr', 'history'), ('csr', 'cohort'), ('ses', 'history'), ('persistence', 'cohort')]
def boot(D, cl, seed=20261215):
    z = pd.DataFrame({'D': D, 's': cl}).groupby('s').D.agg(['sum', 'size']).to_numpy(float); rng = np.random.default_rng(seed); t = []
    for _ in range(10):
        w = rng.multinomial(len(z), np.full(len(z), 1 / len(z)), size=2000); t.append(w @ z[:, 0] / np.maximum(w @ z[:, 1], 1))
    return np.percentile(np.concatenate(t), [2.5, 97.5, .5, 99.5])
out, dr = [], []
for key, q in e[~e.protocol.eq('none')].groupby(G):
    if key[0] == 'reconciled': q = pd.concat([q, e[e.protocol.eq('none')]])
    L = q.groupby(['row', 'spec']).ae.mean().unstack(); info = q.drop_duplicates('row').set_index('row').loc[L.index]
    S = q.groupby(['row', 'spec', 'draw']).ae.mean().unstack([1, 2])
    for a, b in C:
        if a not in L or b not in L: continue
        D0 = (L[a] - L[b]); ok = D0.notna()
        for per, k in [('2020-2025', info.year.gt(0)), ('2020-2024', info.year.lt(2025))] + [(str(y), info.year.eq(y)) for y in range(2020, 2026)]:
            if not (k & ok).any() or (per.startswith('2020-') and not (k & ok).eq(k).all()): continue
            for sub in ['all'] + (sorted(info.group.unique()) if per == '2020-2025' else []):
                j = k & ok & (info.group.eq(sub) if sub != 'all' else True); D = D0[j]; s = info.school[j]
                base = dict(zip(G, key), base=a, candidate=b, period=per, subset=sub, n=len(D), schools=s.nunique(), base_mae=L.loc[j, a].mean(), mae=L.loc[j, b].mean(), gain=D.mean())
                out.append({**base, 'cluster': 'school', **dict(zip(['lo', 'hi', 'adjlo', 'adjhi'], boot(D.to_numpy(), s.to_numpy())))})
                if sub == 'all' and per == '2020-2025': out.append({**base, 'cluster': 'municipality', **dict(zip(['lo', 'hi', 'adjlo', 'adjhi'], boot(D.to_numpy(), muni.reindex(s).to_numpy())))})
            for name, truth in [('cohort+placebo', 'cohort+external'), ('cohort+inse_placebo', 'cohort+inse')]:
                if (a, b) == ('cohort', truth) and name in L:
                    for d in range(10):
                        j = k & S[name][d].notna()
                        if j.any() and (j[k].all() or not per.startswith('2020-')): dr.append(dict(zip(G, key), control=name, period=per, draw=d, gain=(L['cohort'] - S[name][d])[j].mean(), true_gain=(L['cohort'] - L[truth])[j].mean()))
o = pd.DataFrame(out); o.to_csv(HERE / 'main_pairs.csv', index=False); pd.DataFrame(dr).to_csv(HERE / 'main_draws.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 500)
print(o[o.period.eq('2020-2025') & o.subset.eq('all') & o.cluster.eq('school')].drop(columns=['period', 'subset', 'cluster', 'schools']).round(3).to_string())
