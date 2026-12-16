"""Description of the main sample and of the reconciliation. Usage: python describe_sample.py panel.csv full.csv
Writes sample_stage.csv, sample_schools.csv, sample_years.csv and eligibility.csv."""
import sys
import numpy as np
import pandas as pd
from panel import DATA, HERE, KEYS
import study_inputs as old
K = KEYS[:2]; h = pd.read_csv(sys.argv[1], low_memory=False); f0 = pd.read_csv(sys.argv[2], low_memory=False)
f0 = f0[f0.prediction_year.gt(2017) | f0.gap.eq(1)]; a = f0[f0.last_target.gt(0)]; e = a[a.prediction_year.ge(2020)]
m = pd.read_csv(HERE / 'main_metrics.csv'); m = m[m.design.eq('reconciled') & m.protocol.eq('tuned') & m.period.eq('2020-2025')].set_index(['spec', 'subset'])
r = []
for g, q in list(e.groupby('group')) + [('all', e)]:
    b, c = m.loc[('history', g)], m.loc[('cohort', g)]
    r.append(dict(stage=g, n=len(q), schools=q[K[0]].nunique(), mean=q.target.mean(), q1=q.target.quantile(.25), median=q.target.median(), q3=q.target.quantile(.75), zeros=int(q.target.eq(0).sum()), mae_history=b.mae, wape_history=b.wape, mae_adjacent=c.mae, wape_adjacent=c.wape, reduction_pct=100 * (1 - c.mae / b.mae)))
pd.DataFrame(r).to_csv(HERE / 'sample_stage.csv', index=False); print(pd.DataFrame(r).round(2).to_string())
y = e.groupby('prediction_year').agg(n=('target', 'size'), schools=(K[0], 'nunique'), zeros=('target', lambda x: int(x.eq(0).sum())), no_previous=('recent', lambda x: int(x.eq(0).sum())))
z = f0[f0.prediction_year.ge(2020) & f0.last_target.le(0)].groupby('prediction_year').target.agg(excluded='size', reopened=lambda x: int(x.gt(0).sum())); y = y.join(z)
y['supplied_n'] = h[h.prediction_year.ge(2020)].groupby('prediction_year').size(); y['supplied_zeros'] = h[h.prediction_year.ge(2020)].groupby('prediction_year').target.apply(lambda x: int(x.eq(0).sum())); y['train_rows'] = [int(a.prediction_year.lt(t).sum()) for t in y.index]
y.reset_index().to_csv(HERE / 'sample_years.csv', index=False); print(y.to_string())
ids = sorted(e[K[0]].unique()); c = pd.concat([pd.read_csv(DATA / f'dados/censo_cache/censo_{t}.csv', low_memory=False) for t in (2024, 2023)]).drop_duplicates('CO_ENTIDADE').set_index('CO_ENTIDADE').reindex(ids)
o = [('region', k, v) for k, v in pd.Series(ids).astype(str).str[0].map(dict(zip('12345', ['North', 'Northeast', 'Southeast', 'South', 'Central-West']))).value_counts().items()]
for col, lab in [('TP_DEPENDENCIA', old.DEPENDENCY_LABELS), ('TP_LOCALIZACAO', old.LOCATION_LABELS)]: o += [(col, lab.get(k, 'unknown'), v) for k, v in c[col].value_counts(dropna=False).items()]
o += [('municipalities', 'n', c.CO_MUNICIPIO.nunique()), ('missing municipality', 'n', int(c.CO_MUNICIPIO.isna().sum())), ('states', 'n', len({str(i)[:2] for i in ids}))]
o = pd.DataFrame(o, columns=['field', 'value', 'schools']); o.to_csv(HERE / 'sample_schools.csv', index=False); print(o.to_string())
L = pd.read_csv(HERE / 'reconciliation.csv'); print(L.groupby('kind')['keys'].sum(), L[L['keys'].gt(0)].pivot_table(index='year', columns='kind', values='keys', aggfunc='sum'))
keys = [tuple(x) for x in pd.read_csv(DATA / 'amostras/samples/full_zip_3636.csv').itertuples(index=False, name=None)]
k25 = a[a.prediction_year.eq(2025)]; n = [len(keys), sum(g in old.INEP_2025_STAGE_COLUMNS for _, g in keys), len(old.read_inep_2025_targets(DATA / 'dados/microdados_censo_escolar_2025_.zip', sorted(keys))), int(f0.prediction_year.eq(2025).sum()), len(k25)]
pd.DataFrame(dict(criterion=['Supplied list', 'Stage mapped to 2025 Census', 'Observed 2025 enrollment', 'At least one earlier count', 'Students in the latest count'], keys=n)).to_csv(HERE / 'eligibility.csv', index=False); print(n)
