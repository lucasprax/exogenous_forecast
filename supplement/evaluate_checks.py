"""Intervals for overlap_checks.py, seed spread and size of the measured-rate signal. Usage: python evaluate_checks.py private_main.pkl private_checks.pkl full.csv"""
import os, sys
os.environ['LAYERS_NOBUILD'] = '1'
import numpy as np
import pandas as pd
from panel import HERE
def boot(D, s):
    z = pd.DataFrame({'D': D, 's': s}).groupby('s').D.agg(['sum', 'size']).to_numpy(float); w = np.random.default_rng(20261215).multinomial(len(z), np.full(len(z), 1 / len(z)), size=20000)
    return np.percentile(w @ z[:, 0] / (w @ z[:, 1]), [2.5, 97.5, .5, 99.5])
e = pd.read_pickle(sys.argv[1]); e = e[e.design.eq('reconciled') & e.protocol.eq('tuned')]
q = pd.concat([e, pd.read_pickle(sys.argv[2])]); q['ae'] = abs(q.pred - q.target); q['raw'] = q.spec
q['spec'] = q.spec.str.replace(r'^(noise|inse)\d$', r'\1*', regex=True); info = q.drop_duplicates('row').set_index('row')
L = q.groupby(['row', 'spec']).ae.mean().unstack(); out = []
for a, b, y in [('noshare', 'cohort', 0), ('history', 'noshare', 0), ('noshare', 'noshare+capacity', 0), ('cohort', 'cohort+capacity', 0)] + [(a, b, 2025) for a, b in [('cohort', 'cohort+marker'), ('cohort', 'marker4'), ('cohort', 'noise*'), ('cohort', 'inse*'), ('cohort', 'cohort+inse'), ('inse*', 'cohort+inse'), ('noise*', 'inse*')]]:
    D = (L[a] - L[b]).dropna(); D = D[info.year.loc[D.index].eq(y)] if y else D
    r = q[q.spec.eq(b) & (q.year.eq(y) if y else True)].groupby('raw').ae.mean(); g = L.loc[D.index, a].mean() - r
    out.append([a, b, y or '2020-2025', len(D), L.loc[D.index, a].mean(), L.loc[D.index, b].mean(), D.mean(), *boot(D.to_numpy(), info.school.loc[D.index].to_numpy()), g.min(), g.max()])
o = pd.DataFrame(out, columns='base candidate period n base_mae mae gain lo hi adjlo adjhi draw_min draw_max'.split()); o.to_csv(HERE / 'overlap_checks.csv', index=False); print(o.round(3).to_string())
s = e.assign(ae=abs(e.pred - e.target)).groupby(['seed', 'year', 'spec']).ae.mean().unstack(); t = e.assign(ae=abs(e.pred - e.target)).groupby(['seed', 'spec']).ae.mean().unstack()
z = pd.concat([s.reset_index(), t.reset_index().assign(year='2020-2025')]); r = pd.DataFrame(dict(seed=z.seed, year=z.year.astype(str), external=z.cohort - z['cohort+external'], measured_vs_fixed=z['cohort+fixed'] - z['cohort+mixed'])); r.to_csv(HERE / 'main_seeds.csv', index=False); print(r[r.year.isin(['2025', '2020-2025'])].round(3).to_string())
f = pd.read_csv(sys.argv[3], low_memory=False); f = f[f.prediction_year.ge(2020) & f.last_target.gt(0) & f.previous_cohort.notna()]; k = (f.previous_cohort - f.last_target).abs(); p = (f.dated_ideb_flow_diff_lag1 / (f.previous_cohort - f.last_target))[k.gt(5)]; d = (f.dated_ideb_flow_diff_lag1 - f.fixed_ideb_flow_diff_lag1).abs()
v = dict(linked=len(f), over5=int(k.gt(5).sum()), rate_mean=p.mean(), rate_sd=p.std(), shift_mean=d.mean(), shift_median=d.median(), cohort_gap_mean=k.mean()); pd.DataFrame(v.items(), columns=['item', 'value']).to_csv(HERE / 'main_signal.csv', index=False); print(v)
