"""Scores of the local benchmark against the main global models. Usage: python evaluate_local.py private_local.pkl private_main.pkl"""
import sys
import numpy as np
import pandas as pd
from panel import HERE
d = pd.read_pickle(sys.argv[1]); e = pd.read_pickle(sys.argv[2]); e = e[e.design.eq('reconciled') & e.protocol.eq('tuned') & e.spec.isin(['history', 'cohort'])]
names = ['ses_065', 'local_select', 'local_combine', 'local_select_cohort', 'local_combine_cohort']; L, M = {}, []; y = d.target.to_numpy()
def add(name, P):
    L[name] = np.mean([abs(p - y) for p in P], axis=0)
    M.append(dict(model=name, n=len(y), mae=L[name].mean(), rmse=np.mean([((p - y) ** 2).mean() ** .5 for p in P]), wape=100 * L[name].sum() / y.sum(), under=np.mean([np.clip(y - p, 0, None).sum() for p in P]), over=np.mean([np.clip(p - y, 0, None).sum() for p in P])))
for n in names: add(n, [d[n].to_numpy(float)])
for s in ['history', 'cohort']:
    q = e[e.spec.eq(s)].pivot(index='row', columns='seed', values='pred').loc[d.index]; assert q.notna().all().all() and len(q) == len(e[e.spec.eq(s)]) / 5; add('global_' + s, [q[c].to_numpy() for c in q])
pd.DataFrame(M).to_csv(HERE / 'local_metrics.csv', index=False); out = []
for a, b in [('local_select', 'local_combine'), ('local_select', 'local_select_cohort'), ('local_combine', 'local_combine_cohort'), ('local_combine', 'ses_065'), ('local_combine', 'global_history'), ('local_combine', 'global_cohort'), ('local_select', 'global_cohort'), ('local_combine_cohort', 'global_cohort')]:
    D = L[a] - L[b]; z = pd.DataFrame({'D': D, 's': d.cod_entidade.to_numpy()}).groupby('s').D.agg(['sum', 'size']).to_numpy(float)
    w = np.random.default_rng(20261215).multinomial(len(z), np.full(len(z), 1 / len(z)), size=20000); out.append([a, b, len(D), L[a].mean(), L[b].mean(), D.mean(), 100 * D.mean() / L[a].mean(), *np.percentile(w @ z[:, 0] / (w @ z[:, 1]), [2.5, 97.5])])
o = pd.DataFrame(out, columns='base candidate n base_mae mae gain gain_pct lo hi'.split()); o.to_csv(HERE / 'local_pairs.csv', index=False)
print(pd.DataFrame(M).round(3).to_string()); print(o.round(3).to_string())
