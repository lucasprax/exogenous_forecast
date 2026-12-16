"""Main layers with up to 3,000 trees instead of 1,000. Same grid, validation year and seeds. Usage: python tree_limit.py panel.csv full.csv"""
import os, sys
os.environ['LAYERS_NOBUILD'] = '1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import main_study as m
from panel import HERE
m.TREES = [50, 100, 150, 250, 375, 500, 750, 1000, 1500, 2000, 3000]
def start(): m.D.clear(); m.D['reconciled'] = m.build_main(sys.argv[2])['reconciled']
if __name__ == '__main__':
    J = [('tuned', 'reconciled', y, n, 'lightgbm') for y in range(2025, 2019, -1) for n in ['all', 'cohort+external', 'cohort', 'history']]
    with ProcessPoolExecutor(11, initializer=start) as pool: r = list(pool.map(m.run, J))
    c = pd.DataFrame([x[2] for x in r]); c.to_csv(HERE / 'tree_limit_choices.csv', index=False)
    e = pd.concat([x[1] for x in r]); e['ae'] = abs(e.pred - e.target); L = e.groupby(['row', 'spec']).ae.mean().unstack(); s = e.drop_duplicates('row').set_index('row').school.loc[L.index]; out = []
    for a, b in [('history', 'cohort'), ('cohort', 'cohort+external'), ('cohort', 'all'), ('history', 'all')]:
        D = L[a] - L[b]; z = D.groupby(s).agg(['sum', 'size']).to_numpy(float); w = np.random.default_rng(20261215).multinomial(len(z), np.full(len(z), 1 / len(z)), size=20000)
        out.append([a, b, len(D), L[a].mean(), L[b].mean(), D.mean(), *np.percentile(w @ z[:, 0] / (w @ z[:, 1]), [2.5, 97.5, .5, 99.5])])
    o = pd.DataFrame(out, columns='base candidate n base_mae mae gain lo hi adjlo adjhi'.split()); o.to_csv(HERE / 'tree_limit.csv', index=False); print(o.round(3).to_string()); print(c[['year', 'spec', 'trees']].pivot(index='year', columns='spec', values='trees'))
