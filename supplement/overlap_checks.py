"""Two checks under the tuning protocol of main_study.py. Usage: python overlap_checks.py panel.csv full.csv private_checks.pkl

1. Adjacent grades without C/(1+M), the one field that uses total school enrollment, alone and with the capacity layer.
2. Why values from other schools gain more than a calendar marker in 2025: four copies of the marker, and four columns of
   random numbers, constant within a school and present from 2024 as INSE is (ten draws)."""
import os, sys
os.environ['LAYERS_NOBUILD'] = '1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import main_study as m
from layers import B, CAPACITY, SETS, KEYS
SHARE = 'engineered_cohort_share_of_school'
SETS['noshare'] = [x for x in B if x != SHARE]
SETS['noshare+capacity'] = SETS['noshare'] + CAPACITY
SETS['marker4'] = B + [f'mark{j}' for j in range(4)]
for k in range(10): SETS[f'noise{k}'] = B + [f'noise{k}_{j}' for j in range(4)]
def start():
    d = m.build_main(sys.argv[2])['reconciled']; s = np.unique(d[KEYS[0]]); on = d.prediction_year.ge(2024); new = {f'mark{j}': on.astype(int) for j in range(4)}
    for k in range(10):
        v = np.random.default_rng(20261215 + k).normal(size=(len(s), 4)); i = np.searchsorted(s, d[KEYS[0]])
        for j in range(4): new[f'noise{k}_{j}'] = np.where(on, v[i, j], np.nan)
    m.D.clear(); m.D['reconciled'] = pd.concat([d, pd.DataFrame(new, index=d.index)], axis=1)
if __name__ == '__main__':
    J = [('tuned', 'reconciled', 2025, n, 'lightgbm') for n in ['marker4'] + [f'noise{k}' for k in range(10)]]
    J += [('tuned', 'reconciled', y, n, 'lightgbm') for y in range(2025, 2019, -1) for n in ['noshare', 'noshare+capacity']]
    with ProcessPoolExecutor(12, initializer=start) as pool: r = list(pool.map(m.run, J))
    pd.concat([x[1] for x in r], ignore_index=True).to_pickle(sys.argv[3]); print('done')
