"""One-at-a-time changes to the inherited constants, fixed settings, five seeds. Usage: python sensitivity.py panel.csv full.csv scratch_dir"""
import os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
os.environ['LAYERS_NOBUILD'] = '1'
import main_study as m
from panel import HERE
def start(path): m.D.clear(); m.D.update({'reconciled': m.build_main(path)['reconciled']})
V = ['', 'alpha=.5', 'alpha=.8', 'k=1', 'k=10', 'half=0', 'half=1', 'p=.85', 'p=.97', 'v=.2', 'v=.5']
if __name__ == '__main__':
    out = []
    for v in V:
        path = f'{sys.argv[3]}/variant.csv'
        subprocess.run([sys.executable, str(HERE / 'panel.py'), path, '--full'], env={**os.environ, 'PANEL_CONSTANTS': v}, check=True, stdout=subprocess.DEVNULL)
        J = [('fixed', 'reconciled', y, n, 'lightgbm') for y in range(2020, 2026) for n in ['history', 'cohort', 'cohort+external', 'cohort+fixed', 'cohort+mixed']]
        with ProcessPoolExecutor(12, initializer=start, initargs=(path,)) as pool: e = pd.concat([r[1] for r in pool.map(m.run, J)])
        e['ae'] = abs(e.pred - e.target); q = e.groupby('spec').ae.mean(); out.append(dict(variant=v or 'as reported', **q, adjacent=q.history - q.cohort, external=q.cohort - q['cohort+external'], fixed=q.cohort - q['cohort+fixed'], measured_vs_fixed=q['cohort+fixed'] - q['cohort+mixed'])); print(out[-1], flush=True); os.remove(path)
    pd.DataFrame(out).to_csv(HERE / 'sensitivity.csv', index=False)
