"""Local model-selection benchmark: one small model set per school-grade series, no pooling across series.

Usage: python local_benchmark.py panel.csv reconciled.csv private_local.pkl
   or: python local_benchmark.py panel.csv full.csv private_local.pkl histories.csv   (reconciled main sample)
Design fixed before scoring. For target year t only rows with target year < t are used for screening,
fitting and selection, and the forecast row holds lags through t-1.
  inputs      : last three counts, smoothed level, mean of five, slope, school students, teachers and classes at u-1
  screening   : absolute Spearman correlation with the target, at most three inputs
  candidates  : persistence, SES, damped Holt, linear regression, SVR, random forest, gradient boosting
  evaluation  : one-step-ahead errors on the last three available origins
  output      : the candidate with the lowest error (selection) or inverse-error weights (combination)
The second variant also offers the previous count of the preceding grade to the screening step.
"""
import os, sys, warnings
if len(sys.argv) > 4: os.environ['LAYERS_NOBUILD'] = '1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from scipy.stats import rankdata
import layers
from panel import KEYS, HERE, PREVIOUS_STAGE, DATA
import csv
from io import TextIOWrapper
from zipfile import ZipFile
MIN_ROWS, ORIGINS, KEEP = 4, 3, 3

def histories():
    Y = {}
    with ZipFile(DATA / 'amostras/mec-prospeccao-amostra500-2025.zip') as z:
        for name in z.namelist():
            if not name.endswith('input.csv'): continue
            s, g = map(int, name.split('/')[-3:-1])
            with z.open(name) as f:
                for r in csv.DictReader(TextIOWrapper(f, encoding='utf-8-sig')):
                    y, v = int(float(r['YEAR'])), float(r['TARGET'] or 'nan')
                    if y <= 2024 and np.isfinite(v): Y.setdefault((s, g), {})[y] = v
    return Y

def holt(v, a=.5, b=.15, phi=.8):
    level, trend = v[0], 0.
    for x in v[1:]:
        old = level; level = a * x + (1 - a) * (level + phi * trend); trend = b * (level - old) + (1 - b) * phi * trend
    return level + phi * trend

def inputs(h, prev, school, u):
    """Inputs for target year u, from records before u only."""
    ys = [y for y in sorted(h) if y < u]
    if not ys: return None
    v = [h[y] for y in ys]; ses = v[0]
    for x in v[1:]: ses = .65 * x + .35 * ses
    n5 = v[-5:]
    size = school.get(u - 1, [np.nan] * 4)[:3]
    return np.array([v[-1], v[-2] if len(v) > 1 else np.nan, v[-3] if len(v) > 2 else np.nan, ses, np.mean(n5),
                     np.polyfit(ys[-5:], n5, 1)[0] if len(v) > 1 else 0., *[x if x >= 0 else np.nan for x in size], prev.get(u - 1, np.nan)]), holt(v)

def candidates(X, y, x, hx, cols):
    """Forecasts of every candidate for row x after screening on the training rows."""
    out = [x[0], x[3], hx]
    ok = [c for c in cols if np.isfinite(x[c]) and np.isfinite(X[:, c]).all() and np.ptp(X[:, c]) > 0]
    if len(y) >= MIN_ROWS and ok and np.ptp(y) > 0:
        ry = rankdata(y)
        rho = [abs(np.corrcoef(rankdata(X[:, c]), ry)[0, 1]) for c in ok]
        pick = [ok[i] for i in np.argsort(-np.array(rho), kind='stable')[:KEEP]]
        A, b = X[:, pick], x[pick][None]
        for m in [LinearRegression(), make_pipeline(StandardScaler(), SVR(C=max(1., np.ptp(y)), epsilon=.5)),
                  RandomForestRegressor(40, min_samples_leaf=2, random_state=10), GradientBoostingRegressor(n_estimators=40, max_depth=2, learning_rate=.1, random_state=10)]:
            out.append(float(m.fit(A, y).predict(b)[0]))
    else: out += [x[3]] * 4
    top = 2 * max(y.max() if len(y) else 0, x[0])
    return np.clip(out, 0, max(top, 1))

def forecast(job):
    warnings.filterwarnings('ignore')
    row, h, prev, school, t = job
    years = [u for u in sorted(h) if u < t]
    F = [(u, inputs(h, prev, school, u)) for u in years]; F = [(u, f) for u, f in F if f is not None]
    fx = inputs(h, prev, school, t)
    res = [row]
    if not F: return res + [fx[0][3], fx[0][3], 1] * 2     # a single earlier count
    X = np.array([f[0] for _, f in F]).reshape(len(F), -1); y = np.array([h[u] for u, _ in F])
    for cols in (range(9), range(10)):
        cols = list(cols); errs = []
        for k in range(max(1, len(F) - ORIGINS), len(F)):
            errs.append(abs(candidates(X[:k], y[:k], X[k], F[k][1][1], cols) - y[k]))
        p = candidates(X, y, fx[0], fx[1], cols)
        if errs:
            e = np.mean(errs, axis=0); w = 1 / (e + .5)
            res += [p[int(np.argmin(e))], float(w @ p / w.sum()), int(np.argmin(e))]
        else: res += [p[1], p[1], 1]
    return res

if __name__ == '__main__':
    if len(sys.argv) > 4:
        import main_study
        d = main_study.build_main(sys.argv[2])['reconciled']; Y = {}; S = main_study.SCHOOL
        for s, g, y, v in pd.read_csv(sys.argv[4]).itertuples(index=False, name=None): Y.setdefault((s, g), {})[y] = v
    else: d = layers.DATASETS['supplied']; Y, S = histories(), layers.school_records()
    d = d[d.prediction_year.ge(2020)]; by = {}
    for (s, y), v in S.items(): by.setdefault(s, {})[y] = v
    jobs = [(i, {a: b for a, b in Y[s, g].items() if a < t}, {a: b for a, b in Y.get((s, PREVIOUS_STAGE.get(g)), {}).items() if a < t},
             {a: b for a, b in by.get(s, {}).items() if a < t}, t) for i, s, g, t in zip(d.index, d[KEYS[0]], d[KEYS[1]], d.prediction_year)]
    with ProcessPoolExecutor(11) as pool: res = list(pool.map(forecast, jobs, chunksize=40))
    r = pd.DataFrame(res, columns='row local_select local_combine choice local_select_cohort local_combine_cohort choice_cohort'.split()).set_index('row')
    d = d[KEYS + ['target', 'group', 'recent', 'ses_065']].join(r)
    d.to_pickle(sys.argv[3])
    print(d.choice.value_counts(normalize=True).round(3).to_dict(), d.choice_cohort.value_counts(normalize=True).round(3).to_dict())
    for c in ['ses_065', 'local_select', 'local_combine', 'local_select_cohort', 'local_combine_cohort']: print(c, (d[c] - d.target).abs().mean())
