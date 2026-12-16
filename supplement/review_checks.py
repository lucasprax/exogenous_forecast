"""Short checks: RMSE by layer, disasters by exposure, ridge with a selected penalty, clipping limits, national profile.

Usage: python review_checks.py main.pkl full.csv [2022.zip]
2022.zip is microdados_censo_escolar_2022.zip from download.inep.gov.br/dados_abertos. Writes layer_rmse.csv,
s2id_exposure.csv, ridge_tuned.csv, ridge_choices.csv, clipping.csv and national_profile.csv."""
import os, sys, zipfile, warnings
os.environ['LAYERS_NOBUILD'] = '1'; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import main_study as M
from panel import HERE, KEYS
K = KEYS[0]
def sums(x, s):
    z = pd.DataFrame(dict(D=np.asarray(x, float), s=np.asarray(s))).groupby('s').D.agg(['sum', 'size']).to_numpy(float)
    return z, np.random.default_rng(20261215).multinomial(len(z), np.full(len(z), 1 / len(z)), size=20000)
def interval(x, s): z, w = sums(x, s); return np.percentile(w @ z[:, 0] / (w @ z[:, 1]), [2.5, 97.5])
def rmse_interval(a, b, s):
    (za, w), (zb, _) = sums(a, s), sums(b, s); n = w @ za[:, 1]
    return np.percentile(np.sqrt(w @ za[:, 0] / n) - np.sqrt(w @ zb[:, 0] / n), [2.5, 97.5])
D = M.build_main(sys.argv[2])['reconciled']; e = pd.read_pickle(sys.argv[1]); e = e[e.design.eq('reconciled') & e.protocol.eq('tuned')]
e['ae'] = abs(e.pred - e.target); e['se'] = e.ae ** 2; A = e.groupby(['row', 'spec']).ae.mean().unstack(); Q = e.groupby(['row', 'spec']).se.mean().unstack(); q = D.loc[A.index]; sc = q[K].to_numpy()
pairs = [('history', 'cohort'), ('history', 'history+capacity'), ('history', 'history+external')] + [('cohort', 'cohort+' + x) for x in ['capacity', 'ideb', 'inse', 'ibge', 's2id', 'external', 'fixed', 'mixed']] + [('cohort', 'all'), ('cohort+fixed', 'cohort+mixed')]
o = pd.DataFrame([dict(base=a, candidate=b, base_rmse=Q[a].mean() ** .5, rmse=Q[b].mean() ** .5, gain=Q[a].mean() ** .5 - Q[b].mean() ** .5, **dict(zip(['lo', 'hi'], rmse_interval(Q[a], Q[b], sc)))) for a, b in pairs]); o.to_csv(HERE / 'layer_rmse.csv', index=False); print(o.round(3).to_string())
ev, sch = q.s2id_num_desastres_lag1.gt(0), q.s2id_escolas_atingidas_lag1.gt(0); r = []
for name, k in [('no recorded event', ~ev), ('recorded event', ev), ('schools affected', sch)]:
    for s in ['cohort+s2id', 'cohort+external']:
        x = (A.cohort - A[s])[k]; lo, hi = interval(x, sc[k]); a, b = rmse_interval(Q.cohort[k], Q[s][k], sc[k])
        r.append(dict(subset=name, candidate=s, n=int(k.sum()), schools=q[K][k].nunique(), gain=x.mean(), lo=lo, hi=hi, rmse_gain=Q.cohort[k].mean() ** .5 - Q[s][k].mean() ** .5, rmse_lo=a, rmse_hi=b))
o = pd.DataFrame(r); o.to_csv(HERE / 's2id_exposure.csv', index=False); print(o.round(3).to_string()); print(q.assign(ev=ev, sch=sch).groupby('prediction_year')[['ev', 'sch']].mean().round(3).to_string())
def ridge(tr, te, cols, a):
    X, Z = tr[cols + ['stage']].copy(), te[cols + ['stage']].copy(); X['stage'], Z['stage'] = X.stage.astype(str), Z.stage.astype(str)
    t = ColumnTransformer([('n', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler()), cols), ('c', OneHotEncoder(handle_unknown='ignore'), ['stage'])])
    return np.maximum(make_pipeline(t, Ridge(a)).fit(X, tr.target - tr.ses_065).predict(Z) + te.ses_065, 0)
R, c = {}, []
for s in ['history', 'cohort', 'cohort+external', 'cohort+fixed', 'cohort+mixed']:
    f = []
    for y in range(2020, 2026):
        v = {a: abs(ridge(D[D.prediction_year < y - 1], D[D.prediction_year == y - 1], M.SETS[s], a) - D.target[D.prediction_year == y - 1]).mean() for a in [.01, .1, 1, 10, 100, 1e3, 3e3, 1e4, 3e4, 1e5, 1e6]}
        a = min(v, key=v.get); te = D[D.prediction_year == y]; f.append(abs(ridge(D[D.prediction_year < y], te, M.SETS[s], a) - te.target)); c.append(dict(spec=s, year=y, penalty=a, validation_mae=v[a]))
    R[s] = pd.concat(f)
R = pd.DataFrame(R); g = D[K].loc[R.index].to_numpy(); pd.DataFrame(c).to_csv(HERE / 'ridge_choices.csv', index=False)
o = pd.DataFrame([dict(base=a, candidate=b, base_mae=R[a].mean(), mae=R[b].mean(), gain=(R[a] - R[b]).mean(), **dict(zip(['lo', 'hi'], interval(R[a] - R[b], g)))) for a, b in [('history', 'cohort'), ('cohort', 'cohort+external'), ('cohort', 'cohort+mixed'), ('cohort+fixed', 'cohort+mixed')]]); o.to_csv(HERE / 'ridge_tuned.csv', index=False); print(o.round(3).to_string())
t = D[D.prediction_year.ge(2020)].cohort_survival_rate_hist.dropna()
o = pd.DataFrame(dict(rows=[len(t)], at_030_or_250=[(t.le(.3) | t.ge(2.5)).mean()], beyond_040_or_200=[(t.lt(.4) | t.gt(2)).mean()], between_limits=[(t.between(.3, .4, inclusive='left') | t.between(2, 2.5, inclusive='right')).mean()])); o.to_csv(HERE / 'clipping.csv', index=False); print(o.round(4).to_string())
if len(sys.argv) > 3:
    z = zipfile.ZipFile(sys.argv[3]); n = [i for i in z.namelist() if i.lower().endswith('.csv') and 'ed_basica' in i.lower()][0]
    d = pd.read_csv(z.open(n), sep=';', encoding='latin1', low_memory=False, usecols=['CO_ENTIDADE', 'CO_REGIAO', 'TP_DEPENDENCIA', 'TP_LOCALIZACAO', 'TP_SITUACAO_FUNCIONAMENTO', 'QT_MAT_BAS'])
    d = d[d.TP_SITUACAO_FUNCIONAMENTO.eq(1) & d.QT_MAT_BAS.gt(0)]; ours = d[d.CO_ENTIDADE.isin(set(sc))]; r = []
    for name, x in [('sample', ours), ('public schools', d[d.TP_DEPENDENCIA.le(3)]), ('all schools', d)]:
        r.append(dict(group=name, schools=len(x), rural=x.TP_LOCALIZACAO.eq(2).mean(), median=x.QT_MAT_BAS.median(), mean=x.QT_MAT_BAS.mean(), **{k: x.CO_REGIAO.eq(i + 1).mean() for i, k in enumerate(['north', 'northeast', 'southeast', 'south', 'central_west'])}))
        r[-1].update(federal=x.TP_DEPENDENCIA.eq(1).mean(), state=x.TP_DEPENDENCIA.eq(2).mean(), municipal=x.TP_DEPENDENCIA.eq(3).mean(), private=x.TP_DEPENDENCIA.eq(4).mean())
    o = pd.DataFrame(r); o.to_csv(HERE / 'national_profile.csv', index=False); print(o.round(3).T.to_string())
