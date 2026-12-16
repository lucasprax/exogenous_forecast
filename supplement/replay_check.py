"""Why two 2024 runs of the archived local procedure differ. Usage: python replay_check.py

In the multi-year replay the forecast row is a copy of the last history row, so its lagged fields stop one
year early. The sample files hold a 2024 row with lags through 2023. Writes replay_check.csv (aggregates only)."""
import csv
from io import TextIOWrapper
from zipfile import ZipFile
import numpy as np
import pandas as pd
from panel import DATA, HERE
K = ['cod_entidade', 'cod_etapa_ensino']
rows = []
with ZipFile(DATA / 'amostras/amostra_v4_2300.zip') as z:
    for name in z.namelist():
        if not name.endswith('input.csv'): continue
        s, g = map(int, name.split('/')[-3:-1])
        with z.open(name) as f:
            d = sorted(csv.DictReader(TextIOWrapper(f, encoding='utf-8-sig')), key=lambda r: float(r['YEAR']))
        d = [r for r in d if float(r['YEAR']) <= 2024]
        num = lambda r, c: float(r.get(c) or 'nan')
        if not d or int(float(d[-1]['YEAR'])) != 2024: continue
        past = [num(r, 'TARGET') for r in d[:-1]]; past = [x for x in past if np.isfinite(x)]
        if len(past) < 3: continue
        rows.append([s, g, past[-1], past[-2], np.mean(past[-2:]), num(d[-1], 'feat_roll_mean_2'), num(d[-2], 'feat_roll_mean_2')])
a = pd.DataFrame(rows, columns=K + ['last', 'before', 'mean2', 'row24', 'row23'])
R = DATA.parent / '03_resultados_completos/results_integration/multiyear_balanced_predictions.csv'
b = pd.read_csv(R); b = b[b.prediction_year == 2024][K + ['target', 'archived_prediction']].rename(columns={'archived_prediction': 'replay'})
m = b.merge(a, on=K)
for n, f in [('target_in_input', '2024_predictions_first_run.csv'), ('current_lags', '2024_predictions_clean.csv')]:
    m = m.merge(pd.read_csv(DATA / 'dados' / f)[K + ['pred_qt1']].rename(columns={'pred_qt1': n}), on=K)
fresh = m['last'] - m['before']
out = [dict(check='two-year mean in the 2024 row uses 2023', n=len(a), value=np.isclose(a.row24, a.mean2, atol=.02).mean()),
       dict(check='two-year mean in the preceding row, copied by the replay, uses 2023', n=len(a), value=np.isclose(a.row23, a.mean2, atol=.02).mean())]
for n in ['target_in_input', 'current_lags', 'replay']:
    out.append(dict(check='MAE ' + n, n=len(m), value=(m[n] - m.target).abs().mean()))
out.append(dict(check='Spearman of current_lags minus replay with the latest annual change', n=len(m), value=(m.current_lags - m.replay).corr(fresh, method='spearman')))
for n in ['current_lags', 'replay']:
    e = (m[n] - m.target).abs(); big = fresh.abs() >= fresh.abs().quantile(.75)
    out += [dict(check=f'MAE {n}, largest quarter of latest changes', n=int(big.sum()), value=e[big].mean()), dict(check=f'MAE {n}, other series', n=int((~big).sum()), value=e[~big].mean())]
o = pd.DataFrame(out); o.to_csv(HERE / 'replay_check.csv', index=False); print(o.to_string())
