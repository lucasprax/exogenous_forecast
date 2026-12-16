"""Time the original SVR and compare it with archived forecasts for 2025."""
from time import perf_counter
from zipfile import ZipFile
from io import TextIOWrapper
import csv
import numpy as np
import pandas as pd
from panel import DATA, RESULT, HERE, old
import kernel as original

times={}
class TimedSVR(original.SVR):
    def fit(self,X,y):
        times['train_n']=len(X)
        start=perf_counter()
        fitted=super().fit(X,y)
        times['fit_s']=perf_counter()-start
        times['support_vectors']=len(self.support_)
        return fitted
    def predict(self,X):
        times['test_n']=len(X)
        start=perf_counter()
        p=super().predict(X)
        times['predict_s']=perf_counter()-start
        return p

def run():
    original.SVR=TimedSVR
    keys=sorted(pd.read_csv(DATA/'amostras/samples/full_zip_3636.csv').itertuples(index=False,name=None))
    target=old.read_inep_2025_targets(DATA/'dados/microdados_censo_escolar_2025_.zip',keys)
    rows=[]
    with ZipFile(DATA/'amostras/mec-prospeccao-amostra500-2025.zip') as z:
        for s,g in keys:
            with z.open(f'mec-prospeccao-amostra-2025/prospeccao_split/{s}/{g}/input.csv') as f:
                for row in csv.DictReader(TextIOWrapper(f,encoding='utf-8-sig')):
                    t=int(float(row['YEAR']))
                    if t<2025 and row['TARGET']: rows.append((s,g,t,float(row['TARGET'])))
    panel=pd.concat([pd.DataFrame(rows,columns=old.KEYS+['year','target']),target.assign(year=2025)],ignore_index=True)
    panel=panel.dropna().drop_duplicates(old.KEYS+['year'],keep='last')
    test=pd.read_csv(RESULT/'results_integration/multiyear_balanced_predictions.csv').query('prediction_year==2025')
    pred=original.fit_predict_reference_svr(panel,2025,test)
    assert np.array_equal(test[old.KEYS].to_numpy(),pred[old.KEYS].to_numpy())
    times['max_abs_diff']=np.max(abs(test.svr_prediction.to_numpy()-pred.svr_prediction.to_numpy()))
    times['mae']=np.mean(abs(test.target.to_numpy()-pred.svr_prediction.to_numpy()))
    print(times)
    pd.DataFrame([times]).to_csv(HERE/'runtime_svr.csv',index=False)

if __name__=='__main__': run()
