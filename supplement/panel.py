"""Reconstruct a panel from the study archive, without invoking production archived local procedure."""
from pathlib import Path
import sys
import csv
from io import TextIOWrapper
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import os
ROOT = Path(os.environ.get("ENROLLMENT_ROOT",HERE.parents[1]))
import study_inputs as old
from study_inputs import PREVIOUS_STAGE, PREVIOUS_STAGE_STEP2

DATA = ROOT / '05_amostras_e_dados'
RESULT = ROOT / '03_resultados_completos'
RANK = RESULT / 'results_complemento_orientador'
COMPACT = ['archived_prediction', 'ses_065', 'last_target', 'ideb_eb_csm_diff_lag1', 'cohort_csm_diff_lag1', 'ideb_flow_diff_lag1', 'target_lag_2', 'inse_adjusted_ideb_flow_diff_lag1', 'cohort_step2_lag2', 'cohort_survival_rate_hist', 'cohort_csm_pred_lag1', 'ideb_flow_lag1', 'target_lag_3', 'target_trend_5', 'cohort_log_diff_lag1', 'ideb_flow_ratio_lag1', 'cohort_ratio_lag1', 'engineered_cohort_share_of_school', 'target_mean_5']
HISTORY = [x for x in COMPACT if x.startswith(('last_', 'ses_', 'target_'))]
EXT = [x for x in COMPACT if x.startswith(('ideb_', 'inse_'))]
COHORT = [x for x in COMPACT if x not in HISTORY + EXT + ['archived_prediction']]
KEYS = old.KEYS + ['prediction_year']
# Dates used as upper bounds for eligibility, month end where only month was checked.
# Constants of the flow equations and the smoothing weight. sensitivity.py overrides them one at a time.
C0 = dict(alpha=.65,k=3,half=.5,p=.92,v=.35)
C0.update({a:float(b) for a,b in (x.split('=') for x in os.environ.get('PANEL_CONSTANTS','').split(',') if x)})
RELEASES = {'ideb': {2015:'2016-09-30', 2017:'2018-09-03', 2019:'2020-09-15',
                     2021:'2022-09-30', 2023:'2024-08-14'},
            'inse': {2021:'2023-05-10', 2023:'2025-11-30'}}

def eligible(source, t):
    return max((y for y, date in RELEASES[source].items()
                if y < t and date <= f'{t}-04-30'), default=None)

# Official stage totals and the grades they contain. Single missing grades are recovered only where the total has no other component.
TOTALS = {'QT_MAT_INF_CRE':(1,), 'QT_MAT_INF_PRE':(2,), 'QT_MAT_FUND_AI':(14,15,16,17,18), 'QT_MAT_FUND_AF':(19,20,21,41),
          'QT_MAT_MED':(25,26,27,28), 'QT_MAT_EJA_FUND':(69,70), 'QT_MAT_EJA_MED':(71,)}
EXACT = ('QT_MAT_INF_CRE','QT_MAT_INF_PRE','QT_MAT_FUND_AI','QT_MAT_FUND_AF')

def fill_from_totals(Y, total, supply, keys):
    """2017-2022: the public files hold stage totals only. A missing grade is zero when the observed grades already
    add up to the total, and equals the remainder when it is the only one missing. Other gaps stay missing."""
    table=pd.read_csv(DATA/'dados/censo_cache/stage_totals_2017_2022.csv').set_index(['CO_ENTIDADE','year']); ks=set(keys); log=[]
    schools={}
    for s,g in keys: schools.setdefault(s,[]).append(g)
    for (s,y),row in table.iterrows():
        for col,grades in TOTALS.items():
            missing=[g for g in grades if (s,g,y) not in Y]
            wanted=[g for g in missing if (s,g) in ks]
            if not wanted: continue
            rest=row[col]-sum(Y[s,g,y] for g in grades if (s,g,y) in Y)
            if rest==0: kind='zero'; new={g:0. for g in wanted}
            elif rest>0 and len(missing)==1 and col in EXACT: kind='remainder'; new={wanted[0]:float(rest)}
            else: kind='no total' if pd.isna(rest) else 'undetermined'; new={}
            for g in wanted: log.append((y,col,kind,s,g))
            for g,v in new.items(): Y[s,g,y]=v
        if np.isfinite(row.QT_MAT_BAS):
            for g in schools[s]:
                total[s,g,y]=row.QT_MAT_BAS; supply[s,g,y]=[row.QT_DOC_BAS,row.QT_TUR_BAS]
    log=pd.DataFrame(log,columns='year total kind school grade'.split())
    log.groupby(['year','total','kind']).size().rename('keys').reset_index().to_csv(HERE/'reconciliation.csv',index=False)
    print(log.groupby(['year','kind']).size().unstack(fill_value=0))

HISTORIES = {}
def panel(reconcile=False, full=False):
    keys = sorted(pd.read_csv(DATA/'amostras/samples/full_zip_3636.csv').itertuples(index=False,name=None))
    census = DATA/'dados/microdados_censo_escolar_2025_.zip'
    targets = old.read_inep_2025_targets(census, keys)
    meta = pd.DataFrame.from_dict(old.read_school_metadata(census, keys),orient='index')
    archive = pd.read_csv(RESULT/'results_integration/multiyear_balanced_predictions.csv')
    balanced = set(archive[KEYS[0]])
    for name, schools in [('source',set(s for s,g in keys)), ('balanced',balanced)]:
        m=meta.reindex(sorted(schools))
        print(name,len(m),m.state.nunique(),m.analysis_dependency.value_counts(dropna=False).to_dict(),
              m.analysis_location.value_counts(dropna=False).to_dict())
    Y, total, supply = {}, {}, {}
    with ZipFile(DATA/'amostras/mec-prospeccao-amostra500-2025.zip') as z:
        for s,g in keys:
            path=f'mec-prospeccao-amostra-2025/prospeccao_split/{s}/{g}/input.csv'
            with z.open(path) as src:
                for row in csv.DictReader(TextIOWrapper(src,encoding='utf-8-sig')):
                    y=int(float(row['YEAR']))
                    if y>2024: continue
                    total[s,g,y]=float(row['QT_MAT_BAS'] or 'nan')
                    supply[s,g,y]=[float(row[k] or 'nan') for k in ['QT_DOC_BAS','QT_TUR_BAS']]
                    v=float(row['TARGET'] or 'nan')
                    if np.isfinite(v): Y[s,g,y]=v
    original=Y.copy()
    if full: fill_from_totals(Y, total, supply, keys)
    if reconcile:
        for yr in (2023,2024):
            table=pd.read_csv(DATA/f'dados/censo_cache/censo_{yr}.csv').set_index('CO_ENTIDADE')
            assert table.index.is_unique
            for school,grade in keys:
                if grade not in old.STAGE_CENSUS_COLS or school not in table.index: continue
                value=table.loc[school,list(old.STAGE_CENSUS_COLS[grade])].sum(min_count=1)
                if pd.notna(value): Y[school,grade,yr]=float(value)
                total[school,grade,yr]=table.at[school,'QT_MAT_BAS']
                supply[school,grade,yr]=[table.at[school,c] for c in ['QT_DOC_BAS','QT_TUR_BAS']]
    HISTORIES.update(Y)
    for s,g,val in targets.itertuples(index=False,name=None): Y[s,g,2025]=val
    # Read only the trusted local study cache. Exclude synthetic municipal series.
    cache=pd.read_pickle(DATA/'dados/cache_exogenas_municipais_todas_escolas_t1.pkl').set_index(['ESCOLA','YEAR'])
    approvals=cache.ideb_taxa_aprovacao_lag1.to_dict()
    vulner=cache.inse_pc_vuln_123_lag1.to_dict()
    out=[]
    for s,g in keys:
        if g not in old.INEP_2025_STAGE_COLUMNS: continue
        prev,prev2=PREVIOUS_STAGE.get(g),PREVIOUS_STAGE_STEP2.get(g)
        obs=[]; years=[]; ratios=[]; ses=np.nan; last_size=np.nan
        for t in range(2008,2026):
            target=Y.get((s,g,t))
            c=Y.get((s,prev,t-1),np.nan)
            if target is not None and obs and t>=2017:
                last=obs[-1]
                r=dict(zip(KEYS,[s,g,t]))
                r.update(target=target,stage=str(g),group=old.STAGE_GROUPS[g],last_target=last,
                         ses_065=ses, target_lag_2=obs[-2] if len(obs)>1 else np.nan,
                         target_lag_3=obs[-3] if len(obs)>2 else np.nan,
                         target_mean_5=np.mean(obs[-5:]),gap=t-years[-1],
                         target_trend_5=np.polyfit(years[-5:],obs[-5:],1)[0] if len(obs)>1 else 0.,
                         cohort_step2_lag2=Y.get((s,prev2,t-2),np.nan),
                         cohort_log_diff_lag1=np.log1p(c)-np.log1p(last),
                         cohort_ratio_lag1=c/(last+1),
                         engineered_cohort_share_of_school=c/(last_size+1) if last_size>0 else np.nan)
                teachers,classes=supply.get((s,g,t-1),[np.nan,np.nan])
                r['prior_lag1'],r['prior_lag2'],lag3=[Y.get((s,g,t-i),np.nan) for i in (1,2,3)]
                r['accel']=r['prior_lag1']-2*r['prior_lag2']+lag3
                r['students_teacher']=r['prior_lag1']/(teachers+1e-6)
                r['students_class']=r['prior_lag1']/(classes+1e-6)
                tau=np.clip(np.median(ratios),.3,2.5) if ratios and np.isfinite(c) else np.nan
                r.update(cohort_survival_rate_hist=tau,cohort_csm_pred_lag1=tau*c,
                         cohort_csm_diff_lag1=tau*c-last,
                         csr=c*np.mean(ratios[-3:]) if ratios and np.isfinite(c) else ses,
                         linked=bool(ratios and np.isfinite(c)))
                for mode in ('ref','dated','fixed'):
                    iy=eligible('ideb',t); vy=eligible('inse',t)
                    a=approvals.get((s,t if mode=='ref' else iy+1),np.nan)
                    v=vulner.get((s,t if mode=='ref' else (vy+1 if vy else 0)),np.nan)
                    if mode=='fixed': a=v=np.nan
                    r[mode+'_has_inse']=np.isfinite(v)
                    p=np.clip(a/100 if a>1 else a,.5,1) if np.isfinite(a) and a>0 else C0['p']
                    v=v/100 if np.isfinite(v) else C0['v']
                    k=len(ratios)
                    shrunk=(k*np.clip(np.median(ratios),.4,2)+C0['k']*p)/(k+C0['k']) if k else p
                    flow=p*c+(1-p)*last
                    for col,value in dict(ideb_eb_csm_diff_lag1=shrunk*c-last,ideb_flow_diff_lag1=flow-last,
                         inse_adjusted_ideb_flow_diff_lag1=flow-C0['half']*v*(1-p)*last-last,
                         ideb_flow_lag1=flow,ideb_flow_ratio_lag1=flow/(last+1)).items():
                        r[mode+'_'+col]=value
                r['previous_cohort']=c
                r['source_gap']=t-max((u for u in range(2008,t) if (s,g,u) in original),default=0)
                r['recent']=int(r['gap']==1)
                r['previous_zero']=int(r['gap']==1 and last==0)
                out.append(r)
            if target is not None:
                if c>0: ratios.append(target/c)
                ses=C0['alpha']*target+(1-C0['alpha'])*ses if obs else target
                obs.append(target); years.append(t)
            if (s,g,t) in total: last_size=total[s,g,t]
    df=pd.DataFrame(out).sort_values(KEYS[::-1]).reset_index(drop=True)
    if reconcile: return df
    df=df.merge(archive.drop(columns=['ses_065']),on=KEYS,how='outer',suffixes=('','_archive'),validate='1:1',indicator=True)
    print('2025 mapped keys',sum(g in old.INEP_2025_STAGE_COLUMNS for s,g in keys),'with label',len(targets))
    print(df._merge.value_counts(),df.groupby('prediction_year').size())
    assert not (df._merge=='right_only').any()
    df['balanced']=df._merge=='both'
    assert np.allclose(df.loc[df.balanced,'target'],df.loc[df.balanced,'target_archive'])
    return df

if __name__=='__main__':
    panel(bool({'--reconcile','--full'} & set(sys.argv[2:])), '--full' in sys.argv[2:]).to_csv(sys.argv[1],index=False)
    if '--histories' in sys.argv: pd.Series(HISTORIES).rename('count').rename_axis(['school','grade','year']).reset_index().to_csv(sys.argv[sys.argv.index('--histories')+1],index=False)
