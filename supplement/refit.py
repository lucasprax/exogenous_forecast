"""Expanding-window refits. Use panel.py first. Outputs with school keys stay local."""
from time import perf_counter
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from panel import KEYS, HISTORY, COHORT, COMPACT, EXT, HERE

def boosting():
    return LGBMRegressor(objective='mae',n_estimators=500, learning_rate=.025,num_leaves=15,
                         min_child_samples=35,subsample=.85,subsample_freq=0,colsample_bytree=.8,
                         reg_lambda=10,verbosity=-1,random_state=10,n_jobs=4)

def fit(df):
    timings=[]; output=[]; permutations=[]
    df['stage']=df[KEYS[1]].astype(str)
    for year in range(2020,2026):
        test=df.loc[df.prediction_year==year].copy()
        for balanced in (True,False):
            tr=df.loc[(df.prediction_year<year)&(df.balanced | (not balanced))]
            te=test.loc[test.balanced | (not balanced)]
            assert tr.prediction_year.max()<year and len(tr)>0
            names=[x for x in COMPACT if balanced or x!='archived_prediction']
            for variant in ['ref','dated','fixed','census','history','ridge','direct','cat','vote']:
                if variant in ('ridge','direct','cat','vote') and (year!=2025 or balanced): continue
                if variant=='history' and balanced: continue
                cols=names
                if variant=='census': cols=[x for x in names if x not in EXT]
                if variant=='history': cols=HISTORY
                if variant=='vote': cols=['prior_lag1','prior_lag2','accel','students_teacher','students_class']
                mode=variant if variant in ('ref','fixed') else 'dated'
                xcols=[mode+'_'+x if x in EXT else x for x in cols]
                X,Z=[d[xcols+['stage']].copy() for d in (tr,te)]
                residual=variant not in ('direct','vote')
                y=tr.target-tr.ses_065 if residual else tr.target
                offset=te.ses_065.to_numpy() if residual else 0.
                learner=boosting()
                if variant=='cat':
                    learner=CatBoostRegressor(iterations=450,depth=5,learning_rate=.035,loss_function='MAE',
                                              l2_leaf_reg=12,random_seed=10,thread_count=4,verbose=False,
                                              allow_writing_files=False,cat_features=['stage'])
                elif variant in ('ridge','vote'):
                    prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),xcols),
                                            ('stage',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['stage'])])
                    learner=make_pipeline(prep,Ridge(alpha=1.0))
                    if variant=='vote':
                        from sklearn.ensemble import VotingRegressor
                        learner=make_pipeline(prep,VotingRegressor([
                            ('xgb',XGBRegressor(n_estimators=500,max_depth=5,learning_rate=.025,
                                                random_state=10,n_jobs=4,tree_method='hist')),
                            ('lgb',LGBMRegressor(n_estimators=500,num_leaves=15,learning_rate=.025,
                                                 random_state=10,n_jobs=4,verbosity=-1))]))
                else:
                    cats=sorted(X.stage.unique())
                    for a in (X,Z): a['stage']=pd.Categorical(a.stage.where(a.stage.isin(cats)),categories=cats)
                name=('b_' if balanced else 'e_')+variant
                start=perf_counter()
                learner.fit(X,y)
                end=perf_counter()
                pred=np.maximum(learner.predict(Z)+offset,0)
                timing=perf_counter()-end
                assert np.isfinite(pred).all()
                test.loc[te.index,name]=pred
                timings.append([year,name,len(X),len(Z),end-start,timing])
                print(year,name,len(X),len(Z),round(abs(te.target-pred).mean(),5),flush=True)
                if year==2025 and not balanced and variant=='dated':
                    rng=np.random.default_rng(20261215)
                    for block,subset in [('history',HISTORY),('cohorts',COHORT),('flows',['dated_'+x for x in EXT]),
                                         ('joint',COHORT+['dated_'+x for x in EXT])]:
                        for k in range(50):
                            order=np.arange(len(Z))
                            for ix in Z.groupby('stage',observed=True).indices.values():
                                order[ix]=rng.permutation(ix)
                            shuffled=Z.copy()
                            shuffled[subset]=Z[subset].to_numpy()[order]
                            delta=abs(te.target-np.maximum(learner.predict(shuffled)+offset,0))-abs(te.target-pred)
                            permutations.append([block,k,delta.mean()])
        for mode in ['ref','dated','census']:
            test['blend_'+mode]=.65*test['b_'+mode]+.35*test.svr_prediction
        output.append(test)
    pd.DataFrame(timings,columns=['year','model','train_n','test_n','fit_s','predict_s']).to_csv(HERE/'runtime.csv',index=False)
    pd.DataFrame(permutations,columns=['block','repeat','mae_increase']).to_csv(HERE/'permutation.csv',index=False)
    return pd.concat(output,ignore_index=True)

if __name__=='__main__':
    fit(pd.read_csv(sys.argv[1])).to_csv(sys.argv[2],index=False)
