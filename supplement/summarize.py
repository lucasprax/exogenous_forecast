"""Report estimates, pairs and stage-wise Bonferroni intervals."""
import sys
import pandas as pd
import numpy as np
from panel import HERE, RESULT, KEYS, old, eligible

def interval(d,b,c):
    x=abs(d[b]-d.target); y=abs(d[c]-d.target)
    assert (x-y).notna().all()
    by=(x-y).groupby(d[KEYS[0]]).agg(['sum','size'])
    s,n=by.to_numpy().T
    k=len(s)
    rng=np.random.default_rng(20261215)
    i=rng.integers(k,size=(20000,k),dtype=np.int32)
    draw=s[i].sum(axis=1)/n[i].sum(axis=1)
    lo,hi,adjlo,adjhi=np.quantile(draw,[.025,.975,.005,.995])
    return dict(base=b,candidate=c,n=len(d),schools=k,base_mae=x.mean(),mae=y.mean(),
                gain=(x-y).mean(),lo=lo,hi=hi,adjlo=adjlo,adjhi=adjhi)

def summarize(d):
    secondary=pd.read_csv(RESULT/'results_v5_exogenous_experiments/2024_exploratory_predictions.csv')
    secondary['group']=secondary[KEYS[1]].map(old.STAGE_GROUPS).fillna('other')
    stages=[]; metrics=[]; pairs=[]; availability=[]
    def groups(frame,label,a,b):
        for name,g in [('all',frame),*list(frame.groupby('group')),
                       ('secondary',frame[frame.group.isin(['elementary_late','high_school'])])]:
            stages.append(dict(panel=label,stage=name,**interval(g,a,b)))
    groups(secondary,'secondary24','censo_no_external_db_prediction','corrected_prediction')
    def score(g,subset,year,cols):
        for m in cols:
            diff=g[m]-g.target
            assert diff.notna().all()
            metrics.append(dict(year=year,panel=subset,n=len(g),schools=g[KEYS[0]].nunique(),
                           model=m,mean=g.target.mean(),zeros=(g.target==0).sum(),linked=g.linked.sum(),
                           mae=diff.abs().mean(),rmse=np.sqrt((diff**2).mean()),
                           wape=100*diff.abs().sum()/g.target.sum(),bias=diff.mean()))
    for t,g in d.groupby('prediction_year'):
        b=g[g.balanced]
        availability.append(dict(year=t,ideb=eligible('ideb',t),inse=eligible('inse',t),
                            ref_inse=g.ref_has_inse.sum(),dated_inse=g.dated_has_inse.sum(),
                            changed=((g.ref_inse_adjusted_ideb_flow_diff_lag1-g.dated_inse_adjusted_ideb_flow_diff_lag1).abs()>1e-10).sum()))
        score(b,'balanced',t,['b_fixed','archived_prediction','ses_065','history_only_prediction','candidate_prediction',
              'enrollment_history_only_prediction','pred_v5_19vars','svr_prediction','pred_v5_19_plus_svr',
              'b_ref','b_dated','b_census','blend_ref','blend_dated','blend_census','csr','last_target'])
        score(g,'expanded',t,['e_fixed','last_target','ses_065','csr','e_history','e_census','e_dated','e_ref'])
        if t!=2025: continue
        groups(b,'balanced25','b_census','b_dated')
        groups(g,'expanded25','e_census','e_dated')
        groups(b,'balanced_fixed25','b_fixed','b_dated')
        groups(g,'expanded_fixed25','e_fixed','e_dated')
        score(g,'expanded',t,['e_cat','e_ridge','e_direct','e_vote'])
        for name,sub in [('overlap',b),('additional',g[~g.balanced]),('additional_recent',g[(~g.balanced)&(g.gap==1)]),
                         ('stale',g[g.gap>1]),('linked',g[g.linked]),('unlinked',g[~g.linked]),('recent',g[g.gap==1])]:
            score(sub,name,t,['last_target','ses_065','csr','e_history','e_census','e_dated','e_direct'])
        for sub,a,c in [(b,'b_ref','b_dated'),(b,'blend_ref','blend_dated'),(b,'b_dated','blend_dated'),
                        (b,'archived_prediction','blend_dated'),(b,'csr','b_dated'),(b,'pred_v5_19vars','pred_v5_19_plus_svr'),
                        (g,'e_history','e_census'),(g,'e_ref','e_dated'),(g,'csr','e_dated'),
                        (g,'e_direct','e_dated'),(g,'e_vote','e_dated'),(g,'e_cat','e_dated'),(g,'e_ridge','e_dated'),
                        (g[g.linked],'csr','e_dated')]:
            pairs.append(interval(sub,a,c))
    for f,rows in [('metrics',metrics),('stage',stages),('pairs',pairs),('availability',availability)]:
        pd.DataFrame(rows).to_csv(HERE/(f+'.csv'),index=False,float_format='%.8f')

if __name__=='__main__': summarize(pd.read_csv(sys.argv[1]))
