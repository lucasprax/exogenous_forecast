"""Derive the input inventory and importance summaries from the archived ranking."""
from panel import HERE, COMPACT, pd
from study_inputs import HYBRID_COHORT_EXT

d=pd.read_csv(HERE/'standardized_ranking_archived_first.csv')
d['block']=d.origin_tier.map({'target_history_ses_archived_stage':'History and stage',
    'censo_escolar_and_cohort':'Census and cohorts','external_db_outside_censo':'Other external'})
d.loc[d.feature.isin(HYBRID_COHORT_EXT),'block']='Mixed flows'
scores=['catboost_importance_pct','lightgbm_importance_pct','ensemble_importance_pct']
assert len(d)==372 and d.feature.is_unique and d.block.notna().all()
tab=d.groupby('block')[scores].sum()
print(tab.to_string())
tab.to_csv(HERE/'importance.csv')
extra=['exog_bf_'+s+'_lag1' for s in ['total_beneficiarios','valor_total_pago','valor_medio_beneficio','cobertura_ratio','growth']]
extra+=['exog_pdm_'+s+'_lag1' for s in ['total_beneficiarios','valor_total_pago','n_matricula']]
extra+=['engineered_beneficiary_rate','engineered_pdm_per_med_student']
d['scope']='Broad designs'
d=pd.concat([d,pd.DataFrame({'feature':extra,'scope':'Longitudinal extension (from schema)','block':'Program data'})],ignore_index=True)
d['compact_order']=[str(COMPACT.index(c)+1) if c in COMPACT else 'always' if c=='stage' else '' for c in d.feature]
definitions={
 'history_length':'Number of previous observations','years_since_last_target':'Year minus last observed year',
 'stage':'Teaching stage code (always included separately)','last_target':'Latest count L','ses_065':'SES forecast S, alpha 0.65',
 'target_trend_5':'OLS slope on year, last five available observations (0 for one observation)',
 'archived_prediction':'archived local procedure forecast for target year','cohort_previous_stage_lag1':'Previous grade last year C',
 'cohort_step2_lag2':'Two grades earlier, two years earlier','cohort_diff_lag1':'C - L',
 'cohort_ratio_lag1':'C/(1+L)','cohort_log_diff_lag1':'log(1+C) - log(1+L)',
 'cohort_csm_pred_lag1':'C times clipped median ratio tau','cohort_csm_diff_lag1':'C*tau - L',
 'cohort_survival_rate_hist':'Historical median transition ratio clipped to [0.3,2.5]',
 'engineered_cohort_share_of_school':'C/(1+basic enrollment)',
 'engineered_school_total_growth_lag1':'Change in basic enrollment divided by 1 + previous basic enrollment',
 'engineered_room_utilization':'Used rooms / existing rooms','engineered_students_per_room':'L / used rooms',
 'engineered_school_occupancy':'Basic enrollment / used rooms','engineered_students_per_staff':'L / employees',
 'engineered_students_per_doc':'Basic enrollment / teachers','engineered_students_per_turma':'Basic enrollment / classes',
 'engineered_stage_share_of_school':'L / basic enrollment','engineered_services_value_per_capita':'Services value added / population',
 'engineered_beneficiary_rate':'Bolsa Familia beneficiaries / population',
 'engineered_pdm_per_med_student':'Program enrollments / (1 + high school enrollment) for eligible stages',
 'ideb_flow_lag1':'F = p*C + (1-p)*L','ideb_flow_diff_lag1':'F - L','ideb_flow_ratio_lag1':'F/(1+L)',
 'ideb_consensus_diff_lag1':'0.40*F + 0.35*B + 0.25*S - L','ideb_eb_csm_diff_lag1':'B - L, B uses a three-transition prior',
 'inse_adjusted_ideb_flow_diff_lag1':'F - L - 0.5*v*(1-p)*L','inse_ideb_vuln_dropout_lag1':'v*(1-p)*L',
 'inse_pc_vuln_123_lag1':'Percent at levels I-III','inse_pc_extreme_12_lag1':'Percent at levels I-II',
 'inse_pc_high_678_lag1':'Percent at levels VI-VIII','inse_muni_diff_lag1':'School minus municipal mean INSE',
 'exog_inse_valor_absoluto':'School INSE mean','exog_inse_classificacao_num':'School INSE category',
 'exog_ibge_pib_growth_lag1':'Change in GDP per capita / (1 + prior GDP per capita)',
 'exog_ibge_pop_growth_lag1':'Population change / (1 + prior population)',
 'exog_bf_growth_lag1':'Change in beneficiary count / (1 + prior count)'}
def meaning(x):
    if x in definitions: return definitions[x]
    if x.startswith('target_mean_'): return 'Mean of last '+x[-1]+' available counts'
    if x.startswith('target_lag_'): return 'Observed lag '+x[-1]+' of enrollment'
    if x.startswith('exog_') and x[5:].isupper(): return 'Latest prior Census record, official field '+x[5:]
    if x.startswith('exog_'): return 'Prior processed indicator, cache field '+x[5:]
    raise ValueError(x)
d['definition_or_source_field']=d.feature.map(meaning)
d['input_type']=['categorical' if x=='stage' or x.startswith('exog_TP_') else 'numeric' for x in d.feature]
assert d.feature.is_unique and set(COMPACT)<=set(d.feature)
d[['feature','block','scope','input_type','compact_order','definition_or_source_field']+scores].to_csv(HERE/'dictionary.csv',index=False)
