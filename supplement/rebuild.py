"""Build readable results tables and vector figures from the included aggregates alone."""
from pathlib import Path
import runpy
import pandas as pd
here=Path(__file__).resolve().parent
def read(name):return pd.read_csv(here/(name+'.csv'))
def show(title,data):
    parts.append('<h2>'+title+'</h2><div>'+data.to_html(index=False,border=0,na_rep='—',float_format=lambda x:f'{x:.3f}')+'</div>')
parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><title>Enrollment results</title>
<style>body{font:15px system-ui;margin:4%;color:#112d40}div{overflow:auto;max-height:74vh}
table{border-collapse:collapse;white-space:nowrap}td,th{padding:6px 12px;text-align:right}td:first-child{text-align:left}
th{background:#174a6b;color:white;position:sticky;top:0}tr:nth-child(even){background:#eff6f9}h2{color:#067568}</style>
<h1>Enrollment forecasts · Aggregate results</h1><p>The first sections hold the results reported in the manuscript. Sections marked Earlier experiments precede the layered study. Results are shown at three decimal places. See README.md for model codes. No school records are needed.</p>''']
m0=read('main_metrics')
q=m0[m0.design.eq('reconciled')&m0.protocol.isin(['tuned','none'])&m0.subset.eq('all')]
assert q[q.period.eq('2020-2025')].n.isin([14348]).all()
for title,name in [('Table 2 · Eligibility','eligibility'),('Section III-D · Reconciliation of missing counts','reconciliation'),('Section III-A · Schools','sample_schools'),('Section III-A · Sample by year','sample_years'),('Tables 3 and 8 · Sample and errors by stage','sample_stage')]: show(title,read(name))
show('Table 5 · MAE by input layer',q.pivot_table(index='spec',columns='period',values='mae').reset_index())
show('Tables 5, 9 and 10 · All scores',m0)
show('Tables 6, 9 and 10, Figures 2–4 · Paired gains',read('main_pairs'))
for title,name in [('Table 7 and Section V-F · Overlap and columns without meaning','overlap_checks'),('Section V-C · Each reassignment draw','main_draws'),('Section V-C · Each training seed','main_seeds'),('Section V-C · Size of the measured-rate signal','main_signal'),('Section V-F · Inherited constants','sensitivity'),('Table 5 and Section V-B · RMSE by layer','layer_rmse'),('Section V-B · Disaster fields by exposure','s2id_exposure'),('Section V-F · Ridge with a selected penalty','ridge_tuned'),('Ridge penalties','ridge_choices'),('Section V-F · Up to 3,000 trees','tree_limit'),('Settings with up to 3,000 trees','tree_limit_choices'),('Section III-A · Sample and 2022 Census','national_profile'),('Section IV · Clipping ranges','clipping'),('Selected settings','main_choices'),('Table 11 · Local and global forecasts','local_metrics'),('Section V-G · Paired gains over the local benchmark','local_pairs'),('Section IV-E · Archived local procedure','replay_check')]: show(title,read(name))
audit=read('audit')
assert audit.groupby('year').n.sum().eq(2909).all()
show('Earlier experiments · Cross-source reconciliation',audit)
show('Earlier experiments · Differences by grade',read('mismatch'))
show('Earlier experiments · Edition choices',read('availability'))
fields=read('dictionary')
show('Earlier experiments · Compact features',fields[fields.compact_order.notna()].sort_values('compact_order',key=lambda x:pd.to_numeric(x,errors='coerce'))[['compact_order','feature','definition_or_source_field']])
show('Earlier experiments · Weight sensitivity',read('matched_weights'))
show('Earlier experiments · Archived phases',read('multiyear_balanced_phase_comparison'))
show('Earlier experiments · Archived comparisons',read('multiyear_cluster_bootstrap'))
m=read('metrics')
show('Earlier experiments · Balanced outcomes',m.query("panel=='balanced' and year==2025"))
q=m[m.model.isin(['b_ref','b_dated','blend_ref','blend_dated','e_ref','e_dated']) & m.panel.isin(['balanced','expanded'])]
show('Earlier experiments · Release rules',q.pivot(index='year',columns='model',values='mae').reset_index())
d=read('gap_metrics')
x=d[d.subset=='all'].set_index('model')
assert x.n.eq(2909).all() and x.schools.eq(412).all()
assert ((x.mae*x.n-x.under-x.over).abs()<1e-5).all()
names='last_target ses_065 csr e_vote e_history e_census e_fixed e_dated e_ridge e_cat e_direct z_last_target census s_dated r_dated'.split()
show('Earlier experiments · Expanded 2025 results',x.loc[names,['mae','rmse','wape','under','over','missed','missed_enrollment']].reset_index())
rows=[]
for label in ['all','recent','balanced','additional','additional_recent','gap','verified_zero','verified_positive','unknown']:
    z=d[d.subset==label].set_index('model')
    r=z.loc['r_dated']
    rows.append(dict(subset=label,keys=r.n,schools=r.schools,zero_pct=100*r.zeros/r.n,
        **z.loc[['e_dated','z_last_target','census','r_dated'],'mae'].to_dict(),under=r.under,over=r.over))
show('Earlier experiments · Coverage and errors',pd.DataFrame(rows))
rows=[]
for mode in ['history','cohort','fixed','dated','direct']:
    rows.append(dict(model=mode,zero=x.at['z_e_'+('census' if mode=='cohort' else mode),'mae'],
             gap=x.at['s_'+mode,'mae'],reconciled=x.at['r_'+mode,'mae']))
show('Earlier experiments · Matched comparisons',pd.DataFrame(rows))
show('Earlier experiments · Paired gains and subgroup differences',read('gap_pairs'))
show('Earlier experiments · Secondary archived models',read('secondary_integration_metrics'))
show('Earlier experiments · Additional archived controls',read('secondary_controls'))
show('Earlier experiments · Importance',read('importance'))
show('Earlier experiments · Stage estimates',read('stage'))
show('Earlier experiments · Original intervals',read('external_db_ablation_by_stage'))
show('All availability experiments',d)
(here/'tables.html').write_text('\n'.join(parts)+'</html>',encoding='utf8')
runpy.run_path(str(here/'main_figures.py'))
runpy.run_path(str(here/'figures.py'))
print('Created',here/'tables.html','with the manuscript figures in',here.parent/'figures','and earlier figures in',here/'earlier_figures')
