"""Aggregate the retrospective audit and matched comparisons. No key-level output."""
import sys,csv
from zipfile import ZipFile
from io import TextIOWrapper
import numpy as np
import pandas as pd
from panel import DATA,HERE,KEYS,old
from summarize import interval
s,g,t=KEYS
def score(d,m):
    err=d[m]-d.target
    assert np.isfinite(err).all()
    miss=(d[m]==0)&(d.target>0)
    return dict(model=m,n=len(d),schools=d[s].nunique(),zeros=sum(d.target==0),positive=sum(d.target>0),
        mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),wape=100*err.abs().sum()/d.target.sum() if d.target.sum() else np.nan,
        bias=err.mean(),under=(-err).clip(lower=0).sum(),over=err.clip(lower=0).sum(),
        under_n=sum(err<0),over_n=sum(err>0),missed=sum(miss),missed_enrollment=d.loc[miss,'target'].sum())
def read_sources():
    keys=pd.read_csv(DATA/'amostras/samples/full_zip_3636.csv')
    with ZipFile(DATA/'dados/microdados_censo_escolar_2025_.zip') as z:
        def read(name,fields):
            with z.open(f'microdados_censo_escolar_2025/dados/Tabela_{name}_2025.csv') as f:
                return pd.read_csv(f,sep=';',encoding='latin1',usecols=fields)
        mun=read('Escola',['CO_ENTIDADE','CO_MUNICIPIO']).set_index('CO_ENTIDADE').CO_MUNICIPIO
        enroll=read('Matricula',['CO_ENTIDADE']).CO_ENTIDADE
    eligible=keys[keys[g].isin(old.STAGE_CENSUS_COLS)]
    out=eligible[~eligible[s].isin(enroll)]
    print('unmapped',keys[~keys[g].isin(old.STAGE_CENSUS_COLS)][g].value_counts().to_dict(),
          'school code absent from enrollment',len(out),out[s].nunique())
    keys=eligible.copy()
    raw={}
    with ZipFile(DATA/'amostras/mec-prospeccao-amostra500-2025.zip') as z:
        for a,b in eligible.itertuples(index=False,name=None):
            with z.open(f'mec-prospeccao-amostra-2025/prospeccao_split/{a}/{b}/input.csv') as f:
                for row in csv.DictReader(TextIOWrapper(f,encoding='utf-8-sig')):
                    y=int(float(row['YEAR']))
                    v=float(row['TARGET'] or 'nan')
                    if np.isfinite(v) and 2008<=y<=2024:raw[a,b,y]=v
    for y in [2023,2024]:
        tab=pd.read_csv(DATA/f'dados/censo_cache/censo_{y}.csv').set_index('CO_ENTIDADE')
        assert tab.index.is_unique
        def entry(a,b):
            q=tab.loc[a,list(old.STAGE_CENSUS_COLS[b])] if a in tab.index else pd.Series(dtype=float)
            return [raw.get((a,b,y),np.nan),q.sum(min_count=1),next((raw[a,b,k] for k in range(y,2007,-1) if (a,b,k) in raw),np.nan),
                    *[q.get(f'QT_MAT_MED_{field}_{b-24}',np.nan) for field in ('PROP','CT','NM')]]
        keys[['raw'+str(y),'c'+str(y),'last'+str(y),'prop'+str(y),'ct'+str(y),'nm'+str(y)]]=[
            entry(a,b) for a,b in keys[[s,g]].itertuples(index=False,name=None)]
    keys['municipality']=keys[s].map(mun)
    return keys

def contrast(d,b,c):
    # Difference in gains (gap minus recent), with the same school draws for both.
    gain=abs(d[b]-d.target)-abs(d[c]-d.target)
    x=d.gap>1
    a=pd.DataFrame(dict(v=gain*x,n=x.astype(int),w=gain*~x,k=(~x).astype(int))).groupby(d[s]).sum()
    rng=np.random.default_rng(20261215)
    ix=rng.integers(len(a),size=(20000,len(a)),dtype=np.int32)
    v,n,w,k=[r[ix].sum(1) for r in a.to_numpy().T]
    draws=v/n-w/k
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(base=b,candidate=c,gain=gain[x].mean()-gain[~x].mean(),lo=lo,hi=hi)

def main(orig,new):
    d=orig.loc[orig[t]==2025].merge(read_sources(),on=[s,g],validate='1:1')
    assert len(d)==2909 and np.allclose(d.last_target,d.last2024)
    audit=[];diffs=[];results=[];pairs=[]
    for year in ('2023','2024'):
        u,v=d['raw'+year],d['c'+year]
        state=np.select([v.isna(),v==0,u.isna(),u==v],['unknown','zero','positive','agree'],default='different')
        for (avail,st),z in d.groupby([u.notna(),state]):
            audit.append(dict(year=year,supplied=avail,state=st,n=len(z),schools=z[s].nunique(),
                zero2025=sum(z.target==0),positive2025=sum(z.target>0),enrollment2025=z.target.sum()))
        for grade,z in d[state=='different'].groupby(g):
            diffs.append(dict(year=year,grade=grade,n=len(z),schools=z[s].nunique(),difference=(z['c'+year]-z['raw'+year]).sum(),
                         prop_match=sum(z['prop'+year]==z['raw'+year]),ct=z['ct'+year].sum(),nm=z['nm'+year].sum()))
    pd.DataFrame(audit).to_csv(HERE/'audit.csv',index=False)
    pd.DataFrame(diffs).to_csv(HERE/'mismatch.csv',index=False)
    models=list(new.columns[new.columns.get_loc('design')+1:])
    r=new[(new.design=='reconciled')&(new[t]==2025)]
    for prefix,df in [('s_',new[new.design=='supplied']),('r_',r)]:
        a=df.set_index(KEYS)[models].dropna(axis=1,how='all').add_prefix(prefix)
        d=d.merge(a,on=KEYS,validate='1:1')
    assert len(d)==2909 and d.municipality.notna().all()
    print('municipalities',d.municipality.nunique())
    d['census']=d.c2024.fillna(d.last_target)
    base=['last_target','ses_065','csr']+[c for c in d if c.startswith('e_')]+['s_'+m for m in models if 's_'+m in d]
    for m in base:d['z_'+m]=d[m].where(d.gap==1,0.)
    for name,z in [('all',d),('balanced',d[d.balanced]),('additional',d[~d.balanced]),('recent',d[d.gap==1]),
                   ('additional_recent',d[(d.gap==1)&~d.balanced]),('gap',d[d.gap>1]),('verified_zero',d[d.c2024==0]),
                   ('verified_positive',d[d.c2024>0]),('unknown',d[d.c2024.isna()]),('high_school',d[d.group=='high_school'])]:
        for m in base+['z_'+m for m in base]+['census']+['r_'+m for m in models]:
            results.append(dict(year=2025,subset=name,**score(z,m)))
    for name,z in [('restored',r[r.source_gap>1000]),('extended',r)]:
        for m in ['last_target']+models:results.append(dict(year=2025,subset=name,**score(z,m)))
    valid=new[(new.design=='reconciled')&(new[t]==2024)].merge(d[[s,g,'last2023','raw2023','c2023']],on=[s,g])
    valid=valid[valid.last2023.notna()].copy()
    valid['z_last']=valid.raw2023.fillna(0)
    valid['census']=valid.c2023.fillna(valid.last2023)
    for m in ['last2023','z_last','census']+models:
        results.append(dict(year=2024,subset='overlap',**score(valid,m)))
    pd.DataFrame(results).to_csv(HERE/'gap_metrics.csv',index=False)
    tests=[('last_target','z_last_target'),('z_last_target','z_e_dated'),('e_dated','s_dated'),
           ('z_last_target','census'),('census','r_dated'),('z_e_dated','r_dated'),('r_no_indicators','r_dated'),
           ('r_short_dated','r_short_two_part'),('r_short_direct','r_short_two_part'),('r_short_dated','r_matched_svr'),
           ('r_short_dated','r_matched_blend'),('r_matched_svr','r_matched_blend'),('r_dated','r_short_dated')]
    for pre in ['z_e_','s_','r_','r_short_']:
        co='census' if pre=='z_e_' else 'cohort'
        for b,c in [('history',co),(co,'dated'),('fixed','dated'),('direct','dated')]:
            tests.append((pre+b,pre+c))
        if pre in ['s_','r_']:
            tests.extend([(pre+'no_share',pre+co),(pre+'no_adult',pre+co)])
    for b,c in tests:
        pairs.append(dict(subset='all',cluster='school',**interval(d,b,c)))
        if (b,c) in [('z_last_target','z_e_dated'),('r_history','r_cohort'),('r_cohort','r_dated'),
                     ('r_fixed','r_dated'),('census','r_dated'),('e_dated','s_dated')]:
            p=interval(d.assign(cod_entidade=d.municipality),b,c)
            p['clusters']=p.pop('schools')
            pairs.append(dict(subset='all',cluster='municipality',**p))
            for name,z in [('gap',d[d.gap>1]),('recent',d[d.gap==1])]:
                pairs.append(dict(subset=name,cluster='school',**interval(z,b,c)))
            pairs.append(dict(subset='gap_minus_recent',cluster='school',**contrast(d,b,c)))
    pd.DataFrame(pairs).to_csv(HERE/'gap_pairs.csv',index=False)
if __name__=='__main__':main(pd.read_csv(sys.argv[1]),pd.read_csv(sys.argv[2],low_memory=False))
