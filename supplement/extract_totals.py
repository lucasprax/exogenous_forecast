"""Extract school-level stage totals of the 2017-2022 School Census for the study schools.

Usage: python extract_totals.py folder_with_year_zips full_zip_3636.csv stage_totals_2017_2022.csv
The files are microdados_censo_escolar_YYYY.zip from download.inep.gov.br/dados_abertos, saved as YYYY.zip."""
import zipfile,sys,pandas as pd
S,keys,dest=sys.argv[1:4]; ids=set(pd.read_csv(keys).iloc[:,0])
want=['CO_ENTIDADE','TP_SITUACAO_FUNCIONAMENTO','QT_MAT_BAS','QT_DOC_BAS','QT_TUR_BAS','QT_SALAS_UTILIZADAS','QT_MAT_INF_CRE','QT_MAT_INF_PRE','QT_MAT_FUND_AI','QT_MAT_FUND_AF','QT_MAT_MED','QT_MAT_EJA_FUND','QT_MAT_EJA_MED']
out=[]
for y in range(2017,2023):
    z=zipfile.ZipFile(f'{S}/{y}.zip'); n=[i for i in z.infolist() if i.filename.lower().endswith('.csv') and 'ed_basica' in i.filename.lower()][0]
    d=pd.read_csv(z.open(n),sep=';',encoding='latin1',usecols=lambda c:c in want,low_memory=False); print(y,len(d),set(want)-set(d)); d=d[d.CO_ENTIDADE.isin(ids)]; assert d.CO_ENTIDADE.is_unique; out.append(d.assign(year=y))
pd.concat(out).to_csv(dest,index=False)
