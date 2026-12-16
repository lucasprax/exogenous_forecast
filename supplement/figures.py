"""Regenerate the vector figures from summary CSV files."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

here=Path(__file__).resolve().parent
dest=here/'earlier_figures'
dest.mkdir(exist_ok=True)
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#afb9c2','ytick.major.size':0,'xtick.major.size':3,
    'xtick.color':'#263846','ytick.color':'#263846','text.color':'#122c40','axes.labelcolor':'#18354a'})
navy,teal,orange,gray='#153c60','#007568','#b5480f','#556778'
def save(f,n):
    f.savefig(dest/(n+'.pdf'),bbox_inches='tight',pad_inches=.035)
    plt.close(f)

f,a=plt.subplots(figsize=(6.95,1.52))
a.axis('off')
a.set(xlim=(2011.8,2026),ylim=(-.15,3.98))
for year in range(2015,2026): a.text(year+.5,3.5,str(year),ha='center',va='center',size=8)
for j,(name,blocks) in enumerate([
    ('Archived panel',[(2015,2017,'Fit',gray),(2017,2020,'Selection',navy),(2020,2026,'Annual evaluation',teal)]),
    ('2024 comparison',[(2021,2022,'Fit',gray),(2022,2024,'Selection',navy),(2024,2025,'Test',teal)]),
    ('New refits',[(2017,2020,'Initial fit',gray),(2020,2026,'Annual evaluation',teal)])]):
    a.text(2014.84,2.54-j,name,va='center',ha='right',weight='bold',size=8.6)
    for x,end,label,color in blocks:
        a.add_patch(Rectangle((x,2.15-j),end-x-.025,.76,color=color,lw=0))
        a.text((x+end)/2,2.53-j,label,va='center',ha='center',color='white',size=8.3)
for x in range(2015,2027): a.plot([x,x],[.05,3.12],lw=.45,color='white',alpha=.48)
save(f,'windows')

d=pd.read_csv(here/'multiyear_balanced_yearly_comparison.csv')
f,a=plt.subplots(figsize=(3.52,2.36))
a.axvspan(2016.7,2019.5,color='#eaf0f5')
a.grid(axis='y',lw=.5,color='#ced8e1')
for i,label,sty,color in [(2,'archived local procedure','o-',navy),(4,'History + archived local procedure','s--',gray),(9,'Compact + SVR','D-',teal)]:
    a.plot(d.year,d.iloc[:,i],sty,ms=4,lw=1.6,label=label,color=color)
a.set(xlim=(2016.7,2025.3),ylim=(7,15),ylabel='MAE (students)',xticks=range(2017,2026,2),yticks=range(8,16,2))
a.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=3,fontsize=7.8,frameon=False,handlelength=1.6,columnspacing=1,handletextpad=.45)
save(f,'annual')

d=pd.read_csv(here/'iterative_refinement_rfe_metrics.csv')
d=d[d.archived_version=='archived_first'].sort_values('n_features_val')
f,a=plt.subplots(figsize=(3.42,2.08))
a.grid(axis='y',lw=.5,color='#ced8e1')
a.set_xscale('log')
a.plot(d.n_features_val,d.pooled_mae_2022_2023,'o-',color=navy,ms=3.9,lw=1.4)
lim=d.pooled_mae_2022_2023.min()*1.005
a.axhline(lim,ls='--',color=orange,lw=1.4)
a.text(285,lim+.004,'0.5% tolerance',ha='right',color=orange,fontsize=9)
r=d.loc[d.n_features_val==28].iloc[0]
a.scatter([28],[r.pooled_mae_2022_2023],s=43,color=teal,zorder=4)
a.annotate('Selected',xy=(28,r.pooled_mae_2022_2023),xytext=(14,8.585),color=teal,fontsize=9,
           arrowprops={'arrowstyle':'->','color':teal})
a.set(xlabel='Predictors retained (log scale)',ylabel='Validation MAE',xlim=(12,325),ylim=(8.575,d.pooled_mae_2022_2023.max()+.01))
a.set_xticks([14,20,28,40,60,100,180,300],['14','20','28','40','60','100','180','300'])
a.minorticks_off()
save(f,'pruning')

d=pd.read_csv(here/'stage.csv')
f,axes=plt.subplots(1,3,figsize=(6.25,2.05),sharey=True,sharex=True)
groups=['early_childhood','elementary_early','elementary_late','high_school','adult_education']
labels=['Early childhood','Grades 1–5','Grades 6–9','High school','Adult education']
for a,p,title in zip(axes,['secondary24','balanced25','expanded25'],['2024 • 30 inputs','2025 • balanced','2025 • expanded']):
    q=d[d.panel==p].set_index('stage').loc[groups]
    a.axvline(0,color=gray,ls=':',lw=1)
    for i,(_,row) in enumerate(q.iterrows()):
        a.plot([row.adjlo,row.adjhi],[4-i]*2,color=teal if row.adjlo>0 else navy,lw=1.7)
        a.plot(row.gain,4-i,'o',color=teal if row.adjlo>0 else navy,ms=4.6)
    a.set(xticks=[-.4,0,.4,.8],xlim=(-.5,1.07),ylim=(-.5,4.5))
    a.set_title(title,fontsize=9.6,weight='bold')
    a.set_yticks(range(5),labels[::-1],fontsize=9.4)
    a.tick_params(axis='x',labelsize=9)
    a.grid(axis='y',color='#dee4e9',lw=.6)
    a.set_axisbelow(True)
f.supxlabel('MAE reduction (students)',size=10,y=-.1)
save(f,'stage')
