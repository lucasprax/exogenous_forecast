"""Manuscript figures from main_pairs.csv and main_metrics.csv, plus the diagram of the study design."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
H = Path(__file__).resolve().parent; F = H.parent / 'figures'; F.mkdir(exist_ok=True)
mpl.rcParams.update({'pdf.fonttype': 42, 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'axes.edgecolor': '#afb9c2', 'ytick.major.size': 0,
    'xtick.color': '#263846', 'ytick.color': '#263846', 'axes.labelcolor': '#18354a', 'axes.titlesize': 9, 'axes.titleweight': 'bold'})
navy, teal, orange, gray = '#153c60', '#007568', '#b5480f', '#6d7f8d'
p = pd.read_csv(H / 'main_pairs.csv', dtype={'period': str}); p = p[p.design.eq('reconciled') & p.protocol.eq('tuned') & p.cluster.eq('school')]
m = pd.read_csv(H / 'main_metrics.csv', dtype={'period': str}); m = m[m.design.eq('reconciled') & m.protocol.eq('tuned') & m.subset.eq('all')]
def pick(a, b, period='2020-2025', subset='all'):
    q = p[p.base.eq(a) & p.candidate.eq(b) & p.period.eq(period) & p.subset.eq(subset)]; assert len(q) == 1, (a, b, len(q)); return q.iloc[0]
def forest(a, items, title):
    n = len(items); a.axvline(0, color=gray, lw=1, ls=':')
    for i, (lab, r) in enumerate(items):
        c = teal if r.lo > 0 else orange if r.hi < 0 else navy; a.plot([r.lo, r.hi], [n - 1 - i] * 2, color=c, lw=1.8); a.plot(r.gain, n - 1 - i, 'o', color=c, ms=4.6)
    a.set_yticks(range(n), [x[0] for x in items][::-1]); a.set(ylim=(-.6, n - .4), title=title); a.grid(axis='y', color='#e3e8ec', lw=.6); a.set_axisbelow(True)
def save(f, name): f.savefig(F / name, bbox_inches='tight', pad_inches=.03); plt.close(f)
f, ax = plt.subplots(1, 2, figsize=(7.1, 2.45), gridspec_kw={'width_ratios': [1, 1.12], 'wspace': .62})
forest(ax[0], [(l, pick('history', c)) for l, c in [('Adjacent grades', 'cohort'), ('School capacity', 'history+capacity'), ('External indicators', 'history+external')]], 'Added to own history')
forest(ax[1], [(l, pick('cohort', 'cohort+' + c)) for l, c in [('School capacity', 'capacity'), ('IDEB', 'ideb'), ('INSE', 'inse'), ('IBGE', 'ibge'), ('S2ID', 's2id'), ('All external indicators', 'external'), ('Reassigned indicators', 'placebo'), ('Flows, fixed rates', 'fixed'), ('Flows, measured rates', 'mixed')]], 'Added to history and adjacent grades')
ax[0].set(xlim=(-.15, 2.25), xlabel='MAE reduction (students)'); ax[1].set(xlim=(-.08, .08), xticks=[-.08, -.04, 0, .04, .08], xlabel='MAE reduction (students)'); save(f, 'layers.pdf')
years = [str(y) for y in range(2020, 2026)]; f, ax = plt.subplots(2, 1, figsize=(3.75, 3.7), sharex=True, gridspec_kw={'hspace': .28})
for s, l, sty, c in [('history', 'Own history', 's--', gray), ('cohort', 'Plus adjacent grades', 'o-', navy), ('all', 'All exogenous', 'D:', teal)]: ax[0].plot(range(6), m[m.spec.eq(s)].set_index('period').loc[years].mae, sty, color=c, ms=4, lw=1.5, label=l)
ax[0].set(ylabel='MAE (students)', ylim=(6, 11.5)); ax[1].axhline(0, color=gray, lw=1, ls=':')
for k, (a, b, l, sty, c) in enumerate([('cohort+fixed', 'cohort+mixed', 'Measured vs. fixed', 'o', navy), ('cohort', 'cohort+external', 'External', 'D', teal), ('cohort', 'cohort+placebo', 'Reassigned', 's', orange)]):
    r = [pick(a, b, y) for y in years]; ax[1].errorbar(np.arange(6) + (k - 1) * .2, [z.gain for z in r], yerr=[[z.gain - z.lo for z in r], [z.hi - z.gain for z in r]], fmt=sty, color=c, ms=3.8, lw=1.2, label=l)
ax[1].set(ylabel='MAE reduction', xticks=range(6), ylim=(-.2, .2)); ax[1].set_xticklabels(years)
for a in ax: a.grid(axis='y', color='#dde4e9', lw=.5); a.set_axisbelow(True); a.legend(frameon=False, fontsize=7.2, loc='lower center', bbox_to_anchor=(.46, .98), ncol=3, columnspacing=.7, handlelength=1.5, handletextpad=.3)
save(f, 'years.pdf')
G = [('early_childhood', 'Early childhood'), ('elementary_early', 'Grades 1–5'), ('elementary_late', 'Grades 6–9'), ('high_school', 'High school'), ('adult_education', 'Adult education')]
f, ax = plt.subplots(1, 3, figsize=(7.1, 1.85), sharey=True, gridspec_kw={'wspace': .16})
for a, (b, c, t, lim) in zip(ax, [('history', 'cohort', 'Adjacent grades', (-.4, 5)), ('cohort', 'cohort+external', 'External indicators', (-.4, .4)), ('cohort+fixed', 'cohort+mixed', 'Measured vs. fixed rates', (-.4, .4))]):
    items = []
    for g, l in G: r = pick(b, c, subset=g).copy(); r['lo'], r['hi'] = r.adjlo, r.adjhi; items.append((l, r))
    forest(a, items, t); a.set(xlim=lim, xlabel='MAE reduction')
save(f, 'stages.pdf')
# Study design
f = plt.figure(figsize=(7.1, 1.75)); a = f.add_axes([0, 0, 1, 1]); a.set(xlim=(0, 100), ylim=(0, 30)); a.axis('off')
B = [('Data', 'Counts by school\nand grade\nCensus totals\nExternal sources'), ('Preparation', 'Gaps resolved with\nCensus totals\nEditions admitted\nby release date'), ('Input layers', 'Own history\n+ adjacent grades\n+ school capacity\n+ external, flows'), ('Yearly refit', 'Settings chosen\non year t − 1\nTraining before t\nFive seeds'), ('Controls', 'Fixed rates in\nthe equations\nIndicators taken\nfrom other schools'), ('Evaluation', 'Paired differences\nin absolute error\nBootstrap by school')]
for i, (t, s) in enumerate(B):
    x = .4 + i * 16.75; c = teal if i in (2, 4) else navy; a.add_patch(FancyBboxPatch((x, 3), 14.2, 24, boxstyle='round,pad=0,rounding_size=1', fc='#f3f7f9', ec=c, lw=1.1)); a.text(x + 7.1, 23.4, t, ha='center', va='center', weight='bold', color=c, fontsize=8.3); a.text(x + 7.1, 12.2, s, ha='center', va='center', fontsize=6.6, color='#263846', linespacing=1.45)
    if i: a.annotate('', (x - .1, 15), (x - 2.45, 15), arrowprops=dict(arrowstyle='-|>', color=gray, lw=1.2, mutation_scale=8))
save(f, 'design.pdf')
