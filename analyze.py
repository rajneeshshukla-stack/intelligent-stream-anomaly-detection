import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pathlib,json,itertools,hashlib
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score
R=pathlib.Path(__file__).parent;O=R/'outputs';df=pd.DataFrame(json.loads((O/'metrics.json').read_text()));d=df[df.q==.99];g=d.groupby(['machine','method']).mean(numeric_only=True).reset_index();summary=g.groupby('method')[['AP','AUROC','F1','precision','recall','FPR','event_recall','fit_seconds','score_seconds']].mean();summary.to_csv(O/'summary.csv');g.to_csv(O/'per_machine.csv',index=False)
p=g.pivot(index='machine',columns='method',values='AP');diff=(p.fusion-p['mean']).values;obs=diff.mean();null=np.array([np.mean(diff*np.array(s)) for s in itertools.product([-1,1],repeat=6)]);pv=float(np.mean(np.abs(null)>=abs(obs)-1e-15));rng=np.random.default_rng(2026);boot=np.mean(rng.choice(diff,(10000,6),replace=True),1)
stat=dict(primary_difference=float(obs),machine_differences=diff.tolist(),p_two_sided=pv,null_assignments=64,bootstrap_95_CI=np.quantile(boot,[.025,.975]).tolist(),bootstrap_reps=10000,bootstrap_seed=2026,n_machines=6,positive_machines=int((diff>0).sum()),median_difference=float(np.median(diff)),relative_macro_change_percent=float(obs/p['mean'].mean()*100),method_macro_AP=summary.AP.to_dict())
# Deterministic metric recomputation from every saved prediction file.
errors=[];checks=0
for row in d.to_dict('records'):
 z=np.load(O/f"{row['machine']}_{row['seed']}_{row['method']}.npz");a=average_precision_score(z['labels'],z['score']);u=roc_auc_score(z['labels'],z['score']);f=f1_score(z['labels'],z['score']>np.quantile(z['calibration'],.99,method='higher'),zero_division=0);checks+=3
 if max(abs(a-row['AP']),abs(u-row['AUROC']),abs(f-row['F1']))>1e-12:errors.append(row)
stat['metric_recompute_checks']=checks;stat['metric_recompute_errors']=len(errors)
# Seed stability: paired macro values, not independent datasets.
stat['seed_macro_AP']={str(s):d[(d.seed==s)&(d.method=='fusion')].AP.mean() for s in [11,29,47]}
# Tail saturation diagnostic (fixed primary scores; descriptive only).
sat=[]
for m in p.index:
 z=np.load(O/f'{m}_11_fusion.npz');s=z['score'];sat.append(dict(machine=m,max_score_fraction=float((s==s.max()).mean()),unique_scores=int(len(np.unique(s)))))
stat['saturation']=sat
(O/'statistics.json').write_text(json.dumps(stat,indent=2));df.to_csv(O/'metrics.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7,3.4));x=np.arange(6);w=.23
for j,(method,label) in enumerate([('mean','Deep mean'),('fusion','Tail breadth fusion'),('persistence','Persistence')]):ax.bar(x+(j-1)*w,p[method],w,label=label)
ax.set_xticks(x,[s.replace('machine-','') for s in p.index]);ax.set_xlabel('Server stream');ax.set_ylabel('Average precision');ax.set_ylim(0,1);ax.legend(ncol=3,fontsize=8);fig.tight_layout();fig.savefig(O/'AP.png',dpi=220);plt.close(fig)
s=df[df.method=='fusion'].groupby(['machine','q']).mean(numeric_only=True).groupby('q')[['F1','FPR','recall']].mean()
fig,ax=plt.subplots(figsize=(6.5,3));
for c in s:ax.plot(s.index,s[c],marker='o',label=c)
ax.set_xlabel('Calibration quantile');ax.set_ylabel('Machine macro value');ax.legend();fig.tight_layout();fig.savefig(O/'sensitivity.png',dpi=220);plt.close(fig)
m='machine-1-1';z=np.load(O/f'{m}_11_fusion.npz');n=np.load(O/f'{m}_11_mean.npz');fig,axs=plt.subplots(2,1,figsize=(7,3.6),sharex=True)
for ax,zz,label in zip(axs,[n,z],['Deep mean','Tail breadth fusion']):
 ax.plot(zz['score'],lw=.5);ax.fill_between(np.arange(len(zz['labels'])),0,1,where=zz['labels']==1,transform=ax.get_xaxis_transform(),alpha=.2,color='red');ax.axhline(np.quantile(zz['calibration'],.99,method='higher'),ls='--',color='black',lw=.8);ax.set_ylabel(label,fontsize=8)
axs[-1].set_xlabel('Test sample index after warmup');fig.tight_layout();fig.savefig(O/'trace.png',dpi=220);plt.close(fig)
print(summary.round(5).to_string());print(json.dumps(stat,indent=2));print(pd.DataFrame(json.loads((O/'splits.json').read_text())).to_string(index=False))
