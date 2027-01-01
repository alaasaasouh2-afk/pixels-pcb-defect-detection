from pathlib import Path
import os,json
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
os.chdir(Path(__file__).resolve().parent)
for f in ['figures','tables']: Path(f).mkdir(exist_ok=True)
O=Path('.')
d=pd.read_csv(O/'metrics.csv')
p=pd.read_csv(O/'per_class_ap.csv')
a=json.loads((O/'dataset_audit.json').read_text())
counts=pd.DataFrame(a['class_counts'])
C=list(counts.index)
M=['image_scratch','image_transfer','template_transfer']
L=['Image scratch','Image transfer','Guided transfer']
S=[42,123,2026]
H=[0,2,4,8,16]
colors=['#975321','#3866a2','#007765']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a5b0bb','text.color':'#152f47','pdf.fonttype':42})
K=['model','seed','shift']
expected={(m,s,h) for m in M for s in S for h in (H if m==M[2] else [0])}
assert len(d)==21 and set(d.set_index(K).index)==expected
assert len(p)==126 and set(p.set_index(K+['class']).index)=={(*k,c) for k in expected for c in C}
assert d.images.eq(500).all() and d.confidence.eq(.25).all() and d.match_iou.eq(.5).all()
np.testing.assert_allclose(p.groupby(K).ap50.mean().sort_index(),d.set_index(K).map50.sort_index())
b=d[d['shift']==0].sort_values(K)
v=b.pivot(index='seed',columns='model',values='map50')[M]*100
q=p[p['shift']==0].pivot(index=['seed','class'],columns='model',values='ap50')[M]*100
g=d[d.model==M[2]].pivot(index='seed',columns='shift',values='map50')*100
def table(name,t):t.to_csv('tables/'+name+'.csv',float_format='%.8f')
def stats(t):return t.agg(['mean','std']).T
counts.loc['All defects']=counts.sum()
counts.loc['Pairs']=a['pairs']
counts['total']=counts.sum(axis=1)
table('01_dataset',counts)
table('02_models',pd.DataFrame({'channels':['I I I','I I I','I T I'],'initialization':['random','COCO','COCO']},index=M))
table('03_settings',pd.Series(dict(architecture='YOLOv8n',optimizer='AdamW',lr0=.001,batch=16,size=640,max_epochs=100,patience=20,split_seed=42,training_seeds='42 123 2026',checkpoint='maximum validation mAP50',confidence=.25,match_IoU=.5,NMS_IoU=.7),name='value'))
scores=['map50','map50_95','precision','recall','macro_f1','object_accuracy']
table('04_aligned_percent',b.set_index(K)[scores]*100)
summary=(b.set_index('model')[scores]*100).groupby(level=0).agg(['mean','std'])
summary.columns=['_'.join(c) for c in summary.columns]
table('05_summary_percent',summary)
delta=pd.DataFrame({'guided_minus_transfer':v[M[2]]-v[M[1]],'transfer_minus_scratch':v[M[1]]-v[M[0]]})
table('06_paired_pp',delta)
table('07_shift_percent',stats(g))
table('08_class_AP_percent',q)
table('09_class_gain_pp',(q[M[2]]-q[M[1]]).groupby('class').agg(['mean','std']))
cms=[];reports=[];errors=[];hist={};epochs=[]
for i,m in enumerate(M):
 mats=[]
 for s in S:
  key=f'{m}_s{s}'
  folder=Path('training')/key
  r=pd.read_csv(folder/'results.csv')
  r.columns=r.columns.str.strip()
  j=json.loads((folder/'best_map50.json').read_text())
  assert list(r.epoch)==list(range(1,len(r)+1))
  metric=r['metrics/mAP50(B)']
  assert np.isclose(metric.max(),j['score']) and np.isclose(metric.iloc[j['epoch']-1],j['score'])
  hist[i,s]=r
  epochs.append([m,s,len(r),j['epoch'],100*j['score']])
  cm=pd.read_csv(O/'evaluation'/(key+'_shift0')/'confusion_matrix.csv',index_col=0).values
  assert np.array_equal(cm.sum(1)[:6],counts.test.iloc[:6])
  mats.append(cm)
  t=cm.diagonal()[:6];pr=t/cm.sum(0)[:6];rc=t/cm.sum(1)[:6];f=2*t/(cm.sum(0)+cm.sum(1))[:6]
  row=b[(b.model==m)&(b.seed==s)].iloc[0]
  np.testing.assert_allclose([pr.mean(),rc.mean(),f.mean(),t.sum()/cm.sum()],row[['precision','recall','macro_f1','object_accuracy']].astype(float))
  for k,c in enumerate(C):reports.append([m,s,c,100*pr[k],100*rc[k],100*f[k],cm[k].sum()])
  errors.append([m,s,cm[:6,6].sum(),cm[6,:6].sum(),cm[:6,:6].sum()-t.sum()])
 cms.append(np.sum(mats,axis=0))
rep=pd.DataFrame(reports,columns=['model','seed','class','precision','recall','F1','support'])
table('10_classification_percent',rep.set_index(['model','class','seed']))
avg=rep.groupby(['model','class'])[['precision','recall','F1']].agg(['mean','std'])
avg.columns=['_'.join(c) for c in avg.columns]
table('11_classification_summary_percent',avg)
err=pd.DataFrame(errors,columns=['model','seed','Missed','Unmatched predictions','Wrong class'])
table('12_errors',err.set_index(['model','seed']))
table('13_epochs',pd.DataFrame(epochs,columns=['model','seed','epochs','selected','val_map50_percent']).set_index(['model','seed']))
print(summary,err,epochs)
pdf=PdfPages('Figures.pdf')
def start(w=8,h=4):return plt.subplots(figsize=(w,h),layout='constrained')
def save(name):
 fig=plt.gcf()
 fig.savefig('figures/'+name+'.png',dpi=320)
 fig.savefig('figures/'+name+'.pdf')
 pdf.savefig(fig);plt.close(fig)
fig,ax=start(10,4);ax.axis('off');ax.set(xlim=(0,10),ylim=(0,4))
for i,(lab,channel,init) in enumerate(zip(L,['[I, I, I]','[I, I, I]','[I, T, I]'],['Random','COCO','COCO'])):
 y=3.35-i*1.18
 for x,txt in zip([1.18,3.5,6.05,8.8],[lab,channel,init+' YOLOv8n','Boxes + classes']):
  ax.text(x,y,txt,ha='center',va='center',bbox=dict(boxstyle='round,pad=.55',fc='white',ec=colors[i]))
 for x,u in [(2.21,2.93),(4.1,4.95),(7.2,7.82)]:ax.annotate('',(u,y),(x,y),arrowprops=dict(arrowstyle='->',color=colors[i]))
ax.text(5,.17,'I = inspected image     T = aligned template     Input size = 640 × 640     Six defect classes',ha='center')
save('01_method')
fig,ax=start()
counts.iloc[:6,:3].plot.bar(stacked=True,color=colors,ax=ax,rot=12)
ax.set_ylabel('Annotated defects');ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.15))
save('02_distribution')
def compare(t,name,label):
 fig,ax=start(9,4.3)
 x=np.arange(len(t))
 for i in range(3):
  ax.errorbar(x+(i-1)*.2,t.iloc[:,i*2],yerr=t.iloc[:,i*2+1],fmt=['o','s','^'][i],color=colors[i],label=L[i],capsize=4)
 ax.set_xticks(x,t.index,rotation=12);ax.set_ylabel(label);ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1));ax.grid(axis='y',alpha=.2)
 save(name)
u=pd.concat([stats(b[b.model==m][scores]*100) for m in M],axis=1)
u.index=['mAP50','mAP50–95','Precision','Recall','Macro F1','Event accuracy']
compare(u,'03_models','Score (%)')
fig,ax=start()
for i,s in enumerate(S):ax.plot(L,v.loc[s],marker='o',color=colors[i],label=str(s))
ax.set_ylabel('Test mAP@50 (%)');ax.legend(title='Seed');save('04_seeds')
compare(q.groupby('class').agg(['mean','std']).loc[C],'05_classes','AP@50 (%)')
fig,ax=start()
ax.errorbar(H,g.mean(),yerr=g.std(),capsize=5,marker='o',color=colors[2],label='Guided transfer')
ax.axhline(v[M[1]].mean(),ls='--',color=colors[1],label='Image transfer mean')
ax.set(xticks=H,xlabel='Rightward template shift (pixels)',ylabel='Test mAP@50 (%)');ax.legend();save('06_shift')
fig,ax=start()
for c,marker in zip(C,'os^Dvx'):
 t=p[(p.model==M[2])&(p['class']==c)].groupby('shift').ap50.mean()*100
 ax.plot(t.index,t,marker=marker,label=c)
ax.legend(bbox_to_anchor=(1,1));ax.set(xticks=H,xlabel='Rightward template shift (pixels)',ylabel='Mean AP@50 (%)');save('07_shift_class')
for loss in [True,False]:
 fig,axs=plt.subplots(3,3,figsize=(10,7),layout='constrained',sharey=True)
 for i in range(3):
  for j,s in enumerate(S):
   ax=axs[i,j];r=hist[i,s]
   keys=['train/box_loss','val/box_loss'] if loss else ['metrics/mAP50(B)','metrics/mAP50-95(B)']
   for k,key in enumerate(keys):ax.plot(r.epoch,r[key],color=colors[k],lw=1.3)
   if i==0:ax.set_title('Seed '+str(s))
   if j==0:ax.set_ylabel(L[i])
   if i==2:ax.set_xlabel('Epoch')
 axs[0,0].legend(['Train','Validation'] if loss else ['mAP50','mAP50–95'],fontsize=8)
 fig.suptitle('Bounding-box loss' if loss else 'Validation detection scores')
 save('08_loss' if loss else '09_validation')
fig,axs=plt.subplots(1,3,figsize=(13,4.6),layout='constrained')
for ax,m,l in zip(axs,cms,L):
 ax.imshow(np.log1p(m),vmin=0,vmax=np.log1p(2000),cmap='Blues')
 for (i,j),x in np.ndenumerate(m):ax.text(j,i,str(x),ha='center',va='center',color='white' if x>70 else '#102942',fontsize=9)
 ax.set_xticks(range(7),C+['background'],rotation=50,ha='right');ax.set_yticks(range(7),C+['background']);ax.set_title(l);ax.set_xlabel('Predicted')
axs[0].set_ylabel('Actual');save('10_confusion')
compare(rep.pivot(index=['seed','class'],columns='model',values='F1')[M].groupby('class').agg(['mean','std']).loc[C],'11_f1','F1 (%)')
fig,ax=start(9,4)
e=err.groupby('model').mean().drop(columns='seed');e.index=L
e.plot.bar(ax=ax,rot=0,color=colors);ax.set_ylabel('Mean events per 500 test pairs');save('12_errors')
pdf.close()
